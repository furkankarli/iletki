//! Framework-agnostic 3D Orientation Gizmo / ViewCube [`ViewportLayer`] with crisp SDF face
//! labels (`TOP`, `BOT`, `FRONT`, `BACK`, `LEFT`, `RIGHT`), 26-region hover highlights, RGB
//! orientation axes, and animated [`CameraTransition`] helpers.

use crate::vertex::Mesh3D;
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, CameraTransition, DrawPhase, DrawPhaseMask, PickId, SdfFontAtlas,
    VIEWCUBE_CAMERA_DIST, VIEWCUBE_CHAMFER_FRAC, VIEWCUBE_HALF_EXTENT, VIEWCUBE_TAN_HALF_FOV, Vec2,
    Vec3, ViewCubeConfig, ViewCubeHit, ViewCubeRegion, ViewportId, viewcube_camera_basis,
    viewcube_hit_test, viewcube_rect, viewcube_transition,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{LayerRevision, PaintCtx, PrepareCtx, ViewportLayer, ViewportLifetime};

const REGION_AXIS: u32 = 255;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewCubeVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color: [u8; 4],
    region_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewCubeUniform {
    view_proj: [[f32; 4]; 4],
    hovered_region: u32,
    is_srgb: u32,
    _pad0: u32,
    _pad1: u32,
}

struct ViewCubeViewport {
    id: ViewportId,
    lifetime: ViewportLifetime,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    rect_px: Option<[u32; 4]>,
    is_3d: bool,
}

struct ViewCubeGpu {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa: u32,
    cube_buf: wgpu::Buffer,
    cube_count: u32,
    axis_buf: wgpu::Buffer,
    axis_count: u32,
    label_buf: wgpu::Buffer,
    label_count: u32,
    _atlas_tex: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    bgl: wgpu::BindGroupLayout,
    cube_pipe: wgpu::RenderPipeline,
    label_pipe: wgpu::RenderPipeline,
    viewports: Vec<ViewCubeViewport>,
}

/// Interactive 3D CAD Orientation Gizmo / ViewCube rendered in [`DrawPhase::Overlay`].
///
/// Supports all 26 clickable regions (6 faces, 12 chamfered edges, 8 isometric corners), live
/// hover highlighting with zero GPU readback latency, crisp SDF face labels, optional X/Y/Z axis
/// tripod, multi-viewport Quad-View sharing, and smooth [`CameraTransition`] animation.
///
/// Strictly zero-tax when hidden (`set_visible(false)` removes the layer from all draw phases).
pub struct ViewCubeLayer {
    layer_id: u16,
    revision: LayerRevision,
    config: ViewCubeConfig,
    visible: bool,
    hovered: Option<ViewCubeRegion>,
    gpu: Option<ViewCubeGpu>,
}

impl std::fmt::Debug for ViewCubeLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewCubeLayer")
            .field("layer_id", &self.layer_id)
            .field("config", &self.config)
            .field("visible", &self.visible)
            .field("hovered", &self.hovered)
            .finish()
    }
}

impl ViewCubeLayer {
    /// Creates a new visible ViewCube layer with identifier `layer_id` and layout `config`.
    #[must_use]
    pub fn new(layer_id: u16, config: ViewCubeConfig) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            config: config.sanitized(),
            visible: true,
            hovered: None,
            gpu: None,
        }
    }

    /// Returns the active sanitized [`ViewCubeConfig`].
    #[must_use]
    pub const fn config(&self) -> ViewCubeConfig {
        self.config
    }

    /// Updates ViewCube layout and behavior configuration.
    pub fn set_config(&mut self, config: ViewCubeConfig) {
        let next = config.sanitized();
        if next != self.config {
            self.config = next;
            self.revision.mark_dynamic();
        }
    }

    /// Returns whether the ViewCube is currently visible.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Shows or hides the ViewCube. Hidden ViewCubes emit zero GPU draws.
    pub fn set_visible(&mut self, visible: bool) {
        if self.visible != visible {
            self.visible = visible;
            self.revision.mark_dynamic();
        }
    }

    /// Returns the currently highlighted [`ViewCubeRegion`], if any.
    #[must_use]
    pub const fn hovered(&self) -> Option<ViewCubeRegion> {
        self.hovered
    }

    /// Explicitly sets the highlighted region (invalidating only the dynamic overlay cache).
    pub fn set_hovered(&mut self, region: Option<ViewCubeRegion>) {
        if self.hovered != region {
            self.hovered = region;
            self.revision.mark_dynamic();
        }
    }

    /// Analytically hit-tests `cursor_logical` against all 26 ViewCube regions in `< 1 µs`.
    #[must_use]
    pub fn hit_test(
        &self,
        camera: &Camera,
        cursor_logical: Vec2,
        viewport_logical: Vec2,
    ) -> Option<ViewCubeHit> {
        if !self.visible {
            return None;
        }
        viewcube_hit_test(camera, self.config, cursor_logical, viewport_logical)
    }

    /// Updates the live hover highlight from pointer motion and returns any hit region.
    ///
    /// Automatically marks the layer's dynamic revision only when the hovered region changes.
    pub fn on_pointer_move(
        &mut self,
        camera: &Camera,
        cursor_logical: Vec2,
        viewport_logical: Vec2,
    ) -> Option<ViewCubeHit> {
        let hit = self.hit_test(camera, cursor_logical, viewport_logical);
        self.set_hovered(hit.map(|h| h.region));
        hit
    }

    /// Resolves a pointer click on the ViewCube into a smooth [`CameraTransition`] framing
    /// `scene_bounds`, returning `(transition, new_orbit_pivot, region)`.
    #[must_use]
    pub fn transition_for_click(
        &self,
        camera: &Camera,
        scene_bounds: Bounds3,
        cursor_logical: Vec2,
        viewport_logical: Vec2,
    ) -> Option<(CameraTransition, Vec3, ViewCubeRegion)> {
        let hit = self.hit_test(camera, cursor_logical, viewport_logical)?;
        let (tr, pivot) = viewcube_transition(
            camera,
            scene_bounds,
            viewport_logical,
            hit.region,
            self.config,
        )?;
        Some((tr, pivot, hit.region))
    }

    /// Releases per-viewport GPU bindings belonging to closed viewports.
    pub fn prune_closed_viewports(&mut self) -> usize {
        let Some(gpu) = self.gpu.as_mut() else {
            return 0;
        };
        let before = gpu.viewports.len();
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());
        before.saturating_sub(gpu.viewports.len())
    }

    fn ensure_gpu<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.gpu.as_ref().is_some_and(|g| {
            g.color_format == ctx.color_format
                && g.depth_format == ctx.depth_format
                && g.msaa == ctx.msaa_samples
        }) {
            return;
        }

        let atlas = SdfFontAtlas::cad_default();
        let atlas_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-3d viewcube sdf font"),
            size: wgpu::Extent3d {
                width: atlas.width(),
                height: atlas.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            atlas_tex.as_image_copy(),
            atlas.data(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas.width()),
                rows_per_image: Some(atlas.height()),
            },
            wgpu::Extent3d {
                width: atlas.width(),
                height: atlas.height(),
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-3d viewcube sdf sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });

        let cube_verts = build_cube_vertices();
        let axis_verts = build_axis_vertices();
        let label_verts = build_label_vertices(&atlas);

        let cube_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d viewcube mesh"),
                contents: bytemuck::cast_slice(&cube_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d viewcube axes"),
                contents: bytemuck::cast_slice(&axis_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let label_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d viewcube labels"),
                contents: bytemuck::cast_slice(&label_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });

        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d viewcube shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/viewcube.wgsl").into()),
            });
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-3d viewcube bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                ViewCubeUniform,
                            >()
                                as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d viewcube layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let vert_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ViewCubeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
                3 => Unorm8x4,
                4 => Uint32
            ],
        };

        let cube_pipe = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d viewcube solid pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_cube"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vert_layout.clone())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_cube"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctx.color_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: ctx.depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: ctx.msaa_samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache: None,
            });

        let label_pipe = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d viewcube label pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_cube"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vert_layout)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_label"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: ctx.color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: ctx.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: ctx.msaa_samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache: None,
            });

        self.gpu = Some(ViewCubeGpu {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            cube_buf,
            cube_count: cube_verts.len() as u32,
            axis_buf,
            axis_count: axis_verts.len() as u32,
            label_buf,
            label_count: label_verts.len() as u32,
            _atlas_tex: atlas_tex,
            atlas_view,
            atlas_sampler,
            bgl,
            cube_pipe,
            label_pipe,
            viewports: Vec::new(),
        });
    }
}

impl<W> ViewportLayer<W> for ViewCubeLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        if self.visible {
            DrawPhaseMask::OVERLAY
        } else {
            DrawPhaseMask::NONE
        }
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        if !self.visible {
            return false;
        }
        self.ensure_gpu(ctx);
        let Some(gpu) = self.gpu.as_mut() else {
            return false;
        };
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());

        let basis = viewcube_camera_basis(ctx.camera);
        let rect_px = basis.and_then(|_| {
            let r = viewcube_rect(self.config, ctx.logical_size)?;
            let dpi = f64::from(ctx.dpi_scale.max(0.01));
            let x = (r.min.x * dpi).floor().max(0.0) as u32;
            let y = (r.min.y * dpi).floor().max(0.0) as u32;
            let w = (r.size().x * dpi).round().max(1.0) as u32;
            let h = (r.size().y * dpi).round().max(1.0) as u32;
            let [aw, ah] = ctx.active_px;
            if x >= aw || y >= ah {
                return None;
            }
            let rw = w.min(aw.saturating_sub(x));
            let rh = h.min(ah.saturating_sub(y));
            (rw >= 8 && rh >= 8).then_some([x, y, rw, rh])
        });

        let vp_idx = if let Some(idx) = gpu.viewports.iter().position(|v| v.id == ctx.viewport_id) {
            idx
        } else {
            let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d viewcube uniform"),
                size: std::mem::size_of::<ViewCubeUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d viewcube bg"),
                layout: &gpu.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&gpu.atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&gpu.atlas_sampler),
                    },
                ],
            });
            gpu.viewports.push(ViewCubeViewport {
                id: ctx.viewport_id,
                lifetime: ctx.viewport_lifetime(),
                uniform_buf,
                bind_group,
                rect_px: None,
                is_3d: false,
            });
            gpu.viewports.len().saturating_sub(1)
        };

        let Some(vp) = gpu.viewports.get_mut(vp_idx) else {
            return false;
        };
        vp.rect_px = rect_px;
        vp.is_3d = basis.is_some();

        if let Some((right, up, forward)) = basis {
            let uniform = ViewCubeUniform {
                view_proj: viewcube_matrix(right, up, forward),
                hovered_region: self.hovered.map_or(u32::MAX, ViewCubeRegion::region_index),
                is_srgb: u32::from(ctx.color_format.is_srgb()),
                _pad0: 0,
                _pad1: 0,
            };
            ctx.queue
                .write_buffer(&vp.uniform_buf, 0, bytemuck::bytes_of(&uniform));
        }
        false
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if phase != DrawPhase::Overlay || !self.visible {
            return;
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let Some(vp) = gpu.viewports.iter().find(|v| v.id == ctx.viewport_id) else {
            return;
        };
        if !vp.is_3d {
            return;
        }
        let Some([rx, ry, rw, rh]) = vp.rect_px else {
            return;
        };

        pass.set_viewport(rx as f32, ry as f32, rw as f32, rh as f32, 0.0, 1.0);
        pass.set_scissor_rect(rx, ry, rw, rh);

        pass.set_pipeline(&gpu.cube_pipe);
        pass.set_bind_group(0, &vp.bind_group, &[]);
        pass.set_vertex_buffer(0, gpu.cube_buf.slice(..));
        pass.draw(0..gpu.cube_count, 0..1);

        if self.config.show_axes && gpu.axis_count > 0 {
            pass.set_vertex_buffer(0, gpu.axis_buf.slice(..));
            pass.draw(0..gpu.axis_count, 0..1);
        }

        if gpu.label_count > 0 {
            pass.set_pipeline(&gpu.label_pipe);
            pass.set_bind_group(0, &vp.bind_group, &[]);
            pass.set_vertex_buffer(0, gpu.label_buf.slice(..));
            pass.draw(0..gpu.label_count, 0..1);
        }

        // Restore full viewport & scissor for subsequent overlay layers.
        let [aw, ah] = ctx.active_px;
        pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, aw, ah);
        pass.set_bind_group(0, ctx.camera_bind_group, &[]);
    }
}

/// Column-major mild-perspective Reversed-Z projection matrix matching [`viewcube_hit_test`]
/// pixel-for-pixel and mapping view depth `[1.5, 8.5]` into NDC `[0.99, 0.85]`.
fn viewcube_matrix(right: Vec3, up: Vec3, forward: Vec3) -> [[f32; 4]; 4] {
    let s = (1.0 / VIEWCUBE_TAN_HALF_FOV) as f32;
    let d = VIEWCUBE_CAMERA_DIST as f32;
    let a = 0.82_f32;
    let b = 0.255_f32;
    let r = right.to_f32();
    let u = up.to_f32();
    let f = forward.to_f32();
    [
        [s * r[0], s * u[0], a * f[0], f[0]],
        [s * r[1], s * u[1], a * f[1], f[1]],
        [s * r[2], s * u[2], a * f[2], f[2]],
        [0.0, 0.0, a * d + b, d],
    ]
}

struct FaceSpec {
    normal: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    base_dir: [i8; 3],
    u_dir: [i8; 3],
    v_dir: [i8; 3],
    label: &'static str,
    color: [u8; 4],
}

const CUBE_FACES: [FaceSpec; 6] = [
    FaceSpec {
        normal: Vec3::Z,
        u_axis: Vec3::X,
        v_axis: Vec3::Y,
        base_dir: [0, 0, 1],
        u_dir: [1, 0, 0],
        v_dir: [0, 1, 0],
        label: "TOP",
        color: [228, 234, 242, 255],
    },
    FaceSpec {
        normal: Vec3::new(0.0, 0.0, -1.0),
        u_axis: Vec3::X,
        v_axis: Vec3::new(0.0, -1.0, 0.0),
        base_dir: [0, 0, -1],
        u_dir: [1, 0, 0],
        v_dir: [0, -1, 0],
        label: "BOT",
        color: [168, 176, 188, 255],
    },
    FaceSpec {
        normal: Vec3::new(0.0, -1.0, 0.0),
        u_axis: Vec3::X,
        v_axis: Vec3::Z,
        base_dir: [0, -1, 0],
        u_dir: [1, 0, 0],
        v_dir: [0, 0, 1],
        label: "FRONT",
        color: [210, 218, 228, 255],
    },
    FaceSpec {
        normal: Vec3::Y,
        u_axis: Vec3::new(-1.0, 0.0, 0.0),
        v_axis: Vec3::Z,
        base_dir: [0, 1, 0],
        u_dir: [-1, 0, 0],
        v_dir: [0, 0, 1],
        label: "BACK",
        color: [204, 212, 222, 255],
    },
    FaceSpec {
        normal: Vec3::X,
        u_axis: Vec3::Y,
        v_axis: Vec3::Z,
        base_dir: [1, 0, 0],
        u_dir: [0, 1, 0],
        v_dir: [0, 0, 1],
        label: "RIGHT",
        color: [198, 206, 218, 255],
    },
    FaceSpec {
        normal: Vec3::new(-1.0, 0.0, 0.0),
        u_axis: Vec3::new(0.0, -1.0, 0.0),
        v_axis: Vec3::Z,
        base_dir: [-1, 0, 0],
        u_dir: [0, -1, 0],
        v_dir: [0, 0, 1],
        label: "LEFT",
        color: [196, 204, 216, 255],
    },
];

fn build_cube_vertices() -> Vec<ViewCubeVertex> {
    let half = VIEWCUBE_HALF_EXTENT;
    let c = VIEWCUBE_CHAMFER_FRAC;
    // 3x3 grid boundaries along each face in [-1, 1] matching VIEWCUBE_CHAMFER_FRAC (0.70 -> UV 0.15..0.85).
    let bands = [(-1.0, -c, -1i8), (-c, c, 0i8), (c, 1.0, 1i8)];
    let mut verts = Vec::with_capacity(6 * 9 * 6);

    for face in &CUBE_FACES {
        let n = face.normal.to_f32();
        for &(v0, v1, vs) in &bands {
            for &(u0, u1, us) in &bands {
                let sx = face.base_dir[0] + face.u_dir[0] * us + face.v_dir[0] * vs;
                let sy = face.base_dir[1] + face.u_dir[1] * us + face.v_dir[1] * vs;
                let sz = face.base_dir[2] + face.u_dir[2] * us + face.v_dir[2] * vs;
                let region_id = ViewCubeRegion::from_dir(sx, sy, sz)
                    .map_or(REGION_AXIS, ViewCubeRegion::region_index);

                // Subtle contrast tint on edge/corner bands for CAD bevel readability.
                let mut col = face.color;
                if us != 0 || vs != 0 {
                    col[0] = col[0].saturating_sub(14);
                    col[1] = col[1].saturating_sub(12);
                    col[2] = col[2].saturating_sub(8);
                }

                let pt = |u: f64, v: f64| -> [f32; 3] {
                    (face.normal * half + face.u_axis * (u * half) + face.v_axis * (v * half))
                        .to_f32()
                };
                let uv = |u: f64, v: f64| -> [f32; 2] {
                    [((u + 1.0) * 0.5) as f32, ((1.0 - v) * 0.5) as f32]
                };

                let bl = ViewCubeVertex {
                    pos: pt(u0, v0),
                    normal: n,
                    uv: uv(u0, v0),
                    color: col,
                    region_id,
                };
                let br = ViewCubeVertex {
                    pos: pt(u1, v0),
                    normal: n,
                    uv: uv(u1, v0),
                    color: col,
                    region_id,
                };
                let tr = ViewCubeVertex {
                    pos: pt(u1, v1),
                    normal: n,
                    uv: uv(u1, v1),
                    color: col,
                    region_id,
                };
                let tl = ViewCubeVertex {
                    pos: pt(u0, v1),
                    normal: n,
                    uv: uv(u0, v1),
                    color: col,
                    region_id,
                };
                verts.extend_from_slice(&[bl, br, tr, bl, tr, tl]);
            }
        }
    }
    verts
}

fn build_axis_vertices() -> Vec<ViewCubeVertex> {
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    let corner = Vec3::splat(-VIEWCUBE_HALF_EXTENT - 0.14);
    let len = 1.18;
    let shaft = 0.036;
    let head = 0.095;
    mesh.push_axis_arrow(Vec3::X, len, shaft, head, [235, 72, 72, 255], PickId::NONE);
    mesh.push_axis_arrow(Vec3::Y, len, shaft, head, [68, 212, 92, 255], PickId::NONE);
    mesh.push_axis_arrow(Vec3::Z, len, shaft, head, [72, 146, 245, 255], PickId::NONE);
    mesh.push_box(
        Vec3::splat(-0.075),
        Vec3::splat(0.075),
        [232, 236, 242, 255],
        PickId::NONE,
        false,
    );
    mesh.vertices
        .into_iter()
        .map(|v| ViewCubeVertex {
            pos: [
                v.position[0] + corner.x as f32,
                v.position[1] + corner.y as f32,
                v.position[2] + corner.z as f32,
            ],
            normal: v.normal,
            uv: [0.5, 0.5],
            color: v.color,
            region_id: REGION_AXIS,
        })
        .collect()
}

fn build_label_vertices(atlas: &SdfFontAtlas) -> Vec<ViewCubeVertex> {
    let half = VIEWCUBE_HALF_EXTENT;
    let lift = half + 0.004;
    let text_color = [32, 40, 52, 245];
    let mut quads = Vec::new();
    let mut verts = Vec::new();

    for face in &CUBE_FACES {
        let region_id =
            ViewCubeRegion::from_dir(face.base_dir[0], face.base_dir[1], face.base_dir[2])
                .map_or(REGION_AXIS, ViewCubeRegion::region_index);
        let n = face.normal.to_f32();

        // Scale label text so "FRONT" / "RIGHT" fits comfortably inside the center face panel.
        let raw_size = atlas.measure_text(face.label, 1.0);
        let max_w = half * VIEWCUBE_CHAMFER_FRAC * 1.62;
        let max_h = half * VIEWCUBE_CHAMFER_FRAC * 0.62;
        let font_scale = if raw_size.x > 0.0 {
            (max_w / raw_size.x).min(max_h) as f32
        } else {
            0.25
        };
        let total_w = (raw_size.x * f64::from(font_scale)) as f32;
        let total_h = font_scale;

        quads.clear();
        atlas.layout_text(
            face.label,
            Vec2::new(-f64::from(total_w) * 0.5, -f64::from(total_h) * 0.5),
            font_scale,
            &mut quads,
        );
        for q in &quads {
            // layout_text uses +Y down, so map local y -> -v_axis so text reads right-side-up!
            let x0 = f64::from(q.rect[0]);
            let y0 = f64::from(q.rect[1]);
            let x1 = f64::from(q.rect[2]);
            let y1 = f64::from(q.rect[3]);
            let pt = |x: f64, y: f64| -> [f32; 3] {
                (face.normal * lift + face.u_axis * x - face.v_axis * y).to_f32()
            };
            let bl = ViewCubeVertex {
                pos: pt(x0, y1),
                normal: n,
                uv: [q.uv_rect[0], q.uv_rect[3]],
                color: text_color,
                region_id,
            };
            let br = ViewCubeVertex {
                pos: pt(x1, y1),
                normal: n,
                uv: [q.uv_rect[2], q.uv_rect[3]],
                color: text_color,
                region_id,
            };
            let tr = ViewCubeVertex {
                pos: pt(x1, y0),
                normal: n,
                uv: [q.uv_rect[2], q.uv_rect[1]],
                color: text_color,
                region_id,
            };
            let tl = ViewCubeVertex {
                pos: pt(x0, y0),
                normal: n,
                uv: [q.uv_rect[0], q.uv_rect[1]],
                color: text_color,
                region_id,
            };
            verts.extend_from_slice(&[bl, br, tr, bl, tr, tl]);
        }
    }
    verts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_faces_have_outward_ccw_winding_and_26_regions() {
        for f in &CUBE_FACES {
            assert!(
                f.u_axis.cross(f.v_axis).approx_eq(f.normal, 1e-12),
                "face {} must satisfy u x v == normal",
                f.label
            );
        }
        let verts = build_cube_vertices();
        assert_eq!(verts.len(), 6 * 9 * 6);
        let mut seen = [false; 26];
        for v in &verts {
            assert!((v.region_id as usize) < 26);
            seen[v.region_id as usize] = true;
        }
        assert!(seen.iter().all(|&b| b));

        let atlas = SdfFontAtlas::cad_default();
        let labels = build_label_vertices(&atlas);
        assert!(!labels.is_empty());
    }

    #[test]
    fn hidden_viewcube_is_strictly_zero_tax() {
        let mut vc = ViewCubeLayer::new(7, ViewCubeConfig::default());
        assert_eq!(ViewportLayer::<()>::phases(&vc), DrawPhaseMask::OVERLAY);
        vc.set_visible(false);
        assert_eq!(ViewportLayer::<()>::phases(&vc), DrawPhaseMask::NONE);
    }
}
