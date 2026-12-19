//! `f64`-anchored octree 3D point cloud layer (`PointCloud3DLayer`) and `PointCloudPlugin`.

use crate::colormap::{ColorMap, ColorMode};
use crate::edl::{EdlConfig, EdlPipelines, EdlUniform, ViewEdlState, supports_edl};
use crate::gpu_cull::{
    ARGS_STRIDE, CHUNK_DRAWN, ChunkView, CullParams, CullPipelines, GpuDraw, LeafTable,
    MIN_GPU_LEAVES, ViewCull,
};
use crate::octree::{OctreeLeaf, partition_point_octree};
use crate::point::{Point3D, PointCloud};
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, DrawPhase, DrawPhaseMask, Mat4, Projection, Vec3, Vec4, ViewportId,
};
use iletki_wgpu::cull::pack_clip_planes;
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, LayerRevision, PICK_ID_FORMAT, PaintCtx, PassHookCtx, PassHookMask,
    PassHookStage, PrepareCtx, SELECTION_ID_FORMAT, ViewportLayer, ViewportLifetime,
    ViewportPlugin, wgpu,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CLOUD_ID: AtomicU64 = AtomicU64::new(1);

/// Identifier of a point-cloud chunk stored inside [`PointCloud3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PointCloudId {
    index: usize,
    generation: u64,
}

/// Screen-space splat shape rendered for each 3D point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PointShape {
    /// Analytic anti-aliased circular disc (default).
    #[default]
    Circle,
    /// Sharp screen-aligned square splat.
    Square,
    /// Opaque circular disc of the configured diameter, antialiased by testing each multisample
    /// sample against the exact circle (the same edge quality as real disc geometry under MSAA).
    ///
    /// Unlike [`PointShape::Circle`] it does not blend: the color's alpha is ignored, depth is
    /// written per covered sample and the result does not depend on draw order. It shades about
    /// half the fragments of `Circle`. Without MSAA the edge is aliased (one sample per pixel),
    /// and on OpenGL / WebGL2, which cannot write a sample mask, it is cut at pixel centers.
    Disc,
}

/// How each point's splat diameter is computed on screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointSizeMode {
    /// Constant diameter in logical screen points (scaled by DPI).
    Pixels(f32),
    /// Perspective-attenuated physical diameter in world units (clamped to `[min_px, max_px]`).
    World {
        /// Physical diameter in world units (e.g. meters).
        diameter: f32,
        /// Minimum rendered diameter in physical pixels.
        min_px: f32,
        /// Maximum rendered diameter in physical pixels.
        max_px: f32,
    },
}

impl Default for PointSizeMode {
    fn default() -> Self {
        Self::Pixels(3.0)
    }
}

/// Rendering and screen-space LOD settings for [`PointCloud3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCloudConfig {
    /// Splat silhouette shape (`Circle` by default).
    pub shape: PointShape,
    /// Splat diameter sizing mode (`Pixels(3.0)` by default).
    pub size: PointSizeMode,
    /// Optional per-frame point budget for continuous uniform-density screen-space LOD.
    ///
    /// When `Some(budget)` and visible leaves exceed `budget` points, each octree leaf receives a
    /// draw fraction proportional to its projected screen radius (close leaves stay at 100%
    /// density while distant leaves smoothly subsample without popping). `None` draws 100% of all
    /// frustum-visible leaves.
    pub lod_point_budget: Option<u32>,
}

impl Default for PointCloudConfig {
    fn default() -> Self {
        Self {
            shape: PointShape::Circle,
            size: PointSizeMode::Pixels(3.0),
            lod_point_budget: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PointUniforms {
    offset_rel_and_elev: [f32; 4],
    elev_axis_and_inv_span: [f32; 4],
    size_and_range: [f32; 4],
    proj_and_inv_vp: [f32; 4],
    pixels_circle: [f32; 4],
    pixels_square_and_outer_sq: [f32; 4],
    modes: [u32; 4],
}

struct CloudChunk {
    generation: u64,
    origin: Vec3,
    local_bounds: Bounds3,
    visible: bool,
    pending: Option<Box<PointCloud>>,
    point_buf: Option<wgpu::Buffer>,
    pick_buf: Option<wgpu::Buffer>,
    point_count: u32,
    has_picks: bool,
    leaves: Vec<OctreeLeaf>,
}

struct Pipelines {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    bind_layout: wgpu::BindGroupLayout,
    lut_tex: wgpu::Texture,
    lut_view: wgpu::TextureView,
    lut_sampler: wgpu::Sampler,
    lut_revision: u64,
    circle_pipeline: wgpu::RenderPipeline,
    square_pipeline: Option<wgpu::RenderPipeline>,
    circle_select_pipeline: Option<wgpu::RenderPipeline>,
    square_select_pipeline: Option<wgpu::RenderPipeline>,
    disc_pipeline: Option<wgpu::RenderPipeline>,
    disc_select_pipeline: Option<wgpu::RenderPipeline>,
    pick_pipeline: wgpu::RenderPipeline,
    color_shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
}

impl Pipelines {
    fn matches<W>(&self, ctx: &PrepareCtx<'_, W>) -> bool {
        self.color_format == ctx.color_format
            && self.depth_format == ctx.depth_format
            && self.msaa_samples == ctx.msaa_samples
    }

    fn build<W>(ctx: &PrepareCtx<'_, W>, lut_bytes: &[[u8; 4]; 256], lut_revision: u64) -> Self {
        let bind_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-points group1 layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(size_of::<PointUniforms>() as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let lut_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-points colormap lut"),
            size: wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(lut_bytes),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let lut_sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-points colormap sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let is_gl = ctx.device.adapter_info().backend == wgpu::Backend::Gl;
        let full_src = point_shader_source(is_gl);
        let color_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-points shader"),
                source: wgpu::ShaderSource::Wgsl(full_src.into()),
            });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-points pipeline layout"),
                bind_group_layouts: &[Some(ctx.camera_bind_group_layout), Some(&bind_layout)],
                immediate_size: 0,
            });

        let circle_pipeline = Self::create_color_pipeline(
            ctx.device,
            &pipeline_layout,
            &color_shader,
            ctx.color_format,
            ctx.depth_format,
            ctx.msaa_samples,
            PointShape::Circle,
            false,
            ctx.pipeline_cache(),
        );
        let pick_pipeline = Self::create_pick_pipeline(
            ctx.device,
            &pipeline_layout,
            &color_shader,
            ctx.pipeline_cache(),
        );

        Self {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
            bind_layout,
            lut_tex,
            lut_view,
            lut_sampler,
            lut_revision,
            circle_pipeline,
            square_pipeline: None,
            circle_select_pipeline: None,
            square_select_pipeline: None,
            disc_pipeline: None,
            disc_select_pipeline: None,
            pick_pipeline,
            color_shader,
            pipeline_layout,
        }
    }

    fn ensure_color_pipeline<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        shape: PointShape,
        with_select_mrt: bool,
    ) {
        let slot = match (shape, with_select_mrt) {
            (PointShape::Circle, false) => return,
            (PointShape::Square, false) => &mut self.square_pipeline,
            (PointShape::Circle, true) => &mut self.circle_select_pipeline,
            (PointShape::Square, true) => &mut self.square_select_pipeline,
            (PointShape::Disc, false) => &mut self.disc_pipeline,
            (PointShape::Disc, true) => &mut self.disc_select_pipeline,
        };
        if slot.is_none() {
            *slot = Some(Self::create_color_pipeline(
                ctx.device,
                &self.pipeline_layout,
                &self.color_shader,
                ctx.color_format,
                ctx.depth_format,
                ctx.msaa_samples,
                shape,
                with_select_mrt,
                ctx.pipeline_cache(),
            ));
        }
    }

    fn color_pipeline(
        &self,
        shape: PointShape,
        with_select_mrt: bool,
    ) -> Option<&wgpu::RenderPipeline> {
        match (shape, with_select_mrt) {
            (PointShape::Circle, false) => Some(&self.circle_pipeline),
            (PointShape::Square, false) => self.square_pipeline.as_ref(),
            (PointShape::Circle, true) => self.circle_select_pipeline.as_ref(),
            (PointShape::Square, true) => self.square_select_pipeline.as_ref(),
            (PointShape::Disc, false) => self.disc_pipeline.as_ref(),
            (PointShape::Disc, true) => self.disc_select_pipeline.as_ref(),
        }
    }

    fn update_lut(&mut self, queue: &wgpu::Queue, lut_bytes: &[[u8; 4]; 256], lut_revision: u64) {
        if self.lut_revision == lut_revision {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(lut_bytes),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.lut_revision = lut_revision;
    }

    #[allow(clippy::too_many_arguments)]
    fn create_color_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
        shape: PointShape,
        with_select_mrt: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::RenderPipeline {
        const POINT_ATTRS: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4, 2 => Float32];
        // Discs are opaque: coverage comes from the per-sample mask, not from alpha.
        let blend = (shape != PointShape::Disc).then_some(wgpu::BlendState::ALPHA_BLENDING);
        let single = [Some(wgpu::ColorTargetState {
            format: color_format,
            blend,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let mrt = [
            Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: SELECTION_ID_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::empty(),
            }),
        ];
        let targets: &[Option<wgpu::ColorTargetState>] =
            if with_select_mrt { &mrt } else { &single };
        let (label, vs_entry, fs_entry, topology) = match (shape, with_select_mrt) {
            (PointShape::Circle, false) => (
                "iletki-points circle pipeline",
                "vs_color_circle",
                "fs_color_circle",
                wgpu::PrimitiveTopology::TriangleList,
            ),
            (PointShape::Circle, true) => (
                "iletki-points circle mrt pipeline",
                "vs_color_circle",
                "fs_color_circle",
                wgpu::PrimitiveTopology::TriangleList,
            ),
            (PointShape::Square, false) => (
                "iletki-points square pipeline",
                "vs_color_square",
                "fs_color_square",
                wgpu::PrimitiveTopology::TriangleStrip,
            ),
            (PointShape::Square, true) => (
                "iletki-points square mrt pipeline",
                "vs_color_square",
                "fs_color_square",
                wgpu::PrimitiveTopology::TriangleStrip,
            ),
            (PointShape::Disc, false) => (
                "iletki-points disc pipeline",
                "vs_color_disc",
                "fs_color_disc",
                wgpu::PrimitiveTopology::TriangleList,
            ),
            (PointShape::Disc, true) => (
                "iletki-points disc mrt pipeline",
                "vs_color_disc",
                "fs_color_disc",
                wgpu::PrimitiveTopology::TriangleList,
            ),
        };
        // GLSL ES 3.0 cannot write `gl_SampleMask`: discs fall back to a pixel-center cut there.
        let fs_entry =
            if fs_entry == "fs_color_disc" && device.adapter_info().backend == wgpu::Backend::Gl {
                "fs_color_disc_center"
            } else {
                fs_entry
            };
        let constants = [("POINT_SAMPLES", f64::from(msaa_samples))];
        let compilation_options = wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Point3D>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &POINT_ATTRS,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs_entry),
                compilation_options,
                targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache,
        })
    }

    fn create_pick_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::RenderPipeline {
        const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
        const PICK_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![3 => Uint32x2];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-points pick pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Point3D>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &POS_ATTR,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<[u32; 2]>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &PICK_ATTR,
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PICK_ID_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache,
        })
    }
}

struct ChunkUniformSlot {
    buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

struct PreparedDraw {
    chunk_index: usize,
    uniform_slot: usize,
    ranges: Vec<Range<u32>>,
}

struct ViewState {
    id: ViewportId,
    picking: bool,
    lifetime: ViewportLifetime,
    draws: Vec<PreparedDraw>,
    uniform_slots: Vec<ChunkUniformSlot>,
    edl: Option<ViewEdlState>,
    /// GPU leaf-cull buffers (non-picking views on capable devices only).
    gpu: Option<ViewCull>,
    gpu_draws: Vec<GpuDraw>,
    /// Whether this frame draws through the GPU cull path.
    gpu_active: bool,
}

impl ViewState {
    fn new<W>(ctx: &PrepareCtx<'_, W>, picking: bool) -> Self {
        Self {
            id: ctx.viewport_id,
            picking,
            lifetime: ctx.viewport_lifetime(),
            draws: Vec::new(),
            uniform_slots: Vec::new(),
            edl: None,
            gpu: None,
            gpu_draws: Vec::new(),
            gpu_active: false,
        }
    }

    fn ensure_slot(
        &mut self,
        slot_index: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Pipelines,
        uniform: &PointUniforms,
    ) {
        while self.uniform_slots.len() <= slot_index {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-points chunk uniform"),
                size: size_of::<PointUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-points chunk bg"),
                layout: &pipelines.bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pipelines.lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&pipelines.lut_sampler),
                    },
                ],
            });
            self.uniform_slots.push(ChunkUniformSlot { buf, bg });
        }
        if let Some(slot) = self.uniform_slots.get(slot_index) {
            queue.write_buffer(&slot.buf, 0, bytemuck::bytes_of(uniform));
        }
    }
}

/// Camera-relative Reversed-Z 3D octree point cloud layer implementing [`ViewportLayer`].
///
/// Supports `f64`-anchored UTM/GIS coordinates, 6 section clip planes, frustum culling per octree
/// leaf, uniform-density screen-space LOD, 1D scientific colormap LUTs, opt-in Eye-Dome Lighting,
/// and 64-bit GPU point picking across simultaneous split viewports.
pub struct PointCloud3DLayer {
    layer_id: u16,
    revision: LayerRevision,
    config: PointCloudConfig,
    color_mode: ColorMode,
    lut_bytes: [[u8; 4]; 256],
    lut_revision: u64,
    edl: EdlConfig,
    pipelines: Option<Pipelines>,
    edl_pipelines: Option<EdlPipelines>,
    chunks: Vec<Option<CloudChunk>>,
    free_chunks: BinaryHeap<Reverse<usize>>,
    pending_clouds: usize,
    views: Vec<ViewState>,
    gpu_culling_enabled: bool,
    /// `Some` once pipelines exist on a device that supports GPU leaf culling.
    cull_pipelines: Option<CullPipelines>,
    leaf_table: Option<LeafTable>,
    leaf_table_dirty: bool,
    leaf_table_generation: u64,
    /// Test-only reference mode that draws every leaf with no culling or LOD.
    #[cfg(test)]
    draw_all_for_test: bool,
}

impl std::fmt::Debug for PointCloud3DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PointCloud3DLayer")
            .field("layer_id", &self.layer_id)
            .field("chunks", &self.chunks.len())
            .field("points", &self.point_count())
            .field("edl", &self.edl.enabled)
            .finish()
    }
}

impl PointCloud3DLayer {
    /// Creates an empty 3D point cloud layer with identifier `layer_id`.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            config: PointCloudConfig::default(),
            color_mode: ColorMode::VertexColor,
            lut_bytes: ColorMap::Viridis.build_lut(),
            lut_revision: 1,
            edl: EdlConfig::default(),
            pipelines: None,
            edl_pipelines: None,
            chunks: Vec::new(),
            free_chunks: BinaryHeap::new(),
            pending_clouds: 0,
            views: Vec::new(),
            gpu_culling_enabled: true,
            cull_pipelines: None,
            leaf_table: None,
            leaf_table_dirty: false,
            leaf_table_generation: 0,
            #[cfg(test)]
            draw_all_for_test: false,
        }
    }

    /// Inserts an `f64`-anchored [`PointCloud`] chunk and returns its [`PointCloudId`].
    pub fn insert(&mut self, cloud: PointCloud) -> PointCloudId {
        self.revision.mark_static();
        self.pending_clouds = self.pending_clouds.saturating_add(1);
        let generation = NEXT_CLOUD_ID.fetch_add(1, Ordering::Relaxed);
        let origin = cloud.origin;
        let local_bounds = cloud.local_bounds;
        let has_picks = !cloud.pick_ids.is_empty();
        let entry = CloudChunk {
            generation,
            origin,
            local_bounds,
            visible: true,
            pending: Some(Box::new(cloud)),
            point_buf: None,
            pick_buf: None,
            point_count: 0,
            has_picks,
            leaves: Vec::new(),
        };
        let index = if let Some(Reverse(idx)) = self.free_chunks.pop()
            && let Some(slot @ None) = self.chunks.get_mut(idx)
        {
            *slot = Some(entry);
            idx
        } else {
            let idx = self.chunks.len();
            self.chunks.push(Some(entry));
            idx
        };
        PointCloudId { index, generation }
    }

    /// Removes a point cloud chunk and releases its GPU buffers.
    pub fn remove(&mut self, id: PointCloudId) -> bool {
        if let Some(slot) = self.chunks.get_mut(id.index)
            && slot.as_ref().is_some_and(|c| c.generation == id.generation)
        {
            if let Some(removed) = slot.take()
                && removed.pending.is_some()
            {
                self.pending_clouds = self.pending_clouds.saturating_sub(1);
            }
            self.free_chunks.push(Reverse(id.index));
            self.leaf_table_dirty = true;
            self.revision.mark_static();
            return true;
        }
        false
    }

    /// Toggles visibility of a point cloud chunk.
    pub fn set_visible(&mut self, id: PointCloudId, visible: bool) {
        if let Some(chunk) = self.chunk_mut(id)
            && chunk.visible != visible
        {
            chunk.visible = visible;
            self.revision.mark_static();
        }
    }

    /// Updates a point cloud chunk's `f64` world origin without re-uploading points.
    pub fn set_origin(&mut self, id: PointCloudId, origin: Vec3) {
        if origin.is_finite()
            && let Some(chunk) = self.chunk_mut(id)
        {
            chunk.origin = origin;
            self.revision.mark_static();
        }
    }

    /// Updates splat shape, sizing mode, and optional continuous screen-space LOD budget.
    pub fn set_config(&mut self, config: PointCloudConfig) {
        if self.config != config {
            self.config = config;
            self.revision.mark_static();
        }
    }

    /// Returns the active [`PointCloudConfig`].
    #[must_use]
    pub const fn config(&self) -> PointCloudConfig {
        self.config
    }

    /// Enables or disables GPU octree-leaf culling (enabled by default).
    ///
    /// The GPU path runs frustum, section-plane and LOD-budget culling in compute shaders and
    /// draws every chunk with one indirect call while keeping the CPU path's draw order, so the
    /// image is unchanged. It needs compute shaders and a device created with
    /// [`wgpu::Features::INDIRECT_FIRST_INSTANCE`]; other devices (including OpenGL / WebGL2)
    /// always use the CPU path. Picking always uses the CPU path.
    pub fn set_gpu_culling_enabled(&mut self, enabled: bool) {
        if self.gpu_culling_enabled != enabled {
            self.gpu_culling_enabled = enabled;
            self.revision.mark_static();
        }
    }

    /// Returns whether GPU octree-leaf culling is allowed (see [`Self::set_gpu_culling_enabled`]).
    #[must_use]
    pub const fn gpu_culling_enabled(&self) -> bool {
        self.gpu_culling_enabled
    }

    /// Switches point shading between vertex RGB, scalar 1D colormap LUT, or `f64` world elevation
    /// colormap LUT without re-uploading point buffers.
    pub fn set_color_mode(&mut self, mode: ColorMode) {
        if self.color_mode == mode {
            return;
        }
        match &mode {
            ColorMode::Scalar { map, .. } | ColorMode::Elevation { map, .. } => {
                self.lut_bytes = map.build_lut();
                self.lut_revision = self.lut_revision.wrapping_add(1);
            }
            ColorMode::VertexColor => {}
        }
        self.color_mode = mode;
        self.revision.mark_static();
    }

    /// Returns the active [`ColorMode`].
    #[must_use]
    pub fn color_mode(&self) -> &ColorMode {
        &self.color_mode
    }

    /// Configures opt-in screen-space Eye-Dome Lighting (`EdlConfig::default()` is disabled with
    /// zero extra GPU allocations or passes).
    pub fn set_edl(&mut self, config: EdlConfig) {
        let clean = config.sanitized();
        if self.edl == clean {
            return;
        }
        self.edl = clean;
        if !self.edl.enabled || self.edl.strength <= 0.0 {
            self.edl_pipelines = None;
            for v in &mut self.views {
                v.edl = None;
            }
        }
        self.revision.mark_static();
    }

    /// Returns the active [`EdlConfig`].
    #[must_use]
    pub const fn edl(&self) -> EdlConfig {
        self.edl
    }

    /// Total number of uploaded + pending points across all live chunks.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.chunks
            .iter()
            .flatten()
            .map(|c| {
                if let Some(p) = &c.pending {
                    p.len()
                } else {
                    c.point_count as usize
                }
            })
            .sum()
    }

    /// Total number of uploaded spatial octree leaves across all live chunks.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.chunks.iter().flatten().map(|c| c.leaves.len()).sum()
    }

    /// Conservative `f64` world-space bounding box of all currently visible point clouds.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let mut bounds = Bounds3::EMPTY;
        for chunk in self.chunks.iter().flatten() {
            if chunk.visible && chunk.origin.is_finite() && !chunk.local_bounds.is_empty() {
                bounds.include(chunk.origin + chunk.local_bounds.min);
                bounds.include(chunk.origin + chunk.local_bounds.max);
            }
        }
        bounds
    }

    fn chunk_mut(&mut self, id: PointCloudId) -> Option<&mut CloudChunk> {
        self.chunks
            .get_mut(id.index)?
            .as_mut()
            .filter(|c| c.generation == id.generation)
    }

    fn prune_closed_viewports(&mut self) {
        self.views.retain(|v| v.lifetime.is_alive());
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.pipelines.as_ref().is_some_and(|p| p.matches(ctx)) {
            if let Some(p) = self.pipelines.as_mut() {
                p.update_lut(ctx.queue, &self.lut_bytes, self.lut_revision);
                p.ensure_color_pipeline(ctx, self.config.shape, ctx.selection_id_attachment());
            }
            return;
        }
        self.views.clear();
        self.cull_pipelines = crate::gpu_cull::supports(ctx.device)
            .then(|| CullPipelines::new(ctx.device, ctx.pipeline_cache()));
        self.leaf_table = None;
        self.leaf_table_dirty = true;
        let mut built = Pipelines::build(ctx, &self.lut_bytes, self.lut_revision);
        built.ensure_color_pipeline(ctx, self.config.shape, ctx.selection_id_attachment());
        self.pipelines = Some(built);
    }

    fn build_uniform(
        &self,
        chunk: &CloudChunk,
        camera: &Camera,
        logical_size: iletki_core::Vec2,
        dpi_scale: f32,
    ) -> PointUniforms {
        let cam_pos = camera.position_3d();
        let offset_rel = (chunk.origin - cam_pos).to_f32();
        let (color_mode_u, elev_axis, elev_offset, scalar_min, inv_span) = match &self.color_mode {
            ColorMode::VertexColor => (0u32, [0.0, 0.0, 1.0], 0.0_f32, 0.0_f32, 1.0_f32),
            ColorMode::Scalar { min, max, .. } => {
                let lo = if min.is_finite() { *min } else { 0.0 };
                let hi = if max.is_finite() { *max } else { lo + 1.0 };
                let span = (hi - lo).abs().max(1e-9);
                let inv = if hi >= lo { 1.0 / span } else { -1.0 / span };
                (1u32, [0.0, 0.0, 1.0], 0.0_f32, lo, inv)
            }
            ColorMode::Elevation { axis, min, max, .. } => {
                let lo = if min.is_finite() { *min } else { 0.0 };
                let hi = if max.is_finite() { *max } else { lo + 1.0 };
                let span = (hi - lo).abs().max(1e-9);
                let inv = if hi >= lo {
                    (1.0 / span) as f32
                } else {
                    (-1.0 / span) as f32
                };
                // Subtract `min` in full f64 against chunk origin before converting to f32!
                let origin_proj = axis.project_f64(chunk.origin) - lo;
                let offset_f32 = if origin_proj.is_finite() {
                    origin_proj as f32
                } else {
                    0.0
                };
                (2u32, axis.unit_vec(), offset_f32, 0.0_f32, inv)
            }
        };

        let shape_u = match self.config.shape {
            PointShape::Circle => 0u32,
            PointShape::Square => 1u32,
            PointShape::Disc => 2u32,
        };
        let (size_mode_u, size_val, min_r, max_r) = size_params(self.config.size);
        let (proj_y_scale, is_persp) = match camera.projection {
            Projection::Perspective3D { fov_y, .. } => {
                let half = (fov_y * 0.5).clamp(1e-4, std::f64::consts::FRAC_PI_2 - 1e-4);
                ((1.0 / half.tan()) as f32, 1u32)
            }
            Projection::Ortho3D { view_height, .. } => {
                let h = if view_height.is_finite() && view_height > 1e-9 {
                    view_height
                } else {
                    1.0
                };
                ((2.0 / h) as f32, 0u32)
            }
            Projection::Ortho2D { zoom, .. } => (zoom.max(1e-9) as f32, 0u32),
        };

        let dpi = if dpi_scale.is_finite() && dpi_scale > 0.0 {
            dpi_scale
        } else {
            1.0
        };
        let vp_x = ((logical_size.x.max(0.0) as f32) * dpi).max(1.0);
        let vp_y = ((logical_size.y.max(0.0) as f32) * dpi).max(1.0);
        let inv_vp_2x = 2.0 / vp_x;
        let inv_vp_2y = 2.0 / vp_y;
        let r_px = (size_val * dpi * 0.5).clamp(min_r, max_r);
        let r_denom = r_px.max(0.25);
        let aa = (1.0 / r_px.max(0.5)).max(0.02);
        let outer = 1.0 + aa * 0.5;
        let inv_aa = 1.0 / aa;
        let eff_r = r_px + 0.5;

        PointUniforms {
            offset_rel_and_elev: [offset_rel[0], offset_rel[1], offset_rel[2], elev_offset],
            elev_axis_and_inv_span: [elev_axis[0], elev_axis[1], elev_axis[2], inv_span],
            size_and_range: [scalar_min, size_val, min_r, max_r],
            proj_and_inv_vp: [proj_y_scale, inv_vp_2x, inv_vp_2y, eff_r / r_denom],
            pixels_circle: [eff_r * inv_vp_2x, eff_r * inv_vp_2y, outer, inv_aa],
            pixels_square_and_outer_sq: [r_px * inv_vp_2x, r_px * inv_vp_2y, outer * outer, 0.0],
            modes: [color_mode_u, shape_u, size_mode_u, is_persp],
        }
    }
}

impl PointCloud3DLayer {
    /// Rebuilds the GPU leaf table after uploads or removals.
    fn refresh_leaf_table(&mut self, device: &wgpu::Device) {
        if !self.leaf_table_dirty && self.leaf_table.is_some() {
            return;
        }
        self.leaf_table_dirty = false;
        self.leaf_table_generation = self.leaf_table_generation.wrapping_add(1);
        let chunks = self.chunks.iter().enumerate().filter_map(|(i, c)| {
            c.as_ref()
                .filter(|c| c.point_buf.is_some() && !c.leaves.is_empty())
                .map(|c| (i, c.leaves.as_slice()))
        });
        self.leaf_table = LeafTable::build(device, chunks, self.leaf_table_generation);
    }

    /// Prepares a colour view on the GPU path: O(chunks) CPU work, leaves are culled on the GPU.
    fn prepare_gpu_view<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        view_idx: usize,
        vp: Mat4,
        margin: [f64; 2],
        lod_budget: Option<u32>,
    ) {
        let (Some(table), Some(cull), Some(pipelines)) = (
            self.leaf_table.as_ref(),
            self.cull_pipelines.as_ref(),
            self.pipelines.as_ref(),
        ) else {
            return;
        };
        let cam_pos = ctx.camera.position_3d();
        let clip = ctx.camera.clip_planes();
        let mut chunk_views = vec![ChunkView::default(); table.chunks.len()];
        let mut uniforms: Vec<PointUniforms> = Vec::new();
        let mut draws: Vec<GpuDraw> = Vec::new();
        for (dst, cl) in chunk_views.iter_mut().zip(&table.chunks) {
            let Some(Some(chunk)) = self.chunks.get(cl.chunk_index) else {
                continue;
            };
            if !chunk.visible || chunk.point_buf.is_none() {
                continue;
            }
            let world = Bounds3::from_corners(
                chunk.origin + chunk.local_bounds.min,
                chunk.origin + chunk.local_bounds.max,
            );
            if !world.is_empty()
                && (!splats_on_screen(world, cam_pos, vp, margin)
                    || leaf_excluded_by_clip_planes(world, clip))
            {
                continue;
            }
            *dst = ChunkView {
                offset_rel: (chunk.origin - cam_pos).to_f32(),
                flags: CHUNK_DRAWN,
            };
            draws.push(GpuDraw {
                chunk_index: cl.chunk_index,
                dense_index: cl.dense_index,
                uniform_slot: uniforms.len(),
                leaf_base: cl.base,
                leaf_count: cl.count,
            });
            uniforms.push(self.build_uniform(chunk, ctx.camera, ctx.logical_size, ctx.dpi_scale));
        }
        let (clip_planes, clip_count) = pack_clip_planes(ctx.camera);
        let vertex_count = match self.config.shape {
            PointShape::Circle | PointShape::Disc => 3,
            PointShape::Square => 4,
        };
        let params = CullParams {
            view_proj: vp.to_cols_array_f32(),
            clip_planes,
            ndc_margin: [margin[0] as f32, margin[1] as f32],
            leaf_count: table.leaf_count,
            clip_count,
            dispatch_x_threads: 0,
            lod_budget: lod_budget.unwrap_or(0),
            vertex_count,
            _pad1: 0,
        };
        let Some(view) = self.views.get_mut(view_idx) else {
            return;
        };
        if let Some(st) = view.edl.as_mut()
            && draws.is_empty()
        {
            st.active = false;
        }
        for (slot, uniform) in uniforms.iter().enumerate() {
            view.ensure_slot(slot, ctx.device, ctx.queue, pipelines, uniform);
        }
        let vc = ViewCull::ensure(&mut view.gpu, ctx.device, cull, table);
        vc.update(ctx.queue, cull, &chunk_views, params);
        view.draws.clear();
        view.gpu_active = !draws.is_empty();
        view.gpu_draws = draws;
    }
}

/// Extra screen margin absorbing rounding in the conservative splat test.
const SCREEN_SAFETY_PX: f64 = 1.0;

/// NDC half-extent of `px` physical pixels across an axis of `axis_px` pixels.
fn ndc_margin(px: f64, axis_px: u32) -> f64 {
    if axis_px == 0 {
        return f64::INFINITY;
    }
    px * 2.0 / f64::from(axis_px)
}

/// Conservative test that splats centred inside `world` can cover a viewport sample.
///
/// Projects the 8 corners of the camera-relative box and grows the NDC rectangle by `margin`
/// (the largest splat half-extent). Boxes reaching the camera plane are kept.
fn splats_on_screen(world: Bounds3, cam_pos: Vec3, vp: Mat4, margin: [f64; 2]) -> bool {
    if world.is_empty() {
        return false;
    }
    let lo = world.min - cam_pos;
    let hi = world.max - cam_pos;
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut all_near, mut all_far) = (true, true);
    for c in 0..8u8 {
        let corner = Vec4::new(
            if c & 1 != 0 { hi.x } else { lo.x },
            if c & 2 != 0 { hi.y } else { lo.y },
            if c & 4 != 0 { hi.z } else { lo.z },
            1.0,
        );
        let clip = vp.mul_vec4(corner);
        // A corner at or behind the camera plane (or NaN from hostile input) is unbounded.
        if clip.w.is_nan() || clip.w <= 1e-6 {
            return true;
        }
        let (nx, ny) = (clip.x / clip.w, clip.y / clip.w);
        min_x = min_x.min(nx);
        max_x = max_x.max(nx);
        min_y = min_y.min(ny);
        max_y = max_y.max(ny);
        // Reversed-Z depth stays in [0, w]; boxes entirely outside one side are clipped.
        all_near &= clip.z > clip.w * (1.0 + 1e-9) + 1e-12;
        all_far &= clip.z < -1e-12;
    }
    if all_near || all_far {
        return false;
    }
    let [mx, my] = margin;
    max_x + mx >= -1.0 && min_x - mx <= 1.0 && max_y + my >= -1.0 && min_y - my <= 1.0
}

/// Budgeted point count for one visible leaf.
///
/// Every visible leaf keeps one point while the budget allows it, and the rest of the budget is
/// shared by `weighted / total_weight` with `floor`, so the sum over all visible leaves never
/// exceeds `budget`.
fn lod_draw_count(
    weighted: f64,
    total_weight: f64,
    count: u32,
    budget: u32,
    visible_leaves: u64,
) -> u32 {
    // Absorbs f64 rounding in `total_weight` so the shares sum strictly below the budget.
    const SAFETY: f64 = 1.0 - 1e-9;
    let share = if total_weight > 0.0 && weighted.is_finite() {
        (weighted / total_weight).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let draw = if u64::from(budget) >= visible_leaves {
        let rest = (u64::from(budget) - visible_leaves) as f64 * SAFETY;
        1.0 + (share * rest).floor()
    } else {
        (share * f64::from(budget) * SAFETY).floor()
    };
    (draw as u32).min(count)
}

/// Shader size parameters `(size_mode, size_value, min_radius_px, max_radius_px)` for `size`.
fn size_params(size: PointSizeMode) -> (u32, f32, f32, f32) {
    match size {
        PointSizeMode::Pixels(px) => {
            let clean = if px.is_finite() {
                px.clamp(0.5, 256.0)
            } else {
                3.0
            };
            (0u32, clean, 0.5_f32, 256.0_f32)
        }
        PointSizeMode::World {
            diameter,
            min_px,
            max_px,
        } => {
            let d = if diameter.is_finite() && diameter > 0.0 {
                diameter
            } else {
                0.05
            };
            let lo = if min_px.is_finite() {
                min_px.clamp(0.5, 256.0) * 0.5
            } else {
                0.5
            };
            let hi = if max_px.is_finite() {
                max_px.clamp(lo * 2.0, 512.0) * 0.5
            } else {
                32.0
            };
            (1u32, d, lo, hi)
        }
    }
}

/// Largest on-screen splat half-extent in physical pixels, including the circle AA feather.
fn max_splat_extent_px(config: PointCloudConfig, dpi_scale: f32) -> f64 {
    let (mode, size, min_r, max_r) = size_params(config.size);
    let dpi = if dpi_scale.is_finite() && dpi_scale > 0.0 {
        dpi_scale
    } else {
        1.0
    };
    let radius = if mode == 0 {
        (size * dpi * 0.5).clamp(min_r, max_r)
    } else {
        max_r
    };
    let feather = if config.shape != PointShape::Square {
        0.5
    } else {
        0.0
    };
    f64::from(radius) + feather
}

fn leaf_excluded_by_clip_planes(world_bounds: Bounds3, clip_planes: &[iletki_core::Plane]) -> bool {
    if world_bounds.is_empty() || clip_planes.is_empty() {
        return false;
    }
    for plane in clip_planes {
        let far = Vec3::new(
            if plane.normal.x >= 0.0 {
                world_bounds.max.x
            } else {
                world_bounds.min.x
            },
            if plane.normal.y >= 0.0 {
                world_bounds.max.y
            } else {
                world_bounds.min.y
            },
            if plane.normal.z >= 0.0 {
                world_bounds.max.z
            } else {
                world_bounds.min.z
            },
        );
        if plane.signed_distance(far) < -1e-4 {
            return true;
        }
    }
    false
}

fn leaf_lod_weight(leaf: &OctreeLeaf, origin: Vec3, cam_pos: Vec3) -> f64 {
    let Some(local_center) = leaf.local_bounds.center() else {
        return 1.0;
    };
    let dist = ((origin + local_center) - cam_pos).length();
    let r = leaf.radius.max(1e-3);
    if !dist.is_finite() || dist <= r {
        return 100.0;
    }
    (r / dist).clamp(1e-4, 100.0)
}

impl PointCloud3DLayer {
    /// Draws the points of `phase`; [`ViewportLayer::paint`] adds the profiling span.
    fn paint_points<W>(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        let Some(pipelines) = &self.pipelines else {
            return;
        };
        let picking = phase == DrawPhase::Picking;
        if phase != DrawPhase::Opaque && !picking {
            return;
        }
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && v.picking == picking)
        else {
            return;
        };
        let gpu = !picking && view.gpu_active;
        if view.draws.is_empty() && !gpu {
            return;
        }
        let pipeline = if picking {
            &pipelines.pick_pipeline
        } else if let Some(p) =
            pipelines.color_pipeline(self.config.shape, ctx.selection_id_attachment())
        {
            p
        } else {
            return;
        };
        pass.set_pipeline(pipeline);
        if gpu {
            let Some(vc) = &view.gpu else {
                return;
            };
            let use_count = self
                .cull_pipelines
                .as_ref()
                .is_some_and(CullPipelines::supports_indirect_count);
            let counts_buf = self.leaf_table.as_ref().map(LeafTable::counts_buf);
            for draw in &view.gpu_draws {
                let (Some(Some(chunk)), Some(slot)) = (
                    self.chunks.get(draw.chunk_index),
                    view.uniform_slots.get(draw.uniform_slot),
                ) else {
                    continue;
                };
                let Some(pt_buf) = &chunk.point_buf else {
                    continue;
                };
                pass.set_bind_group(1, &slot.bg, &[]);
                pass.set_vertex_buffer(0, pt_buf.slice(..));
                if use_count && let Some(cbuf) = counts_buf {
                    pass.multi_draw_indirect_count(
                        vc.args(),
                        u64::from(draw.leaf_base) * ARGS_STRIDE,
                        cbuf,
                        u64::from(draw.dense_index) * 4,
                        draw.leaf_count,
                    );
                } else {
                    pass.multi_draw_indirect(
                        vc.args(),
                        u64::from(draw.leaf_base) * ARGS_STRIDE,
                        draw.leaf_count,
                    );
                }
            }
            return;
        }
        let vertex_count = if picking || self.config.shape == PointShape::Square {
            4u32
        } else {
            3u32
        };
        for draw in &view.draws {
            let Some(Some(chunk)) = self.chunks.get(draw.chunk_index) else {
                continue;
            };
            let Some(pt_buf) = &chunk.point_buf else {
                continue;
            };
            let Some(slot) = view.uniform_slots.get(draw.uniform_slot) else {
                continue;
            };
            pass.set_bind_group(1, &slot.bg, &[]);
            pass.set_vertex_buffer(0, pt_buf.slice(..));
            if picking {
                let Some(pk_buf) = &chunk.pick_buf else {
                    continue;
                };
                pass.set_vertex_buffer(1, pk_buf.slice(..));
            }
            for range in &draw.ranges {
                if range.end > range.start {
                    pass.draw(0..vertex_count, range.clone());
                }
            }
        }
    }
}

impl<W> ViewportLayer<W> for PointCloud3DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::OPAQUE.union(DrawPhaseMask::PICKING)
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn pass_hooks(&self, viewport_id: ViewportId) -> PassHookMask {
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == viewport_id && !v.picking)
        else {
            return PassHookMask::NONE;
        };
        let mut mask = PassHookMask::NONE;
        if view.gpu_active {
            mask = mask.union(PassHookMask::PRE_SCENE);
        }
        if self.edl.enabled
            && self.edl.strength > 0.0
            && self.edl_pipelines.is_some()
            && view.edl.as_ref().is_some_and(|e| e.active)
        {
            mask = mask.union(PassHookMask::POST_SCENE_RESOLVED);
        }
        mask
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.prune_closed_viewports();
        self.ensure_pipelines(ctx);

        // Progressive octree partitioning and GPU upload respecting UploadTracker budget.
        let mut pending = false;
        if self.pending_clouds > 0 {
            for entry in &mut self.chunks {
                let Some(chunk) = entry.as_mut() else {
                    continue;
                };
                let Some(cloud) = &chunk.pending else {
                    continue;
                };
                let pt_bytes = cloud.points.len().saturating_mul(size_of::<Point3D>());
                let pk_bytes = cloud.pick_ids.len().saturating_mul(size_of::<[u32; 2]>());
                if !ctx.uploads.reserve(pt_bytes.saturating_add(pk_bytes)) {
                    pending = true;
                    continue;
                }
                if let Some(cloud) = chunk.pending.take() {
                    self.pending_clouds = self.pending_clouds.saturating_sub(1);
                    self.revision.mark_static();
                    let picks = (cloud.pick_ids.len() == cloud.points.len())
                        .then_some(cloud.pick_ids.as_slice());
                    let (pts, pids, leaves) = partition_point_octree(&cloud.points, picks);
                    if pts.is_empty() {
                        chunk.point_buf = None;
                        chunk.pick_buf = None;
                        chunk.point_count = 0;
                        chunk.has_picks = false;
                        chunk.leaves.clear();
                    } else {
                        chunk.point_count = u32::try_from(pts.len()).unwrap_or(0);
                        chunk.point_buf = Some(ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("iletki-points vertex buffer"),
                                contents: bytemuck::cast_slice(&pts),
                                usage: wgpu::BufferUsages::VERTEX,
                            },
                        ));
                        chunk.has_picks = pids.len() == pts.len() && !pids.is_empty();
                        chunk.pick_buf = chunk.has_picks.then(|| {
                            ctx.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("iletki-points pick buffer"),
                                    contents: bytemuck::cast_slice(&pids),
                                    usage: wgpu::BufferUsages::VERTEX,
                                })
                        });
                        chunk.leaves = leaves;
                    }
                    self.leaf_table_dirty = true;
                    ctx.uploads.finish_upload();
                }
            }
        }

        let picking = ctx.picking_rect_px().is_some();
        let view_idx = self
            .views
            .iter()
            .position(|v| v.id == ctx.viewport_id && v.picking == picking)
            .unwrap_or_else(|| {
                let idx = self.views.len();
                self.views.push(ViewState::new(ctx, picking));
                idx
            });

        // Prepare opt-in EDL state (zero allocation when disabled or unsupported).
        if !picking {
            let want_edl = self.edl.enabled
                && self.edl.strength > 0.0
                && supports_edl(ctx.device, ctx.msaa_samples);
            if want_edl {
                if let Some(u) =
                    EdlUniform::from_camera(ctx.camera, ctx.active_px, ctx.msaa_samples, self.edl)
                {
                    if !self
                        .edl_pipelines
                        .as_ref()
                        .is_some_and(|ep| ep.matches(ctx))
                    {
                        self.edl_pipelines = Some(EdlPipelines::build(ctx));
                        for v in &mut self.views {
                            v.edl = None;
                        }
                    }
                    if let Some(view) = self.views.get_mut(view_idx) {
                        let st = view
                            .edl
                            .get_or_insert_with(|| ViewEdlState::new(ctx.device));
                        st.active = true;
                        st.update(ctx.queue, u);
                    }
                } else if let Some(view) = self.views.get_mut(view_idx)
                    && let Some(st) = view.edl.as_mut()
                {
                    st.active = false;
                }
            } else {
                if self.edl_pipelines.is_some() {
                    self.edl_pipelines = None;
                    for v in &mut self.views {
                        v.edl = None;
                    }
                } else if let Some(view) = self.views.get_mut(view_idx) {
                    view.edl = None;
                }
            }
        }

        if self.pipelines.is_none() {
            return pending;
        }
        let cam_pos = ctx.camera.position_3d();
        let vp = ctx.camera.view_proj_relative(ctx.logical_size);
        let clip_planes = ctx.camera.clip_planes();
        let extent_px = max_splat_extent_px(self.config, ctx.dpi_scale) + SCREEN_SAFETY_PX;
        let margin = [
            ndc_margin(extent_px, ctx.active_px[0]),
            ndc_margin(extent_px, ctx.active_px[1]),
        ];
        let lod_budget = if picking {
            None
        } else {
            self.config.lod_point_budget.filter(|&b| b > 0)
        };

        // GPU leaf culling for colour views; picking keeps the exact CPU path.
        if !picking && self.gpu_culling_enabled && self.cull_pipelines.is_some() {
            self.refresh_leaf_table(ctx.device);
        }
        let gpu_leaves = self
            .leaf_table
            .as_ref()
            .map_or(0, |t| t.leaf_count as usize);
        #[cfg(test)]
        let gpu_leaves = if self.draw_all_for_test {
            0
        } else {
            gpu_leaves
        };
        let use_gpu = !picking
            && self.gpu_culling_enabled
            && self.cull_pipelines.is_some()
            && gpu_leaves >= MIN_GPU_LEAVES;

        if use_gpu {
            self.prepare_gpu_view(ctx, view_idx, vp, margin, lod_budget);
            return pending;
        }

        // Collect visible leaves across all live chunks.
        struct CandidateLeaf {
            chunk_index: usize,
            leaf: OctreeLeaf,
            weight: f64,
        }
        let mut candidates: Vec<CandidateLeaf> = Vec::new();
        let mut total_visible_points = 0u64;
        #[cfg(test)]
        let draw_all = self.draw_all_for_test;
        #[cfg(not(test))]
        let draw_all = false;
        for (chunk_index, entry) in self.chunks.iter().enumerate() {
            let Some(chunk) = entry else { continue };
            if !chunk.visible || chunk.point_buf.is_none() || chunk.leaves.is_empty() {
                continue;
            }
            if picking && !chunk.has_picks {
                continue;
            }
            let chunk_world = Bounds3::from_corners(
                chunk.origin + chunk.local_bounds.min,
                chunk.origin + chunk.local_bounds.max,
            );
            if !draw_all
                && !chunk_world.is_empty()
                && (!splats_on_screen(chunk_world, cam_pos, vp, margin)
                    || leaf_excluded_by_clip_planes(chunk_world, clip_planes))
            {
                continue;
            }
            for &leaf in &chunk.leaves {
                let leaf_world = Bounds3::from_corners(
                    chunk.origin + leaf.local_bounds.min,
                    chunk.origin + leaf.local_bounds.max,
                );
                if !draw_all
                    && !leaf_world.is_empty()
                    && (!splats_on_screen(leaf_world, cam_pos, vp, margin)
                        || leaf_excluded_by_clip_planes(leaf_world, clip_planes))
                {
                    continue;
                }
                let weight = leaf_lod_weight(&leaf, chunk.origin, cam_pos);
                total_visible_points = total_visible_points.saturating_add(u64::from(leaf.count));
                candidates.push(CandidateLeaf {
                    chunk_index,
                    leaf,
                    weight,
                });
            }
        }

        // Optional uniform-density screen-space LOD budget (skipped during exact picking).
        let lod_budget = lod_budget.filter(|&b| !draw_all && total_visible_points > u64::from(b));
        let total_weight: f64 = if lod_budget.is_some() {
            candidates
                .iter()
                .map(|c| c.weight * f64::from(c.leaf.count))
                .sum::<f64>()
                .max(1e-9)
        } else {
            0.0
        };
        let visible_leaves = candidates.len() as u64;

        let mut uniforms_to_upload: Vec<(usize, PointUniforms)> = Vec::new();
        let mut draws: Vec<PreparedDraw> = Vec::new();

        for cand in &candidates {
            let draw_count = if let Some(budget) = lod_budget {
                lod_draw_count(
                    cand.weight * f64::from(cand.leaf.count),
                    total_weight,
                    cand.leaf.count,
                    budget,
                    visible_leaves,
                )
            } else {
                cand.leaf.count
            };
            if draw_count == 0 {
                continue;
            }
            let range = cand.leaf.start..cand.leaf.start.saturating_add(draw_count);
            if let Some(last) = draws.last_mut()
                && last.chunk_index == cand.chunk_index
            {
                if let Some(prev) = last.ranges.last_mut()
                    && prev.end == range.start
                {
                    prev.end = range.end;
                } else {
                    last.ranges.push(range);
                }
            } else {
                let slot_idx = uniforms_to_upload.len();
                if let Some(Some(chunk)) = self.chunks.get(cand.chunk_index) {
                    uniforms_to_upload.push((
                        slot_idx,
                        self.build_uniform(chunk, ctx.camera, ctx.logical_size, ctx.dpi_scale),
                    ));
                    draws.push(PreparedDraw {
                        chunk_index: cand.chunk_index,
                        uniform_slot: slot_idx,
                        ranges: vec![range],
                    });
                }
            }
        }

        let Some(pipelines) = self.pipelines.as_ref() else {
            return pending;
        };
        if let Some(view) = self.views.get_mut(view_idx) {
            if let Some(st) = view.edl.as_mut()
                && draws.is_empty()
            {
                st.active = false;
            }
            for (slot_idx, uniform) in &uniforms_to_upload {
                view.ensure_slot(*slot_idx, ctx.device, ctx.queue, pipelines, uniform);
            }
            view.draws = draws;
            view.gpu_draws.clear();
            view.gpu_active = false;
        }
        pending
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage == PassHookStage::PreScene {
            if let Some(cull) = &self.cull_pipelines
                && let Some(view) = self
                    .views
                    .iter()
                    .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_active)
                && let Some(vc) = &view.gpu
            {
                vc.encode(encoder, cull);
            }
            return;
        }
        if stage != PassHookStage::PostSceneResolved {
            return;
        }
        let Some(pipelines) = &self.edl_pipelines else {
            return;
        };
        if let Some(view) = self
            .views
            .iter_mut()
            .find(|v| v.id == ctx.viewport_id && !v.picking)
            && let Some(edl) = view.edl.as_mut()
        {
            edl.encode(encoder, pipelines, ctx);
        }
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if phase == DrawPhase::Opaque {
            crate::trace::in_pass(pass, "iletki-points splats", |pass| {
                self.paint_points(phase, pass, ctx);
            });
        } else {
            self.paint_points(phase, pass, ctx);
        }
    }
}

/// First-party [`ViewportPlugin`] wrapper for [`PointCloud3DLayer`].
#[derive(Debug)]
pub struct PointCloudPlugin {
    layer: PointCloud3DLayer,
}

impl PointCloudPlugin {
    /// Wraps `layer` as a [`ViewportPlugin`] for [`iletki_wgpu::ViewportBuilder::with_plugin`].
    #[must_use]
    pub const fn new(layer: PointCloud3DLayer) -> Self {
        Self { layer }
    }

    /// Returns a shared reference to the inner [`PointCloud3DLayer`].
    #[must_use]
    pub const fn layer(&self) -> &PointCloud3DLayer {
        &self.layer
    }

    /// Returns a mutable reference to the inner [`PointCloud3DLayer`].
    #[must_use]
    pub fn layer_mut(&mut self) -> &mut PointCloud3DLayer {
        &mut self.layer
    }
}

impl<W> ViewportPlugin<W> for PointCloudPlugin {
    fn id(&self) -> &'static str {
        "iletki-points.point-cloud"
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// The point shader source for one backend.
///
/// OpenGL ES and WebGL2 differ from the other backends in two ways:
/// - Their provoking vertex is the last one, so flat inputs use `either` and the shader writes flat
///   values on every vertex (`ILETKI_FLAT_FIRST == false`).
/// - GLSL ES has no `noperspective` qualifier, so `linear` becomes `perspective`. Every splat corner
///   carries its center's clip `w`, which makes both interpolations the same.
fn point_shader_source(is_gl: bool) -> String {
    let raw = include_str!("shaders/points3d.wgsl");
    if is_gl {
        let adapted = raw
            .replace("@interpolate(flat)", "@interpolate(flat, either)")
            .replace("@interpolate(linear)", "@interpolate(perspective)");
        format!("{CAMERA_WGSL}\nconst ILETKI_FLAT_FIRST: bool = false;\n{adapted}")
    } else {
        format!("{CAMERA_WGSL}\nconst ILETKI_FLAT_FIRST: bool = true;\n{raw}")
    }
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod test_gpu;

#[cfg(test)]
mod tests {
    use super::test_gpu::{block_on, headless_adapter};
    use super::*;
    use iletki_core::{PickId, Plane, UploadBudget};
    use iletki_wgpu::{ViewportConfig, ViewportHost};

    /// Translates every entry point the way the wgpu OpenGL ES backend does (GLSL ES 3.00 for
    /// WebGL2, 3.10 for native GLES), so shader features GLSL ES lacks fail here, without a GL
    /// context.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[allow(clippy::expect_used)]
    fn gl_point_shaders_translate_to_glsl_es() {
        use wgpu::naga;
        use wgpu::naga::back::glsl;

        let src = point_shader_source(true);
        let module = naga::front::wgsl::parse_str(&src).expect("GL point shader parses");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // wgpu's GL backend always reports `SHADER_F16_IN_F32` (`pack2x16float`).
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("GL point shader validates");
        let mut translated = 0;
        for samples in [1.0, 4.0] {
            let mut constants = naga::back::PipelineConstants::default();
            constants.insert("POINT_SAMPLES".to_owned(), samples);
            for version in [
                glsl::Version::Embedded {
                    version: 300,
                    is_webgl: true,
                },
                glsl::Version::Embedded {
                    version: 310,
                    is_webgl: false,
                },
            ] {
                for ep in &module.entry_points {
                    let (m, i) = naga::back::pipeline_constants::process_overrides(
                        &module,
                        &info,
                        Some((ep.stage, &ep.name)),
                        &constants,
                    )
                    .expect("overrides resolve");
                    let options = glsl::Options {
                        version,
                        writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE
                            | glsl::WriterFlags::FORCE_POINT_SIZE,
                        ..glsl::Options::default()
                    };
                    let pipeline = glsl::PipelineOptions {
                        shader_stage: ep.stage,
                        entry_point: ep.name.clone(),
                        multiview: None,
                    };
                    let mut out = String::new();
                    let result = glsl::Writer::new(
                        &mut out,
                        &m,
                        &i,
                        &options,
                        &pipeline,
                        naga::proc::BoundsCheckPolicies::default(),
                    )
                    .and_then(|mut w| w.write().map(|_| ()));
                    assert!(result.is_ok(), "{} for {version:?}: {result:?}", ep.name);
                    translated += 1;
                }
            }
        }
        assert!(translated >= 4 * 9, "translated {translated} entry points");
    }

    #[allow(clippy::expect_used)]
    fn gpu_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let adapter = headless_adapter()?;
        let wanted =
            wgpu::Features::INDIRECT_FIRST_INSTANCE | wgpu::Features::DEPTH32FLOAT_STENCIL8;
        Some(
            block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wanted,
                ..Default::default()
            }))
            .expect("point cloud GPU device"),
        )
    }

    fn mix(mut x: u32) -> u32 {
        x = x.wrapping_add(0x9e37_79b9);
        x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
        x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
        x ^ (x >> 16)
    }

    const UTM: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);

    /// Four overlapping chunks (~44 leaves) of hashed terrain with per-point pick IDs.
    fn scene(config: PointCloudConfig, edl: bool) -> PointCloud3DLayer {
        let mut layer = PointCloud3DLayer::new(9);
        layer.set_config(config);
        for c in 0..4u32 {
            let origin = UTM + Vec3::new(f64::from(c) * 7.0, f64::from(c % 2) * 5.0, 0.0);
            let mut cloud = PointCloud::with_capacity(origin, 150_000);
            for i in 0..150_000u32 {
                let h = mix(i ^ (c << 24));
                let x = (f64::from(h & 0xffff) / 65_535.0 - 0.5) * 16.0;
                let y = (f64::from(h >> 16) / 65_535.0 - 0.5) * 12.0;
                let z = (x * 0.6).sin() + (y * 0.4).cos() * 0.7 + f64::from(mix(h) & 7) * 0.04;
                let color = [
                    (70 + (h & 0x7f)) as u8,
                    (90 + ((h >> 8) & 0x7f)) as u8,
                    (30 + c * 50) as u8,
                    255,
                ];
                cloud.push_point_scalar(
                    Vec3::new(x, y, z),
                    color,
                    z as f32,
                    PickId::new(9, c * 1_000_000 + i + 1, 0),
                );
            }
            layer.insert(cloud);
        }
        if edl {
            layer.set_edl(EdlConfig::enabled());
        }
        layer
    }

    struct Rig {
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    impl Rig {
        fn host(&self, msaa: u32) -> ViewportHost {
            ViewportHost::new(
                &self.device,
                ViewportConfig {
                    color_format: wgpu::TextureFormat::Rgba8Unorm,
                    msaa_samples: msaa,
                    clear_color: [0.04, 0.06, 0.09, 1.0],
                    upload_budget: UploadBudget::UNLIMITED,
                    initial_px: [320, 200],
                    ..ViewportConfig::default()
                },
            )
            .unwrap()
        }

        fn render(
            &self,
            host: &mut ViewportHost,
            layer: &mut PointCloud3DLayer,
            cam: &Camera,
        ) -> Vec<u8> {
            *host.camera_mut() = cam.clone();
            let mut enc = self.device.create_command_encoder(&Default::default());
            host.render_to_texture(&self.device, &self.queue, &mut enc, &(), &mut [layer]);
            self.queue.submit([enc.finish()]);
            host.readback_rgba_blocking(&self.device, &self.queue)
                .unwrap()
                .pixels
        }

        fn picks(&self, host: &mut ViewportHost, layer: &mut PointCloud3DLayer) -> Vec<(u32, u32)> {
            let mut ids: Vec<(u32, u32)> = host
                .pick_rect_blocking(
                    &self.device,
                    &self.queue,
                    &(),
                    &mut [layer],
                    [0, 0, 320, 200],
                )
                .unwrap()
                .iter()
                .map(|h| (h.id.object, h.depth.to_bits()))
                .collect();
            ids.sort_unstable();
            ids
        }

        /// Sum of `instance_count` over a view's indirect args.
        fn drawn_points(&self, layer: &PointCloud3DLayer) -> u64 {
            let Some(vc) = layer
                .views
                .iter()
                .find(|v| !v.picking)
                .and_then(|v| v.gpu.as_ref())
            else {
                return 0;
            };
            let size = vc.args().size();
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(vc.args(), 0, &staging, 0, size);
            self.queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(60)),
                })
                .unwrap();
            rx.try_recv().unwrap().unwrap();
            let data = staging.slice(..).get_mapped_range().unwrap();
            let args: &[[u32; 4]] = bytemuck::cast_slice(&data);
            args.iter().map(|a| u64::from(a[1])).sum()
        }
    }

    fn cameras() -> Vec<(&'static str, Camera)> {
        let persp = |eye: Vec3, target: Vec3, fov: f64| {
            Camera::perspective_3d(UTM + eye, UTM + target, Vec3::Z, fov.to_radians(), 0.1)
        };
        let mut clipped = persp(Vec3::new(10.0, -22.0, 9.0), Vec3::new(10.0, 2.0, 0.0), 50.0);
        clipped.set_clip_planes(&[Plane::from_normal_point(
            Vec3::new(1.0, 0.3, 0.0),
            UTM + Vec3::new(9.0, 0.0, 0.0),
        )
        .unwrap()]);
        vec![
            (
                "overview",
                persp(Vec3::new(10.0, -22.0, 9.0), Vec3::new(10.0, 2.0, 0.0), 50.0),
            ),
            // Narrow view: most leaves lie just off-screen, so large splats straddle the border.
            (
                "narrow",
                persp(Vec3::new(3.0, -9.0, 2.0), Vec3::new(5.0, 0.0, 0.0), 12.0),
            ),
            // Camera inside the cloud extent, looking along the terrain.
            (
                "inside",
                persp(Vec3::new(4.0, 0.0, 1.5), Vec3::new(20.0, 3.0, 0.5), 70.0),
            ),
            ("clipped", clipped),
            (
                "ortho",
                Camera::ortho_3d(
                    UTM + Vec3::new(10.0, -30.0, 25.0),
                    UTM + Vec3::new(14.0, 2.0, 0.0),
                    Vec3::Z,
                    9.0,
                    0.1,
                    500.0,
                ),
            ),
        ]
    }

    fn diff(a: &[u8], b: &[u8]) -> (usize, u8) {
        let mut n = 0;
        let mut max = 0u8;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            if pa != pb {
                n += 1;
                for (x, y) in pa.iter().zip(pb) {
                    max = max.max(x.abs_diff(*y));
                }
            }
        }
        (n, max)
    }

    #[test]
    fn gpu_and_cpu_culling_are_bit_exact_with_drawing_every_leaf() {
        let Some((device, queue)) = gpu_device() else {
            return;
        };
        let rig = Rig { device, queue };
        let gpu_capable = crate::gpu_cull::supports(&rig.device);
        let configs = [
            (
                "circle4",
                PointShape::Circle,
                PointSizeMode::Pixels(4.0),
                4,
                false,
            ),
            (
                "circle24",
                PointShape::Circle,
                PointSizeMode::Pixels(24.0),
                1,
                false,
            ),
            (
                "square12",
                PointShape::Square,
                PointSizeMode::Pixels(12.0),
                4,
                false,
            ),
            (
                "world",
                PointShape::Circle,
                PointSizeMode::World {
                    diameter: 0.4,
                    min_px: 1.0,
                    max_px: 40.0,
                },
                1,
                true,
            ),
        ];
        for (name, shape, size, msaa, edl) in configs {
            let config = PointCloudConfig {
                shape,
                size,
                lod_point_budget: None,
            };
            let mut reference = scene(config, edl);
            reference.draw_all_for_test = true;
            let mut gpu = scene(config, edl);
            let mut cpu = scene(config, edl);
            cpu.set_gpu_culling_enabled(false);
            let (mut h_ref, mut h_gpu, mut h_cpu) =
                (rig.host(msaa), rig.host(msaa), rig.host(msaa));
            for (view, cam) in cameras() {
                let r = rig.render(&mut h_ref, &mut reference, &cam);
                let g = rig.render(&mut h_gpu, &mut gpu, &cam);
                let c = rig.render(&mut h_cpu, &mut cpu, &cam);
                assert_eq!(
                    gpu.views.iter().any(|v| !v.picking && v.gpu_active),
                    gpu_capable,
                    "{name}/{view}: GPU path activation"
                );
                assert_eq!(
                    diff(&g, &r),
                    (0, 0),
                    "{name}/{view}: GPU culling changed pixels"
                );
                assert_eq!(
                    diff(&c, &r),
                    (0, 0),
                    "{name}/{view}: CPU culling changed pixels"
                );
                assert!(
                    r.iter().any(|&b| b > 40),
                    "{name}/{view}: scene must draw something"
                );
                if view == "narrow" || view == "clipped" {
                    let total = 4 * 150_000u64;
                    let cpu_drawn: u64 = cpu
                        .views
                        .iter()
                        .filter(|v| !v.picking)
                        .flat_map(|v| v.draws.iter().flat_map(|d| d.ranges.iter()))
                        .map(|r| u64::from(r.end - r.start))
                        .sum();
                    assert!(
                        cpu_drawn < total * 9 / 10,
                        "{name}/{view}: CPU culled nothing"
                    );
                    if gpu_capable {
                        let gpu_drawn = rig.drawn_points(&gpu);
                        assert!(
                            gpu_drawn < total * 9 / 10,
                            "{name}/{view}: GPU culled nothing"
                        );
                        assert!(
                            gpu_drawn >= cpu_drawn,
                            "{name}/{view}: GPU must stay as conservative"
                        );
                    }
                }
            }
            // Picking always uses the CPU path: identical hits with or without GPU culling.
            let cam = &cameras()[0].1;
            *h_gpu.camera_mut() = cam.clone();
            *h_ref.camera_mut() = cam.clone();
            let pg = rig.picks(&mut h_gpu, &mut gpu);
            let pr = rig.picks(&mut h_ref, &mut reference);
            assert!(!pg.is_empty());
            assert_eq!(pg, pr, "{name}: 64-bit pick parity");
        }
    }

    #[test]
    fn lod_budget_is_never_exceeded_and_gpu_matches_cpu_within_tolerance() {
        let Some((device, queue)) = gpu_device() else {
            return;
        };
        let rig = Rig { device, queue };
        let budget = 50_000u32;
        let config = PointCloudConfig {
            shape: PointShape::Circle,
            size: PointSizeMode::Pixels(3.0),
            lod_point_budget: Some(budget),
        };
        let mut gpu = scene(config, false);
        let mut cpu = scene(config, false);
        cpu.set_gpu_culling_enabled(false);
        let (mut h_gpu, mut h_cpu) = (rig.host(4), rig.host(4));
        for (view, cam) in cameras() {
            let g = rig.render(&mut h_gpu, &mut gpu, &cam);
            let c = rig.render(&mut h_cpu, &mut cpu, &cam);
            let cpu_points: u64 = cpu
                .views
                .iter()
                .filter(|v| !v.picking)
                .flat_map(|v| v.draws.iter().flat_map(|d| d.ranges.iter()))
                .map(|r| u64::from(r.end - r.start))
                .sum();
            assert!(
                cpu_points <= u64::from(budget),
                "{view}: CPU drew {cpu_points} > {budget}"
            );
            if crate::gpu_cull::supports(&rig.device) {
                let gpu_points = rig.drawn_points(&gpu);
                assert!(
                    gpu_points <= u64::from(budget),
                    "{view}: GPU drew {gpu_points} > {budget}"
                );
                // f32 vs f64 shares move at most a few points per leaf.
                let leaves = gpu.leaf_count() as u64;
                assert!(
                    cpu_points.abs_diff(gpu_points) <= 2 * leaves,
                    "{view}: {gpu_points} vs {cpu_points}"
                );
                let (changed, _) = diff(&g, &c);
                assert!(
                    changed * 100 <= 320 * 200,
                    "{view}: GPU LOD changed {changed} px (> 1%) against the CPU LOD"
                );
            }
        }
    }

    #[test]
    fn lod_draw_counts_sum_within_budget() {
        let mut seed = 7u32;
        for case in 0..400 {
            seed = mix(seed);
            let leaves = 1 + (seed % 300) as usize;
            let budget = mix(seed) % 20_000;
            let counts: Vec<u32> = (0..leaves)
                .map(|i| 1 + mix(seed ^ i as u32) % 16_384)
                .collect();
            let weights: Vec<f64> = (0..leaves)
                .map(|i| f64::from(mix(seed.wrapping_add(i as u32)) % 10_000 + 1) * 1e-3)
                .collect();
            let weighted: Vec<f64> = weights
                .iter()
                .zip(&counts)
                .map(|(w, &c)| w * f64::from(c))
                .collect();
            let total: f64 = weighted.iter().sum();
            let drawn: u64 = weighted
                .iter()
                .zip(&counts)
                .map(|(&w, &c)| u64::from(lod_draw_count(w, total, c, budget, leaves as u64)))
                .sum();
            assert!(
                drawn <= u64::from(budget),
                "case {case}: {drawn} > {budget}"
            );
            if u64::from(budget) >= leaves as u64 {
                assert!(
                    drawn >= leaves as u64,
                    "case {case}: every leaf keeps a point"
                );
            }
        }
        assert_eq!(lod_draw_count(f64::NAN, 1.0, 10, 100, 1), 1);
        assert_eq!(lod_draw_count(5.0, 0.0, 10, 100, 1), 1);
    }

    #[test]
    fn splat_test_keeps_boxes_through_the_camera_and_rejects_far_off_screen() {
        let cam = Camera::perspective_3d(Vec3::ZERO, Vec3::new(0.0, 10.0, 0.0), Vec3::Z, 0.8, 0.1);
        let vp = cam.view_proj_relative(iletki_core::Vec2::new(320.0, 200.0));
        let m = [0.01, 0.01];
        let around = Bounds3::from_corners(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        assert!(splats_on_screen(around, Vec3::ZERO, vp, m));
        let behind =
            Bounds3::from_corners(Vec3::new(-1.0, -20.0, -1.0), Vec3::new(1.0, -10.0, 1.0));
        assert!(
            splats_on_screen(behind, Vec3::ZERO, vp, m),
            "w <= 0 corners stay conservative"
        );
        let side = Bounds3::from_corners(Vec3::new(500.0, 9.0, 0.0), Vec3::new(501.0, 10.0, 1.0));
        assert!(!splats_on_screen(side, Vec3::ZERO, vp, m));
        // A huge splat margin brings the same box back.
        assert!(splats_on_screen(side, Vec3::ZERO, vp, [200.0, 200.0]));
        assert!(!splats_on_screen(Bounds3::EMPTY, Vec3::ZERO, vp, m));
    }
}
