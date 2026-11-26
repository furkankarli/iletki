//! `f64`-anchored octree 3D point cloud layer (`PointCloud3DLayer`) and `PointCloudPlugin`.

use crate::colormap::{ColorMap, ColorMode};
use crate::edl::{EdlConfig, EdlPipelines, EdlUniform, ViewEdlState, supports_edl};
use crate::octree::{OctreeLeaf, partition_point_octree};
use crate::point::{Point3D, PointCloud};
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, DrawPhase, DrawPhaseMask, Frustum, Projection, Vec3, ViewportId,
};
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
pub enum PointShape {
    /// Analytic anti-aliased circular disc (default).
    #[default]
    Circle,
    /// Sharp screen-aligned square splat.
    Square,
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
    proj_params: [f32; 4],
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
    color_pipeline: wgpu::RenderPipeline,
    select_pipeline: Option<wgpu::RenderPipeline>,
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

        let raw_wgsl = include_str!("shaders/points3d.wgsl");
        let adapted = if ctx.device.adapter_info().backend == wgpu::Backend::Gl {
            raw_wgsl.replace("@interpolate(flat)", "@interpolate(flat, either)")
        } else {
            raw_wgsl.to_owned()
        };
        let full_src = format!("{CAMERA_WGSL}\n{adapted}");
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

        let color_pipeline = Self::create_color_pipeline(
            ctx.device,
            &pipeline_layout,
            &color_shader,
            ctx.color_format,
            ctx.depth_format,
            ctx.msaa_samples,
            false,
        );
        let pick_pipeline = Self::create_pick_pipeline(ctx.device, &pipeline_layout, &color_shader);

        Self {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
            bind_layout,
            lut_tex,
            lut_view,
            lut_sampler,
            lut_revision,
            color_pipeline,
            select_pipeline: None,
            pick_pipeline,
            color_shader,
            pipeline_layout,
        }
    }

    fn ensure_select<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.select_pipeline.is_none() {
            self.select_pipeline = Some(Self::create_color_pipeline(
                ctx.device,
                &self.pipeline_layout,
                &self.color_shader,
                ctx.color_format,
                ctx.depth_format,
                ctx.msaa_samples,
                true,
            ));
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

    fn create_color_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
        with_select_mrt: bool,
    ) -> wgpu::RenderPipeline {
        const POINT_ATTRS: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4, 2 => Float32];
        let single = [Some(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let mrt = [
            Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if with_select_mrt {
                "iletki-points color mrt pipeline"
            } else {
                "iletki-points color pipeline"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_color"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Point3D>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &POINT_ATTRS,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_color"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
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
            cache: None,
        })
    }

    fn create_pick_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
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
            cache: None,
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
                if ctx.selection_id_attachment() {
                    p.ensure_select(ctx);
                }
            }
            return;
        }
        self.views.clear();
        let mut built = Pipelines::build(ctx, &self.lut_bytes, self.lut_revision);
        if ctx.selection_id_attachment() {
            built.ensure_select(ctx);
        }
        self.pipelines = Some(built);
    }

    fn build_uniform(&self, chunk: &CloudChunk, camera: &Camera) -> PointUniforms {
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
        };
        let (size_mode_u, size_val, min_r, max_r) = match self.config.size {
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
        };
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

        PointUniforms {
            offset_rel_and_elev: [offset_rel[0], offset_rel[1], offset_rel[2], elev_offset],
            elev_axis_and_inv_span: [elev_axis[0], elev_axis[1], elev_axis[2], inv_span],
            size_and_range: [scalar_min, size_val, min_r, max_r],
            proj_params: [proj_y_scale, 0.0, 0.0, 0.0],
            modes: [color_mode_u, shape_u, size_mode_u, is_persp],
        }
    }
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
        if self.edl.enabled
            && self.edl.strength > 0.0
            && self.edl_pipelines.is_some()
            && self.views.iter().any(|v| {
                v.id == viewport_id && !v.picking && v.edl.as_ref().is_some_and(|e| e.active)
            })
        {
            PassHookMask::POST_SCENE_RESOLVED
        } else {
            PassHookMask::NONE
        }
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

        let Some(pipelines) = self.pipelines.as_ref() else {
            return pending;
        };
        let cam_pos = ctx.camera.position_3d();
        let vp = ctx.camera.view_proj_relative(ctx.logical_size);
        let frustum = Frustum::from_view_proj_reverse_z(vp);
        let clip_planes = ctx.camera.clip_planes();

        // Collect frustum + section visible leaves across all live chunks.
        struct CandidateLeaf {
            chunk_index: usize,
            leaf: OctreeLeaf,
            weight: f64,
        }
        let mut candidates: Vec<CandidateLeaf> = Vec::new();
        let mut total_visible_points = 0u64;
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
            if !chunk_world.is_empty()
                && (!frustum.intersects_bounds_world(chunk_world, cam_pos)
                    || leaf_excluded_by_clip_planes(chunk_world, clip_planes))
            {
                continue;
            }
            for &leaf in &chunk.leaves {
                let leaf_world = Bounds3::from_corners(
                    chunk.origin + leaf.local_bounds.min,
                    chunk.origin + leaf.local_bounds.max,
                );
                if !leaf_world.is_empty()
                    && (!frustum.intersects_bounds_world(leaf_world, cam_pos)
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

        // Apply optional uniform-density screen-space LOD budget (skipped during exact picking).
        let lod_budget = if picking {
            None
        } else {
            self.config.lod_point_budget.filter(|&b| b > 0)
        };
        let total_weight: f64 = if lod_budget.is_some_and(|b| total_visible_points > u64::from(b)) {
            candidates
                .iter()
                .map(|c| c.weight * f64::from(c.leaf.count))
                .sum::<f64>()
                .max(1e-9)
        } else {
            0.0
        };

        let mut uniforms_to_upload: Vec<(usize, PointUniforms)> = Vec::new();
        let mut draws: Vec<PreparedDraw> = Vec::new();

        for cand in &candidates {
            let draw_count = if let Some(budget) = lod_budget
                && total_weight > 0.0
            {
                let share =
                    (cand.weight * f64::from(cand.leaf.count) / total_weight) * f64::from(budget);
                (share.round() as u32).clamp(1, cand.leaf.count)
            } else {
                cand.leaf.count
            };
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
                    uniforms_to_upload.push((slot_idx, self.build_uniform(chunk, ctx.camera)));
                    draws.push(PreparedDraw {
                        chunk_index: cand.chunk_index,
                        uniform_slot: slot_idx,
                        ranges: vec![range],
                    });
                }
            }
        }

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
        }
        pending
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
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
        if view.draws.is_empty() {
            return;
        }
        let pipeline = if picking {
            &pipelines.pick_pipeline
        } else if ctx.selection_id_attachment() {
            let Some(sel) = &pipelines.select_pipeline else {
                return;
            };
            sel
        } else {
            &pipelines.color_pipeline
        };
        pass.set_pipeline(pipeline);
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
                    pass.draw(0..4, range.clone());
                }
            }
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
