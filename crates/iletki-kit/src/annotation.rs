//! Crisp SDF 2D/3D text labels, callouts, and engineering dimensioning [`ViewportLayer`] with
//! exact `f64` world anchoring.
//!
//! Works seamlessly with both 3D (`Perspective3D` / `Ortho3D`) and 2D (`Ortho2D`) cameras across
//! single-view and multi-viewport Quad-View hosts, including national-grid / UTM coordinates.
//! Strictly zero-tax when empty or hidden (`0 B` GPU buffers, `0` draw calls).

use crate::measure::{
    DistanceUnit, format_angle_deg, measure_angle, measure_distance, measure_polygon,
};
use crate::sdf_font::{GlyphQuad, SdfFontAtlas};
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Camera, DirtyFlags, DrawPhase, DrawPhaseMask, KeyCode, OperatorCtx, OperatorOutcome,
    PRIORITY_TOOL, PointerButton, Projection, Vec2, Vec3, ViewportId, ViewportInput,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::{
    LayerRevision, PaintCtx, PrepareCtx, ViewportLayer, ViewportLifetime, ViewportPlugin,
};
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ANNOTATION_GEN: AtomicU64 = AtomicU64::new(1);

/// Generational handle identifying an annotation stored inside [`AnnotationLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnnotationId {
    index: usize,
    generation: u64,
}

/// Visual styling and formatting options for a technical annotation or dimension.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnotationStyle {
    /// Dimension / leader line and arrowhead sRGB RGBA color.
    pub line_color: [u8; 4],
    /// Label SDF text sRGB RGBA color.
    pub text_color: [u8; 4],
    /// Pill badge background sRGB RGBA color (`alpha = 0` disables badge fill).
    pub bg_color: [u8; 4],
    /// Pill badge border sRGB RGBA color (`alpha = 0` disables border).
    pub border_color: [u8; 4],
    /// Label font size in logical points (default `13.0`, clamped `8.0..=96.0`).
    pub font_size_px: f32,
    /// Line stroke thickness in logical points (default `1.6`, clamped `0.75..=12.0`).
    pub line_width_px: f32,
    /// Engineering length/area unit used for automatic measurement formatting.
    pub unit: DistanceUnit,
    /// Number of decimal places for formatted numbers (`0..=6`).
    pub decimals: usize,
    /// When `true`, hides 3D annotations whose anchor lies on the clipped side of an active
    /// section clip plane.
    pub respect_clip_planes: bool,
}

impl Default for AnnotationStyle {
    fn default() -> Self {
        Self {
            line_color: [255, 204, 68, 245],
            text_color: [246, 250, 255, 255],
            bg_color: [16, 22, 32, 218],
            border_color: [255, 204, 68, 215],
            font_size_px: 13.0,
            line_width_px: 1.6,
            unit: DistanceUnit::Meters,
            decimals: 2,
            respect_clip_planes: true,
        }
    }
}

impl AnnotationStyle {
    /// Returns a sanitized copy with finite clamped font size and line width.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            font_size_px: if self.font_size_px.is_finite() {
                self.font_size_px.clamp(8.0, 96.0)
            } else {
                13.0
            },
            line_width_px: if self.line_width_px.is_finite() {
                self.line_width_px.clamp(0.75, 12.0)
            } else {
                1.6
            },
            decimals: self.decimals.min(6),
            ..self
        }
    }
}

/// Geometry and semantic type of a world-anchored CAD annotation.
#[derive(Debug, Clone, PartialEq)]
pub enum AnnotationKind {
    /// Floating 2D/3D text badge anchored at `anchor` with screen-space `offset_px`.
    TextLabel {
        /// Exact `f64` world anchor point (`z = 0` for 2D scenes).
        anchor: Vec3,
        /// Text string to display.
        text: String,
        /// Screen-space offset in logical points (`+Y` down).
        offset_px: Vec2,
    },
    /// Technical callout with anchor dot, bent leader line, and text badge.
    Callout {
        /// Exact `f64` world anchor point.
        anchor: Vec3,
        /// Text string to display inside the callout badge.
        text: String,
        /// Screen-space elbow/badge offset in logical points (`+Y` down).
        offset_px: Vec2,
    },
    /// Point-to-point linear distance dimension with extension lines, arrowheads, and `f64` length.
    LinearDimension {
        /// Start point in `f64` world space.
        a: Vec3,
        /// End point in `f64` world space.
        b: Vec3,
        /// World-space displacement vector offsetting the dimension line away from `(a, b)`.
        offset: Vec3,
        /// Optional custom label replacing the auto-formatted distance.
        label_override: Option<String>,
    },
    /// 3-point angular dimension at `vertex` between `vertex -> a` and `vertex -> b`.
    AngularDimension {
        /// Corner vertex in `f64` world space.
        vertex: Vec3,
        /// First leg reference point.
        a: Vec3,
        /// Second leg reference point.
        b: Vec3,
        /// Arc radius in world units (clamped automatically if non-positive).
        arc_radius: f64,
        /// Optional custom label replacing the auto-formatted angle (`"90.0°"`).
        label_override: Option<String>,
    },
    /// Radius (`R`) or diameter (`⌀`) dimension from `center` to `rim`.
    RadialDimension {
        /// Circle/arc center in `f64` world space.
        center: Vec3,
        /// Point on the circumference in `f64` world space.
        rim: Vec3,
        /// When `true`, formats diameter (`⌀ 2r`) and spans across the circle; otherwise `R r`.
        diameter: bool,
        /// Optional custom label override.
        label_override: Option<String>,
    },
    /// Precision coordinate spot marker formatting `X, Y, Z` at `anchor`.
    SpotCoordinate {
        /// World-space `f64` point.
        anchor: Vec3,
        /// Screen-space leader offset in logical points (`+Y` down).
        offset_px: Vec2,
    },
    /// Closed 3D/2D polygon area and perimeter measurement.
    AreaMeasurement {
        /// Ordered polygon boundary vertices in `f64` world space (`>= 3` points).
        points: Vec<Vec3>,
        /// Optional custom label replacing the auto-formatted area.
        label_override: Option<String>,
    },
}

/// A complete world-anchored CAD annotation or technical dimension.
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
    /// Semantic annotation variant and `f64` geometry.
    pub kind: AnnotationKind,
    /// Visual styling and unit formatting options.
    pub style: AnnotationStyle,
    /// Per-annotation visibility toggle.
    pub visible: bool,
}

impl Annotation {
    /// Creates a floating text label anchored at `anchor`.
    #[must_use]
    pub fn label(anchor: Vec3, text: impl Into<String>) -> Self {
        Self {
            kind: AnnotationKind::TextLabel {
                anchor,
                text: text.into(),
                offset_px: Vec2::new(0.0, -18.0),
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a leader-line callout anchored at `anchor` with screen-space `offset_px`.
    #[must_use]
    pub fn callout(anchor: Vec3, text: impl Into<String>, offset_px: Vec2) -> Self {
        Self {
            kind: AnnotationKind::Callout {
                anchor,
                text: text.into(),
                offset_px,
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a point-to-point linear distance dimension between `a` and `b` offset by `offset`.
    #[must_use]
    pub fn linear_dimension(a: Vec3, b: Vec3, offset: Vec3) -> Self {
        Self {
            kind: AnnotationKind::LinearDimension {
                a,
                b,
                offset,
                label_override: None,
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a 3-point angular dimension at `vertex` with arc radius `arc_radius`.
    #[must_use]
    pub fn angular_dimension(vertex: Vec3, a: Vec3, b: Vec3, arc_radius: f64) -> Self {
        Self {
            kind: AnnotationKind::AngularDimension {
                vertex,
                a,
                b,
                arc_radius,
                label_override: None,
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a radial or diameter dimension from `center` to `rim`.
    #[must_use]
    pub fn radial_dimension(center: Vec3, rim: Vec3, diameter: bool) -> Self {
        Self {
            kind: AnnotationKind::RadialDimension {
                center,
                rim,
                diameter,
                label_override: None,
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a coordinate spot callout at `anchor`.
    #[must_use]
    pub fn spot_coordinate(anchor: Vec3, offset_px: Vec2) -> Self {
        Self {
            kind: AnnotationKind::SpotCoordinate { anchor, offset_px },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Creates a closed polygon area measurement.
    #[must_use]
    pub fn area(points: Vec<Vec3>) -> Self {
        Self {
            kind: AnnotationKind::AreaMeasurement {
                points,
                label_override: None,
            },
            style: AnnotationStyle::default(),
            visible: true,
        }
    }

    /// Builder helper customizing [`AnnotationStyle`].
    #[must_use]
    pub fn with_style(mut self, style: AnnotationStyle) -> Self {
        self.style = style.sanitized();
        self
    }
}

struct AnnotationEntry {
    generation: u64,
    annotation: Annotation,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnnotationUniform {
    viewport_logical: [f32; 2],
    dpi_scale: f32,
    is_srgb: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeVertex {
    pos_px: [f32; 2],
    color: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlyphVertex {
    pos_px: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

struct ViewportBatch {
    id: ViewportId,
    lifetime: ViewportLifetime,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    shape_buf: Option<wgpu::Buffer>,
    shape_cap: usize,
    shape_count: u32,
    glyph_buf: Option<wgpu::Buffer>,
    glyph_cap: usize,
    glyph_count: u32,
}

struct AnnotationGpu {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa: u32,
    _atlas_tex: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    bgl: wgpu::BindGroupLayout,
    shape_pipe: wgpu::RenderPipeline,
    glyph_pipe: wgpu::RenderPipeline,
    viewports: Vec<ViewportBatch>,
    shape_scratch: Vec<ShapeVertex>,
    glyph_scratch: Vec<GlyphVertex>,
    quad_scratch: Vec<GlyphQuad>,
}

/// Framework-agnostic SDF text, callout, and engineering dimensioning [`ViewportLayer`].
///
/// Renders in [`DrawPhase::Overlay`] over both 3D and 2D viewports with exact `f64` world
/// anchoring, section clip-plane awareness, multi-viewport sharing, and zero GPU overhead when
/// empty or hidden.
pub struct AnnotationLayer {
    layer_id: u16,
    revision: LayerRevision,
    visible: bool,
    atlas: SdfFontAtlas,
    atlas_dirty: bool,
    entries: Vec<Option<AnnotationEntry>>,
    live_count: usize,
    preview: Option<Annotation>,
    gpu: Option<AnnotationGpu>,
}

impl std::fmt::Debug for AnnotationLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnnotationLayer")
            .field("layer_id", &self.layer_id)
            .field("visible", &self.visible)
            .field("live_count", &self.live_count)
            .field("has_preview", &self.preview.is_some())
            .finish()
    }
}

impl AnnotationLayer {
    /// Creates an empty annotation layer using the built-in zero-dependency CAD SDF font atlas.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            visible: true,
            atlas: SdfFontAtlas::cad_default(),
            atlas_dirty: false,
            entries: Vec::new(),
            live_count: 0,
            preview: None,
            gpu: None,
        }
    }

    /// Replaces the SDF font atlas with a custom caller-provided [`SdfFontAtlas`].
    pub fn set_font_atlas(&mut self, atlas: SdfFontAtlas) {
        self.atlas = atlas;
        self.atlas_dirty = true;
        self.revision.mark_dynamic();
    }

    /// Returns a reference to the active [`SdfFontAtlas`].
    #[must_use]
    pub const fn font_atlas(&self) -> &SdfFontAtlas {
        &self.atlas
    }

    /// Shows or hides all annotations in this layer.
    pub fn set_visible(&mut self, visible: bool) {
        if self.visible != visible {
            self.visible = visible;
            self.revision.mark_dynamic();
        }
    }

    /// Returns whether this layer is visible.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Number of persistent annotations currently stored (excluding any transient preview).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.live_count
    }

    /// Returns `true` if no persistent annotations and no transient preview are active.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0 && self.preview.is_none()
    }

    /// Inserts a persistent [`Annotation`] and returns its generational [`AnnotationId`].
    pub fn insert(&mut self, mut annotation: Annotation) -> AnnotationId {
        annotation.style = annotation.style.sanitized();
        let generation = NEXT_ANNOTATION_GEN.fetch_add(1, Ordering::Relaxed);
        let entry = AnnotationEntry {
            generation,
            annotation,
        };
        let index = if let Some(slot_idx) = self.entries.iter().position(Option::is_none) {
            if let Some(slot) = self.entries.get_mut(slot_idx) {
                *slot = Some(entry);
            }
            slot_idx
        } else {
            let idx = self.entries.len();
            self.entries.push(Some(entry));
            idx
        };
        self.live_count = self.live_count.saturating_add(1);
        self.revision.mark_dynamic();
        AnnotationId { index, generation }
    }

    /// Updates an existing annotation by handle, returning `false` if stale or removed.
    pub fn update(&mut self, id: AnnotationId, mut annotation: Annotation) -> bool {
        annotation.style = annotation.style.sanitized();
        if let Some(Some(entry)) = self.entries.get_mut(id.index)
            && entry.generation == id.generation
        {
            entry.annotation = annotation;
            self.revision.mark_dynamic();
            return true;
        }
        false
    }

    /// Removes an annotation by handle, returning `true` if it existed.
    pub fn remove(&mut self, id: AnnotationId) -> bool {
        if let Some(slot) = self.entries.get_mut(id.index)
            && slot.as_ref().is_some_and(|e| e.generation == id.generation)
        {
            *slot = None;
            self.live_count = self.live_count.saturating_sub(1);
            self.revision.mark_dynamic();
            return true;
        }
        false
    }

    /// Removes all persistent annotations and clears any transient preview.
    pub fn clear(&mut self) {
        if !self.is_empty() {
            self.entries.clear();
            self.live_count = 0;
            self.preview = None;
            self.revision.mark_dynamic();
        }
    }

    /// Sets or clears a transient rubber-band preview annotation (e.g. while dragging a live
    /// distance or angle measurement before committing it with [`Self::insert`]).
    pub fn set_preview(&mut self, preview: Option<Annotation>) {
        let sanitized = preview.map(|mut a| {
            a.style = a.style.sanitized();
            a
        });
        if self.preview != sanitized {
            self.preview = sanitized;
            self.revision.mark_dynamic();
        }
    }

    /// Releases per-viewport GPU caches belonging to closed viewports.
    pub fn prune_closed_viewports(&mut self) -> usize {
        let Some(gpu) = self.gpu.as_mut() else {
            return 0;
        };
        let before = gpu.viewports.len();
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());
        before.saturating_sub(gpu.viewports.len())
    }

    fn ensure_gpu<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        let needs_rebuild = self.atlas_dirty
            || !self.gpu.as_ref().is_some_and(|g| {
                g.color_format == ctx.color_format
                    && g.depth_format == ctx.depth_format
                    && g.msaa == ctx.msaa_samples
            });
        if !needs_rebuild {
            return;
        }
        self.atlas_dirty = false;

        let atlas_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-3d annotation sdf font"),
            size: wgpu::Extent3d {
                width: self.atlas.width(),
                height: self.atlas.height(),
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
            self.atlas.data(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.atlas.width()),
                rows_per_image: Some(self.atlas.height()),
            },
            wgpu::Extent3d {
                width: self.atlas.width(),
                height: self.atlas.height(),
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-3d annotation sdf sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });

        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d annotation shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/annotation.wgsl").into()),
            });
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-3d annotation bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                AnnotationUniform,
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
                label: Some("iletki-3d annotation layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

        let depth_state = Some(wgpu::DepthStencilState {
            format: ctx.depth_format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let target = [Some(wgpu::ColorTargetState {
            format: ctx.color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let multisample = wgpu::MultisampleState {
            count: ctx.msaa_samples,
            ..wgpu::MultisampleState::default()
        };

        let shape_pipe = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d annotation shape pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shape"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ShapeVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x2,
                            1 => Unorm8x4
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_shape"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &target,
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth_state.clone(),
                multisample,
                multiview_mask: None,
                cache: ctx.pipeline_cache(),
            });

        let glyph_pipe = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iletki-3d annotation glyph pipe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_glyph"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<GlyphVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x2,
                            1 => Float32x2,
                            2 => Unorm8x4
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_glyph"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &target,
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth_state,
                multisample,
                multiview_mask: None,
                cache: ctx.pipeline_cache(),
            });

        self.gpu = Some(AnnotationGpu {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            _atlas_tex: atlas_tex,
            atlas_view,
            atlas_sampler,
            bgl,
            shape_pipe,
            glyph_pipe,
            viewports: Vec::new(),
            shape_scratch: Vec::new(),
            glyph_scratch: Vec::new(),
            quad_scratch: Vec::new(),
        });
    }
}

impl<W> ViewportLayer<W> for AnnotationLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        if self.visible && !self.is_empty() {
            DrawPhaseMask::OVERLAY
        } else {
            DrawPhaseMask::NONE
        }
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        if !self.visible || self.is_empty() {
            return false;
        }
        self.ensure_gpu(ctx);
        let Some(gpu) = self.gpu.as_mut() else {
            return false;
        };
        gpu.viewports.retain(|vp| vp.lifetime.is_alive());
        gpu.shape_scratch.clear();
        gpu.glyph_scratch.clear();

        let vp_size = ctx.logical_size;
        for entry in self.entries.iter().flatten() {
            if entry.annotation.visible {
                emit_annotation(
                    &entry.annotation,
                    ctx.camera,
                    vp_size,
                    &self.atlas,
                    &mut gpu.shape_scratch,
                    &mut gpu.glyph_scratch,
                    &mut gpu.quad_scratch,
                );
            }
        }
        if let Some(preview) = self.preview.as_ref().filter(|p| p.visible) {
            emit_annotation(
                preview,
                ctx.camera,
                vp_size,
                &self.atlas,
                &mut gpu.shape_scratch,
                &mut gpu.glyph_scratch,
                &mut gpu.quad_scratch,
            );
        }

        let vp_idx = if let Some(idx) = gpu.viewports.iter().position(|v| v.id == ctx.viewport_id) {
            idx
        } else {
            let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d annotation uniform"),
                size: std::mem::size_of::<AnnotationUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d annotation bg"),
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
            gpu.viewports.push(ViewportBatch {
                id: ctx.viewport_id,
                lifetime: ctx.viewport_lifetime(),
                uniform_buf,
                bind_group,
                shape_buf: None,
                shape_cap: 0,
                shape_count: 0,
                glyph_buf: None,
                glyph_cap: 0,
                glyph_count: 0,
            });
            gpu.viewports.len().saturating_sub(1)
        };

        let Some(vp) = gpu.viewports.get_mut(vp_idx) else {
            return false;
        };
        let uniform = AnnotationUniform {
            viewport_logical: [vp_size.x.max(1.0) as f32, vp_size.y.max(1.0) as f32],
            dpi_scale: ctx.dpi_scale.max(0.5),
            is_srgb: u32::from(ctx.color_format.is_srgb()),
        };
        ctx.queue
            .write_buffer(&vp.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        upload_vertices(
            ctx.device,
            ctx.queue,
            "iletki-3d annotation shapes",
            &gpu.shape_scratch,
            &mut vp.shape_buf,
            &mut vp.shape_cap,
            &mut vp.shape_count,
        );
        upload_vertices(
            ctx.device,
            ctx.queue,
            "iletki-3d annotation glyphs",
            &gpu.glyph_scratch,
            &mut vp.glyph_buf,
            &mut vp.glyph_cap,
            &mut vp.glyph_count,
        );
        false
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if phase != DrawPhase::Overlay || !self.visible || self.is_empty() {
            return;
        }
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let Some(vp) = gpu.viewports.iter().find(|v| v.id == ctx.viewport_id) else {
            return;
        };

        if let Some(buf) = vp.shape_buf.as_ref()
            && vp.shape_count > 0
        {
            pass.set_pipeline(&gpu.shape_pipe);
            pass.set_bind_group(0, &vp.bind_group, &[]);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..vp.shape_count, 0..1);
        }
        if let Some(buf) = vp.glyph_buf.as_ref()
            && vp.glyph_count > 0
        {
            pass.set_pipeline(&gpu.glyph_pipe);
            pass.set_bind_group(0, &vp.bind_group, &[]);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..vp.glyph_count, 0..1);
        }
        pass.set_bind_group(0, ctx.camera_bind_group, &[]);
    }
}

fn upload_vertices<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    verts: &[T],
    buf: &mut Option<wgpu::Buffer>,
    cap: &mut usize,
    count: &mut u32,
) {
    *count = u32::try_from(verts.len()).unwrap_or(0);
    if verts.is_empty() {
        return;
    }
    let bytes = bytemuck::cast_slice(verts);
    if buf.is_none() || verts.len() > *cap {
        let new_cap = verts.len().next_power_of_two().max(64);
        let byte_cap = (new_cap * std::mem::size_of::<T>()) as u64;
        let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_cap,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&new_buf, 0, bytes);
        *buf = Some(new_buf);
        *cap = new_cap;
    } else if let Some(existing) = buf.as_ref() {
        queue.write_buffer(existing, 0, bytes);
    }
}

fn project_world(
    camera: &Camera,
    world: Vec3,
    viewport_size: Vec2,
    respect_clip_planes: bool,
) -> Option<Vec2> {
    if !world.is_finite() {
        return None;
    }
    match camera.projection {
        Projection::Ortho2D { .. } => {
            camera.world_to_screen_2d(Vec2::new(world.x, world.y), viewport_size)
        }
        Projection::Perspective3D { .. } | Projection::Ortho3D { .. } => {
            if respect_clip_planes
                && camera
                    .clip_planes()
                    .iter()
                    .any(|p| p.signed_distance(world) < -1e-5)
            {
                return None;
            }
            camera.world_to_screen_3d(world, viewport_size)
        }
    }
}

fn emit_annotation(
    ann: &Annotation,
    camera: &Camera,
    vp: Vec2,
    atlas: &SdfFontAtlas,
    shapes: &mut Vec<ShapeVertex>,
    glyphs: &mut Vec<GlyphVertex>,
    quads: &mut Vec<GlyphQuad>,
) {
    let style = ann.style.sanitized();
    let clip = style.respect_clip_planes;

    match &ann.kind {
        AnnotationKind::TextLabel {
            anchor,
            text,
            offset_px,
        } => {
            if let Some(p) = project_world(camera, *anchor, vp, clip) {
                let off = if offset_px.is_finite() {
                    *offset_px
                } else {
                    Vec2::ZERO
                };
                push_badge(p + off, text, style, atlas, shapes, glyphs, quads);
            }
        }
        AnnotationKind::Callout {
            anchor,
            text,
            offset_px,
        } => {
            if let Some(p) = project_world(camera, *anchor, vp, clip) {
                let off = if offset_px.is_finite() {
                    *offset_px
                } else {
                    Vec2::new(36.0, -28.0)
                };
                let elbow = p + off;
                let shelf_dir = if off.x >= 0.0 { 1.0 } else { -1.0 };
                let shelf_end = elbow + Vec2::new(14.0 * shelf_dir, 0.0);
                push_dot(p, 3.2, style.line_color, shapes);
                push_line(p, elbow, style.line_width_px, style.line_color, shapes);
                push_line(
                    elbow,
                    shelf_end,
                    style.line_width_px,
                    style.line_color,
                    shapes,
                );

                let text_size = atlas.measure_text(text, style.font_size_px);
                let pad_x = 7.0;
                let center_x = shelf_end.x + shelf_dir * (text_size.x * 0.5 + pad_x);
                push_badge(
                    Vec2::new(center_x, shelf_end.y),
                    text,
                    style,
                    atlas,
                    shapes,
                    glyphs,
                    quads,
                );
            }
        }
        AnnotationKind::LinearDimension {
            a,
            b,
            offset,
            label_override,
        } => {
            let Some(m) = measure_distance(*a, *b) else {
                return;
            };
            let off = if offset.is_finite() {
                *offset
            } else {
                Vec3::ZERO
            };
            let da = *a + off;
            let db = *b + off;
            let (Some(sa), Some(sb), Some(sda), Some(sdb)) = (
                project_world(camera, *a, vp, clip),
                project_world(camera, *b, vp, clip),
                project_world(camera, da, vp, clip),
                project_world(camera, db, vp, clip),
            ) else {
                return;
            };

            // Extension lines (subtle opacity) from endpoints to offset dimension line.
            let mut ext_col = style.line_color;
            ext_col[3] = ((u16::from(ext_col[3]) * 165) / 255) as u8;
            if (sda - sa).length() > 1.5 {
                push_line(
                    sa,
                    sda,
                    (style.line_width_px * 0.75).max(1.0),
                    ext_col,
                    shapes,
                );
                push_dot(sa, 2.4, style.line_color, shapes);
            }
            if (sdb - sb).length() > 1.5 {
                push_line(
                    sb,
                    sdb,
                    (style.line_width_px * 0.75).max(1.0),
                    ext_col,
                    shapes,
                );
                push_dot(sb, 2.4, style.line_color, shapes);
            }

            // Main dimension line + dual arrowheads.
            push_line(sda, sdb, style.line_width_px, style.line_color, shapes);
            if let Some(dir) = (sdb - sda).normalized() {
                let arrow_len = (style.line_width_px * 5.2).clamp(7.0, 14.0) as f64;
                let arrow_w = arrow_len * 0.38;
                push_arrowhead(sda, -dir, arrow_len, arrow_w, style.line_color, shapes);
                push_arrowhead(sdb, dir, arrow_len, arrow_w, style.line_color, shapes);
            }

            let text = label_override
                .clone()
                .unwrap_or_else(|| style.unit.format_distance(m.distance, style.decimals));
            let mid_px =
                project_world(camera, (da + db) * 0.5, vp, false).unwrap_or((sda + sdb) * 0.5);
            push_badge(mid_px, &text, style, atlas, shapes, glyphs, quads);
        }
        AnnotationKind::AngularDimension {
            vertex,
            a,
            b,
            arc_radius,
            label_override,
        } => {
            let Some(ang) = measure_angle(*vertex, *a, *b) else {
                return;
            };
            let leg_min = (*a - *vertex).length().min((*b - *vertex).length());
            let r = if arc_radius.is_finite() && *arc_radius > 1e-6 {
                *arc_radius
            } else {
                (leg_min * 0.45).max(0.25)
            };
            let Some(ua) = (*a - *vertex).normalized() else {
                return;
            };
            let Some(sv) = project_world(camera, *vertex, vp, clip) else {
                return;
            };
            let Some(va_end) = project_world(camera, *vertex + ua * (r * 1.15), vp, clip) else {
                return;
            };
            let Some(ub) = (*b - *vertex).normalized() else {
                return;
            };
            let Some(vb_end) = project_world(camera, *vertex + ub * (r * 1.15), vp, clip) else {
                return;
            };

            let mut ext_col = style.line_color;
            ext_col[3] = ((u16::from(ext_col[3]) * 165) / 255) as u8;
            push_line(
                sv,
                va_end,
                (style.line_width_px * 0.75).max(1.0),
                ext_col,
                shapes,
            );
            push_line(
                sv,
                vb_end,
                (style.line_width_px * 0.75).max(1.0),
                ext_col,
                shapes,
            );
            push_dot(sv, 2.5, style.line_color, shapes);

            // Smooth 24-segment circular arc in the exact 3D angle plane.
            let ortho_b = ang.normal.cross(ua).normalized().unwrap_or(ub);
            let steps = 24usize;
            let mut prev_px: Option<Vec2> = None;
            let mut first_px = None;
            let mut second_px = None;
            let mut prev_last_px = None;
            let mut last_px = None;
            for i in 0..=steps {
                let frac = (i as f64) / (steps as f64);
                let theta = ang.radians * frac;
                let wp = *vertex + (ua * theta.cos() + ortho_b * theta.sin()) * r;
                if let Some(sp) = project_world(camera, wp, vp, clip) {
                    if i == 0 {
                        first_px = Some(sp);
                    } else if i == 1 {
                        second_px = Some(sp);
                    }
                    if i + 1 == steps {
                        prev_last_px = Some(sp);
                    } else if i == steps {
                        last_px = Some(sp);
                    }
                    if let Some(prev) = prev_px {
                        push_line(prev, sp, style.line_width_px, style.line_color, shapes);
                    }
                    prev_px = Some(sp);
                } else {
                    prev_px = None;
                }
            }
            let arrow_len = (style.line_width_px * 4.8).clamp(6.5, 13.0) as f64;
            if let (Some(p0), Some(p1)) = (first_px, second_px)
                && let Some(dir) = (p0 - p1).normalized()
            {
                push_arrowhead(
                    p0,
                    dir,
                    arrow_len,
                    arrow_len * 0.38,
                    style.line_color,
                    shapes,
                );
            }
            if let (Some(p0), Some(p1)) = (prev_last_px, last_px)
                && let Some(dir) = (p1 - p0).normalized()
            {
                push_arrowhead(
                    p1,
                    dir,
                    arrow_len,
                    arrow_len * 0.38,
                    style.line_color,
                    shapes,
                );
            }

            let text = label_override
                .clone()
                .unwrap_or_else(|| format_angle_deg(ang.degrees, style.decimals.min(2)));
            let label_world = *vertex + ang.bisector * (r * 1.18);
            if let Some(lp) = project_world(camera, label_world, vp, false) {
                push_badge(lp, &text, style, atlas, shapes, glyphs, quads);
            }
        }
        AnnotationKind::RadialDimension {
            center,
            rim,
            diameter,
            label_override,
        } => {
            let Some(m) = measure_distance(*center, *rim) else {
                return;
            };
            let (Some(sc), Some(sr)) = (
                project_world(camera, *center, vp, clip),
                project_world(camera, *rim, vp, clip),
            ) else {
                return;
            };
            // Center crosshair mark.
            push_line(
                sc + Vec2::new(-5.0, 0.0),
                sc + Vec2::new(5.0, 0.0),
                1.2,
                style.line_color,
                shapes,
            );
            push_line(
                sc + Vec2::new(0.0, -5.0),
                sc + Vec2::new(0.0, 5.0),
                1.2,
                style.line_color,
                shapes,
            );

            let start_px = if *diameter {
                let opp = *center - (*rim - *center);
                project_world(camera, opp, vp, clip).unwrap_or(sc)
            } else {
                sc
            };
            push_line(start_px, sr, style.line_width_px, style.line_color, shapes);
            if let Some(dir) = (sr - start_px).normalized() {
                let arrow_len = (style.line_width_px * 5.0).clamp(7.0, 14.0) as f64;
                push_arrowhead(
                    sr,
                    dir,
                    arrow_len,
                    arrow_len * 0.38,
                    style.line_color,
                    shapes,
                );
                if *diameter {
                    push_arrowhead(
                        start_px,
                        -dir,
                        arrow_len,
                        arrow_len * 0.38,
                        style.line_color,
                        shapes,
                    );
                }
            }
            let text = label_override.clone().unwrap_or_else(|| {
                if *diameter {
                    format!(
                        "⌀ {}",
                        style.unit.format_distance(m.distance * 2.0, style.decimals)
                    )
                } else {
                    format!(
                        "R {}",
                        style.unit.format_distance(m.distance, style.decimals)
                    )
                }
            });
            let mid = (start_px + sr) * 0.5;
            push_badge(mid, &text, style, atlas, shapes, glyphs, quads);
        }
        AnnotationKind::SpotCoordinate { anchor, offset_px } => {
            if let Some(p) = project_world(camera, *anchor, vp, clip) {
                let d = style.decimals;
                let text = format!(
                    "X:{:.d$} Y:{:.d$} Z:{:.d$}",
                    style.unit.from_meters(anchor.x),
                    style.unit.from_meters(anchor.y),
                    style.unit.from_meters(anchor.z),
                );
                let off = if offset_px.is_finite() {
                    *offset_px
                } else {
                    Vec2::new(28.0, -24.0)
                };
                let elbow = p + off;
                push_line(
                    p + Vec2::new(-5.0, 0.0),
                    p + Vec2::new(5.0, 0.0),
                    1.3,
                    style.line_color,
                    shapes,
                );
                push_line(
                    p + Vec2::new(0.0, -5.0),
                    p + Vec2::new(0.0, 5.0),
                    1.3,
                    style.line_color,
                    shapes,
                );
                push_line(p, elbow, style.line_width_px, style.line_color, shapes);
                let text_size = atlas.measure_text(&text, style.font_size_px);
                let dir = if off.x >= 0.0 { 1.0 } else { -1.0 };
                push_badge(
                    Vec2::new(elbow.x + dir * (text_size.x * 0.5 + 7.0), elbow.y),
                    &text,
                    style,
                    atlas,
                    shapes,
                    glyphs,
                    quads,
                );
            }
        }
        AnnotationKind::AreaMeasurement {
            points,
            label_override,
        } => {
            let Some(m) = measure_polygon(points) else {
                return;
            };
            let n = points.len();
            for i in 0..n {
                let (Some(&p0), Some(&p1)) = (points.get(i), points.get((i + 1) % n)) else {
                    continue;
                };
                if let (Some(s0), Some(s1)) = (
                    project_world(camera, p0, vp, clip),
                    project_world(camera, p1, vp, clip),
                ) {
                    push_line(s0, s1, style.line_width_px, style.line_color, shapes);
                    push_dot(s0, 2.5, style.line_color, shapes);
                }
            }
            if let Some(cp) = project_world(camera, m.centroid, vp, clip) {
                let text = label_override
                    .clone()
                    .unwrap_or_else(|| style.unit.format_area(m.area, style.decimals));
                push_badge(cp, &text, style, atlas, shapes, glyphs, quads);
            }
        }
    }
}

fn push_quad(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, color: [u8; 4], out: &mut Vec<ShapeVertex>) {
    let v = |p: Vec2| ShapeVertex {
        pos_px: [p.x as f32, p.y as f32],
        color,
    };
    let (v0, v1, v2, v3) = (v(p0), v(p1), v(p2), v(p3));
    out.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
}

fn push_line(a: Vec2, b: Vec2, width: f32, color: [u8; 4], out: &mut Vec<ShapeVertex>) {
    let Some(dir) = (b - a).normalized() else {
        return;
    };
    let n = Vec2::new(-dir.y, dir.x) * (f64::from(width) * 0.5);
    push_quad(a - n, b - n, b + n, a + n, color, out);
}

fn push_arrowhead(
    tip: Vec2,
    dir: Vec2,
    len: f64,
    half_width: f64,
    color: [u8; 4],
    out: &mut Vec<ShapeVertex>,
) {
    let base = tip - dir * len;
    let perp = Vec2::new(-dir.y, dir.x) * half_width;
    let v = |p: Vec2| ShapeVertex {
        pos_px: [p.x as f32, p.y as f32],
        color,
    };
    out.extend_from_slice(&[v(tip), v(base + perp), v(base - perp)]);
}

fn push_dot(center: Vec2, radius: f64, color: [u8; 4], out: &mut Vec<ShapeVertex>) {
    const SEGS: usize = 10;
    let c = ShapeVertex {
        pos_px: [center.x as f32, center.y as f32],
        color,
    };
    for i in 0..SEGS {
        let a0 = (i as f64) * std::f64::consts::TAU / (SEGS as f64);
        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (SEGS as f64);
        let p0 = center + Vec2::new(radius * a0.cos(), radius * a0.sin());
        let p1 = center + Vec2::new(radius * a1.cos(), radius * a1.sin());
        out.extend_from_slice(&[
            c,
            ShapeVertex {
                pos_px: [p0.x as f32, p0.y as f32],
                color,
            },
            ShapeVertex {
                pos_px: [p1.x as f32, p1.y as f32],
                color,
            },
        ]);
    }
}

fn push_badge(
    center_px: Vec2,
    text: &str,
    style: AnnotationStyle,
    atlas: &SdfFontAtlas,
    shapes: &mut Vec<ShapeVertex>,
    glyphs: &mut Vec<GlyphVertex>,
    quads: &mut Vec<GlyphQuad>,
) {
    if !center_px.is_finite() || text.is_empty() {
        return;
    }
    let text_size = atlas.measure_text(text, style.font_size_px);
    let pad_x = 6.5_f64;
    let pad_y = 3.5_f64;
    let x0 = center_px.x - text_size.x * 0.5 - pad_x;
    let y0 = center_px.y - text_size.y * 0.5 - pad_y;
    let x1 = center_px.x + text_size.x * 0.5 + pad_x;
    let y1 = center_px.y + text_size.y * 0.5 + pad_y;

    if style.bg_color[3] > 0 {
        push_quad(
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
            style.bg_color,
            shapes,
        );
    }
    if style.border_color[3] > 0 {
        let bw = 1.0_f32;
        push_line(
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            bw,
            style.border_color,
            shapes,
        );
        push_line(
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            bw,
            style.border_color,
            shapes,
        );
        push_line(
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
            bw,
            style.border_color,
            shapes,
        );
        push_line(
            Vec2::new(x0, y1),
            Vec2::new(x0, y0),
            bw,
            style.border_color,
            shapes,
        );
    }

    quads.clear();
    atlas.layout_text(
        text,
        Vec2::new(
            center_px.x - text_size.x * 0.5,
            center_px.y - text_size.y * 0.5,
        ),
        style.font_size_px,
        quads,
    );
    for q in quads.iter() {
        let [qx0, qy0, qx1, qy1] = q.rect;
        let [u0, v0, u1, v1] = q.uv_rect;
        let tl = GlyphVertex {
            pos_px: [qx0, qy0],
            uv: [u0, v0],
            color: style.text_color,
        };
        let tr = GlyphVertex {
            pos_px: [qx1, qy0],
            uv: [u1, v0],
            color: style.text_color,
        };
        let br = GlyphVertex {
            pos_px: [qx1, qy1],
            uv: [u1, v1],
            color: style.text_color,
        };
        let bl = GlyphVertex {
            pos_px: [qx0, qy1],
            uv: [u0, v1],
            color: style.text_color,
        };
        glyphs.extend_from_slice(&[tl, tr, br, tl, br, bl]);
    }
}

/// Interactive measurement tool mode driven by [`AnnotationPlugin`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum MeasureMode {
    /// Display-only mode: renders stored annotations with zero input overhead.
    #[default]
    Off,
    /// Two-click linear distance dimension tool with live rubber-band preview.
    Linear {
        /// First clicked `f64` world point, if set.
        start: Option<Vec3>,
    },
    /// Three-click angular dimension tool (`vertex -> ray1 -> ray2`) with live arc preview.
    Angle {
        /// Corner vertex in `f64` world space, if set.
        vertex: Option<Vec3>,
        /// First leg reference point in `f64` world space, if set.
        first: Option<Vec3>,
    },
    /// Single-click coordinate spot callout tool (`X / Y / Z`).
    Spot,
}

/// Composable zero-overhead [`ViewportPlugin`] wrapping [`AnnotationLayer`] with optional
/// interactive linear, angular, and spot-coordinate measurement tools.
///
/// Runs at priority `PRIORITY_TOOL - 5` (immediately after [`crate::CadSnapPlugin`] at
/// `PRIORITY_TOOL`) so interactive clicks automatically lock onto the live `f64` snapped anchor
/// published on the viewport [`iletki_core::Blackboard`], falling back cleanly to
/// [`iletki_core::SpatialQuery::raycast_screen`] when snapping is disabled or not compiled in.
#[derive(Debug)]
pub struct AnnotationPlugin {
    layer: AnnotationLayer,
    mode: MeasureMode,
    default_style: AnnotationStyle,
    preview_style: AnnotationStyle,
    linear_offset: Vec3,
    spot_offset_px: Vec2,
    press_pos: Option<Vec2>,
    last_placed: Option<AnnotationId>,
}

impl Default for AnnotationPlugin {
    fn default() -> Self {
        Self::new(7)
    }
}

impl AnnotationPlugin {
    /// Creates an empty display-only [`AnnotationPlugin`] with layer ID `layer_id`.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer: AnnotationLayer::new(layer_id),
            mode: MeasureMode::Off,
            default_style: AnnotationStyle::default(),
            preview_style: AnnotationStyle {
                line_color: [90, 240, 170, 245],
                border_color: [90, 240, 170, 220],
                ..AnnotationStyle::default()
            },
            linear_offset: Vec3::new(0.0, 0.0, 0.35),
            spot_offset_px: Vec2::new(28.0, -24.0),
            press_pos: None,
            last_placed: None,
        }
    }

    /// Returns a shared reference to the inner [`AnnotationLayer`].
    #[must_use]
    pub const fn layer(&self) -> &AnnotationLayer {
        &self.layer
    }

    /// Returns a mutable reference to the inner [`AnnotationLayer`].
    #[must_use]
    pub fn layer_mut(&mut self) -> &mut AnnotationLayer {
        &mut self.layer
    }

    /// Inserts a persistent [`Annotation`] into the inner layer.
    pub fn insert(&mut self, annotation: Annotation) -> AnnotationId {
        self.layer.insert(annotation)
    }

    /// Clears all annotations, active previews, and resets any in-progress measurement step.
    pub fn clear(&mut self) {
        self.layer.clear();
        self.mode = MeasureMode::Off;
        self.press_pos = None;
    }

    /// Returns the active interactive [`MeasureMode`].
    #[must_use]
    pub const fn mode(&self) -> MeasureMode {
        self.mode
    }

    /// Switches the interactive [`MeasureMode`], clearing any stale rubber-band preview.
    pub fn set_mode(&mut self, mode: MeasureMode) {
        self.mode = mode;
        self.press_pos = None;
        self.layer.set_preview(None);
    }

    /// Returns whether the annotation layer is currently visible.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.layer.is_visible()
    }

    /// Shows or hides all annotations cleanly.
    pub fn set_visible(&mut self, visible: bool) {
        self.layer.set_visible(visible);
    }

    /// Sets the default style applied to newly placed interactive measurements.
    pub fn set_default_style(&mut self, style: AnnotationStyle) {
        self.default_style = style.sanitized();
    }

    /// Sets the world-space displacement vector applied to interactive linear dimensions.
    pub fn set_linear_offset(&mut self, offset: Vec3) {
        if offset.is_finite() {
            self.linear_offset = offset;
        }
    }

    /// Takes the most recently placed interactive [`AnnotationId`], if any.
    pub fn take_last_placed(&mut self) -> Option<AnnotationId> {
        self.last_placed.take()
    }

    fn resolve_point(ctx: &mut OperatorCtx<'_>, pos: Vec2) -> Option<Vec3> {
        #[cfg(feature = "snap")]
        if let Some(pt) = ctx
            .blackboard
            .get::<crate::snap::SnapState>()
            .and_then(|s| s.hovered)
            .map(|s| s.position)
        {
            return Some(pt);
        }
        ctx.raycast_screen(pos).map(|h| h.point)
    }

    fn update_preview(&mut self, cur_pt: Option<Vec3>) {
        let Some(cur_pt) = cur_pt else {
            self.layer.set_preview(None);
            return;
        };
        match self.mode {
            MeasureMode::Linear { start: Some(a) } => {
                self.layer.set_preview(Some(
                    Annotation::linear_dimension(a, cur_pt, self.linear_offset)
                        .with_style(self.preview_style),
                ));
            }
            MeasureMode::Angle {
                vertex: Some(v),
                first: Some(a),
            } => {
                let r = ((a - v).length().min((cur_pt - v).length()) * 0.45).max(0.35);
                self.layer.set_preview(Some(
                    Annotation::angular_dimension(v, a, cur_pt, r).with_style(self.preview_style),
                ));
            }
            MeasureMode::Off
            | MeasureMode::Linear { start: None }
            | MeasureMode::Angle { .. }
            | MeasureMode::Spot => {
                self.layer.set_preview(None);
            }
        }
    }

    fn commit_point(&mut self, pt: Vec3) {
        match self.mode {
            MeasureMode::Off => {}
            MeasureMode::Linear { start: None } => {
                self.mode = MeasureMode::Linear { start: Some(pt) };
            }
            MeasureMode::Linear { start: Some(a) } => {
                let id = self.layer.insert(
                    Annotation::linear_dimension(a, pt, self.linear_offset)
                        .with_style(self.default_style),
                );
                self.last_placed = Some(id);
                self.layer.set_preview(None);
                self.mode = MeasureMode::Linear { start: None };
            }
            MeasureMode::Angle { vertex: None, .. } => {
                self.mode = MeasureMode::Angle {
                    vertex: Some(pt),
                    first: None,
                };
            }
            MeasureMode::Angle {
                vertex: Some(v),
                first: None,
            } => {
                self.mode = MeasureMode::Angle {
                    vertex: Some(v),
                    first: Some(pt),
                };
            }
            MeasureMode::Angle {
                vertex: Some(v),
                first: Some(a),
            } => {
                let r = ((a - v).length().min((pt - v).length()) * 0.45).max(0.35);
                let id = self.layer.insert(
                    Annotation::angular_dimension(v, a, pt, r).with_style(self.default_style),
                );
                self.last_placed = Some(id);
                self.layer.set_preview(None);
                self.mode = MeasureMode::Angle {
                    vertex: None,
                    first: None,
                };
            }
            MeasureMode::Spot => {
                let id = self.layer.insert(
                    Annotation::spot_coordinate(pt, self.spot_offset_px)
                        .with_style(self.default_style),
                );
                self.last_placed = Some(id);
            }
        }
    }
}

impl<W: 'static> ViewportPlugin<W> for AnnotationPlugin {
    fn id(&self) -> &'static str {
        "iletki.annotations"
    }

    fn priority(&self) -> i32 {
        PRIORITY_TOOL - 5
    }

    fn enabled(&self) -> bool {
        self.layer.is_visible()
    }

    fn on_input(&mut self, input: &ViewportInput, ctx: &mut OperatorCtx<'_>) -> OperatorOutcome {
        if self.mode == MeasureMode::Off || !self.layer.is_visible() {
            return OperatorOutcome::ignored();
        }
        match input {
            ViewportInput::PointerMove { pos, .. } => {
                let pt = Self::resolve_point(ctx, *pos);
                let prev_rev = ViewportLayer::<W>::revision(&self.layer);
                self.update_preview(pt);
                if ViewportLayer::<W>::revision(&self.layer) != prev_rev {
                    OperatorOutcome::observed(DirtyFlags::OVERLAY)
                } else {
                    OperatorOutcome::ignored()
                }
            }
            ViewportInput::PointerDown {
                pos,
                button: PointerButton::Primary,
                modifiers,
            } if !modifiers.shift && !modifiers.alt && !modifiers.ctrl => {
                self.press_pos = Some(*pos);
                OperatorOutcome::consumed(DirtyFlags::NONE)
            }
            ViewportInput::PointerUp {
                pos,
                button: PointerButton::Primary,
                ..
            } => {
                if let Some(down) = self.press_pos.take()
                    && (*pos - down).length() < 5.0
                {
                    if let Some(pt) = Self::resolve_point(ctx, *pos) {
                        self.commit_point(pt);
                        return OperatorOutcome::consumed(DirtyFlags::OVERLAY);
                    }
                    return OperatorOutcome::consumed(DirtyFlags::NONE);
                }
                OperatorOutcome::ignored()
            }
            ViewportInput::KeyDown {
                key: KeyCode::Escape,
                ..
            } => {
                self.set_mode(MeasureMode::Off);
                OperatorOutcome::consumed(DirtyFlags::OVERLAY)
            }
            ViewportInput::FocusLost => {
                self.press_pos = None;
                OperatorOutcome::ignored()
            }
            _ => OperatorOutcome::ignored(),
        }
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_layer_is_zero_tax_and_handles_crud_cleanly() {
        let mut layer = AnnotationLayer::new(9);
        assert!(layer.is_empty());
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::NONE);

        let id = layer.insert(Annotation::linear_dimension(
            Vec3::ZERO,
            Vec3::new(3.0, 4.0, 0.0),
            Vec3::Z * 0.5,
        ));
        assert_eq!(layer.len(), 1);
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::OVERLAY);
        assert!(layer.update(id, Annotation::label(Vec3::Z, "Updated")));
        assert!(layer.remove(id));
        assert!(!layer.remove(id));
        assert!(layer.is_empty());
        assert_eq!(ViewportLayer::<()>::phases(&layer), DrawPhaseMask::NONE);
    }

    #[test]
    fn emit_annotation_handles_3d_2d_utm_and_clip_planes() {
        let atlas = SdfFontAtlas::cad_default();
        let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
        let cam3d = Camera::perspective_3d(
            utm + Vec3::new(0.0, -8.0, 4.0),
            utm,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.05,
        );
        let vp = Vec2::new(800.0, 600.0);
        let mut shapes = Vec::new();
        let mut glyphs = Vec::new();
        let mut quads = Vec::new();

        for ann in [
            Annotation::linear_dimension(utm, utm + Vec3::X * 2.5, Vec3::Z * 0.4),
            Annotation::angular_dimension(utm, utm + Vec3::X, utm + Vec3::Z, 0.6),
            Annotation::radial_dimension(utm, utm + Vec3::X * 1.2, true),
            Annotation::callout(utm, "Col A1", Vec2::new(30.0, -24.0)),
            Annotation::spot_coordinate(utm, Vec2::new(-30.0, -20.0)),
            Annotation::area(vec![
                utm,
                utm + Vec3::X * 2.0,
                utm + Vec3::new(2.0, 2.0, 0.0),
                utm + Vec3::Y * 2.0,
            ]),
        ] {
            emit_annotation(
                &ann,
                &cam3d,
                vp,
                &atlas,
                &mut shapes,
                &mut glyphs,
                &mut quads,
            );
        }
        assert!(!shapes.is_empty());
        assert!(!glyphs.is_empty());

        // 2D Ortho2D projection works cleanly too.
        let cam2d = Camera::ortho_2d(Vec2::new(utm.x, utm.y), 10.0);
        shapes.clear();
        glyphs.clear();
        emit_annotation(
            &Annotation::label(utm, "2D UTM"),
            &cam2d,
            vp,
            &atlas,
            &mut shapes,
            &mut glyphs,
            &mut quads,
        );
        assert!(!glyphs.is_empty());
    }
}
