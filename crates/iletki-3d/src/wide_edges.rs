//! Wide mesh edges ([`crate::EdgeStyle`]): edge line lists drawn as screen-space quads.
//!
//! Each segment is four unique vertices indexed by a shared `[0, 1, 2, 0, 2, 3] + 4k` pattern
//! buffer and pulled from the chunk's own edge vertex buffer, bound read-only at `@group(2)`, so
//! no edge data is copied. Chunks with their own buffers are placed by the `object` uniform; packed
//! pages read each vertex's chunk slot from the page's slot buffer and its storage transform;
//! repeated pages take the slot per instance, as their faces do. Section planes clip along the 1D
//! segment in the vertex shader.
//!
//! Nothing here is allocated while edges are 1 px wide.

use crate::face_batch::{GeometryPage, VertexBuffers};
use bytemuck::{Pod, Zeroable};
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{CAMERA_WGSL, PrepareCtx, SELECTION_ID_FORMAT, wgpu};
use std::collections::HashMap;
use std::sync::Arc;

/// Indices drawn per edge vertex of a quad edge: six per two-vertex segment.
pub(crate) const VERTEX_SCALE: u32 = 3;

/// Indices drawn per edge vertex of a 1 px line edge: two per two-vertex segment.
pub(crate) const LINE_VERTEX_SCALE: u32 = 1;

/// Pipeline sets kept for viewports that share a layer: the active one and as many as
/// [`crate::Scene3DLayer`] stashes.
const MAX_PIPELINE_SETS: usize = 5;

/// A shared pattern index buffer: `vertex_scale * 2` indices for each of `segments` segments.
#[derive(Clone, Copy)]
pub(crate) struct EdgePattern<'a> {
    pub(crate) indices: &'a wgpu::Buffer,
    pub(crate) segments: u32,
    pub(crate) vertex_scale: u32,
}

/// Initial segment capacity of the shared quad pattern index buffer (`96 KiB`).
const INITIAL_PATTERN_SEGMENTS: u32 = 4_096;

/// Upper bound on segments per single indexed quad draw (`24 MiB`); larger direct chunks slice.
const MAX_PATTERN_SEGMENTS: u32 = 1_048_576;

/// Bytes in the shared `u32` index buffer per edge segment (6 indices × 4 bytes).
const PATTERN_BYTES_PER_SEGMENT: u64 = 24;

/// Read-only storage buffers bound in the vertex stage (1 transform table + 2 edge buffers).
const VERTEX_STORAGE_BINDINGS: u32 = 3;

/// Offscreen coverage mask format for hidden-edge Max-blending compositing (`1 B/px`).
pub(crate) const HIDDEN_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

const HIDDEN_COMPOSITE_WGSL: &str = r#"
struct WideEdgeParams {
    width_px: f32,
    antialiased: f32,
    interleaved: u32,
    _pad: u32,
    hidden_color: vec4<f32>,
    hidden_width_px: f32,
    dash_px: f32,
    gap_px: f32,
    _pad2: u32,
};

@group(1) @binding(0)
var<uniform> wide_params: WideEdgeParams;

@group(1) @binding(1)
var hidden_mask_tex: texture_2d<f32>;

@vertex
fn vs_hidden_composite(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_hidden_composite(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let cov = textureLoad(hidden_mask_tex, vec2<i32>(frag_pos.xy), 0).r;
    if (cov <= 0.0) {
        discard;
    }
    let c = wide_params.hidden_color;
    return vec4<f32>(iletki_color_to_target(c.rgb), c.a * cov);
}
"#;

/// Per-viewport lazily allocated `R8Unorm` coverage mask target for hidden-edge compositing.
pub(crate) struct ViewHiddenEdgeTargets {
    allocated_px: [u32; 2],
    msaa_samples: u32,
    mask_msaa: Option<wgpu::TextureView>,
    mask_resolved: wgpu::TextureView,
    composite_bg: wgpu::BindGroup,
}

impl ViewHiddenEdgeTargets {
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        device: &wgpu::Device,
        composite_layout: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        allocated_px: [u32; 2],
        msaa_samples: u32,
    ) -> &'a Self {
        let rebuild = slot
            .as_ref()
            .is_none_or(|t| t.allocated_px != allocated_px || t.msaa_samples != msaa_samples);
        if rebuild {
            *slot = Some(Self::new(
                device,
                composite_layout,
                params_buf,
                allocated_px,
                msaa_samples,
            ));
        }
        slot.get_or_insert_with(|| {
            Self::new(
                device,
                composite_layout,
                params_buf,
                allocated_px,
                msaa_samples,
            )
        })
    }

    fn new(
        device: &wgpu::Device,
        composite_layout: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        allocated_px: [u32; 2],
        msaa_samples: u32,
    ) -> Self {
        let extent = wgpu::Extent3d {
            width: allocated_px[0].max(1),
            height: allocated_px[1].max(1),
            depth_or_array_layers: 1,
        };
        let mask_resolved_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-3d hidden edge mask resolved"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HIDDEN_MASK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mask_resolved = mask_resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_msaa = (msaa_samples > 1).then(|| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iletki-3d hidden edge mask msaa"),
                size: extent,
                mip_level_count: 1,
                sample_count: msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: HIDDEN_MASK_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        });
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d hidden edge composite bg"),
            layout: composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mask_resolved),
                },
            ],
        });
        Self {
            allocated_px,
            msaa_samples,
            mask_msaa,
            mask_resolved,
            composite_bg,
        }
    }

    pub(crate) fn mask_views(&self) -> (&wgpu::TextureView, Option<&wgpu::TextureView>) {
        match &self.mask_msaa {
            Some(msaa) => (msaa, Some(&self.mask_resolved)),
            None => (&self.mask_resolved, None),
        }
    }

    pub(crate) fn composite_bind_group(&self) -> &wgpu::BindGroup {
        &self.composite_bg
    }
}

/// Returns whether `device` can run wide / hidden quad edges via vertex-stage storage reads.
#[must_use]
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    iletki_wgpu::cull::supports_vertex_storage(device)
        && device.limits().max_storage_buffers_per_shader_stage >= VERTEX_STORAGE_BINDINGS
}

/// Draws `segment_count` edges starting at `first_segment` with `pattern`, whose index buffer the
/// caller has bound, slicing cleanly if `segment_count` exceeds
/// the buffer and skipping safely on zero segments or `i32` base-vertex overflow.
pub(crate) fn draw_edge_pattern(
    pass: &mut wgpu::RenderPass<'_>,
    first_segment: u32,
    segment_count: u32,
    pattern: EdgePattern<'_>,
    instances: std::ops::Range<u32>,
) {
    if segment_count == 0 || pattern.segments == 0 || instances.is_empty() {
        return;
    }
    let mut drawn: u32 = 0;
    while drawn < segment_count {
        let batch = (segment_count - drawn).min(pattern.segments);
        let Some(index_count) = batch.checked_mul(pattern.vertex_scale.saturating_mul(2)) else {
            break;
        };
        let Some(base_vertex) = first_segment
            .checked_add(drawn)
            .and_then(|seg| seg.checked_mul(4))
            .and_then(|v| i32::try_from(v).ok())
        else {
            break;
        };
        pass.draw_indexed(0..index_count, base_vertex, instances.clone());
        drawn = drawn.saturating_add(batch);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct WideEdgeParamsGpu {
    width_px: f32,
    antialiased: f32,
    _pad0: u32,
    _pad: u32,
    hidden_color: [f32; 4],
    hidden_width_px: f32,
    dash_px: f32,
    gap_px: f32,
    _pad2: u32,
}

/// Pipelines of one pass (visible or hidden edges) for one colour-target layout (plain, or with
/// the selection-ID attachment). Every variant compiles lazily on first demand.
#[derive(Default)]
pub(crate) struct WideEdgeTargets {
    pub(crate) direct: Option<wgpu::RenderPipeline>,
    pub(crate) direct_unclipped: Option<wgpu::RenderPipeline>,
    /// Packed pages (storage transforms only).
    pub(crate) page: Option<wgpu::RenderPipeline>,
    /// Repeated pages (storage transforms only).
    pub(crate) repeated: Option<wgpu::RenderPipeline>,
    /// Packed pages without section clipping.
    pub(crate) page_unclipped: Option<wgpu::RenderPipeline>,
    /// Repeated pages without section clipping.
    pub(crate) repeated_unclipped: Option<wgpu::RenderPipeline>,
}

/// Demand mask telling [`WideEdges::ensure_pipelines`] which exact variants this frame uses.
#[derive(Clone, Copy)]
pub(crate) struct WideEdgeDemand {
    pub(crate) select: bool,
    pub(crate) has_clips: bool,
    pub(crate) need_visible: bool,
    /// Visible edges as 1 px lines ([`WideEdgePipelines::lines`]); only without clip planes.
    pub(crate) need_lines: bool,
    pub(crate) need_hidden: bool,
    /// Render hidden edges through the offscreen `R8Unorm` Max-coverage mask + composite pass.
    pub(crate) hidden_mask: bool,
    /// Hard-sided visible edges (`!style.antialiased`): use discard-free Early-Z fragment shader.
    pub(crate) hard_visible: bool,
    /// Solid hard-sided hidden edges (`!style.antialiased && dash == None`): discard-free mask shader.
    pub(crate) solid_hidden: bool,
    pub(crate) has_direct: bool,
    pub(crate) has_clip_exempt_direct: bool,
    pub(crate) has_pages: bool,
    pub(crate) has_repeated: bool,
}

pub(crate) struct WideEdgePipelines {
    base_wgsl: String,
    direct_parts: Option<(wgpu::ShaderModule, wgpu::PipelineLayout)>,
    storage_parts: Option<(wgpu::ShaderModule, wgpu::PipelineLayout)>,
    pub(crate) plain: WideEdgeTargets,
    pub(crate) select: WideEdgeTargets,
    /// 1 px line edges without section clipping (plain, or with the selection-ID attachment).
    pub(crate) lines: (WideEdgeTargets, WideEdgeTargets),
    /// Inline hidden edges (used only by `DrawOrder::Over` overlay layers).
    pub(crate) hidden: (WideEdgeTargets, WideEdgeTargets),
    /// Offscreen `R8Unorm` Max-blending hidden-edge coverage mask pipelines.
    pub(crate) hidden_mask: WideEdgeTargets,
    /// Single fullscreen composite pass applying `hidden_color * max_cov` before visible edges.
    pub(crate) hidden_composite: Option<wgpu::RenderPipeline>,
}

/// What the pipelines were built for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineKey {
    color: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    msaa: u32,
    custom_lighting: bool,
    storage: bool,
    hard_visible: bool,
    solid_hidden: bool,
}

/// A layer's wide-edge state: the parameter uniform, shared quad pattern index buffer,
/// `@group(2)` bind groups of its edge buffers and pipelines, all made on first use.
pub(crate) struct WideEdges {
    layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    params_value: Option<WideEdgeParamsGpu>,
    pattern_indices: wgpu::Buffer,
    pattern_segments: u32,
    /// Line pattern (`[0, 1] + 4k`) covering `pattern_segments`, made with the first line edges.
    line_indices: Option<wgpu::Buffer>,
    /// Most recently prepared first: viewports sharing the layer can differ in format or MSAA.
    pipelines: Vec<(PipelineKey, WideEdgePipelines)>,
    /// Bind groups of packed pages, by page address (the page is kept alive with its group).
    pages: HashMap<usize, (Arc<GeometryPage>, wgpu::BindGroup)>,
    /// Bind groups of chunks with their own edge buffers, by chunk index.
    direct: HashMap<usize, wgpu::BindGroup>,
}

fn max_pattern_segments(device: &wgpu::Device) -> u32 {
    let by_limit = device.limits().max_buffer_size / PATTERN_BYTES_PER_SEGMENT;
    u32::try_from(by_limit)
        .unwrap_or(u32::MAX)
        .clamp(1, MAX_PATTERN_SEGMENTS)
}

fn build_pattern_indices(device: &wgpu::Device, segments: u32) -> (wgpu::Buffer, u32) {
    let count = segments.clamp(1, max_pattern_segments(device));
    let mut indices = Vec::with_capacity((count as usize).saturating_mul(6));
    for seg in 0..count {
        let base = seg.saturating_mul(4);
        indices.extend_from_slice(&[
            base,
            base.saturating_add(1),
            base.saturating_add(2),
            base,
            base.saturating_add(2),
            base.saturating_add(3),
        ]);
    }
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("iletki-3d wide edge pattern indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (buf, count)
}

impl WideEdges {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d wide edge layout"),
            entries: &[
                storage(0),
                storage(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<WideEdgeParamsGpu>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d hidden edge composite layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<WideEdgeParamsGpu>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d wide edge params"),
            size: size_of::<WideEdgeParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (pattern_indices, pattern_segments) =
            build_pattern_indices(device, INITIAL_PATTERN_SEGMENTS);
        Self {
            layout,
            composite_layout,
            params,
            params_value: None,
            pattern_indices,
            pattern_segments,
            line_indices: None,
            pipelines: Vec::new(),
            pages: HashMap::new(),
            direct: HashMap::new(),
        }
    }

    pub(crate) fn composite_layout(&self) -> &wgpu::BindGroupLayout {
        &self.composite_layout
    }

    pub(crate) fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params
    }

    /// Grows the shared quad pattern index buffer to cover at least `segments` per draw,
    /// capped to device limits (larger draws are sliced).
    pub(crate) fn ensure_pattern_segments(&mut self, device: &wgpu::Device, segments: u32) {
        let target = segments.min(max_pattern_segments(device));
        if target <= self.pattern_segments {
            return;
        }
        let next = target
            .max(INITIAL_PATTERN_SEGMENTS)
            .checked_next_power_of_two()
            .unwrap_or(target)
            .min(max_pattern_segments(device));
        let (buf, count) = build_pattern_indices(device, next);
        self.pattern_indices = buf;
        self.pattern_segments = count;
        self.line_indices = None;
    }

    /// Makes the pattern of 1 px line edges for the current [`Self::pattern_segments`].
    pub(crate) fn ensure_line_pattern(&mut self, device: &wgpu::Device) {
        if self.line_indices.is_some() {
            return;
        }
        let mut indices = Vec::with_capacity((self.pattern_segments as usize).saturating_mul(2));
        for segment in 0..self.pattern_segments {
            let base = segment.saturating_mul(4);
            indices.extend_from_slice(&[base, base.saturating_add(1)]);
        }
        self.line_indices = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d line edge pattern indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
    }

    /// The pattern of quad edges (`[0, 1, 2, 0, 2, 3] + 4k`).
    pub(crate) fn quad_pattern(&self) -> EdgePattern<'_> {
        EdgePattern {
            indices: &self.pattern_indices,
            segments: self.pattern_segments,
            vertex_scale: VERTEX_SCALE,
        }
    }

    /// The pattern of 1 px line edges, once [`Self::ensure_line_pattern`] has made it.
    pub(crate) fn line_pattern(&self) -> Option<EdgePattern<'_>> {
        self.line_indices.as_ref().map(|indices| EdgePattern {
            indices,
            segments: self.pattern_segments,
            vertex_scale: LINE_VERTEX_SCALE,
        })
    }

    /// Writes the style's widths, coverage mode, hidden-edge colour and dashes.
    pub(crate) fn write_params(&mut self, queue: &wgpu::Queue, style: &crate::EdgeStyle) {
        let hidden = style.hidden;
        let color = hidden.map_or([0.0; 4], |h| h.color.map(|c| f32::from(c) / 255.0));
        let hidden_width = hidden.map_or(1.0, |h| h.effective_width());
        let [dash_px, gap_px] = hidden
            .and_then(|h| h.dash)
            .and_then(|d| d.lengths())
            .unwrap_or([0.0, 0.0]);
        let value = WideEdgeParamsGpu {
            width_px: style.effective_width(),
            antialiased: if style.antialiased { 1.0 } else { 0.0 },
            _pad0: 0,
            _pad: 0,
            hidden_color: color,
            hidden_width_px: hidden_width,
            dash_px,
            gap_px,
            _pad2: 0,
        };
        if self.params_value != Some(value) {
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&value));
            self.params_value = Some(value);
        }
    }

    /// Ensures only the exact wide/hidden edge pipeline variants demanded by `demand` are compiled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_pipelines<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        object_layout: &wgpu::BindGroupLayout,
        globals_layout: &wgpu::BindGroupLayout,
        custom_lighting: bool,
        storage: bool,
        demand: WideEdgeDemand,
    ) {
        let key = PipelineKey {
            color: ctx.color_format,
            depth: ctx.depth_format,
            msaa: ctx.msaa_samples,
            custom_lighting,
            storage,
            hard_visible: demand.hard_visible,
            solid_hidden: demand.solid_hidden,
        };
        if let Some(found) = self.pipelines.iter().position(|(k, _)| *k == key) {
            if let Some(recent) = self.pipelines.get_mut(..=found) {
                recent.rotate_right(1);
            }
        } else {
            let base_wgsl = format!(
                "{CAMERA_WGSL}\n{}\n{}",
                crate::globals::mesh3d_with_globals(custom_lighting),
                include_str!("shaders/wide_edges.wgsl")
            );
            self.pipelines.truncate(MAX_PIPELINE_SETS - 1);
            self.pipelines.insert(
                0,
                (
                    key,
                    WideEdgePipelines {
                        base_wgsl,
                        direct_parts: None,
                        storage_parts: None,
                        plain: WideEdgeTargets::default(),
                        select: WideEdgeTargets::default(),
                        lines: (WideEdgeTargets::default(), WideEdgeTargets::default()),
                        hidden: (WideEdgeTargets::default(), WideEdgeTargets::default()),
                        hidden_mask: WideEdgeTargets::default(),
                        hidden_composite: None,
                    },
                ),
            );
        }
        let Some((_, pl)) = self.pipelines.first_mut() else {
            return;
        };

        let needed = demand.need_visible || demand.need_lines || demand.need_hidden;
        let need_any_direct = needed && demand.has_direct;
        let need_any_storage = storage && needed && (demand.has_pages || demand.has_repeated);

        if need_any_direct && pl.direct_parts.is_none() {
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d wide edge shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!(
                            "{}\n{}",
                            pl.base_wgsl,
                            include_str!("shaders/wide_edges_direct.wgsl")
                        )
                        .into(),
                    ),
                });
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("iletki-3d wide edge layout"),
                    bind_group_layouts: &[
                        Some(ctx.camera_bind_group_layout),
                        Some(object_layout),
                        Some(&self.layout),
                        Some(globals_layout),
                    ],
                    immediate_size: 0,
                });
            pl.direct_parts = Some((shader, layout));
        }
        if need_any_storage && pl.storage_parts.is_none() {
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d wide edge storage shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!(
                            "{}\n{}\n{}",
                            pl.base_wgsl,
                            crate::storage_batch::storage_wgsl(),
                            include_str!("shaders/wide_edges_storage.wgsl")
                        )
                        .into(),
                    ),
                });
            let group = crate::storage_batch::bind_layout(ctx.device);
            let layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("iletki-3d wide edge storage layout"),
                    bind_group_layouts: &[
                        Some(ctx.camera_bind_group_layout),
                        Some(&group),
                        Some(&self.layout),
                        Some(globals_layout),
                    ],
                    immediate_size: 0,
                });
            pl.storage_parts = Some((shader, layout));
        }

        let slot = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Uint32],
        })];

        let ensure_targets = |targets: &mut WideEdgeTargets,
                              direct_parts: Option<&(wgpu::ShaderModule, wgpu::PipelineLayout)>,
                              storage_parts: Option<&(
            wgpu::ShaderModule,
            wgpu::PipelineLayout,
        )>,
                              select: bool,
                              mode: EdgePassMode| {
            let (kind, frag, compare) = match mode {
                EdgePassMode::Visible => (
                    "edge",
                    if demand.hard_visible {
                        "fs_wide_edge_hard"
                    } else {
                        "fs_wide_edge"
                    },
                    wgpu::CompareFunction::GreaterEqual,
                ),
                EdgePassMode::Lines => {
                    ("line", "fs_line_edge", wgpu::CompareFunction::GreaterEqual)
                }
                EdgePassMode::HiddenInline => {
                    ("hidden", "fs_wide_hidden", wgpu::CompareFunction::Less)
                }
                EdgePassMode::HiddenMask => (
                    "hidden",
                    if demand.solid_hidden {
                        "fs_wide_hidden_mask_solid"
                    } else {
                        "fs_wide_hidden_mask"
                    },
                    wgpu::CompareFunction::Less,
                ),
            };
            let build = |shader, layout, vertex: &str, buffers: &[_]| {
                pipeline(
                    ctx,
                    shader,
                    layout,
                    &format!("vs_wide_{kind}_{vertex}"),
                    frag,
                    buffers,
                    select,
                    compare,
                    mode,
                )
            };
            if demand.has_direct
                && let Some((shader, layout)) = direct_parts
            {
                if demand.has_clips && targets.direct.is_none() {
                    targets.direct = Some(build(shader, layout, "direct", &[]));
                }
                if (!demand.has_clips || demand.has_clip_exempt_direct)
                    && targets.direct_unclipped.is_none()
                {
                    targets.direct_unclipped = Some(build(shader, layout, "direct_unclipped", &[]));
                }
            }
            if let Some((shader, layout)) = storage_parts {
                if demand.has_pages {
                    if demand.has_clips && targets.page.is_none() {
                        targets.page = Some(build(shader, layout, "page", &[]));
                    }
                    if !demand.has_clips && targets.page_unclipped.is_none() {
                        targets.page_unclipped = Some(build(shader, layout, "page_unclipped", &[]));
                    }
                }
                if demand.has_repeated {
                    if demand.has_clips && targets.repeated.is_none() {
                        targets.repeated = Some(build(shader, layout, "repeated", &slot));
                    }
                    if !demand.has_clips && targets.repeated_unclipped.is_none() {
                        targets.repeated_unclipped =
                            Some(build(shader, layout, "repeated_unclipped", &slot));
                    }
                }
            }
        };

        let direct_ref = pl.direct_parts.as_ref();
        let storage_ref = pl.storage_parts.as_ref();
        if demand.need_visible {
            let dst = if demand.select {
                &mut pl.select
            } else {
                &mut pl.plain
            };
            ensure_targets(
                dst,
                direct_ref,
                storage_ref,
                demand.select,
                EdgePassMode::Visible,
            );
        }
        if demand.need_lines && !demand.has_clips {
            let dst = if demand.select {
                &mut pl.lines.1
            } else {
                &mut pl.lines.0
            };
            ensure_targets(
                dst,
                direct_ref,
                storage_ref,
                demand.select,
                EdgePassMode::Lines,
            );
        }
        if demand.need_hidden {
            if demand.hidden_mask {
                ensure_targets(
                    &mut pl.hidden_mask,
                    direct_ref,
                    storage_ref,
                    false,
                    EdgePassMode::HiddenMask,
                );
                if pl.hidden_composite.is_none() {
                    pl.hidden_composite =
                        Some(build_hidden_composite_pipeline(ctx, &self.composite_layout));
                }
            } else {
                let dst = if demand.select {
                    &mut pl.hidden.1
                } else {
                    &mut pl.hidden.0
                };
                ensure_targets(
                    dst,
                    direct_ref,
                    storage_ref,
                    demand.select,
                    EdgePassMode::HiddenInline,
                );
            }
        }
    }

    pub(crate) fn has_direct_groups(&self) -> bool {
        !self.direct.is_empty()
    }

    pub(crate) fn pipelines(&self) -> Option<&WideEdgePipelines> {
        self.pipelines.first().map(|(_, p)| p)
    }

    /// What the last prepared pipelines were built for.
    pub(crate) fn pipeline_key(&self) -> Option<PipelineKey> {
        self.pipelines.first().map(|(key, _)| *key)
    }

    /// The pipelines a view was prepared with, which another viewport may have replaced as the
    /// last prepared ones since.
    pub(crate) fn pipelines_for(&self, key: PipelineKey) -> Option<&WideEdgePipelines> {
        self.pipelines
            .iter()
            .find_map(|(k, p)| (*k == key).then_some(p))
    }

    /// Forgets every bind group (their buffers changed).
    pub(crate) fn clear_groups(&mut self) {
        self.pages.clear();
        self.direct.clear();
    }

    /// The bind group of a packed page, made on first use.
    pub(crate) fn ensure_page(&mut self, device: &wgpu::Device, page: &Arc<GeometryPage>) {
        let key = Arc::as_ptr(page) as usize;
        if self.pages.contains_key(&key) {
            return;
        }
        let group = self.group(device, page.vertex_buffers(), page.slots());
        self.pages.insert(key, (page.clone(), group));
    }

    /// The bind group of a chunk's own edge buffer, made on first use.
    pub(crate) fn ensure_direct(
        &mut self,
        device: &wgpu::Device,
        chunk: usize,
        buffers: &VertexBuffers,
    ) {
        if self.direct.contains_key(&chunk) {
            return;
        }
        // No slot buffer: the edge vertex buffer stands in for the unused binding.
        let edge_buf = buffers.storage_edge_buffer();
        let group = self.group(device, buffers, edge_buf);
        self.direct.insert(chunk, group);
    }

    fn group(
        &self,
        device: &wgpu::Device,
        buffers: &VertexBuffers,
        slots: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let edge_buf = buffers.storage_edge_buffer();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d wide edge group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: edge_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.params.as_entire_binding(),
                },
            ],
        })
    }

    pub(crate) fn page_group(&self, page: &GeometryPage) -> Option<&wgpu::BindGroup> {
        self.pages
            .get(&(std::ptr::from_ref(page) as usize))
            .map(|(_, group)| group)
    }

    pub(crate) fn direct_group(&self, chunk: usize) -> Option<&wgpu::BindGroup> {
        self.direct.get(&chunk)
    }
}

#[derive(Clone, Copy)]
enum EdgePassMode {
    Visible,
    Lines,
    HiddenInline,
    HiddenMask,
}

#[allow(clippy::too_many_arguments)]
fn pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    vertex: &str,
    fragment: &str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    select: bool,
    compare: wgpu::CompareFunction,
    mode: EdgePassMode,
) -> wgpu::RenderPipeline {
    let hidden_mask = matches!(mode, EdgePassMode::HiddenMask);
    let color = if hidden_mask {
        Some(wgpu::ColorTargetState {
            format: HIDDEN_MASK_FORMAT,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Max,
                },
            }),
            write_mask: wgpu::ColorWrites::RED,
        })
    } else {
        Some(wgpu::ColorTargetState {
            format: ctx.color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    // Edges never write the selection-ID attachment, as hardware-line edges do not.
    let selection = Some(wgpu::ColorTargetState {
        format: SELECTION_ID_FORMAT,
        blend: None,
        write_mask: wgpu::ColorWrites::empty(),
    });
    let with_selection = [color.clone(), selection];
    let only_color = [color];
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if hidden_mask {
                "iletki-3d hidden edge mask"
            } else {
                "iletki-3d wide edges"
            }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: if select && !hidden_mask {
                    &with_selection
                } else {
                    &only_color
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: if matches!(mode, EdgePassMode::Lines) {
                    wgpu::PrimitiveTopology::LineList
                } else {
                    wgpu::PrimitiveTopology::TriangleList
                },
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ctx.depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: ctx.msaa_samples,
                ..wgpu::MultisampleState::default()
            },
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}

fn build_hidden_composite_pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    composite_layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d hidden edge composite shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{CAMERA_WGSL}\n{HIDDEN_COMPOSITE_WGSL}").into(),
            ),
        });
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d hidden edge composite layout"),
            bind_group_layouts: &[Some(ctx.camera_bind_group_layout), Some(composite_layout)],
            immediate_size: 0,
        });
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iletki-3d hidden edge composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_hidden_composite"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_hidden_composite"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ctx.color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            // Runs inside the same render pass right before visible edges, so depth attachment matches.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ctx.depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: ctx.msaa_samples,
                ..wgpu::MultisampleState::default()
            },
            multiview_mask: None,
            cache: ctx.pipeline_cache(),
        })
}
