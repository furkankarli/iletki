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

/// Indices drawn per edge vertex: six per two-vertex segment.
pub(crate) const VERTEX_SCALE: u32 = 3;

/// Initial segment capacity of the shared quad pattern index buffer (`96 KiB`).
const INITIAL_PATTERN_SEGMENTS: u32 = 4_096;

/// Upper bound on segments per single indexed quad draw (`24 MiB`); larger direct chunks slice.
const MAX_PATTERN_SEGMENTS: u32 = 1_048_576;

/// Bytes in the shared `u32` index buffer per edge segment (6 indices × 4 bytes).
const PATTERN_BYTES_PER_SEGMENT: u64 = 24;

/// Read-only storage buffers bound in the vertex stage (1 transform table + 3 edge buffers).
const VERTEX_STORAGE_BINDINGS: u32 = 4;

/// Returns whether `device` can run wide / hidden quad edges via vertex-stage storage reads.
#[must_use]
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    iletki_wgpu::cull::supports_vertex_storage(device)
        && device.limits().max_storage_buffers_per_shader_stage >= VERTEX_STORAGE_BINDINGS
}

/// Draws `segment_count` wide-edge quads starting at `first_segment` using the bound shared
/// pattern index buffer (`pattern_segments` capacity), slicing cleanly if `segment_count` exceeds
/// the buffer and skipping safely on zero segments or `i32` base-vertex overflow.
pub(crate) fn draw_indexed_quads(
    pass: &mut wgpu::RenderPass<'_>,
    first_segment: u32,
    segment_count: u32,
    pattern_segments: u32,
    instances: std::ops::Range<u32>,
) {
    if segment_count == 0 || pattern_segments == 0 || instances.is_empty() {
        return;
    }
    let mut drawn: u32 = 0;
    while drawn < segment_count {
        let batch = (segment_count - drawn).min(pattern_segments);
        let Some(index_count) = batch.checked_mul(6) else {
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
    interleaved: u32,
    _pad: u32,
    hidden_color: [f32; 4],
    hidden_width_px: f32,
    dash_px: f32,
    gap_px: f32,
    _pad2: u32,
}

/// Pipelines of one pass (visible or hidden edges) for one colour-target layout (plain, or with
/// the selection-ID attachment).
pub(crate) struct WideEdgeTargets {
    pub(crate) direct: wgpu::RenderPipeline,
    pub(crate) direct_unclipped: wgpu::RenderPipeline,
    /// Packed pages and repeated pages (storage transforms only).
    pub(crate) page: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    /// Packed pages and repeated pages without section clipping.
    pub(crate) page_unclipped: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
}

pub(crate) struct WideEdgePipelines {
    pub(crate) plain: WideEdgeTargets,
    pub(crate) select: WideEdgeTargets,
    /// Hidden edges ([`crate::HiddenEdgeStyle`]), built while the style has them.
    pub(crate) hidden: Option<(WideEdgeTargets, WideEdgeTargets)>,
}

/// What the pipelines were built for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PipelineKey {
    color: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    msaa: u32,
    custom_lighting: bool,
    storage: bool,
    hidden: bool,
}

/// A layer's wide-edge state: the parameter uniform, shared quad pattern index buffer,
/// `@group(2)` bind groups of its edge buffers and pipelines, all made on first use.
pub(crate) struct WideEdges {
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    params_value: Option<WideEdgeParamsGpu>,
    pattern_indices: wgpu::Buffer,
    pattern_segments: u32,
    interleaved: bool,
    pipelines: Option<(PipelineKey, WideEdgePipelines)>,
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
    pub(crate) fn new(device: &wgpu::Device, interleaved: bool) -> Self {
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
                storage(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            params,
            params_value: None,
            pattern_indices,
            pattern_segments,
            interleaved,
            pipelines: None,
            pages: HashMap::new(),
            direct: HashMap::new(),
        }
    }

    /// Grows the shared quad pattern index buffer to cover at least `segments` per draw,
    /// capped to device limits (larger draws slice across `pattern_segments()`).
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
    }

    /// Shared `u32` quad pattern index buffer (`[0, 1, 2, 0, 2, 3] + 4k`).
    pub(crate) fn index_buffer(&self) -> &wgpu::Buffer {
        &self.pattern_indices
    }

    /// Maximum segments covered by a single `draw_indexed` against [`Self::index_buffer`].
    pub(crate) fn pattern_segments(&self) -> u32 {
        self.pattern_segments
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
            interleaved: u32::from(self.interleaved),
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

    /// Builds the pipelines unless they match `ctx` and the layer's shading already.
    pub(crate) fn ensure_pipelines<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        object_layout: &wgpu::BindGroupLayout,
        globals_layout: &wgpu::BindGroupLayout,
        custom_lighting: bool,
        storage: bool,
        hidden: bool,
    ) {
        let key = PipelineKey {
            color: ctx.color_format,
            depth: ctx.depth_format,
            msaa: ctx.msaa_samples,
            custom_lighting,
            storage,
            hidden,
        };
        if self.pipelines.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let base = format!(
            "{CAMERA_WGSL}\n{}\n{}",
            crate::globals::mesh3d_with_globals(custom_lighting),
            include_str!("shaders/wide_edges.wgsl")
        );
        let module = |label, source: String| {
            ctx.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
        };
        let direct_shader = module(
            "iletki-3d wide edge shader",
            format!("{base}\n{}", include_str!("shaders/wide_edges_direct.wgsl")),
        );
        let direct_layout = ctx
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
        let storage_parts = storage.then(|| {
            let shader = module(
                "iletki-3d wide edge storage shader",
                format!(
                    "{base}\n{}\n{}",
                    crate::storage_batch::storage_wgsl(),
                    include_str!("shaders/wide_edges_storage.wgsl")
                ),
            );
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
            (shader, layout)
        });
        let slot = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<u32>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Uint32],
        })];
        // Visible edges pass where nothing nearer was drawn; hidden edges only behind faces.
        let targets = |select: bool, hidden: bool| {
            let (kind, compare) = if hidden {
                ("hidden", wgpu::CompareFunction::Less)
            } else {
                ("edge", wgpu::CompareFunction::GreaterEqual)
            };
            let build = |shader, layout, vertex: &str, buffers: &[_]| {
                pipeline(
                    ctx,
                    shader,
                    layout,
                    &format!("vs_wide_{kind}_{vertex}"),
                    &format!("fs_wide_{kind}"),
                    buffers,
                    select,
                    compare,
                )
            };
            WideEdgeTargets {
                direct: build(&direct_shader, &direct_layout, "direct", &[]),
                direct_unclipped: build(&direct_shader, &direct_layout, "direct_unclipped", &[]),
                page: storage_parts.as_ref().map(|(shader, layout)| {
                    (
                        build(shader, layout, "page", &[]),
                        build(shader, layout, "repeated", &slot),
                    )
                }),
                page_unclipped: storage_parts.as_ref().map(|(shader, layout)| {
                    (
                        build(shader, layout, "page_unclipped", &[]),
                        build(shader, layout, "repeated_unclipped", &slot),
                    )
                }),
            }
        };
        self.pipelines = Some((
            key,
            WideEdgePipelines {
                plain: targets(false, false),
                select: targets(true, false),
                hidden: hidden.then(|| (targets(false, true), targets(true, true))),
            },
        ));
    }

    pub(crate) fn pipelines(&self) -> Option<&WideEdgePipelines> {
        self.pipelines.as_ref().map(|(_, p)| p)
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
        // No slot buffer: the position buffer stands in for the unused binding.
        let (positions, _, _) = buffers.storage_views();
        let group = self.group(device, buffers, positions);
        self.direct.insert(chunk, group);
    }

    fn group(
        &self,
        device: &wgpu::Device,
        buffers: &VertexBuffers,
        slots: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let (positions, attrs, _) = buffers.storage_views();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d wide edge group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: attrs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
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
) -> wgpu::RenderPipeline {
    let color = Some(wgpu::ColorTargetState {
        format: ctx.color_format,
        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask: wgpu::ColorWrites::ALL,
    });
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
            label: Some("iletki-3d wide edges"),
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
                targets: if select { &with_selection } else { &only_color },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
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
            cache: None,
        })
}
