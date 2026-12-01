//! Wide mesh edges ([`crate::EdgeStyle`]): edge line lists drawn as screen-space quads.
//!
//! Each segment is six vertices pulled from the chunk's own edge vertex buffer, bound read-only
//! at `@group(2)`, so no edge data is copied. Chunks with their own buffers are placed by the
//! `object` uniform; packed pages read each vertex's chunk slot from the page's slot buffer and
//! its storage transform; repeated pages take the slot per instance, as their faces do. Draw
//! ranges and GPU-culled arguments are those of the hardware lines, three times longer.
//!
//! Nothing here is allocated while edges are 1 px wide.

use crate::face_batch::{GeometryPage, VertexBuffers};
use bytemuck::{Pod, Zeroable};
use iletki_wgpu::{CAMERA_WGSL, PrepareCtx, SELECTION_ID_FORMAT, wgpu};
use std::collections::HashMap;
use std::sync::Arc;

/// Vertices drawn per edge vertex: six per two-vertex segment.
pub(crate) const VERTEX_SCALE: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct WideEdgeParamsGpu {
    width_px: f32,
    antialiased: f32,
    interleaved: u32,
    _pad: u32,
}

/// Pipelines for one colour-target layout (plain, or with the selection-ID attachment).
pub(crate) struct WideEdgeTargets {
    pub(crate) direct: wgpu::RenderPipeline,
    pub(crate) direct_unclipped: wgpu::RenderPipeline,
    /// Packed pages and repeated pages (storage transforms only).
    pub(crate) page: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
}

pub(crate) struct WideEdgePipelines {
    pub(crate) plain: WideEdgeTargets,
    pub(crate) select: WideEdgeTargets,
}

/// What the pipelines were built for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PipelineKey {
    color: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    msaa: u32,
    custom_lighting: bool,
    storage: bool,
}

/// A layer's wide-edge state: the parameter uniform, the `@group(2)` bind groups of its edge
/// buffers and the pipelines, all made on first use.
pub(crate) struct WideEdges {
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    params_value: Option<WideEdgeParamsGpu>,
    interleaved: bool,
    pipelines: Option<(PipelineKey, WideEdgePipelines)>,
    /// Bind groups of packed pages, by page address (the page is kept alive with its group).
    pages: HashMap<usize, (Arc<GeometryPage>, wgpu::BindGroup)>,
    /// Bind groups of chunks with their own edge buffers, by chunk index.
    direct: HashMap<usize, wgpu::BindGroup>,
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
        Self {
            layout,
            params,
            params_value: None,
            interleaved,
            pipelines: None,
            pages: HashMap::new(),
            direct: HashMap::new(),
        }
    }

    /// Writes the style's width and coverage mode.
    pub(crate) fn write_params(&mut self, queue: &wgpu::Queue, width_px: f32, antialiased: bool) {
        let value = WideEdgeParamsGpu {
            width_px,
            antialiased: if antialiased { 1.0 } else { 0.0 },
            interleaved: u32::from(self.interleaved),
            _pad: 0,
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
    ) {
        let key = PipelineKey {
            color: ctx.color_format,
            depth: ctx.depth_format,
            msaa: ctx.msaa_samples,
            custom_lighting,
            storage,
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
        let targets = |select: bool| {
            let build = |shader, layout, vertex, fragment, buffers: &[_]| {
                pipeline(ctx, shader, layout, vertex, fragment, buffers, select)
            };
            WideEdgeTargets {
                direct: build(
                    &direct_shader,
                    &direct_layout,
                    "vs_wide_edge_direct",
                    "fs_wide_edge",
                    &[],
                ),
                direct_unclipped: build(
                    &direct_shader,
                    &direct_layout,
                    "vs_wide_edge_direct",
                    "fs_wide_edge_unclipped",
                    &[],
                ),
                page: storage_parts.as_ref().map(|(shader, layout)| {
                    (
                        build(shader, layout, "vs_wide_edge_page", "fs_wide_edge", &[]),
                        build(
                            shader,
                            layout,
                            "vs_wide_edge_repeated",
                            "fs_wide_edge",
                            &slot,
                        ),
                    )
                }),
            }
        };
        self.pipelines = Some((
            key,
            WideEdgePipelines {
                plain: targets(false),
                select: targets(true),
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

fn pipeline<W>(
    ctx: &PrepareCtx<'_, W>,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    vertex: &str,
    fragment: &str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    select: bool,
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
        })
}
