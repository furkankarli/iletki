//! Immutable vertex/index pages and per-viewport draw ranges.

use crate::{Vertex3D, scene::ObjectUniforms};
use bytemuck::{Pod, Zeroable};
use iletki_wgpu::wgpu::{self, util::DeviceExt};
use std::{num::NonZeroU64, ops::Range, sync::Arc};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadeAttributes {
    normal: [f32; 3],
    color: [u8; 4],
}

/// Compact 16-byte edge vertex (position + RGBA8 colour, omitting unused normals).
/// Two vertices form one cache-aligned 32-byte segment read in a single storage fetch.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompactEdgeVertex {
    position: [f32; 3],
    color: [u8; 4],
}

// The matching WGSL uniform array is 4 KiB, within the WebGPU uniform binding limit.
pub(crate) const OBJECTS: usize = 256;
pub(crate) const MAX_VERTICES: usize = 65_536;
// Mega-page vertex/index ceilings for storage-backed indexed pages using u16 indices + base_vertex.
// Still bounded per device by `max_buffer_size / 32` (vertices) and `max_buffer_size / 4` (indices),
// keeping every buffer <= 128 MiB on standard 256 MiB WebGPU limits while cutting page count 4x on
// 100M-triangle scenes.
const MAX_STORAGE_INDEXED_VERTICES: usize = 8_388_608;
const MAX_STORAGE_INDEXED_INDICES: usize = 67_108_864;
// Compact edge pages hold up to 65,536 segments (2 MiB compact vertices + 0.5 MiB slots) so the
// shared quad pattern index buffer (1.5 MiB) covers every page segment via `first_index` with
// `base_vertex = 0` (avoiding DX12 `multi_draw_indexed_indirect_count` dropping `base_vertex` from
// `@builtin(vertex_index)`).
const MAX_EDGE_PAGE_VERTICES: usize = 131_072;
// Bound the extra vertex work in exchange for one fewer draw.
const MAX_SECTION_GAP_VERTICES: u32 = 256;
const UNIFORM_BLOCK_BYTES: usize = 1024 * 1024;
pub(crate) const OBJECT_BYTES: u64 = (OBJECTS * size_of::<ObjectUniforms>()) as u64;
const POSITION: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageKind {
    Unindexed,
    IndexedSmooth,
    IndexedFlat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VertexLayout {
    Interleaved,
    Separate,
    /// [`Self::Separate`] for a direct chunk whose vertices share one colour:
    /// positions, a 12-byte normal stream and one 4-byte colour read with `array_stride` 0.
    /// Only the uniform-colour sibling pipelines use it; pages never do.
    SeparateUniformColor,
    /// Compact 16-byte edge vertex (`[f32; 3]` position + `[u8; 4]` colour, no normal).
    CompactEdge,
}

impl VertexLayout {
    pub(crate) fn for_device(device: &wgpu::Device) -> Self {
        // Packed color draws use three attribute streams and one object-slot stream.
        if device.limits().max_vertex_buffers >= 4 {
            Self::Separate
        } else {
            Self::Interleaved
        }
    }

    pub(crate) fn buffers(self) -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
        use wgpu::{VertexBufferLayout, VertexStepMode::Vertex};
        const INTERLEAVED: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4];
        const SHADE_ATTRS: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![1 => Float32x3, 2 => Unorm8x4];
        const COMPACT_EDGE: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![0 => Float32x3, 2 => Unorm8x4];
        match self {
            Self::Interleaved => vec![Some(VertexBufferLayout {
                array_stride: size_of::<Vertex3D>() as u64,
                step_mode: Vertex,
                attributes: &INTERLEAVED,
            })],
            Self::Separate => vec![
                Some(VertexBufferLayout {
                    array_stride: size_of::<[f32; 3]>() as u64,
                    step_mode: Vertex,
                    attributes: &POSITION,
                }),
                Some(VertexBufferLayout {
                    array_stride: size_of::<ShadeAttributes>() as u64,
                    step_mode: Vertex,
                    attributes: &SHADE_ATTRS,
                }),
            ],
            Self::CompactEdge => vec![Some(VertexBufferLayout {
                array_stride: size_of::<CompactEdgeVertex>() as u64,
                step_mode: Vertex,
                attributes: &COMPACT_EDGE,
            })],
            Self::SeparateUniformColor => {
                const NORMAL: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![1 => Float32x3];
                const COLOR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![2 => Unorm8x4];
                vec![
                    Some(VertexBufferLayout {
                        array_stride: size_of::<[f32; 3]>() as u64,
                        step_mode: Vertex,
                        attributes: &POSITION,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: size_of::<[f32; 3]>() as u64,
                        step_mode: Vertex,
                        attributes: &NORMAL,
                    }),
                    Some(VertexBufferLayout {
                        array_stride: 0,
                        step_mode: Vertex,
                        attributes: &COLOR,
                    }),
                ]
            }
        }
    }

    pub(crate) fn position(self) -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: self.position_stride(),
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &POSITION,
        }
    }

    fn position_stride(self) -> u64 {
        match self {
            Self::Interleaved => size_of::<Vertex3D>() as u64,
            Self::Separate | Self::SeparateUniformColor => size_of::<[f32; 3]>() as u64,
            Self::CompactEdge => size_of::<CompactEdgeVertex>() as u64,
        }
    }
}

pub(crate) enum VertexBuffers {
    Interleaved(wgpu::Buffer),
    Separate([wgpu::Buffer; 2]),
    CompactEdge(wgpu::Buffer),
    /// A single-colour direct chunk (see [`VertexLayout::SeparateUniformColor`]).
    SeparateUniform(Box<UniformColorBuffers>),
}

/// Profiling counters of single-colour chunks since the last [`take_uniform_color_counts`]: draws
/// with a uniform-colour sibling pipeline, draws with the expanded standard stream, and draws
/// skipped because the expanded stream was missing (must stay 0).
/// Kept per thread, like the profiling capture, so that parallel tests do not take each other's.
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
mod uniform_color_counts {
    use std::cell::Cell;
    thread_local! {
        pub(super) static COUNTS: [Cell<usize>; 3] = const { [const { Cell::new(0) }; 3] };
    }
}

#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
fn count_uniform_color(kind: usize) {
    uniform_color_counts::COUNTS.with(|counts| {
        if let Some(c) = counts.get(kind) {
            c.set(c.get().saturating_add(1));
        }
    });
}

#[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
fn count_uniform_color(_kind: usize) {}

/// `[variant, expanded, missing]` draw counts, reset to 0.
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
pub(crate) fn take_uniform_color_counts() -> [usize; 3] {
    uniform_color_counts::COUNTS.with(|counts| counts.each_ref().map(|c| c.replace(0)))
}

#[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
pub(crate) fn take_uniform_color_counts() -> [usize; 3] {
    [0; 3]
}

/// Streams of a direct chunk whose vertices share one colour. `expanded` is the standard
/// [`ShadeAttributes`] stream, rebuilt bit for bit on the GPU only while a pipeline without a
/// uniform-colour variant may draw the chunk.
pub(crate) struct UniformColorBuffers {
    positions: wgpu::Buffer,
    normals: wgpu::Buffer,
    color: wgpu::Buffer,
    pub(crate) vertices: u32,
    expanded: Option<wgpu::Buffer>,
}

/// Whether single-colour chunks may keep one colour on `device`. A zero `array_stride` reads one
/// element on Vulkan, Metal, DX12 and WebGPU, but the GL backend may pass it to
/// `glVertexAttribPointer`, where 0 means tightly packed; the fallback expansion needs compute.
pub(crate) fn uniform_colors_supported(device: &wgpu::Device) -> bool {
    device.adapter_info().backend != wgpu::Backend::Gl
        && device.limits().max_storage_buffers_per_shader_stage >= 3
        && device.limits().max_compute_workgroup_size_x >= 256
        && device.limits().max_compute_invocations_per_workgroup >= 256
}

/// Rebuilds the standard 16-byte shading attributes of [`UniformColorBuffers`] on the GPU
/// (normal words copied, the shared colour word appended: bit-exact).
pub(crate) struct UniformColorExpander {
    pipeline: wgpu::ComputePipeline,
}

const EXPAND_WGSL: &str = "
@group(0) @binding(0) var<storage, read> normals: array<u32>;
@group(0) @binding(1) var<storage, read> color: array<u32>;
@group(0) @binding(2) var<storage, read_write> attrs: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&attrs) / 4u) {
        return;
    }
    attrs[4u * i] = normals[3u * i];
    attrs[4u * i + 1u] = normals[3u * i + 1u];
    attrs[4u * i + 2u] = normals[3u * i + 2u];
    attrs[4u * i + 3u] = color[0];
}
";

impl UniformColorExpander {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d uniform colour expand"),
            source: wgpu::ShaderSource::Wgsl(EXPAND_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("iletki-3d uniform colour expand"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self { pipeline }
    }

    /// Records the expansion of `buffers` into `encoder` (segments within the storage binding
    /// and dispatch limits) and returns the new attribute buffer.
    pub(crate) fn expand(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &UniformColorBuffers,
    ) -> wgpu::Buffer {
        let attr_size = size_of::<ShadeAttributes>() as u64;
        let expanded = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d shade attrs (expanded)"),
            size: u64::from(buffers.vertices).max(1) * attr_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let limits = device.limits();
        // Segments start at multiples of 64 vertices (768 B of normals, 1 KiB of attributes),
        // which keeps every binding offset 256-byte aligned.
        let by_binding = limits.max_storage_buffer_binding_size / attr_size;
        let by_dispatch = u64::from(limits.max_compute_workgroups_per_dimension) * 256;
        let segment = (by_binding.min(by_dispatch) / 64 * 64).max(64);
        let layout = self.pipeline.get_bind_group_layout(0);
        let mut first = 0u64;
        let total = u64::from(buffers.vertices);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-3d uniform colour expand"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        while first < total {
            let count = segment.min(total - first);
            let range = |stride: u64| wgpu::BufferBinding {
                buffer: &buffers.normals,
                offset: first * stride,
                size: NonZeroU64::new(count * stride),
            };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d uniform colour expand"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(range(12)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.color.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &expanded,
                            offset: first * attr_size,
                            size: NonZeroU64::new(count * attr_size),
                        }),
                    },
                ],
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(u32::try_from(count.div_ceil(256)).unwrap_or(u32::MAX), 1, 1);
            first += count;
        }
        drop(pass);
        expanded
    }
}

impl VertexBuffers {
    pub(crate) fn upload(
        device: &wgpu::Device,
        layout: VertexLayout,
        vertices: &[Vertex3D],
    ) -> Self {
        Self::upload_with(device, layout, vertices, wgpu::BufferUsages::empty())
    }

    /// [`Self::upload`] for the faces of a direct chunk; a [`VertexLayout::Separate`]
    /// chunk whose vertices all carry the same colour bytes keeps one colour word.
    pub(crate) fn upload_direct_faces(
        device: &wgpu::Device,
        layout: VertexLayout,
        vertices: &[Vertex3D],
    ) -> Self {
        let uniform = layout == VertexLayout::Separate
            && uniform_colors_supported(device)
            && u32::try_from(vertices.len()).is_ok()
            && vertices
                .first()
                .is_some_and(|first| vertices.iter().all(|v| v.color == first.color));
        let Some(first) = vertices.first().filter(|_| uniform) else {
            return Self::upload(device, layout, vertices);
        };
        let usage = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE;
        let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        let normals: Vec<[f32; 3]> = vertices.iter().map(|v| v.normal).collect();
        let buffer = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        Self::SeparateUniform(Box::new(UniformColorBuffers {
            positions: buffer("iletki-3d positions", bytemuck::cast_slice(&positions)),
            normals: buffer("iletki-3d normals", bytemuck::cast_slice(&normals)),
            color: buffer("iletki-3d uniform colour", &first.color),
            vertices: u32::try_from(vertices.len()).unwrap_or(0),
            expanded: None,
        }))
    }

    /// [`Self::upload`] with `extra` buffer usages (`STORAGE` for edges that may draw wide).
    pub(crate) fn upload_with(
        device: &wgpu::Device,
        layout: VertexLayout,
        vertices: &[Vertex3D],
        extra: wgpu::BufferUsages,
    ) -> Self {
        let buffer = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::VERTEX | extra,
            })
        };
        match layout {
            VertexLayout::Interleaved => Self::Interleaved(buffer(
                "iletki-3d mesh vertices",
                bytemuck::cast_slice(vertices),
            )),
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => {
                let mut positions = Vec::with_capacity(vertices.len());
                let mut attrs = Vec::with_capacity(vertices.len());
                for vertex in vertices {
                    positions.push(vertex.position);
                    attrs.push(ShadeAttributes {
                        normal: vertex.normal,
                        color: vertex.color,
                    });
                }
                Self::upload_separate_slices(device, &positions, &attrs, extra)
            }
            VertexLayout::CompactEdge => {
                let mut compact = Vec::with_capacity(vertices.len());
                for vertex in vertices {
                    compact.push(CompactEdgeVertex {
                        position: vertex.position,
                        color: vertex.color,
                    });
                }
                Self::CompactEdge(buffer(
                    "iletki-3d compact edges",
                    bytemuck::cast_slice(&compact),
                ))
            }
        }
    }

    /// Uploads pre-split separate position and shading attribute streams directly without an extra
    /// de-interleave allocation.
    fn upload_separate_slices(
        device: &wgpu::Device,
        positions: &[[f32; 3]],
        attrs: &[ShadeAttributes],
        extra: wgpu::BufferUsages,
    ) -> Self {
        let usage = wgpu::BufferUsages::VERTEX | extra;
        Self::Separate([
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d positions"),
                contents: bytemuck::cast_slice(positions),
                usage,
            }),
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d shade attrs"),
                contents: bytemuck::cast_slice(attrs),
                usage,
            }),
        ])
    }

    /// The primary vertex storage buffer (16 B/vert for [`Self::CompactEdge`]).
    pub(crate) fn storage_edge_buffer(&self) -> &wgpu::Buffer {
        match self {
            Self::CompactEdge(buffer) | Self::Interleaved(buffer) => buffer,
            Self::Separate([positions, _]) => positions,
            Self::SeparateUniform(b) => &b.positions,
        }
    }

    fn bind_position(&self, pass: &mut wgpu::RenderPass<'_>, vertices: Option<&Range<u32>>) {
        let (buffer, layout) = match self {
            Self::Interleaved(buffer) => (buffer, VertexLayout::Interleaved),
            Self::Separate(buffers) => {
                let [positions, _] = buffers;
                (positions, VertexLayout::Separate)
            }
            Self::CompactEdge(buffer) => (buffer, VertexLayout::CompactEdge),
            Self::SeparateUniform(b) => (&b.positions, VertexLayout::Separate),
        };
        bind_vertices(pass, 0, buffer, layout.position_stride(), vertices);
    }

    /// Binds the uniform-colour streams for the sibling pipelines
    /// ([`VertexLayout::SeparateUniformColor`]); `false` for other buffers.
    fn bind_uniform_color(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        let Self::SeparateUniform(b) = self else {
            return false;
        };
        pass.set_vertex_buffer(0, b.positions.slice(..));
        pass.set_vertex_buffer(1, b.normals.slice(..));
        pass.set_vertex_buffer(2, b.color.slice(..));
        count_uniform_color(0);
        true
    }

    /// Binds the standard streams; `false` when a uniform-colour chunk has no expanded attribute
    /// stream (the draw must be skipped).
    fn bind_checked(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if let Self::SeparateUniform(b) = self {
            let Some(expanded) = &b.expanded else {
                count_uniform_color(2);
                return false;
            };
            count_uniform_color(1);
            pass.set_vertex_buffer(0, b.positions.slice(..));
            pass.set_vertex_buffer(1, expanded.slice(..));
            return true;
        }
        self.bind(pass, None);
        true
    }

    /// Binds mesh attributes and returns the next available binding.
    fn bind(&self, pass: &mut wgpu::RenderPass<'_>, vertices: Option<&Range<u32>>) -> u32 {
        self.bind_position(pass, vertices);
        match self {
            Self::Interleaved(_) | Self::CompactEdge(_) => 1,
            Self::Separate(buffers) => {
                let [_, attrs] = buffers;
                bind_vertices(
                    pass,
                    1,
                    attrs,
                    size_of::<ShadeAttributes>() as u64,
                    vertices,
                );
                2
            }
            Self::SeparateUniform(b) => {
                if let Some(expanded) = &b.expanded {
                    let stride = size_of::<ShadeAttributes>() as u64;
                    bind_vertices(pass, 1, expanded, stride, vertices);
                }
                2
            }
        }
    }

    /// Binds mesh attributes into a [`wgpu::RenderBundleEncoder`] and returns the next available
    /// vertex buffer slot.
    fn bind_bundle<'a>(&'a self, enc: &mut wgpu::RenderBundleEncoder<'a>) -> u32 {
        match self {
            Self::Interleaved(buffer) | Self::CompactEdge(buffer) => {
                enc.set_vertex_buffer(0, buffer.slice(..));
                1
            }
            Self::Separate(buffers) => {
                let [positions, attrs] = buffers;
                enc.set_vertex_buffer(0, positions.slice(..));
                enc.set_vertex_buffer(1, attrs.slice(..));
                2
            }
            Self::SeparateUniform(b) => {
                enc.set_vertex_buffer(0, b.positions.slice(..));
                if let Some(expanded) = &b.expanded {
                    enc.set_vertex_buffer(1, expanded.slice(..));
                }
                2
            }
        }
    }
}

fn bind_vertices(
    pass: &mut wgpu::RenderPass<'_>,
    slot: u32,
    buffer: &wgpu::Buffer,
    stride: u64,
    vertices: Option<&Range<u32>>,
) {
    let slice = match vertices {
        Some(range) => buffer.slice(u64::from(range.start) * stride..u64::from(range.end) * stride),
        None => buffer.slice(..),
    };
    pass.set_vertex_buffer(slot, slice);
}

pub(crate) struct GeometryPage {
    vertices: VertexBuffers,
    indices: Option<wgpu::Buffer>,
    index_format: wgpu::IndexFormat,
    slots: wgpu::Buffer,
    picks: Option<wgpu::Buffer>,
    /// Optional 12-byte `[chunk_index, pick_lo, pick_hi]` instance buffer for single-chunk paged
    /// meshes whose vertices all share one pick ID.
    single_chunk_pick: Option<wgpu::Buffer>,
    kind: PageKind,
    repeated_elements: u32,
    repeated_chunk_ids: Option<wgpu::Buffer>,
    is_prototype: bool,
    /// `true` for mega-pages owned exclusively by one large chunk (`slots` holds 4 bytes:
    /// `[chunk_index]` with `VertexStepMode::Instance`).
    single_chunk: bool,
}

impl GeometryPage {
    /// Uploads a single deduplicated prototype mesh into its own instanced [`GeometryPage`]
    /// (`1×` vertices/indices/picks in VRAM regardless of instance count).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_prototype(
        device: &wgpu::Device,
        layout: VertexLayout,
        kind: PageKind,
        vertices: &[Vertex3D],
        indices: Option<&[u32]>,
        picks: Option<&[[u32; 2]]>,
        extra_usage: wgpu::BufferUsages,
    ) -> Option<Arc<Self>> {
        if vertices.is_empty() {
            return None;
        }
        let (indices_buf, index_format, repeated_elements) = match indices {
            Some(idx) if !idx.is_empty() => {
                let count = u32::try_from(idx.len()).ok()?;
                if vertices.len() <= usize::from(u16::MAX) + 1 {
                    let mut u16_idx: Vec<u16> = idx.iter().map(|&i| i as u16).collect();
                    if !u16_idx.len().is_multiple_of(2) {
                        u16_idx.push(0);
                    }
                    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("iletki-3d prototype indices u16"),
                        contents: bytemuck::cast_slice(&u16_idx),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    (Some(buf), wgpu::IndexFormat::Uint16, count)
                } else {
                    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("iletki-3d prototype indices u32"),
                        contents: bytemuck::cast_slice(idx),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    (Some(buf), wgpu::IndexFormat::Uint32, count)
                }
            }
            Some(_) => return None,
            None => {
                let count = u32::try_from(vertices.len()).ok()?;
                (None, wgpu::IndexFormat::Uint16, count)
            }
        };
        let vertex_buffers = VertexBuffers::upload_with(device, layout, vertices, extra_usage);
        // Minimal zeroed slot buffer satisfies non-instanced fallback bindings if needed.
        let slot_zeros = vec![0u32; vertices.len().max(1)];
        let slots = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d prototype slots"),
            contents: bytemuck::cast_slice(&slot_zeros),
            usage: wgpu::BufferUsages::VERTEX | extra_usage,
        });
        let picks_buf = picks.filter(|p| p.len() == vertices.len()).map(|ids| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d prototype pick IDs"),
                contents: bytemuck::cast_slice(ids),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        Some(Arc::new(Self {
            vertices: vertex_buffers,
            indices: indices_buf,
            index_format,
            slots,
            picks: picks_buf,
            single_chunk_pick: None,
            kind,
            repeated_elements,
            repeated_chunk_ids: None,
            is_prototype: true,
            single_chunk: false,
        }))
    }

    pub(crate) fn kind(&self) -> PageKind {
        self.kind
    }

    pub(crate) fn indices(&self) -> Option<&wgpu::Buffer> {
        self.indices.as_ref()
    }

    pub(crate) fn index_format(&self) -> wgpu::IndexFormat {
        self.index_format
    }

    pub(crate) fn slots(&self) -> &wgpu::Buffer {
        &self.slots
    }

    pub(crate) fn vertex_buffers(&self) -> &VertexBuffers {
        &self.vertices
    }

    pub(crate) fn picks(&self) -> Option<&wgpu::Buffer> {
        self.picks.as_ref()
    }

    pub(crate) fn single_chunk_pick(&self) -> Option<&wgpu::Buffer> {
        self.single_chunk_pick.as_ref()
    }

    pub(crate) fn is_single_chunk(&self) -> bool {
        self.single_chunk
    }

    pub(crate) fn is_uniform_color(&self) -> bool {
        matches!(self.vertices, VertexBuffers::SeparateUniform(_))
    }

    pub(crate) fn uniform_color_buffers(&self) -> Option<&UniformColorBuffers> {
        match &self.vertices {
            VertexBuffers::SeparateUniform(b) => Some(b),
            _ => None,
        }
    }

    pub(crate) fn bind_vertices_uniform_color(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        self.vertices.bind_uniform_color(pass)
    }

    pub(crate) fn bind_vertices_with_expanded(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        expanded: Option<&std::collections::HashMap<usize, wgpu::Buffer>>,
    ) -> Option<u32> {
        if let VertexBuffers::SeparateUniform(b) = &self.vertices {
            let key = std::ptr::from_ref(self) as usize;
            let buf = expanded.and_then(|m| m.get(&key)).or(b.expanded.as_ref());
            let Some(exp_buf) = buf else {
                count_uniform_color(2);
                return None;
            };
            count_uniform_color(1);
            pass.set_vertex_buffer(0, b.positions.slice(..));
            pass.set_vertex_buffer(1, exp_buf.slice(..));
            return Some(2);
        }
        Some(self.vertices.bind(pass, None))
    }

    pub(crate) fn repeated_elements(&self) -> u32 {
        self.repeated_elements
    }

    pub(crate) fn repeated_chunk_ids(&self) -> Option<&wgpu::Buffer> {
        self.repeated_chunk_ids.as_ref()
    }

    pub(crate) fn is_prototype(&self) -> bool {
        self.is_prototype
    }

    /// Returns whether this page draws hardware-instanced via per-instance chunk slots (either
    /// an auto-detected repeated page or an explicit [`crate::PrototypeId`] prototype page).
    pub(crate) fn is_repeated_instanced(&self) -> bool {
        self.repeated_elements != 0 && (self.repeated_chunk_ids.is_some() || self.is_prototype)
    }

    pub(crate) fn bind_vertices(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        self.vertices.bind(pass, None)
    }

    pub(crate) fn bind_vertices_bundle<'a>(
        &'a self,
        enc: &mut wgpu::RenderBundleEncoder<'a>,
    ) -> u32 {
        self.vertices.bind_bundle(enc)
    }

    pub(crate) fn bind_position(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.vertices.bind_position(pass, None);
    }
}

/// One contiguous slice of a large chunk stored inside an immutable single-chunk [`GeometryPage`].
pub(crate) struct GeometryPageSlice {
    pub(crate) page: Arc<GeometryPage>,
    /// Vertex range for unindexed slices; index range for indexed slices.
    pub(crate) elements: Range<u32>,
    /// Base vertex offset added to `u16` indices in indexed mega-pages (`0` for unindexed).
    pub(crate) base_vertex: i32,
    /// Tight local AABB covering every triangle in this slice.
    pub(crate) local_bounds: iletki_core::Bounds3,
    /// Cluster bounds and normal cones (offsets relative to `elements.start`).
    pub(crate) clusters: Box<[crate::cluster::ClusterInfo]>,
}

/// Multi-slice spatial mega-page geometry owned by a single large `Chunk3DId`.
pub(crate) struct PagedGeometry {
    pub(crate) pages: Box<[Arc<GeometryPage>]>,
    pub(crate) slices: Box<[GeometryPageSlice]>,
    pub(crate) flat: bool,
    pub(crate) uniform_color: bool,
    pub(crate) uniform_pick: Option<[u32; 2]>,
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    pub(crate) cluster_count: usize,
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    pub(crate) stored_vertices: usize,
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    pub(crate) stored_indices: usize,
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    pub(crate) metadata_bytes: usize,
}

pub(crate) enum VertexRange {
    // Keep buffer handles out of the chunk table that visibility scans every frame.
    Direct(Box<VertexBuffers>),
    DirectIndexed {
        vertices: Box<VertexBuffers>,
        indices: Box<wgpu::Buffer>,
        index_format: wgpu::IndexFormat,
        index_count: u32,
        flat: bool,
    },
    /// Clip-exempt or direct-fallback reference to a shared prototype page (`is_direct() == true`).
    DirectPage(Arc<GeometryPage>),
    Packed {
        page: Arc<GeometryPage>,
        /// Vertex range for unindexed pages; index range for indexed pages.
        elements: Range<u32>,
        /// Base vertex offset for indexed mega-pages (`0` for unindexed, direct-65k, and repeated pages).
        base_vertex: i32,
        slot: usize,
    },
    /// Large single-chunk geometry split into spatial mega-page slices with per-cluster culling.
    Paged(Box<PagedGeometry>),
}

impl VertexRange {
    pub(crate) fn is_flat(&self) -> bool {
        match self {
            Self::Direct(_) => false,
            Self::DirectIndexed { flat, .. } => *flat,
            Self::DirectPage(page) | Self::Packed { page, .. } => {
                page.kind == PageKind::IndexedFlat
            }
            Self::Paged(paged) => paged.flat,
        }
    }

    pub(crate) fn is_direct(&self) -> bool {
        matches!(
            self,
            Self::Direct(_) | Self::DirectIndexed { .. } | Self::DirectPage(_)
        )
    }

    pub(crate) fn repeats(&self) -> bool {
        matches!(self, Self::Packed { page, .. } if page.repeated_elements != 0)
    }

    pub(crate) fn is_prototype(&self) -> bool {
        matches!(self, Self::Packed { page, .. } if page.is_prototype)
    }

    pub(crate) fn packed_subrange(&self, range: Range<u32>) -> Option<Self> {
        let Self::Packed {
            page,
            elements,
            base_vertex,
            slot,
        } = self
        else {
            return None;
        };
        if range.start >= range.end || range.end > elements.end - elements.start {
            return None;
        }
        Some(Self::Packed {
            page: page.clone(),
            elements: elements.start + range.start..elements.start + range.end,
            base_vertex: *base_vertex,
            slot: *slot,
        })
    }

    /// The direct buffers when they keep a single colour.
    fn uniform_color_buffers(&self) -> Option<&UniformColorBuffers> {
        match self {
            Self::Direct(buffers)
            | Self::DirectIndexed {
                vertices: buffers, ..
            } => match &**buffers {
                VertexBuffers::SeparateUniform(b) => Some(b),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn is_uniform_color(&self) -> bool {
        match self {
            Self::Paged(paged) => paged.uniform_color,
            _ => self.uniform_color_buffers().is_some(),
        }
    }

    /// GPU bytes the uniform-colour streams save against [`VertexLayout::Separate`]
    /// (`0` while the expanded stream exists).
    pub(crate) fn uniform_color_saved_bytes(&self) -> u64 {
        match self {
            Self::Paged(paged) => paged
                .pages
                .iter()
                .filter_map(|p| p.uniform_color_buffers())
                .map(|b| u64::from(b.vertices) * 4)
                .sum(),
            _ => self.uniform_color_buffers().map_or(0, |b| {
                if b.expanded.is_some() {
                    0
                } else {
                    u64::from(b.vertices) * 4
                }
            }),
        }
    }

    fn uniform_color_buffers_mut(&mut self) -> Option<&mut UniformColorBuffers> {
        let (Self::Direct(buffers)
        | Self::DirectIndexed {
            vertices: buffers, ..
        }) = self
        else {
            return None;
        };
        match &mut **buffers {
            VertexBuffers::SeparateUniform(b) => Some(b),
            _ => None,
        }
    }

    /// Drops the expanded standard stream of a uniform-colour chunk.
    pub(crate) fn drop_expanded(&mut self) {
        if let Some(b) = self.uniform_color_buffers_mut() {
            b.expanded = None;
        }
    }

    /// Records the standard attribute stream of a uniform-colour chunk when it is
    /// missing; `true` when recorded.
    pub(crate) fn ensure_expanded(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        expander: &UniformColorExpander,
    ) -> bool {
        let Some(b) = self.uniform_color_buffers_mut() else {
            return false;
        };
        if b.expanded.is_some() {
            return false;
        }
        b.expanded = Some(expander.expand(device, encoder, b));
        true
    }

    /// Draws a uniform-colour direct chunk with a sibling pipeline
    /// ([`VertexLayout::SeparateUniformColor`]); `false` (nothing drawn) for other ranges.
    pub(crate) fn draw_direct_instance_uniform_color(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        count: u32,
        instance: u32,
    ) -> bool {
        let instances = instance..instance.saturating_add(1);
        match self {
            Self::Direct(buffers) if buffers.bind_uniform_color(pass) => {
                pass.draw(0..count, instances);
                true
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } if vertices.bind_uniform_color(pass) => {
                pass.set_index_buffer(indices.slice(..), *index_format);
                pass.draw_indexed(0..*index_count, 0, instances);
                true
            }
            _ => false,
        }
    }

    pub(crate) fn draw_direct(&self, pass: &mut wgpu::RenderPass<'_>, count: u32) {
        self.draw_direct_instance(pass, count, 0);
    }

    pub(crate) fn draw_direct_instance(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        count: u32,
        instance: u32,
    ) {
        let instances = instance..instance.saturating_add(1);
        match self {
            Self::Direct(buffers) => {
                if buffers.bind_checked(pass) {
                    pass.draw(0..count, instances);
                }
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } => {
                if vertices.bind_checked(pass) {
                    pass.set_index_buffer(indices.slice(..), *index_format);
                    pass.draw_indexed(0..*index_count, 0, instances);
                }
            }
            Self::DirectPage(page) => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind(pass, None);
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(0..page.repeated_elements, 0, instances);
                } else {
                    page.vertices.bind(pass, None);
                    pass.draw(0..page.repeated_elements, instances);
                }
            }
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind(pass, None);
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(elements.clone(), *base_vertex, instances);
                } else {
                    page.vertices.bind(pass, Some(elements));
                    pass.draw(0..count, instances);
                }
            }
            Self::Paged(paged) => {
                for slice in &paged.slices {
                    if let Some(indices) = &slice.page.indices {
                        slice.page.vertices.bind(pass, None);
                        pass.set_index_buffer(indices.slice(..), slice.page.index_format);
                        pass.draw_indexed(
                            slice.elements.clone(),
                            slice.base_vertex,
                            instances.clone(),
                        );
                    } else {
                        slice.page.vertices.bind(pass, Some(&slice.elements));
                        pass.draw(
                            0..slice.elements.end.saturating_sub(slice.elements.start),
                            instances.clone(),
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn draw_direct_position(&self, pass: &mut wgpu::RenderPass<'_>, count: u32) {
        match self {
            Self::Direct(buffers) => {
                buffers.bind_position(pass, None);
                pass.draw(0..count, 0..1);
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } => {
                vertices.bind_position(pass, None);
                pass.set_index_buffer(indices.slice(..), *index_format);
                pass.draw_indexed(0..*index_count, 0, 0..1);
            }
            Self::DirectPage(page) => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind_position(pass, None);
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(0..page.repeated_elements, 0, 0..1);
                } else {
                    page.vertices.bind_position(pass, None);
                    pass.draw(0..page.repeated_elements, 0..1);
                }
            }
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind_position(pass, None);
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(elements.clone(), *base_vertex, 0..1);
                } else {
                    page.vertices.bind_position(pass, Some(elements));
                    pass.draw(0..count, 0..1);
                }
            }
            Self::Paged(paged) => {
                for slice in &paged.slices {
                    if let Some(indices) = &slice.page.indices {
                        slice.page.vertices.bind_position(pass, None);
                        pass.set_index_buffer(indices.slice(..), slice.page.index_format);
                        pass.draw_indexed(slice.elements.clone(), slice.base_vertex, 0..1);
                    } else {
                        slice
                            .page
                            .vertices
                            .bind_position(pass, Some(&slice.elements));
                        pass.draw(
                            0..slice.elements.end.saturating_sub(slice.elements.start),
                            0..1,
                        );
                    }
                }
            }
        }
    }

    /// Draws a direct chunk for picking from positions only (its single pick id
    /// is in the object uniforms). Other ranges keep their pick streams and draw nothing here.
    pub(crate) fn draw_direct_pick_object(&self, pass: &mut wgpu::RenderPass<'_>, count: u32) {
        match self {
            Self::Direct(buffers) => {
                buffers.bind_position(pass, None);
                pass.draw(0..count, 0..1);
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } => {
                vertices.bind_position(pass, None);
                pass.set_index_buffer(indices.slice(..), *index_format);
                pass.draw_indexed(0..*index_count, 0, 0..1);
            }
            Self::DirectPage(_) | Self::Packed { .. } => {}
            Self::Paged(paged) => {
                for slice in &paged.slices {
                    if let Some(indices) = &slice.page.indices {
                        slice.page.vertices.bind_position(pass, None);
                        pass.set_index_buffer(indices.slice(..), slice.page.index_format);
                        pass.draw_indexed(slice.elements.clone(), slice.base_vertex, 0..1);
                    } else {
                        slice
                            .page
                            .vertices
                            .bind_position(pass, Some(&slice.elements));
                        pass.draw(
                            0..slice.elements.end.saturating_sub(slice.elements.start),
                            0..1,
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn draw_direct_pick(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        direct_picks: Option<&wgpu::Buffer>,
        count: u32,
    ) {
        match self {
            Self::Direct(buffers) => {
                let Some(picks) = direct_picks else {
                    return;
                };
                buffers.bind_position(pass, None);
                pass.set_vertex_buffer(1, picks.slice(..));
                pass.draw(0..count, 0..1);
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } => {
                let Some(picks) = direct_picks else {
                    return;
                };
                vertices.bind_position(pass, None);
                pass.set_vertex_buffer(1, picks.slice(..));
                pass.set_index_buffer(indices.slice(..), *index_format);
                pass.draw_indexed(0..*index_count, 0, 0..1);
            }
            Self::DirectPage(page) => {
                let Some(picks) = direct_picks.or(page.picks.as_ref()) else {
                    return;
                };
                page.vertices.bind_position(pass, None);
                pass.set_vertex_buffer(1, picks.slice(..));
                if let Some(indices) = &page.indices {
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(0..page.repeated_elements, 0, 0..1);
                } else {
                    pass.draw(0..page.repeated_elements, 0..1);
                }
            }
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                let Some(picks) = direct_picks.or(page.picks.as_ref()) else {
                    return;
                };
                if let Some(indices) = &page.indices {
                    page.vertices.bind_position(pass, None);
                    pass.set_vertex_buffer(1, picks.slice(..));
                    pass.set_index_buffer(indices.slice(..), page.index_format);
                    pass.draw_indexed(elements.clone(), *base_vertex, 0..1);
                } else {
                    let stride = size_of::<[u32; 2]>() as u64;
                    page.vertices.bind_position(pass, Some(elements));
                    pass.set_vertex_buffer(
                        1,
                        picks.slice(
                            (u64::from(elements.start) * stride)
                                ..(u64::from(elements.end) * stride),
                        ),
                    );
                    pass.draw(0..count, 0..1);
                }
            }
            Self::Paged(paged) => {
                for slice in &paged.slices {
                    let Some(picks) = direct_picks.or(slice.page.picks.as_ref()) else {
                        continue;
                    };
                    if let Some(indices) = &slice.page.indices {
                        slice.page.vertices.bind_position(pass, None);
                        pass.set_vertex_buffer(1, picks.slice(..));
                        pass.set_index_buffer(indices.slice(..), slice.page.index_format);
                        pass.draw_indexed(slice.elements.clone(), slice.base_vertex, 0..1);
                    } else {
                        let stride = size_of::<[u32; 2]>() as u64;
                        slice
                            .page
                            .vertices
                            .bind_position(pass, Some(&slice.elements));
                        pass.set_vertex_buffer(
                            1,
                            picks.slice(
                                (u64::from(slice.elements.start) * stride)
                                    ..(u64::from(slice.elements.end) * stride),
                            ),
                        );
                        pass.draw(
                            0..slice.elements.end.saturating_sub(slice.elements.start),
                            0..1,
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn upload_index_buffer_u32(device: &wgpu::Device, indices: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("iletki-3d direct indices"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    })
}

pub(crate) struct PageBuilder {
    vertices: Vec<Vertex3D>,
    positions: Vec<[f32; 3]>,
    attrs: Vec<ShadeAttributes>,
    compact_edges: Vec<CompactEdgeVertex>,
    indices: Vec<u16>,
    slots: Vec<u32>,
    picks: Vec<[u32; 2]>,
    // (chunk_index, element_range, vertex_range, base_vertex)
    objects: Vec<(usize, Range<u32>, Range<u32>, i32)>,
    current_base_vertex: u32,
    all_identical: bool,
    max_page_vertices: usize,
    max_page_indices: usize,
    kind: PageKind,
    repeatable: bool,
    global_slots: bool,
    layout: VertexLayout,
    /// Extra usages of the page's vertex and slot buffers (`STORAGE` for wide edges).
    extra_usage: wgpu::BufferUsages,
}

impl Default for PageBuilder {
    fn default() -> Self {
        Self::new(VertexLayout::Separate, PageKind::Unindexed, false, false, 0)
    }
}

/// Buffer size that bounds the face pages on `device`.
///
/// The virtual GPU of macOS guests ("Apple Paravirtual device") draws nothing when `base_vertex` is
/// 65,536 or more, whatever the index format. Pages of at most [`MAX_VERTICES`] vertices keep it at
/// zero there.
pub(crate) fn face_page_buffer_size(device: &wgpu::Device) -> u64 {
    let info = device.adapter_info();
    let size = device.limits().max_buffer_size;
    if info.backend == wgpu::Backend::Metal && info.name.contains("Paravirtual") {
        size.min(MAX_VERTICES as u64 * 32)
    } else {
        size
    }
}

impl PageBuilder {
    fn compute_limits(
        layout: VertexLayout,
        kind: PageKind,
        global_slots: bool,
        max_buffer_size: u64,
    ) -> (usize, usize) {
        if global_slots {
            // Separate layout max buffer is ShadeAttributes (16 B/vert); interleaved is 28 B/vert.
            let vert_budget = usize::try_from(max_buffer_size / 32).unwrap_or(MAX_VERTICES);
            let max_verts = if layout == VertexLayout::CompactEdge {
                // Keep packed edge pages within the shared pattern index buffer (24 B/segment).
                let pattern_vert_budget = usize::try_from((max_buffer_size / 24).saturating_mul(2))
                    .unwrap_or(MAX_EDGE_PAGE_VERTICES);
                vert_budget
                    .min(pattern_vert_budget)
                    .clamp(MAX_VERTICES, MAX_EDGE_PAGE_VERTICES)
            } else {
                vert_budget.clamp(MAX_VERTICES, MAX_STORAGE_INDEXED_VERTICES)
            };
            let max_indices = if kind != PageKind::Unindexed {
                let idx_budget = usize::try_from(max_buffer_size / 4).unwrap_or(MAX_VERTICES * 6);
                idx_budget.clamp(MAX_VERTICES * 6, MAX_STORAGE_INDEXED_INDICES)
            } else {
                usize::MAX
            };
            (max_verts, max_indices)
        } else {
            (MAX_VERTICES, usize::MAX)
        }
    }

    pub(crate) fn new(
        layout: VertexLayout,
        kind: PageKind,
        repeatable: bool,
        global_slots: bool,
        max_buffer_size: u64,
    ) -> Self {
        let (max_page_vertices, max_page_indices) =
            Self::compute_limits(layout, kind, global_slots, max_buffer_size);
        Self {
            vertices: Vec::new(),
            positions: Vec::new(),
            attrs: Vec::new(),
            compact_edges: Vec::new(),
            indices: Vec::new(),
            slots: Vec::new(),
            picks: Vec::new(),
            objects: Vec::new(),
            current_base_vertex: 0,
            all_identical: false,
            max_page_vertices,
            max_page_indices,
            kind,
            repeatable,
            global_slots,
            layout,
            extra_usage: wgpu::BufferUsages::empty(),
        }
    }

    /// Reconfigures this builder for a new upload batch while keeping its allocated scratch buffers.
    pub(crate) fn reset(
        &mut self,
        layout: VertexLayout,
        kind: PageKind,
        repeatable: bool,
        global_slots: bool,
        max_buffer_size: u64,
        extra_usage: wgpu::BufferUsages,
    ) {
        let (max_page_vertices, max_page_indices) =
            Self::compute_limits(layout, kind, global_slots, max_buffer_size);
        self.vertices.clear();
        self.positions.clear();
        self.attrs.clear();
        self.compact_edges.clear();
        self.indices.clear();
        self.slots.clear();
        self.picks.clear();
        self.objects.clear();
        self.current_base_vertex = 0;
        self.all_identical = false;
        self.max_page_vertices = max_page_vertices;
        self.max_page_indices = max_page_indices;
        self.kind = kind;
        self.repeatable = repeatable;
        self.global_slots = global_slots;
        self.layout = layout;
        self.extra_usage = extra_usage;
    }

    /// Releases scratch heap capacity once streaming finishes so idle memory stays minimal.
    pub(crate) fn release_scratch(&mut self) {
        self.vertices = Vec::new();
        self.positions = Vec::new();
        self.attrs = Vec::new();
        self.compact_edges = Vec::new();
        self.indices = Vec::new();
        self.slots = Vec::new();
        self.picks = Vec::new();
        self.objects = Vec::new();
    }

    #[inline]
    fn vertex_len(&self) -> usize {
        match self.layout {
            VertexLayout::Interleaved => self.vertices.len(),
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => self.positions.len(),
            VertexLayout::CompactEdge => self.compact_edges.len(),
        }
    }

    #[inline]
    fn extend_vertices(&mut self, vertices: &[Vertex3D]) {
        match self.layout {
            VertexLayout::Interleaved => self.vertices.extend_from_slice(vertices),
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => {
                self.positions.extend(vertices.iter().map(|v| v.position));
                self.attrs.extend(vertices.iter().map(|v| ShadeAttributes {
                    normal: v.normal,
                    color: v.color,
                }));
            }
            VertexLayout::CompactEdge => {
                self.compact_edges
                    .extend(vertices.iter().map(|v| CompactEdgeVertex {
                        position: v.position,
                        color: v.color,
                    }));
            }
        }
    }

    pub(crate) fn supports(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        limits.max_uniform_buffer_binding_size >= OBJECT_BYTES
            && limits.max_buffer_size >= (MAX_VERTICES * size_of::<Vertex3D>()) as u64
    }

    pub(crate) fn can_pack(vertices: &[Vertex3D], primitive_vertices: usize) -> bool {
        !vertices.is_empty()
            && vertices.len() <= MAX_VERTICES
            && vertices.len().is_multiple_of(primitive_vertices)
    }

    fn vertex_slice_matches(&self, proto_end: usize, range: Range<u32>) -> bool {
        let s = range.start as usize;
        let e = range.end as usize;
        match self.layout {
            VertexLayout::Interleaved => {
                let proto = self.vertices.get(..proto_end).unwrap_or_default();
                let proto_bytes = bytemuck::cast_slice::<_, u8>(proto);
                self.vertices
                    .get(s..e)
                    .is_some_and(|v| bytemuck::cast_slice::<_, u8>(v) == proto_bytes)
            }
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => {
                let proto_p = self.positions.get(..proto_end).unwrap_or_default();
                let proto_a = self.attrs.get(..proto_end).unwrap_or_default();
                let p_bytes = bytemuck::cast_slice::<_, u8>(proto_p);
                let a_bytes = bytemuck::cast_slice::<_, u8>(proto_a);
                self.positions
                    .get(s..e)
                    .is_some_and(|p| bytemuck::cast_slice::<_, u8>(p) == p_bytes)
                    && self
                        .attrs
                        .get(s..e)
                        .is_some_and(|a| bytemuck::cast_slice::<_, u8>(a) == a_bytes)
            }
            VertexLayout::CompactEdge => {
                let proto = self.compact_edges.get(..proto_end).unwrap_or_default();
                let proto_bytes = bytemuck::cast_slice::<_, u8>(proto);
                self.compact_edges
                    .get(s..e)
                    .is_some_and(|v| bytemuck::cast_slice::<_, u8>(v) == proto_bytes)
            }
        }
    }

    fn repeated_elements(&self) -> u32 {
        let Some((_, first_elem, _, _)) = self.objects.first() else {
            return 0;
        };
        if self.all_identical && self.current_base_vertex == 0 && self.objects.len() >= 8 {
            first_elem.end
        } else {
            0
        }
    }

    pub(crate) fn push(
        &mut self,
        chunk: usize,
        vertices: &[Vertex3D],
        picks: Option<&[[u32; 2]]>,
        device: &wgpu::Device,
        uploaded: &mut Vec<(usize, VertexRange)>,
    ) {
        let max_objects = if self.global_slots {
            usize::MAX
        } else {
            OBJECTS
        };
        let keep_repeatable_64k = self.all_identical
            && self.current_base_vertex == 0
            && self.vertex_len() + vertices.len() > MAX_VERTICES;
        if self.objects.len() == max_objects
            || keep_repeatable_64k
            || self.vertex_len() + vertices.len() > self.max_page_vertices
        {
            self.flush(device, uploaded);
        }
        let start = self.vertex_len() as u32;
        if let Some(picks) = picks {
            self.picks.resize(start as usize, [0, 0]);
            self.picks.extend_from_slice(picks);
        } else if !self.picks.is_empty() {
            self.picks.resize(start as usize + vertices.len(), [0, 0]);
        }
        self.extend_vertices(vertices);
        let slot_id = if self.global_slots {
            chunk as u32
        } else {
            self.objects.len() as u32
        };
        self.slots.resize(self.vertex_len(), slot_id);
        let range = start..self.vertex_len() as u32;
        if self.objects.is_empty() {
            self.all_identical = self.repeatable && (1..=64).contains(&range.end);
        } else if self.all_identical {
            let proto_end = self
                .objects
                .first()
                .map_or(0, |(_, _, first_vert, _)| first_vert.end as usize);
            self.all_identical = self.vertex_slice_matches(proto_end, range.clone());
        }
        self.objects.push((chunk, range.clone(), range, 0));
    }

    pub(crate) fn push_indexed(
        &mut self,
        chunk: usize,
        vertices: &[Vertex3D],
        indices: &[u32],
        picks: Option<&[[u32; 2]]>,
        device: &wgpu::Device,
        uploaded: &mut Vec<(usize, VertexRange)>,
    ) {
        let max_objects = if self.global_slots {
            usize::MAX
        } else {
            OBJECTS
        };
        // Keep genuinely repeatable pages under 65,536 vertices so identical CAD parts still
        // collapse into single-prototype repeated pages without mega-page base_vertex splits.
        let keep_repeatable_64k = self.all_identical
            && self.current_base_vertex == 0
            && self.vertex_len() + vertices.len() > MAX_VERTICES;
        if self.objects.len() == max_objects
            || keep_repeatable_64k
            || self.vertex_len() + vertices.len() > self.max_page_vertices
            || self.indices.len() + indices.len() > self.max_page_indices
        {
            self.flush(device, uploaded);
        }
        if self
            .vertex_len()
            .saturating_sub(self.current_base_vertex as usize)
            + vertices.len()
            > MAX_VERTICES
        {
            self.current_base_vertex = self.vertex_len() as u32;
            self.all_identical = false;
        }
        let vert_start = self.vertex_len() as u32;
        let local_vert_start = vert_start.saturating_sub(self.current_base_vertex);
        let idx_start = self.indices.len() as u32;
        if let Some(picks) = picks {
            self.picks.resize(vert_start as usize, [0, 0]);
            self.picks.extend_from_slice(picks);
        } else if !self.picks.is_empty() {
            self.picks
                .resize(vert_start as usize + vertices.len(), [0, 0]);
        }
        self.extend_vertices(vertices);
        let slot_id = if self.global_slots {
            chunk as u32
        } else {
            self.objects.len() as u32
        };
        self.slots.resize(self.vertex_len(), slot_id);
        self.indices.extend(indices.iter().map(|&idx| {
            local_vert_start
                .saturating_add(idx)
                .min(u32::from(u16::MAX)) as u16
        }));
        let elem_range = idx_start..self.indices.len() as u32;
        let vert_range = vert_start..self.vertex_len() as u32;
        if self.objects.is_empty() {
            self.all_identical = self.repeatable
                && self.current_base_vertex == 0
                && (1..=64).contains(&elem_range.end);
        } else if self.all_identical {
            let (proto_elem_end, proto_vert_end) = self
                .objects
                .first()
                .map_or((0, 0), |(_, fe, fv, _)| (fe.end as usize, fv.end as usize));
            let verts_match = self.vertex_slice_matches(proto_vert_end, vert_range.clone());
            let idx_match = verts_match
                && u16::try_from(vert_range.start).ok().is_some_and(|base| {
                    let proto_idx = self.indices.get(..proto_elem_end).unwrap_or_default();
                    self.indices
                        .get(elem_range.start as usize..elem_range.end as usize)
                        .is_some_and(|idx| {
                            idx.len() == proto_idx.len()
                                && idx
                                    .iter()
                                    .zip(proto_idx)
                                    .all(|(&a, &b)| a.checked_sub(base) == Some(b))
                        })
                });
            self.all_identical = idx_match;
        }
        self.objects.push((
            chunk,
            elem_range,
            vert_range,
            self.current_base_vertex as i32,
        ));
    }

    pub(crate) fn flush(
        &mut self,
        device: &wgpu::Device,
        uploaded: &mut Vec<(usize, VertexRange)>,
    ) {
        if self.objects.is_empty() {
            return;
        }
        let make_buffer = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let repeated_elements = self.repeated_elements();
        let repeated_chunk_ids = (self.global_slots && repeated_elements != 0).then(|| {
            let ids: Vec<u32> = self
                .objects
                .iter()
                .map(|(chunk, _, _, _)| *chunk as u32)
                .collect();
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d repeated chunk IDs"),
                contents: bytemuck::cast_slice(&ids),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let indices = if self.kind == PageKind::Unindexed {
            None
        } else {
            if !self.indices.len().is_multiple_of(2) {
                self.indices.push(0);
            }
            Some(make_buffer(
                "iletki-3d geometry indices",
                bytemuck::cast_slice(&self.indices),
                wgpu::BufferUsages::INDEX,
            ))
        };
        let vertex_buffers = match self.layout {
            VertexLayout::Interleaved => {
                VertexBuffers::upload_with(device, self.layout, &self.vertices, self.extra_usage)
            }
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => {
                VertexBuffers::upload_separate_slices(
                    device,
                    &self.positions,
                    &self.attrs,
                    self.extra_usage,
                )
            }
            VertexLayout::CompactEdge => VertexBuffers::CompactEdge(make_buffer(
                "iletki-3d compact edges",
                bytemuck::cast_slice(&self.compact_edges),
                wgpu::BufferUsages::VERTEX | self.extra_usage,
            )),
        };
        let page = Arc::new(GeometryPage {
            vertices: vertex_buffers,
            indices,
            index_format: wgpu::IndexFormat::Uint16,
            slots: make_buffer(
                "iletki-3d geometry slots",
                bytemuck::cast_slice(&self.slots),
                wgpu::BufferUsages::VERTEX | self.extra_usage,
            ),
            picks: (!self.picks.is_empty()).then(|| {
                make_buffer(
                    "iletki-3d geometry pick IDs",
                    bytemuck::cast_slice(&self.picks),
                    wgpu::BufferUsages::VERTEX,
                )
            }),
            single_chunk_pick: None,
            kind: self.kind,
            repeated_elements,
            repeated_chunk_ids,
            is_prototype: false,
            single_chunk: false,
        });
        for (slot, (chunk, elements, _, base_vertex)) in self.objects.drain(..).enumerate() {
            uploaded.push((
                chunk,
                VertexRange::Packed {
                    page: page.clone(),
                    elements,
                    base_vertex,
                    slot,
                },
            ));
        }
        self.vertices.clear();
        self.positions.clear();
        self.attrs.clear();
        self.compact_edges.clear();
        self.indices.clear();
        self.slots.clear();
        self.picks.clear();
        self.current_base_vertex = 0;
        self.all_identical = false;
    }
}

/// Borrowed per-chunk slice descriptor fed to [`pack_and_upload_stream`].
pub(crate) struct PackChunkInput<'a> {
    pub(crate) chunk: usize,
    pub(crate) vertices: &'a [Vertex3D],
    pub(crate) indices: Option<&'a [u32]>,
    pub(crate) picks: Option<&'a [[u32; 2]]>,
}

/// Configuration for one zero-copy batch page stream (faces or edges).
#[derive(Clone, Copy)]
pub(crate) struct PackStreamConfig {
    pub(crate) layout: VertexLayout,
    pub(crate) kind: PageKind,
    pub(crate) repeatable: bool,
    pub(crate) global_slots: bool,
    pub(crate) max_buffer_size: u64,
    pub(crate) extra_usage: wgpu::BufferUsages,
}

struct PlannedChunk {
    input_idx: usize,
    chunk: usize,
    elements: Range<u32>,
    base_vertex: i32,
    local_vert_start: u32,
    vert_len: usize,
    idx_len: usize,
    slot_id: u32,
}

struct PlannedPage {
    entries: Vec<PlannedChunk>,
    total_verts: usize,
    total_indices: usize,
    has_picks: bool,
    repeated_elements: u32,
}

fn plan_stream_pages(cfg: PackStreamConfig, inputs: &[PackChunkInput<'_>]) -> Vec<PlannedPage> {
    if inputs.is_empty() {
        return Vec::new();
    }
    let (max_page_vertices, max_page_indices) =
        PageBuilder::compute_limits(cfg.layout, cfg.kind, cfg.global_slots, cfg.max_buffer_size);
    let max_objects = if cfg.global_slots {
        usize::MAX
    } else {
        OBJECTS
    };
    let is_indexed = cfg.kind != PageKind::Unindexed;

    let mut pages = Vec::new();
    let mut entries: Vec<PlannedChunk> = Vec::new();
    let mut cur_verts: usize = 0;
    let mut cur_indices: usize = 0;
    let mut current_base_vertex: u32 = 0;
    let mut all_identical = false;
    let mut first_input_idx: usize = 0;
    let mut has_picks = false;

    let finish_page = |entries: &mut Vec<PlannedChunk>,
                       cur_verts: &mut usize,
                       cur_indices: &mut usize,
                       current_base_vertex: &mut u32,
                       all_identical: &mut bool,
                       has_picks: &mut bool,
                       pages: &mut Vec<PlannedPage>| {
        if entries.is_empty() {
            return;
        }
        let repeated_elements = if *all_identical
            && *current_base_vertex == 0
            && entries.len() >= 8
            && let Some(first) = entries.first()
        {
            first.elements.end
        } else {
            0
        };
        pages.push(PlannedPage {
            entries: std::mem::take(entries),
            total_verts: *cur_verts,
            total_indices: *cur_indices,
            has_picks: *has_picks,
            repeated_elements,
        });
        *cur_verts = 0;
        *cur_indices = 0;
        *current_base_vertex = 0;
        *all_identical = false;
        *has_picks = false;
    };

    for (input_idx, input) in inputs.iter().enumerate() {
        let vlen = input.vertices.len();
        let ilen = if is_indexed {
            input.indices.map_or(0, <[u32]>::len)
        } else {
            0
        };
        if vlen == 0 || (is_indexed && ilen == 0) {
            continue;
        }
        let keep_repeatable_64k = all_identical
            && current_base_vertex == 0
            && cur_verts.saturating_add(vlen) > MAX_VERTICES;
        if entries.len() == max_objects
            || keep_repeatable_64k
            || cur_verts.saturating_add(vlen) > max_page_vertices
            || (is_indexed && cur_indices.saturating_add(ilen) > max_page_indices)
        {
            finish_page(
                &mut entries,
                &mut cur_verts,
                &mut cur_indices,
                &mut current_base_vertex,
                &mut all_identical,
                &mut has_picks,
                &mut pages,
            );
        }
        if is_indexed
            && cur_verts
                .saturating_sub(current_base_vertex as usize)
                .saturating_add(vlen)
                > MAX_VERTICES
        {
            current_base_vertex = cur_verts as u32;
            all_identical = false;
        }
        let vert_start = cur_verts as u32;
        let local_vert_start = vert_start.saturating_sub(current_base_vertex);
        let idx_start = cur_indices as u32;
        let slot_id = if cfg.global_slots {
            input.chunk as u32
        } else {
            entries.len() as u32
        };
        has_picks |= input.picks.is_some();

        let elem_range = if is_indexed {
            idx_start..idx_start.saturating_add(ilen as u32)
        } else {
            vert_start..vert_start.saturating_add(vlen as u32)
        };
        if entries.is_empty() {
            first_input_idx = input_idx;
            all_identical =
                cfg.repeatable && current_base_vertex == 0 && (1..=64).contains(&elem_range.end);
        } else if all_identical {
            let matches = inputs.get(first_input_idx).is_some_and(|proto| {
                bytemuck::cast_slice::<_, u8>(proto.vertices)
                    == bytemuck::cast_slice::<_, u8>(input.vertices)
                    && (!is_indexed
                        || proto.indices.is_some_and(|pi| {
                            input.indices.is_some_and(|ci| {
                                pi.len() == ci.len()
                                    && u16::try_from(vert_start).is_ok()
                                    && pi == ci
                            })
                        }))
            });
            all_identical = matches;
        }

        cur_verts = cur_verts.saturating_add(vlen);
        cur_indices = cur_indices.saturating_add(ilen);
        entries.push(PlannedChunk {
            input_idx,
            chunk: input.chunk,
            elements: elem_range,
            base_vertex: if is_indexed {
                current_base_vertex as i32
            } else {
                0
            },
            local_vert_start,
            vert_len: vlen,
            idx_len: ilen,
            slot_id,
        });
    }
    finish_page(
        &mut entries,
        &mut cur_verts,
        &mut cur_indices,
        &mut current_base_vertex,
        &mut all_identical,
        &mut has_picks,
        &mut pages,
    );
    pages
}

struct StripSlices<'a> {
    entries: &'a [PlannedChunk],
    interleaved: Option<wgpu::WriteOnly<'a, [u8]>>,
    positions: Option<wgpu::WriteOnly<'a, [[u8; 12]]>>,
    attrs: Option<wgpu::WriteOnly<'a, [[u8; 16]]>>,
    compact_edges: Option<wgpu::WriteOnly<'a, [[u8; 16]]>>,
    indices: Option<wgpu::WriteOnly<'a, [[u8; 2]]>>,
    slots: wgpu::WriteOnly<'a, [[u8; 4]]>,
    picks: Option<wgpu::WriteOnly<'a, [u8]>>,
}

fn fill_strip(inputs: &[PackChunkInput<'_>], mut strip: StripSlices<'_>) {
    for entry in strip.entries {
        let Some(input) = inputs.get(entry.input_idx) else {
            continue;
        };
        let vlen = entry.vert_len;
        if let Some(dst_all) = strip.interleaved.take()
            && let Ok((mut dst, rest)) =
                dst_all.split_at_checked(vlen.saturating_mul(size_of::<Vertex3D>()))
        {
            let src_bytes = bytemuck::cast_slice::<Vertex3D, u8>(input.vertices);
            if dst.len() == src_bytes.len() {
                dst.copy_from_slice(src_bytes);
            }
            strip.interleaved = Some(rest);
        }
        if let Some(pos_all) = strip.positions.take()
            && let Ok((pos_dst, pos_rest)) = pos_all.split_at_checked(vlen)
        {
            if input.vertices.len() == pos_dst.len() {
                pos_dst.write_iter(
                    input
                        .vertices
                        .iter()
                        .map(|v| bytemuck::cast::<[f32; 3], [u8; 12]>(v.position)),
                );
            }
            strip.positions = Some(pos_rest);
        }
        if let Some(attr_all) = strip.attrs.take()
            && let Ok((attr_dst, attr_rest)) = attr_all.split_at_checked(vlen)
        {
            if input.vertices.len() == attr_dst.len() {
                attr_dst.write_iter(input.vertices.iter().map(|v| {
                    bytemuck::cast::<ShadeAttributes, [u8; 16]>(ShadeAttributes {
                        normal: v.normal,
                        color: v.color,
                    })
                }));
            }
            strip.attrs = Some(attr_rest);
        }
        if let Some(edge_all) = strip.compact_edges.take()
            && let Ok((edge_dst, edge_rest)) = edge_all.split_at_checked(vlen)
        {
            if input.vertices.len() == edge_dst.len() {
                edge_dst.write_iter(input.vertices.iter().map(|v| {
                    bytemuck::cast::<CompactEdgeVertex, [u8; 16]>(CompactEdgeVertex {
                        position: v.position,
                        color: v.color,
                    })
                }));
            }
            strip.compact_edges = Some(edge_rest);
        }
        let slots_all = std::mem::take(&mut strip.slots);
        if let Ok((mut slot_dst, slot_rest)) = slots_all.split_at_checked(vlen) {
            slot_dst.fill(entry.slot_id.to_ne_bytes());
            strip.slots = slot_rest;
        }
        if let Some(pick_all) = strip.picks.take()
            && let Ok((mut pick_dst, pick_rest)) =
                pick_all.split_at_checked(vlen.saturating_mul(size_of::<[u32; 2]>()))
        {
            match input.picks {
                Some(src) if src.len() == vlen => {
                    let src_bytes = bytemuck::cast_slice::<[u32; 2], u8>(src);
                    if src_bytes.len() == pick_dst.len() {
                        pick_dst.copy_from_slice(src_bytes);
                    }
                }
                _ => pick_dst.fill(0),
            }
            strip.picks = Some(pick_rest);
        }
        if entry.idx_len > 0
            && let Some(idx_all) = strip.indices.take()
            && let Ok((idx_dst, idx_rest)) = idx_all.split_at_checked(entry.idx_len)
        {
            if let Some(src) = input.indices
                && src.len() == idx_dst.len()
            {
                let base = entry.local_vert_start;
                idx_dst.write_iter(src.iter().map(|&idx| {
                    (base.saturating_add(idx).min(u32::from(u16::MAX)) as u16).to_ne_bytes()
                }));
            }
            strip.indices = Some(idx_rest);
        }
    }
}

struct StripPlan<'a> {
    entries: &'a [PlannedChunk],
    vert_start: usize,
    vert_len: usize,
    idx_start: usize,
    idx_len: usize,
    pad_trailing_index: bool,
}

/// Plans deterministic pages and writes vertices, indices, object slots and pick IDs directly
/// into `mapped_at_creation` GPU buffers (in parallel across `workers` using disjoint
/// `MAP_ALIGNMENT`-aligned mapped ranges when `feature = "threaded"` is enabled and the page is
/// large enough to benefit), eliminating intermediate CPU staging copies.
pub(crate) fn pack_and_upload_stream(
    device: &wgpu::Device,
    cfg: PackStreamConfig,
    inputs: &[PackChunkInput<'_>],
    workers: usize,
    uploaded: &mut Vec<(usize, VertexRange)>,
) {
    let pages = plan_stream_pages(cfg, inputs);
    if pages.is_empty() {
        return;
    }
    #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
    let _ = workers;

    let is_indexed = cfg.kind != PageKind::Unindexed;
    let vert_usage = wgpu::BufferUsages::VERTEX | cfg.extra_usage;

    let upload_page = |page: PlannedPage| -> (Arc<GeometryPage>, Vec<PlannedChunk>) {
        let n_verts = page.total_verts;
        let padded_indices = if is_indexed {
            page.total_indices + (page.total_indices & 1)
        } else {
            0
        };
        let make_mapped = |label: &'static str, bytes: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (bytes as u64).max(4),
                usage,
                mapped_at_creation: true,
            })
        };

        let (interleaved_buf, pos_buf, attr_buf, compact_edge_buf) = match cfg.layout {
            VertexLayout::Interleaved => (
                Some(make_mapped(
                    "iletki-3d mesh vertices",
                    n_verts.saturating_mul(size_of::<Vertex3D>()),
                    vert_usage,
                )),
                None,
                None,
                None,
            ),
            VertexLayout::Separate | VertexLayout::SeparateUniformColor => (
                None,
                Some(make_mapped(
                    "iletki-3d positions",
                    n_verts.saturating_mul(size_of::<[f32; 3]>()),
                    vert_usage,
                )),
                Some(make_mapped(
                    "iletki-3d shade attrs",
                    n_verts.saturating_mul(size_of::<ShadeAttributes>()),
                    vert_usage,
                )),
                None,
            ),
            VertexLayout::CompactEdge => (
                None,
                None,
                None,
                Some(make_mapped(
                    "iletki-3d compact edges",
                    n_verts.saturating_mul(size_of::<CompactEdgeVertex>()),
                    vert_usage,
                )),
            ),
        };
        let idx_buf = is_indexed.then(|| {
            make_mapped(
                "iletki-3d geometry indices",
                padded_indices.saturating_mul(size_of::<u16>()),
                wgpu::BufferUsages::INDEX,
            )
        });
        let slots_buf = make_mapped(
            "iletki-3d geometry slots",
            n_verts.saturating_mul(size_of::<u32>()),
            vert_usage,
        );
        let picks_buf = page.has_picks.then(|| {
            make_mapped(
                "iletki-3d geometry pick IDs",
                n_verts.saturating_mul(size_of::<[u32; 2]>()),
                wgpu::BufferUsages::VERTEX,
            )
        });
        let repeated_chunk_ids = (cfg.global_slots && page.repeated_elements != 0).then(|| {
            let buf = make_mapped(
                "iletki-3d repeated chunk IDs",
                page.entries.len().saturating_mul(size_of::<u32>()),
                wgpu::BufferUsages::VERTEX,
            );
            if let Ok(mut view) = buf.slice(..).get_mapped_range_mut() {
                let (dst, _) = view.slice(..).into_chunks::<4>();
                if dst.len() == page.entries.len() {
                    dst.write_iter(page.entries.iter().map(|e| (e.chunk as u32).to_ne_bytes()));
                }
            }
            buf.unmap();
            buf
        });

        let write_strip_plan = |plan: StripPlan<'_>| {
            let v_range = |elem_size: usize| -> Range<u64> {
                let s = plan.vert_start.saturating_mul(elem_size) as u64;
                let e = plan
                    .vert_start
                    .saturating_add(plan.vert_len)
                    .saturating_mul(elem_size) as u64;
                s..e
            };
            let idx_byte_range = || -> Range<u64> {
                let s = plan.idx_start.saturating_mul(size_of::<u16>()) as u64;
                let end_elems = plan
                    .idx_start
                    .saturating_add(plan.idx_len)
                    .saturating_add(usize::from(plan.pad_trailing_index));
                let e = end_elems.saturating_mul(size_of::<u16>()) as u64;
                s..e
            };

            let mut inter_view = interleaved_buf.as_ref().and_then(|b| {
                b.slice(v_range(size_of::<Vertex3D>()))
                    .get_mapped_range_mut()
                    .ok()
            });
            let mut pos_view = pos_buf.as_ref().and_then(|b| {
                b.slice(v_range(size_of::<[f32; 3]>()))
                    .get_mapped_range_mut()
                    .ok()
            });
            let mut attr_view = attr_buf.as_ref().and_then(|b| {
                b.slice(v_range(size_of::<ShadeAttributes>()))
                    .get_mapped_range_mut()
                    .ok()
            });
            let mut edge_view = compact_edge_buf.as_ref().and_then(|b| {
                b.slice(v_range(size_of::<CompactEdgeVertex>()))
                    .get_mapped_range_mut()
                    .ok()
            });
            let mut idx_view = idx_buf.as_ref().and_then(|b| {
                let r = idx_byte_range();
                if r.end > r.start {
                    b.slice(r).get_mapped_range_mut().ok()
                } else {
                    None
                }
            });
            let mut slots_view = slots_buf
                .slice(v_range(size_of::<u32>()))
                .get_mapped_range_mut()
                .ok();
            let mut picks_view = picks_buf.as_ref().and_then(|b| {
                b.slice(v_range(size_of::<[u32; 2]>()))
                    .get_mapped_range_mut()
                    .ok()
            });

            let inter_wo = inter_view.as_mut().map(|v| v.slice(..));
            let pos_wo = pos_view.as_mut().map(|v| v.slice(..).into_chunks::<12>().0);
            let attr_wo = attr_view
                .as_mut()
                .map(|v| v.slice(..).into_chunks::<16>().0);
            let edge_wo = edge_view
                .as_mut()
                .map(|v| v.slice(..).into_chunks::<16>().0);
            let idx_wo = idx_view.as_mut().map(|v| {
                let (mut chunks, _) = v.slice(..).into_chunks::<2>();
                if plan.pad_trailing_index
                    && let Some(last) = chunks.split_off_last()
                {
                    last.write([0, 0]);
                }
                chunks
            });
            let picks_wo = picks_view.as_mut().map(|v| v.slice(..));

            if let Some(slots_v) = slots_view.as_mut() {
                let (slots_wo, _) = slots_v.slice(..).into_chunks::<4>();
                fill_strip(
                    inputs,
                    StripSlices {
                        entries: plan.entries,
                        interleaved: inter_wo,
                        positions: pos_wo,
                        attrs: attr_wo,
                        compact_edges: edge_wo,
                        indices: idx_wo,
                        slots: slots_wo,
                        picks: picks_wo,
                    },
                );
            }
        };

        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        let use_parallel = workers > 1 && n_verts >= 8_192 && page.entries.len() >= 8;
        #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
            {
                let n_strips = workers.min(page.entries.len().div_ceil(8).max(1));
                let target_verts = n_verts.div_ceil(n_strips).max(1);
                let mut plans: Vec<StripPlan<'_>> = Vec::with_capacity(n_strips);
                let mut rem_entries = page.entries.as_slice();
                let mut cur_v = 0usize;
                let mut cur_i = 0usize;
                while !rem_entries.is_empty() {
                    let is_last_target = plans.len() + 1 >= n_strips;
                    let mut take = 0usize;
                    let mut strip_v = 0usize;
                    let mut strip_i = 0usize;
                    for e in rem_entries {
                        take += 1;
                        strip_v = strip_v.saturating_add(e.vert_len);
                        strip_i = strip_i.saturating_add(e.idx_len);
                        // Keep interior split boundaries aligned to MAP_ALIGNMENT (8 B) across
                        // every buffer: even vertex count (4/8/12/16/28 B -> 8 B) and multiple-of-4
                        // index count (2 B -> 8 B).
                        let aligned_split =
                            strip_v.is_multiple_of(2) && (!is_indexed || strip_i.is_multiple_of(4));
                        if !is_last_target && strip_v >= target_verts && aligned_split {
                            break;
                        }
                    }
                    let Some((head_e, tail_e)) = rem_entries.split_at_checked(take) else {
                        break;
                    };
                    let is_final = tail_e.is_empty();
                    plans.push(StripPlan {
                        entries: head_e,
                        vert_start: cur_v,
                        vert_len: strip_v,
                        idx_start: cur_i,
                        idx_len: strip_i,
                        pad_trailing_index: is_final && padded_indices > page.total_indices,
                    });
                    cur_v = cur_v.saturating_add(strip_v);
                    cur_i = cur_i.saturating_add(strip_i);
                    rem_entries = tail_e;
                }
                if plans.len() > 1 {
                    std::thread::scope(|scope| {
                        let mut iter = plans.into_iter();
                        let first = iter.next();
                        let runner = &write_strip_plan;
                        for plan in iter {
                            let _ = std::thread::Builder::new()
                                .spawn_scoped(scope, move || runner(plan));
                        }
                        if let Some(plan) = first {
                            runner(plan);
                        }
                    });
                } else if let Some(plan) = plans.into_iter().next() {
                    write_strip_plan(plan);
                }
            }
        } else {
            write_strip_plan(StripPlan {
                entries: &page.entries,
                vert_start: 0,
                vert_len: n_verts,
                idx_start: 0,
                idx_len: page.total_indices,
                pad_trailing_index: padded_indices > page.total_indices,
            });
        }

        let vertices = match (interleaved_buf, pos_buf, attr_buf, compact_edge_buf) {
            (Some(buf), _, _, _) => {
                buf.unmap();
                VertexBuffers::Interleaved(buf)
            }
            (_, Some(p), Some(a), _) => {
                p.unmap();
                a.unmap();
                VertexBuffers::Separate([p, a])
            }
            (_, _, _, Some(edge_buf)) => {
                edge_buf.unmap();
                VertexBuffers::CompactEdge(edge_buf)
            }
            _ => unreachable_fallback_empty_buffers(device, vert_usage),
        };
        if let Some(ref b) = idx_buf {
            b.unmap();
        }
        slots_buf.unmap();
        if let Some(ref b) = picks_buf {
            b.unmap();
        }
        let gpu_page = Arc::new(GeometryPage {
            vertices,
            indices: idx_buf,
            index_format: wgpu::IndexFormat::Uint16,
            slots: slots_buf,
            picks: picks_buf,
            single_chunk_pick: None,
            kind: cfg.kind,
            repeated_elements: page.repeated_elements,
            repeated_chunk_ids,
            is_prototype: false,
            single_chunk: false,
        });
        (gpu_page, page.entries)
    };

    for page in pages {
        let (gpu_page, entries) = upload_page(page);
        for (slot, entry) in entries.into_iter().enumerate() {
            uploaded.push((
                entry.chunk,
                VertexRange::Packed {
                    page: gpu_page.clone(),
                    elements: entry.elements,
                    base_vertex: entry.base_vertex,
                    slot,
                },
            ));
        }
    }
}

/// One slice of a paged chunk: a run of whole triangles that `u16` indices can address.
#[derive(Default)]
struct PagedSlice<'a> {
    vertices: &'a [Vertex3D],
    /// Pick IDs of `vertices` when the page stores them per vertex.
    picks: Option<&'a [[u32; 2]]>,
    /// Position in `vertices` of each stored record; `None` stores them all, unindexed.
    sources: Option<Vec<u16>>,
    indices: Vec<u16>,
    clusters: Vec<crate::cluster::ClusterInfo>,
    bounds: iletki_core::Bounds3,
}

impl PagedSlice<'_> {
    fn prepare(&mut self, use_indexed: bool) {
        let cluster_verts = iletki_wgpu::cull::CLUSTER_TRIS.saturating_mul(3);
        self.clusters = Vec::with_capacity(self.vertices.len().div_ceil(cluster_verts));
        self.bounds = iletki_core::Bounds3::EMPTY;
        for (ci, verts) in self.vertices.chunks(cluster_verts).enumerate() {
            let start = u32::try_from(ci.saturating_mul(cluster_verts)).unwrap_or(0);
            let info = iletki_wgpu::cull::compute_cluster_info_by(start, verts, |v| v.position);
            self.bounds.include_bounds(info.bounds);
            self.clusters.push(info);
        }
        if use_indexed
            && let Some((indices, sources)) =
                crate::provoking::local_exact_index_u16(self.vertices, self.picks)
        {
            self.indices = indices;
            self.sources = Some(sources);
        }
    }

    fn kind(&self) -> PageKind {
        if self.sources.is_some() {
            PageKind::IndexedSmooth
        } else {
            PageKind::Unindexed
        }
    }

    fn stored(&self) -> usize {
        self.sources.as_ref().map_or(self.vertices.len(), Vec::len)
    }

    /// `items[k]` for every stored record `k`, in order.
    fn gather<'s, T: Copy + Default, const N: usize>(
        &'s self,
        items: &'s [T],
        bytes: impl Fn(T) -> [u8; N] + 's,
    ) -> impl Iterator<Item = [u8; N]> + 's {
        (0..self.stored()).map(move |k| {
            let at = match &self.sources {
                Some(sources) => sources.get(k).map_or(usize::MAX, |&s| usize::from(s)),
                None => k,
            };
            bytes(items.get(at).copied().unwrap_or_default())
        })
    }
}

/// Fills elements `first..` of a mapped buffer with `count(slice)` elements from each slice.
/// `first * N` must be a multiple of `wgpu::MAP_ALIGNMENT`.
fn write_slices<'s, const N: usize, I: Iterator<Item = [u8; N]>>(
    buffer: &wgpu::Buffer,
    first: usize,
    slices: &'s [PagedSlice<'s>],
    count: impl Fn(&PagedSlice<'s>) -> usize,
    elements: impl Fn(&'s PagedSlice<'s>) -> I,
) -> bool {
    let total: usize = slices.iter().map(&count).sum();
    if total == 0 {
        return true;
    }
    let start = first.saturating_mul(N) as u64;
    let bytes = (total.saturating_mul(N) as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
    let Ok(mut view) = buffer.slice(start..start + bytes).get_mapped_range_mut() else {
        return false;
    };
    let (mut rest, _) = view.slice(..).into_chunks::<N>();
    for slice in slices {
        let Ok((dst, tail)) = rest.split_at_checked(count(slice)) else {
            return false;
        };
        dst.write_iter(elements(slice));
        rest = tail;
    }
    rest.fill([0; N]);
    true
}

/// Builds the pages of one large chunk (`> MAX_VERTICES`).
///
/// Keeps the triangles in input order and cuts them into slices of at most 65,535 vertices, so
/// indexed slices use `u16` indices + `base_vertex`. The slices are indexed first, which fixes the
/// size of every storage-compatible page (bounded by `MAX_STORAGE_INDEXED_VERTICES`,
/// `MAX_STORAGE_INDEXED_INDICES` and `max_buffer_size`); the streams are then written straight
/// from `vertices` into mapped buffers. Both steps run on several threads with the `threaded`
/// feature. A chunk of one colour or one pick ID stores it once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_paged_geometry(
    device: &wgpu::Device,
    layout: VertexLayout,
    chunk_index: usize,
    vertices: &[Vertex3D],
    picks: Option<&[[u32; 2]]>,
    use_indexed: bool,
    max_buffer_size: u64,
    extra_usage: wgpu::BufferUsages,
) -> Option<PagedGeometry> {
    if layout != VertexLayout::Separate
        || vertices.is_empty()
        || !vertices.len().is_multiple_of(3)
        || picks.is_some_and(|p| p.len() != vertices.len())
    {
        return None;
    }
    let chunk_u32 = u32::try_from(chunk_index).ok()?;
    u32::try_from(vertices.len() / 3).ok()?;
    // Triangles keep their input order: the depth test keeps the last of several fragments at equal
    // depth, so reordering them would change which face shows where surfaces meet.
    let cluster_tris = iletki_wgpu::cull::CLUSTER_TRIS;
    let slice_verts = ((MAX_VERTICES / 3) / cluster_tris).max(1) * cluster_tris * 3;
    let workers = crate::provoking::local_index_workers();

    let mut runs: Vec<&[Vertex3D]> = vertices.chunks(slice_verts).collect();
    let uniform_color = vertices
        .first()
        .map(|v| v.color)
        .filter(|_| uniform_colors_supported(device))
        .filter(|&first| {
            crate::provoking::all_in_parallel(&mut runs, workers, |run| {
                run.iter().all(|v| v.color == first)
            })
        });
    let uniform_pick = picks.and_then(|p| {
        let first = *p.first()?;
        p.iter().all(|&id| id == first).then_some(first)
    });
    let stored_picks = picks.filter(|_| uniform_pick.is_none());

    let mut prepared: Vec<PagedSlice<'_>> = runs
        .iter()
        .enumerate()
        .map(|(i, &run)| {
            let start = i.saturating_mul(slice_verts);
            PagedSlice {
                vertices: run,
                picks: stored_picks.and_then(|p| p.get(start..start.saturating_add(run.len()))),
                ..PagedSlice::default()
            }
        })
        .collect();
    // The first slice alone decides whether the chunk is worth indexing.
    let (probe, rest) = prepared.split_first_mut()?;
    probe.prepare(use_indexed);
    let use_indexed = probe.sources.is_some();
    if !crate::provoking::all_in_parallel(rest, workers, |slice| {
        slice.prepare(use_indexed);
        true
    }) {
        return None;
    }

    let (max_page_verts, max_page_indices) =
        PageBuilder::compute_limits(layout, PageKind::IndexedSmooth, true, max_buffer_size);
    let max_page_verts = max_page_verts.min(i32::MAX as usize);
    let max_page_indices = max_page_indices.min(u32::MAX as usize);

    let init = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::VERTEX,
        })
    };
    let mut pages: Vec<Arc<GeometryPage>> = Vec::new();
    let mut slices: Vec<GeometryPageSlice> = Vec::with_capacity(prepared.len());
    let mut stored_vertices = 0usize;
    let mut stored_indices = 0usize;
    let mut remaining = prepared.as_mut_slice();
    while let Some(first) = remaining.first() {
        let kind = first.kind();
        let (mut verts, mut indices, mut taken) = (0usize, 0usize, 0usize);
        // Runs of slices whose first vertex and index are aligned for mapping, so that threads
        // can write them at the same time: (first slice, first vertex, first index).
        let mut strips: Vec<(usize, usize, usize)> = Vec::new();
        for slice in remaining.iter() {
            let next_verts = verts.saturating_add(slice.stored());
            let next_indices = indices.saturating_add(slice.indices.len());
            if taken != 0
                && (slice.kind() != kind
                    || next_verts > max_page_verts
                    || next_indices > max_page_indices)
            {
                break;
            }
            if verts.is_multiple_of(2) && indices.is_multiple_of(4) {
                strips.push((taken, verts, indices));
            }
            (verts, indices, taken) = (next_verts, next_indices, taken + 1);
        }
        let (page_slices, tail) = std::mem::take(&mut remaining).split_at_mut_checked(taken)?;
        remaining = tail;

        let mapped = |label, count: usize, stride: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (count.saturating_mul(stride) as u64)
                    .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
                usage,
                mapped_at_creation: true,
            })
        };
        let usage = wgpu::BufferUsages::VERTEX | extra_usage;
        let stream_usage = if uniform_color.is_some() {
            usage | wgpu::BufferUsages::STORAGE
        } else {
            usage
        };
        let positions = mapped("iletki-3d positions", verts, 12, stream_usage);
        let shading = if uniform_color.is_some() {
            mapped("iletki-3d normals", verts, 12, stream_usage)
        } else {
            mapped("iletki-3d shade attrs", verts, 16, stream_usage)
        };
        let index_buf = (indices != 0).then(|| {
            mapped(
                "iletki-3d paged indices u16",
                indices,
                size_of::<u16>(),
                wgpu::BufferUsages::INDEX,
            )
        });
        let pick_buf = stored_picks.is_some().then(|| {
            mapped(
                "iletki-3d paged pick IDs",
                verts,
                size_of::<[u32; 2]>(),
                wgpu::BufferUsages::VERTEX,
            )
        });
        let shared: &[PagedSlice<'_>] = page_slices;
        let ends = strips.iter().skip(1).map(|s| s.0).chain([taken]);
        let mut jobs: Vec<_> = strips.iter().copied().zip(ends).collect();
        let written = crate::provoking::all_in_parallel(&mut jobs, workers, |job| {
            let ((from, vert, index), to) = *job;
            let Some(part) = shared.get(from..to) else {
                return false;
            };
            write_slices(&positions, vert, part, PagedSlice::stored, |s| {
                s.gather(s.vertices, |v| bytemuck::cast::<_, [u8; 12]>(v.position))
            }) && if uniform_color.is_some() {
                write_slices(&shading, vert, part, PagedSlice::stored, |s| {
                    s.gather(s.vertices, |v| bytemuck::cast::<_, [u8; 12]>(v.normal))
                })
            } else {
                write_slices(&shading, vert, part, PagedSlice::stored, |s| {
                    s.gather(s.vertices, |v| {
                        bytemuck::cast::<_, [u8; 16]>(ShadeAttributes {
                            normal: v.normal,
                            color: v.color,
                        })
                    })
                })
            } && index_buf.as_ref().is_none_or(|buffer| {
                write_slices(
                    buffer,
                    index,
                    part,
                    |s| s.indices.len(),
                    |s| s.indices.iter().map(|i| i.to_ne_bytes()),
                )
            }) && pick_buf.as_ref().is_none_or(|buffer| {
                write_slices(buffer, vert, part, PagedSlice::stored, |s| {
                    s.gather(s.picks.unwrap_or_default(), bytemuck::cast::<_, [u8; 8]>)
                })
            })
        });
        if !written {
            return None;
        }
        for buffer in [
            Some(&positions),
            Some(&shading),
            index_buf.as_ref(),
            pick_buf.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            buffer.unmap();
        }
        let vertex_bufs = match uniform_color {
            Some(color) => VertexBuffers::SeparateUniform(Box::new(UniformColorBuffers {
                positions,
                normals: shading,
                color: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("iletki-3d uniform colour"),
                    contents: &color,
                    usage: stream_usage,
                }),
                vertices: u32::try_from(verts).ok()?,
                expanded: None,
            })),
            None => VertexBuffers::Separate([positions, shading]),
        };
        let page = Arc::new(GeometryPage {
            vertices: vertex_bufs,
            indices: index_buf,
            index_format: wgpu::IndexFormat::Uint16,
            slots: init(
                "iletki-3d paged single-chunk slot",
                &chunk_u32.to_ne_bytes(),
            ),
            picks: pick_buf,
            single_chunk_pick: uniform_pick.map(|[a, b]| {
                init(
                    "iletki-3d paged single-chunk pick",
                    bytemuck::cast_slice(&[chunk_u32, a, b]),
                )
            }),
            kind,
            repeated_elements: 0,
            repeated_chunk_ids: None,
            is_prototype: false,
            single_chunk: true,
        });
        let (mut vert, mut index) = (0usize, 0usize);
        for slice in page_slices {
            let stored = slice.stored();
            let (start, count, base) = if kind == PageKind::Unindexed {
                (vert, stored, 0)
            } else {
                (index, slice.indices.len(), vert)
            };
            let start = u32::try_from(start).ok()?;
            slices.push(GeometryPageSlice {
                page: page.clone(),
                elements: start..start.checked_add(u32::try_from(count).ok()?)?,
                base_vertex: i32::try_from(base).ok()?,
                local_bounds: slice.bounds,
                clusters: std::mem::take(&mut slice.clusters).into_boxed_slice(),
            });
            vert += stored;
            index += slice.indices.len();
        }
        pages.push(page);
        stored_vertices = stored_vertices.saturating_add(verts);
        stored_indices = stored_indices.saturating_add(indices);
    }

    let cluster_count = slices.iter().map(|s| s.clusters.len()).sum::<usize>();
    let metadata_bytes = cluster_count
        .saturating_mul(size_of::<crate::cluster::ClusterInfo>())
        .saturating_add(slices.len().saturating_mul(size_of::<GeometryPageSlice>()));
    Some(PagedGeometry {
        pages: pages.into_boxed_slice(),
        slices: slices.into_boxed_slice(),
        flat: false,
        uniform_color: uniform_color.is_some(),
        uniform_pick,
        cluster_count,
        stored_vertices,
        stored_indices,
        metadata_bytes,
    })
}

fn unreachable_fallback_empty_buffers(
    device: &wgpu::Device,
    usage: wgpu::BufferUsages,
) -> VertexBuffers {
    let empty = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iletki-3d empty vertex fallback"),
        size: 4,
        usage,
        mapped_at_creation: false,
    });
    VertexBuffers::Interleaved(empty)
}

fn dynamic_offsets(limits: &wgpu::Limits) -> bool {
    limits.max_dynamic_uniform_buffers_per_pipeline_layout != 0
}

pub(crate) fn bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iletki-3d geometry page transforms"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic_offsets(&device.limits()),
                min_binding_size: NonZeroU64::new(OBJECT_BYTES),
            },
            count: None,
        }],
    })
}

#[derive(Clone, Copy)]
pub(crate) struct CullFacePipelines<'a> {
    pub(crate) smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) flat: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_flat: Option<&'a wgpu::RenderPipeline>,
}

#[derive(Clone, Copy)]
pub(crate) struct PaintPipelines<'a> {
    pub(crate) smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) flat: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_flat: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_slots: Option<&'a wgpu::Buffer>,
    pub(crate) cull: Option<CullFacePipelines<'a>>,
}

impl PaintPipelines<'_> {
    /// Switch only the face pipelines. Other passes may replay the same list
    /// without supplying a culling variant.
    pub(crate) fn for_faces(self, cull: bool) -> Self {
        if cull && let Some(faces) = self.cull {
            return Self {
                smooth: faces.smooth,
                flat: faces.flat,
                repeated_smooth: faces.repeated_smooth,
                repeated_flat: faces.repeated_flat,
                ..self
            };
        }
        self
    }
}

struct ViewUniforms {
    buffer: wgpu::Buffer,
    binding: wgpu::BindGroup,
    capacity: usize,
}

#[derive(Default)]
pub(crate) struct PackedDraws {
    pages: Vec<[ObjectUniforms; OBJECTS]>,
    buffers: Vec<ViewUniforms>,
    staging: Vec<u8>,
    pages_per_buffer: usize,
    stride: usize,
    dynamic_offsets: bool,
    commands: Vec<Draw>,
    last_page: Option<Arc<GeometryPage>>,
    used_pages: usize,
    section_gap_end: Option<u32>,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    section_gap_vertices: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    face_switches: usize,
}

enum Draw {
    CullFaces(bool),
    Direct(usize),
    Packed {
        geometry: Arc<GeometryPage>,
        uniforms: usize,
        elements: Range<u32>,
        instances: u32,
    },
}

impl PackedDraws {
    pub(crate) fn clear(&mut self) {
        self.commands.clear();
        self.last_page = None;
        self.used_pages = 0;
        self.section_gap_end = None;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        {
            self.section_gap_vertices = 0;
            self.face_switches = 0;
        }
    }

    /// Stages fully clipped elements after an active raster draw. A matching retained range
    /// commits the gap, so trailing clipped geometry stays out of the draw.
    fn stage_section_gap(&mut self, geometry: &VertexRange, offset: ObjectUniforms) {
        let VertexRange::Packed {
            page,
            elements,
            slot,
            ..
        } = geometry
        else {
            return;
        };
        let Some(Draw::Packed {
            geometry: previous_page,
            uniforms,
            elements: previous,
            instances: 0,
        }) = self.commands.last()
        else {
            return;
        };
        if self.section_gap_end.unwrap_or(previous.end) == elements.start
            && elements.end - previous.end <= MAX_SECTION_GAP_VERTICES
            && Arc::ptr_eq(previous_page, page)
            && let Some(transform) = self.pages.get_mut(*uniforms).and_then(|p| p.get_mut(*slot))
        {
            *transform = offset;
            self.section_gap_end = Some(elements.end);
        }
    }

    /// Adds a color range, with short gaps staged only for the raster clipping pipeline.
    #[inline]
    pub(crate) fn push_color(
        &mut self,
        geometry: &VertexRange,
        offset: ObjectUniforms,
        draw_index: usize,
        clipped: bool,
        bridge_sections: bool,
        repeat: bool,
    ) {
        if !clipped {
            self.push_inner(geometry, offset, draw_index, repeat);
        } else if bridge_sections {
            self.stage_section_gap(geometry, offset);
        }
    }

    pub(crate) fn push(
        &mut self,
        geometry: &VertexRange,
        offset: ObjectUniforms,
        draw_index: usize,
    ) {
        self.push_inner(geometry, offset, draw_index, false);
    }

    pub(crate) fn switch_face_culling(&mut self, enabled: bool) {
        self.commands.push(Draw::CullFaces(enabled));
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        {
            self.face_switches = self.face_switches.saturating_add(1);
        }
    }

    pub(crate) fn push_direct(&mut self, draw_index: usize) {
        self.section_gap_end = None;
        self.commands.push(Draw::Direct(draw_index));
    }

    fn push_inner(
        &mut self,
        geometry: &VertexRange,
        offset: ObjectUniforms,
        draw_index: usize,
        repeat: bool,
    ) {
        let gap_end = self.section_gap_end.take();
        let VertexRange::Packed {
            page,
            elements,
            base_vertex: _,
            slot,
        } = geometry
        else {
            self.commands.push(Draw::Direct(draw_index));
            return;
        };
        let repeat = repeat && page.repeated_elements != 0;
        if page.is_prototype && !repeat {
            self.commands.push(Draw::Direct(draw_index));
            return;
        }
        let continuation = !repeat
            || matches!(self.commands.last(), Some(Draw::Packed { instances, .. }) if *instances != 0);
        if !continuation
            || !self
                .last_page
                .as_ref()
                .is_some_and(|prev| Arc::ptr_eq(prev, page))
        {
            if self.used_pages == self.pages.len() {
                self.pages
                    .push([ObjectUniforms::translated([0.0; 3], 1.0); OBJECTS]);
            }
            self.used_pages += 1;
            self.last_page = Some(page.clone());
        }
        let uniforms = self.used_pages.saturating_sub(1);
        if repeat {
            if let Some(Draw::Packed {
                uniforms: previous,
                instances,
                ..
            }) = self.commands.last_mut()
                && *previous == uniforms
                && *instances != 0
                && let Some(transform) = self
                    .pages
                    .get_mut(uniforms)
                    .and_then(|p| p.get_mut(*instances as usize))
            {
                *transform = offset;
                *instances += 1;
                return;
            }
            if let Some(transform) = self.pages.get_mut(uniforms).and_then(|p| p.first_mut()) {
                *transform = offset;
                self.commands.push(Draw::Packed {
                    geometry: page.clone(),
                    uniforms,
                    elements: 0..page.repeated_elements,
                    instances: 1,
                });
            }
            return;
        }
        if let Some(uniforms) = self.pages.get_mut(uniforms)
            && let Some(transform) = uniforms.get_mut(*slot)
        {
            *transform = offset;
        }
        // Each merged element has staged uniforms for this viewport. The range ends at
        // retained geometry and preserves the existing draw order.
        if let Some(Draw::Packed {
            uniforms: prev,
            elements: range,
            instances: 0,
            ..
        }) = self.commands.last_mut()
            && *prev == uniforms
            && gap_end.unwrap_or(range.end) == elements.start
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            if let Some(end) = gap_end {
                self.section_gap_vertices += (end - range.end) as usize;
            }
            range.end = elements.end;
            return;
        }
        self.commands.push(Draw::Packed {
            geometry: page.clone(),
            uniforms,
            elements: elements.clone(),
            instances: 0,
        });
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        queue: &wgpu::Queue,
    ) {
        let limits = device.limits();
        let alignment = (limits.min_uniform_buffer_offset_alignment as usize).max(1);
        let page_bytes = OBJECT_BYTES as usize;
        self.stride = page_bytes.div_ceil(alignment) * alignment;
        self.dynamic_offsets = dynamic_offsets(&limits);
        self.pages_per_buffer = if self.dynamic_offsets {
            (UNIFORM_BLOCK_BYTES / self.stride).max(1)
        } else {
            1
        };

        for (index, pages) in self
            .pages
            .get(..self.used_pages)
            .unwrap_or_default()
            .chunks(self.pages_per_buffer)
            .enumerate()
        {
            if self
                .buffers
                .get(index)
                .is_none_or(|block| block.capacity < pages.len())
            {
                let capacity = pages.len().next_power_of_two().min(self.pages_per_buffer);
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-3d geometry transforms"),
                    size: ((capacity - 1) * self.stride + page_bytes) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iletki-3d geometry transform binding"),
                    layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffer,
                            offset: 0,
                            size: NonZeroU64::new(OBJECT_BYTES),
                        }),
                    }],
                });
                let block = ViewUniforms {
                    buffer,
                    binding,
                    capacity,
                };
                if let Some(existing) = self.buffers.get_mut(index) {
                    *existing = block;
                } else {
                    self.buffers.push(block);
                }
            }
            let Some(block) = self.buffers.get(index) else {
                continue;
            };
            let bytes = if self.stride == page_bytes || pages.len() == 1 {
                bytemuck::cast_slice(pages)
            } else {
                self.staging
                    .resize((pages.len() - 1) * self.stride + page_bytes, 0);
                for (dst, src) in self.staging.chunks_mut(self.stride).zip(pages) {
                    if let Some(page) = dst.get_mut(..page_bytes) {
                        page.copy_from_slice(bytemuck::cast_slice(src));
                    }
                }
                self.staging.as_slice()
            };
            queue.write_buffer(&block.buffer, 0, bytes);
        }
    }

    pub(crate) fn has_packed(&self) -> bool {
        self.used_pages != 0
    }

    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) fn counts(&self) -> (usize, usize) {
        (
            self.commands.len().saturating_sub(self.face_switches),
            self.used_pages.div_ceil(self.pages_per_buffer.max(1)),
        )
    }

    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) fn section_gap_vertices(&self) -> usize {
        self.section_gap_vertices
    }

    pub(crate) fn paint(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &PaintPipelines<'_>,
        picking: bool,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        self.paint_inner(pass, pipelines, picking, picking, direct);
    }

    pub(crate) fn paint_position_only(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipeline: &wgpu::RenderPipeline,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        let pipelines = PaintPipelines {
            smooth: Some(pipeline),
            flat: None,
            repeated_smooth: None,
            repeated_flat: None,
            repeated_slots: None,
            cull: None,
        };
        self.paint_inner(pass, &pipelines, true, false, direct);
    }

    fn paint_inner(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipelines: &PaintPipelines<'_>,
        position_only: bool,
        picking: bool,
        mut direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        let mut bound: Option<(usize, bool)> = None;
        let base = *pipelines;
        let mut pipelines = base;
        for command in &self.commands {
            match command {
                Draw::CullFaces(enabled) => {
                    pipelines = base.for_faces(*enabled);
                    bound = None;
                }
                Draw::Direct(index) => {
                    bound = None;
                    direct(pass, *index);
                }
                Draw::Packed {
                    geometry,
                    uniforms,
                    elements,
                    instances,
                } => {
                    let is_repeated = *instances != 0;
                    if bound != Some((*uniforms, is_repeated)) {
                        let pages_per_buffer = self.pages_per_buffer.max(1);
                        let Some(block) = self.buffers.get(*uniforms / pages_per_buffer) else {
                            continue;
                        };
                        let is_flat = geometry.kind == PageKind::IndexedFlat;
                        let slots = if is_repeated {
                            let pipeline = if is_flat {
                                pipelines.repeated_flat.or(pipelines.repeated_smooth)
                            } else {
                                pipelines.repeated_smooth
                            };
                            let (Some(pipeline), Some(slots)) =
                                (pipeline, pipelines.repeated_slots)
                            else {
                                continue;
                            };
                            pass.set_pipeline(pipeline);
                            slots
                        } else {
                            let Some(pipeline) = (if is_flat {
                                pipelines.flat.or(pipelines.smooth)
                            } else {
                                pipelines.smooth
                            }) else {
                                continue;
                            };
                            pass.set_pipeline(pipeline);
                            &geometry.slots
                        };
                        let slot_binding = if position_only {
                            geometry.vertices.bind_position(pass, None);
                            1
                        } else {
                            geometry.vertices.bind(pass, None)
                        };
                        pass.set_vertex_buffer(slot_binding, slots.slice(..));
                        let offset = [((*uniforms % pages_per_buffer) * self.stride) as u32];
                        let offsets = if self.dynamic_offsets {
                            offset.as_slice()
                        } else {
                            &[]
                        };
                        pass.set_bind_group(1, &block.binding, offsets);
                        if picking {
                            let Some(picks) = &geometry.picks else {
                                continue;
                            };
                            pass.set_vertex_buffer(slot_binding + 1, picks.slice(..));
                        }
                        if let Some(indices) = &geometry.indices {
                            pass.set_index_buffer(indices.slice(..), geometry.index_format);
                        }
                        bound = Some((*uniforms, is_repeated));
                    }
                    if geometry.indices.is_some() {
                        pass.draw_indexed(elements.clone(), 0, 0..(*instances).max(1));
                    } else {
                        pass.draw(elements.clone(), 0..(*instances).max(1));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_limits_enables_storage_megapages_for_unindexed_and_indexed() {
        let large = 256 * 1024 * 1024u64;
        for kind in [
            PageKind::Unindexed,
            PageKind::IndexedSmooth,
            PageKind::IndexedFlat,
        ] {
            let (max_v, _) = PageBuilder::compute_limits(VertexLayout::Separate, kind, true, large);
            assert_eq!(max_v, MAX_STORAGE_INDEXED_VERTICES);
            let (non_global_v, _) =
                PageBuilder::compute_limits(VertexLayout::Separate, kind, false, large);
            assert_eq!(non_global_v, MAX_VERTICES);
        }
        // `face_page_buffer_size` on virtual macOS GPUs: every page starts its own vertices.
        let small = MAX_VERTICES as u64 * 32;
        let (small_v, _) =
            PageBuilder::compute_limits(VertexLayout::Separate, PageKind::IndexedFlat, true, small);
        assert_eq!(small_v, MAX_VERTICES);
        let (edge_max_v, _) = PageBuilder::compute_limits(
            VertexLayout::CompactEdge,
            PageKind::Unindexed,
            true,
            large,
        );
        assert_eq!(edge_max_v, MAX_EDGE_PAGE_VERTICES);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::unwrap_used, clippy::indexing_slicing)]
    fn page_builder_preserves_repeated_pages_without_shattering_heterogeneous_megapages() {
        let Some(adapter) = crate::test_gpu::adapter(wgpu::PowerPreference::LowPower) else {
            return;
        };
        let (device, _queue) = crate::test_gpu::device(
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("face_batch page_builder test"),
                required_limits: adapter.limits(),
                ..Default::default()
            },
        );

        let max_buf = device.limits().max_buffer_size;

        // 1. Homogeneous small repeatable parts: stay under 65,536 vertices per page and set
        //    `repeated_elements != 0` so single-prototype instanced drawing activates.
        let proto_verts: Vec<Vertex3D> = (0..8)
            .map(|i| {
                Vertex3D::new(
                    [i as f32, (i % 3) as f32, 0.0],
                    [0.0, 0.0, 1.0],
                    [200, 100, 50, 255],
                )
            })
            .collect();
        let proto_idx: Vec<u32> = (0..36).map(|i| i % 8).collect();
        let mut builder = PageBuilder::new(
            VertexLayout::Separate,
            PageKind::IndexedFlat,
            true,
            true,
            max_buf,
        );
        let mut uploaded = Vec::new();
        // 8,500 * 8 = 68,000 > 65,536 -> must split cleanly into 2 repeated pages.
        for chunk in 0..8_500usize {
            builder.push_indexed(
                chunk,
                &proto_verts,
                &proto_idx,
                None,
                &device,
                &mut uploaded,
            );
        }
        builder.flush(&device, &mut uploaded);
        assert_eq!(uploaded.len(), 8_500);
        let first_page = match &uploaded[0].1 {
            VertexRange::Packed { page, .. } => page.clone(),
            _ => panic!("expected packed range"),
        };
        let last_page = match &uploaded[8_499].1 {
            VertexRange::Packed { page, .. } => page.clone(),
            _ => panic!("expected packed range"),
        };
        assert_eq!(first_page.repeated_elements(), 36);
        assert_eq!(last_page.repeated_elements(), 36);
        assert!(
            !Arc::ptr_eq(&first_page, &last_page),
            "homogeneous repeatable parts must flush at 64K to stay repeated"
        );

        // 2. Heterogeneous CAD batch whose FIRST chunk happens to be a small 8-vertex box
        //    followed by larger distinct meshes exceeding 65,536 total vertices must pack into ONE
        //    mega-page (via `base_vertex` shifts) instead of shattering at 64K.
        builder.reset(
            VertexLayout::Separate,
            PageKind::IndexedFlat,
            true,
            true,
            max_buf,
            wgpu::BufferUsages::empty(),
        );
        uploaded.clear();
        builder.push_indexed(0, &proto_verts, &proto_idx, None, &device, &mut uploaded);
        for chunk in 1..=20usize {
            let verts: Vec<Vertex3D> = (0..4_000)
                .map(|i| {
                    Vertex3D::new(
                        [(chunk * 100 + i) as f32, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [80, 140, 220, 255],
                    )
                })
                .collect();
            let idx: Vec<u32> = (0..4_000).collect();
            builder.push_indexed(chunk, &verts, &idx, None, &device, &mut uploaded);
        }
        builder.flush(&device, &mut uploaded);
        assert_eq!(uploaded.len(), 21);
        let mega_first = match &uploaded[0].1 {
            VertexRange::Packed { page, .. } => page.clone(),
            _ => panic!("expected packed range"),
        };
        let mega_last = match &uploaded[20].1 {
            VertexRange::Packed {
                page, base_vertex, ..
            } => {
                assert!(
                    *base_vertex > 0,
                    "expected shifted base_vertex in mega-page"
                );
                page.clone()
            }
            _ => panic!("expected packed range"),
        };
        assert_eq!(mega_first.repeated_elements(), 0);
        assert!(
            Arc::ptr_eq(&mega_first, &mega_last),
            "heterogeneous chunks exceeding 64K must stay in one storage mega-page"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::unwrap_used, clippy::indexing_slicing)]
    fn pack_and_upload_stream_matches_page_builder_for_serial_and_parallel_strips() {
        fn read_gpu_bytes(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            src: &wgpu::Buffer,
        ) -> Vec<u8> {
            let size = src.size();
            let dst = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("face_batch test readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(src, 0, &dst, 0, size);
            queue.submit(Some(enc.finish()));
            let slice = dst.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(60)),
                })
                .unwrap();
            rx.try_recv().unwrap().unwrap();
            let data = slice.get_mapped_range().unwrap().to_vec();
            dst.unmap();
            data
        }

        let Some(adapter) = crate::test_gpu::adapter(wgpu::PowerPreference::LowPower) else {
            return;
        };
        let (device, queue) = crate::test_gpu::device(
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("face_batch pack_and_upload_stream test"),
                required_limits: adapter.limits(),
                ..Default::default()
            },
        );

        let max_buf = device.limits().max_buffer_size;

        // 1. Repeated 64K split parity (8,500 identical 8-vertex boxes -> 2 repeated pages).
        let proto_verts: Vec<Vertex3D> = (0..8)
            .map(|i| {
                Vertex3D::new(
                    [i as f32, (i % 3) as f32, 0.0],
                    [0.0, 0.0, 1.0],
                    [200, 100, 50, 255],
                )
            })
            .collect();
        let proto_idx: Vec<u32> = (0..36).map(|i| i % 8).collect();
        let rep_inputs: Vec<PackChunkInput<'_>> = (0..8_500usize)
            .map(|chunk| PackChunkInput {
                chunk,
                vertices: &proto_verts,
                indices: Some(&proto_idx),
                picks: None,
            })
            .collect();
        let rep_cfg = PackStreamConfig {
            layout: VertexLayout::Separate,
            kind: PageKind::IndexedFlat,
            repeatable: true,
            global_slots: true,
            max_buffer_size: max_buf,
            extra_usage: wgpu::BufferUsages::COPY_SRC,
        };
        let mut ref_rep = Vec::new();
        let mut pb = PageBuilder::new(
            rep_cfg.layout,
            rep_cfg.kind,
            rep_cfg.repeatable,
            rep_cfg.global_slots,
            rep_cfg.max_buffer_size,
        );
        pb.reset(
            rep_cfg.layout,
            rep_cfg.kind,
            rep_cfg.repeatable,
            rep_cfg.global_slots,
            rep_cfg.max_buffer_size,
            rep_cfg.extra_usage,
        );
        for inp in &rep_inputs {
            pb.push_indexed(
                inp.chunk,
                inp.vertices,
                inp.indices.unwrap(),
                inp.picks,
                &device,
                &mut ref_rep,
            );
        }
        pb.flush(&device, &mut ref_rep);

        for workers in [1usize, 4usize] {
            let mut got = Vec::new();
            pack_and_upload_stream(&device, rep_cfg, &rep_inputs, workers, &mut got);
            assert_eq!(got.len(), ref_rep.len());
            for ((rc, rv), (gc, gv)) in ref_rep.iter().zip(&got) {
                assert_eq!(rc, gc);
                let (
                    VertexRange::Packed {
                        page: rp,
                        elements: re,
                        base_vertex: rb,
                        slot: rs,
                    },
                    VertexRange::Packed {
                        page: gp,
                        elements: ge,
                        base_vertex: gb,
                        slot: gs,
                    },
                ) = (rv, gv)
                else {
                    panic!("expected packed range");
                };
                assert_eq!(re, ge);
                assert_eq!(rb, gb);
                assert_eq!(rs, gs);
                assert_eq!(rp.repeated_elements(), gp.repeated_elements());
            }
        }

        // 2. Heterogeneous mega-page (>64K vertices, mixed picks, odd index counts) on both
        //    Separate indexed and Interleaved unindexed layouts: verify byte-for-byte GPU match.
        let mut hetero_verts: Vec<Vec<Vertex3D>> = Vec::new();
        let mut hetero_idx: Vec<Vec<u32>> = Vec::new();
        let mut hetero_picks: Vec<Option<Vec<[u32; 2]>>> = Vec::new();
        for c in 0..24usize {
            let n = if c == 0 { 8 } else { 3_600 + (c % 5) * 123 };
            let verts: Vec<Vertex3D> = (0..n)
                .map(|i| {
                    Vertex3D::new(
                        [(c * 1000 + i) as f32, (i % 7) as f32, (c % 3) as f32],
                        [0.0, 1.0, 0.0],
                        [(c * 11) as u8, (i * 3) as u8, 180, 255],
                    )
                })
                .collect();
            let idx_len = if c % 2 == 0 { 9 } else { n };
            let idx: Vec<u32> = (0..idx_len).map(|i| (i % n) as u32).collect();
            let picks = (c % 3 == 1).then(|| {
                (0..n)
                    .map(|i| [c as u32 + 1, i as u32 + 7])
                    .collect::<Vec<_>>()
            });
            hetero_verts.push(verts);
            hetero_idx.push(idx);
            hetero_picks.push(picks);
        }

        for (layout, kind) in [
            (VertexLayout::Separate, PageKind::IndexedSmooth),
            (VertexLayout::Interleaved, PageKind::Unindexed),
            (VertexLayout::CompactEdge, PageKind::Unindexed),
        ] {
            let cfg = PackStreamConfig {
                layout,
                kind,
                repeatable: true,
                global_slots: true,
                max_buffer_size: max_buf,
                extra_usage: wgpu::BufferUsages::COPY_SRC,
            };
            let inputs: Vec<PackChunkInput<'_>> = (0..hetero_verts.len())
                .map(|c| PackChunkInput {
                    chunk: c * 3 + 2,
                    vertices: &hetero_verts[c],
                    indices: (kind != PageKind::Unindexed).then_some(hetero_idx[c].as_slice()),
                    picks: hetero_picks[c].as_deref(),
                })
                .collect();
            let mut ref_out = Vec::new();
            let mut builder = PageBuilder::new(
                cfg.layout,
                cfg.kind,
                cfg.repeatable,
                cfg.global_slots,
                cfg.max_buffer_size,
            );
            builder.reset(
                cfg.layout,
                cfg.kind,
                cfg.repeatable,
                cfg.global_slots,
                cfg.max_buffer_size,
                cfg.extra_usage,
            );
            for inp in &inputs {
                if kind == PageKind::Unindexed {
                    builder.push(inp.chunk, inp.vertices, inp.picks, &device, &mut ref_out);
                } else {
                    builder.push_indexed(
                        inp.chunk,
                        inp.vertices,
                        inp.indices.unwrap(),
                        inp.picks,
                        &device,
                        &mut ref_out,
                    );
                }
            }
            builder.flush(&device, &mut ref_out);

            let ref_page = match &ref_out[0].1 {
                VertexRange::Packed { page, .. } => page.clone(),
                _ => panic!("expected packed range"),
            };
            let ref_slots = read_gpu_bytes(&device, &queue, &ref_page.slots);

            for workers in [1usize, 4usize] {
                let mut got = Vec::new();
                pack_and_upload_stream(&device, cfg, &inputs, workers, &mut got);
                assert_eq!(got.len(), ref_out.len());
                for ((rc, rv), (gc, gv)) in ref_out.iter().zip(&got) {
                    assert_eq!(rc, gc);
                    let (
                        VertexRange::Packed {
                            elements: re,
                            base_vertex: rb,
                            slot: rs,
                            ..
                        },
                        VertexRange::Packed {
                            elements: ge,
                            base_vertex: gb,
                            slot: gs,
                            ..
                        },
                    ) = (rv, gv)
                    else {
                        panic!("expected packed range");
                    };
                    assert_eq!(re, ge);
                    assert_eq!(rb, gb);
                    assert_eq!(rs, gs);
                }
                let got_page = match &got[0].1 {
                    VertexRange::Packed { page, .. } => page.clone(),
                    _ => panic!("expected packed range"),
                };
                assert_eq!(got_page.picks.is_some(), ref_page.picks.is_some());
                assert_eq!(
                    read_gpu_bytes(&device, &queue, &got_page.slots),
                    ref_slots,
                    "slot buffers must match byte-for-byte (workers={workers})"
                );
                match (&ref_page.vertices, &got_page.vertices) {
                    (VertexBuffers::Interleaved(rb), VertexBuffers::Interleaved(gb)) => {
                        assert_eq!(
                            read_gpu_bytes(&device, &queue, gb),
                            read_gpu_bytes(&device, &queue, rb),
                            "interleaved vertex buffers must match (workers={workers})"
                        );
                    }
                    (VertexBuffers::Separate([rp, ra]), VertexBuffers::Separate([gp, ga])) => {
                        assert_eq!(
                            read_gpu_bytes(&device, &queue, gp),
                            read_gpu_bytes(&device, &queue, rp),
                            "position buffers must match (workers={workers})"
                        );
                        assert_eq!(
                            read_gpu_bytes(&device, &queue, ga),
                            read_gpu_bytes(&device, &queue, ra),
                            "attribute buffers must match (workers={workers})"
                        );
                    }
                    (VertexBuffers::CompactEdge(rb), VertexBuffers::CompactEdge(gb)) => {
                        assert_eq!(
                            read_gpu_bytes(&device, &queue, gb),
                            read_gpu_bytes(&device, &queue, rb),
                            "compact edge buffers must match (workers={workers})"
                        );
                    }
                    _ => panic!("mismatched vertex layouts"),
                }
            }

            // Also verify CPU `fill_strip` indices and picks against `PageBuilder`'s contract.
            let planned = plan_stream_pages(cfg, &inputs);
            assert_eq!(planned.len(), 1);
            let page = &planned[0];
            let mut pos = vec![[0u8; 12]; page.total_verts];
            let mut attrs = vec![[0u8; 16]; page.total_verts];
            let mut indices = vec![[0u8; 2]; page.total_indices];
            let mut slots = vec![[0u8; 4]; page.total_verts];
            let mut picks = vec![[0u32; 2]; page.total_verts];
            fill_strip(
                &inputs,
                StripSlices {
                    entries: &page.entries,
                    interleaved: None,
                    positions: Some(wgpu::WriteOnly::from_mut(pos.as_mut_slice())),
                    attrs: Some(wgpu::WriteOnly::from_mut(attrs.as_mut_slice())),
                    compact_edges: None,
                    indices: (kind != PageKind::Unindexed)
                        .then_some(wgpu::WriteOnly::from_mut(indices.as_mut_slice())),
                    slots: wgpu::WriteOnly::from_mut(slots.as_mut_slice()),
                    picks: page.has_picks.then_some(wgpu::WriteOnly::from_mut(
                        bytemuck::cast_slice_mut(picks.as_mut_slice()),
                    )),
                },
            );
            // Spot-check a chunk with picks (chunk index 1 -> c=1) and one without (c=0).
            assert_eq!(&picks[0..8], &[[0, 0]; 8]);
            assert_eq!(picks[8], [2, 7]);
            if kind != PageKind::Unindexed {
                assert_eq!(u16::from_ne_bytes(indices[0]), 0);
                assert_eq!(u16::from_ne_bytes(indices[8]), 0); // 8 % 8 == 0
            }
        }
    }
}
