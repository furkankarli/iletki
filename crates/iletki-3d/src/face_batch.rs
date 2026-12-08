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

// The matching WGSL uniform array is 4 KiB, within the WebGPU uniform binding limit.
pub(crate) const OBJECTS: usize = 256;
pub(crate) const MAX_VERTICES: usize = 65_536;
// Mega-page vertex/index ceilings for storage-backed indexed pages using u16 indices + base_vertex.
// Still bounded per device by `max_buffer_size / 32` (vertices) and `max_buffer_size / 4` (indices),
// keeping every buffer <= 128 MiB on standard 256 MiB WebGPU limits while cutting page count 4x on
// 100M-triangle scenes.
const MAX_STORAGE_INDEXED_VERTICES: usize = 8_388_608;
const MAX_STORAGE_INDEXED_INDICES: usize = 67_108_864;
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
            Self::Separate => size_of::<[f32; 3]>() as u64,
        }
    }
}

pub(crate) enum VertexBuffers {
    Interleaved(wgpu::Buffer),
    Separate([wgpu::Buffer; 2]),
}

impl VertexBuffers {
    pub(crate) fn upload(
        device: &wgpu::Device,
        layout: VertexLayout,
        vertices: &[Vertex3D],
    ) -> Self {
        Self::upload_with(device, layout, vertices, wgpu::BufferUsages::empty())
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
            VertexLayout::Separate => {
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

    /// The position buffer and the buffer holding colours (the same buffer when interleaved),
    /// and whether they are interleaved [`Vertex3D`]s.
    pub(crate) fn storage_views(&self) -> (&wgpu::Buffer, &wgpu::Buffer, bool) {
        match self {
            Self::Interleaved(buffer) => (buffer, buffer, true),
            Self::Separate([positions, attrs]) => (positions, attrs, false),
        }
    }

    fn bind_position(&self, pass: &mut wgpu::RenderPass<'_>, vertices: Option<&Range<u32>>) {
        let (buffer, layout) = match self {
            Self::Interleaved(buffer) => (buffer, VertexLayout::Interleaved),
            Self::Separate(buffers) => {
                let [positions, _] = buffers;
                (positions, VertexLayout::Separate)
            }
        };
        bind_vertices(pass, 0, buffer, layout.position_stride(), vertices);
    }

    /// Binds mesh attributes and returns the next available binding.
    fn bind(&self, pass: &mut wgpu::RenderPass<'_>, vertices: Option<&Range<u32>>) -> u32 {
        self.bind_position(pass, vertices);
        match self {
            Self::Interleaved(_) => 1,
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
        }
    }

    /// Binds mesh attributes into a [`wgpu::RenderBundleEncoder`] and returns the next available
    /// vertex buffer slot.
    fn bind_bundle<'a>(&'a self, enc: &mut wgpu::RenderBundleEncoder<'a>) -> u32 {
        match self {
            Self::Interleaved(buffer) => {
                enc.set_vertex_buffer(0, buffer.slice(..));
                1
            }
            Self::Separate(buffers) => {
                let [positions, attrs] = buffers;
                enc.set_vertex_buffer(0, positions.slice(..));
                enc.set_vertex_buffer(1, attrs.slice(..));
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
    slots: wgpu::Buffer,
    picks: Option<wgpu::Buffer>,
    kind: PageKind,
    repeated_elements: u32,
    repeated_chunk_ids: Option<wgpu::Buffer>,
}

impl GeometryPage {
    pub(crate) fn kind(&self) -> PageKind {
        self.kind
    }

    pub(crate) fn indices(&self) -> Option<&wgpu::Buffer> {
        self.indices.as_ref()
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

    pub(crate) fn repeated_elements(&self) -> u32 {
        self.repeated_elements
    }

    pub(crate) fn repeated_chunk_ids(&self) -> Option<&wgpu::Buffer> {
        self.repeated_chunk_ids.as_ref()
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
    Packed {
        page: Arc<GeometryPage>,
        /// Vertex range for unindexed pages; index range for indexed pages.
        elements: Range<u32>,
        /// Base vertex offset for indexed mega-pages (`0` for unindexed, direct-65k, and repeated pages).
        base_vertex: i32,
        slot: usize,
    },
}

impl VertexRange {
    pub(crate) fn is_flat(&self) -> bool {
        match self {
            Self::Direct(_) => false,
            Self::DirectIndexed { flat, .. } => *flat,
            Self::Packed { page, .. } => page.kind == PageKind::IndexedFlat,
        }
    }

    pub(crate) fn is_direct(&self) -> bool {
        matches!(self, Self::Direct(_) | Self::DirectIndexed { .. })
    }

    pub(crate) fn repeats(&self) -> bool {
        matches!(self, Self::Packed { page, .. } if page.repeated_elements != 0)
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
                buffers.bind(pass, None);
                pass.draw(0..count, instances);
            }
            Self::DirectIndexed {
                vertices,
                indices,
                index_format,
                index_count,
                ..
            } => {
                vertices.bind(pass, None);
                pass.set_index_buffer(indices.slice(..), *index_format);
                pass.draw_indexed(0..*index_count, 0, instances);
            }
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind(pass, None);
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(elements.clone(), *base_vertex, instances);
                } else {
                    page.vertices.bind(pass, Some(elements));
                    pass.draw(0..count, instances);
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
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                if let Some(indices) = &page.indices {
                    page.vertices.bind_position(pass, None);
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(elements.clone(), *base_vertex, 0..1);
                } else {
                    page.vertices.bind_position(pass, Some(elements));
                    pass.draw(0..count, 0..1);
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
            Self::Packed {
                page,
                elements,
                base_vertex,
                ..
            } => {
                let Some(picks) = &page.picks else {
                    return;
                };
                if let Some(indices) = &page.indices {
                    page.vertices.bind_position(pass, None);
                    pass.set_vertex_buffer(1, picks.slice(..));
                    pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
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

impl PageBuilder {
    fn compute_limits(kind: PageKind, global_slots: bool, max_buffer_size: u64) -> (usize, usize) {
        if global_slots {
            // Separate layout max buffer is ShadeAttributes (16 B/vert); interleaved is 28 B/vert.
            let vert_budget = usize::try_from(max_buffer_size / 32).unwrap_or(MAX_VERTICES);
            let max_verts = vert_budget.clamp(MAX_VERTICES, MAX_STORAGE_INDEXED_VERTICES);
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
            Self::compute_limits(kind, global_slots, max_buffer_size);
        Self {
            vertices: Vec::new(),
            positions: Vec::new(),
            attrs: Vec::new(),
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
            Self::compute_limits(kind, global_slots, max_buffer_size);
        self.vertices.clear();
        self.positions.clear();
        self.attrs.clear();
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
        self.indices = Vec::new();
        self.slots = Vec::new();
        self.picks = Vec::new();
        self.objects = Vec::new();
    }

    /// Pre-reserves scratch capacity for an incoming upload batch (capped to one page's limit)
    /// to avoid repeated `Vec` reallocations on large `UNLIMITED` uploads.
    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
    pub(crate) fn reserve_for_batch(&mut self, verts: usize, indices: usize, picks: usize) {
        let v_cap = verts.min(self.max_page_vertices);
        if v_cap > 0 {
            match self.layout {
                VertexLayout::Interleaved => {
                    if self.vertices.capacity() < v_cap {
                        self.vertices
                            .reserve(v_cap.saturating_sub(self.vertices.len()));
                    }
                }
                VertexLayout::Separate => {
                    if self.positions.capacity() < v_cap {
                        self.positions
                            .reserve(v_cap.saturating_sub(self.positions.len()));
                    }
                    if self.attrs.capacity() < v_cap {
                        self.attrs.reserve(v_cap.saturating_sub(self.attrs.len()));
                    }
                }
            }
            if self.slots.capacity() < v_cap {
                self.slots.reserve(v_cap.saturating_sub(self.slots.len()));
            }
        }
        let i_cap = indices.min(self.max_page_indices);
        if i_cap > 0 && self.indices.capacity() < i_cap {
            self.indices
                .reserve(i_cap.saturating_sub(self.indices.len()));
        }
        let p_cap = picks.min(self.max_page_vertices);
        if p_cap > 0 && self.picks.capacity() < p_cap {
            self.picks.reserve(p_cap.saturating_sub(self.picks.len()));
        }
    }

    #[inline]
    fn vertex_len(&self) -> usize {
        match self.layout {
            VertexLayout::Interleaved => self.vertices.len(),
            VertexLayout::Separate => self.positions.len(),
        }
    }

    #[inline]
    fn extend_vertices(&mut self, vertices: &[Vertex3D]) {
        match self.layout {
            VertexLayout::Interleaved => self.vertices.extend_from_slice(vertices),
            VertexLayout::Separate => {
                self.positions.extend(vertices.iter().map(|v| v.position));
                self.attrs.extend(vertices.iter().map(|v| ShadeAttributes {
                    normal: v.normal,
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
            VertexLayout::Separate => {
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
            VertexLayout::Separate => VertexBuffers::upload_separate_slices(
                device,
                &self.positions,
                &self.attrs,
                self.extra_usage,
            ),
        };
        let page = Arc::new(GeometryPage {
            vertices: vertex_buffers,
            indices,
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
            kind: self.kind,
            repeated_elements,
            repeated_chunk_ids,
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
        self.indices.clear();
        self.slots.clear();
        self.picks.clear();
        self.current_base_vertex = 0;
        self.all_identical = false;
    }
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

pub(crate) struct PaintPipelines<'a> {
    pub(crate) smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) flat: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_smooth: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_flat: Option<&'a wgpu::RenderPipeline>,
    pub(crate) repeated_slots: Option<&'a wgpu::Buffer>,
    pub(crate) cull: Option<CullFacePipelines<'a>>,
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
}

enum Draw {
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
            self.commands.len(),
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
        for command in &self.commands {
            match command {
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
                            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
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
            let (max_v, _) = PageBuilder::compute_limits(kind, true, large);
            assert_eq!(max_v, MAX_STORAGE_INDEXED_VERTICES);
            let (non_global_v, _) = PageBuilder::compute_limits(kind, false, large);
            assert_eq!(non_global_v, MAX_VERTICES);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[allow(clippy::unwrap_used, clippy::indexing_slicing)]
    fn page_builder_preserves_repeated_pages_without_shattering_heterogeneous_megapages() {
        use std::future::Future;
        use std::pin::Pin;
        use std::task::{Context, Poll, Waker};

        fn block_on<F: Future>(fut: F) -> F::Output {
            let mut boxed: Pin<Box<F>> = Box::pin(fut);
            let mut cx = Context::from_waker(Waker::noop());
            loop {
                if let Poll::Ready(v) = boxed.as_mut().poll(&mut cx) {
                    return v;
                }
                std::thread::yield_now();
            }
        }

        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) else {
            return;
        };
        let Ok((device, _queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("face_batch page_builder test"),
            required_limits: adapter.limits(),
            ..Default::default()
        })) else {
            return;
        };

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
}
