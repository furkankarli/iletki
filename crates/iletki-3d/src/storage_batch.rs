//! Persistent storage-buffer chunk transforms and retained per-viewport draw lists.
//!
//! Capability-gated to backends that support read-only vertex-stage storage buffers (Vulkan, DX12,
//! Metal and WebGPU core). OpenGL / WebGL2 keep the 256-entry uniform fallback path in
//! [`crate::face_batch`].

use crate::face_batch::{GeometryPage, PageKind, PaintPipelines, VertexRange};
use crate::material::{MAX_MATERIAL_ID, MaterialGpu, MaterialId, MaterialTable};
use bytemuck::{Pod, Zeroable};
use iletki_core::Vec3;
use iletki_wgpu::cull::{
    DRAW_INDEXED_INDIRECT_STRIDE as DRAW_INDEXED_STRIDE,
    DRAW_INDIRECT_STRIDE as DRAW_NON_INDEXED_STRIDE, DrawIndexedIndirectArgs, DrawIndirectArgs,
    in_q32_range, supports_vertex_storage, to_q32_32,
};
use iletki_wgpu::wgpu;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;

pub(crate) use iletki_wgpu::cull::ViewCameraOrigin;

const MIN_TRANSFORM_CAPACITY: usize = 256;
// Bound the extra vertex work bridged across clipped gaps in raster section mode.
const MAX_SECTION_GAP_ELEMENTS: u32 = 256;
// Merge nearby dirty transform writes (up to 16 entries = 768 B) to avoid many tiny queue writes
// without turning sparse strided edits into multi-megabyte uploads.
const DIRTY_SPAN_GAP: usize = 16;
// Threshold at which unordered masks pack into per-page multi-draw indirect buffers.
const MIN_INDIRECT_DRAWS: usize = 32;

/// Chunk flag bit indicating per-chunk CAD ghost translucency.
pub(crate) const CHUNK_FLAG_GHOST: u32 = 1 << 2;

/// Packs a per-chunk opacity in `[0.0, 1.0]` into 5 bits (`0` = exact `1.0`, `1..=31` = `(k - 1) / 30.0`).
#[inline]
pub(crate) fn pack_chunk_opacity(opacity: f32) -> u32 {
    if !opacity.is_finite() || opacity >= 0.999 {
        return 0;
    }
    let clamped = opacity.clamp(0.0, 1.0);
    let step = (clamped * 30.0).round().clamp(0.0, 30.0) as u32;
    step.saturating_add(1)
}

/// Per-chunk rotation and colour-source state stored next to the Q32.32 origin.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct ChunkGpuExtra {
    /// `f32` unit quaternion, `Some` only for rotated chunks.
    pub(crate) rotation: Option<[f32; 4]>,
    /// Vertex colour bytes are palette indices.
    pub(crate) palette: bool,
}

/// [`ChunkTransformGpu::object_flags`] bits, equal to the `ObjectUniforms::flags` bits.
pub(crate) const CHUNK_OBJECT_ROTATED: u32 = 1 << 0;
pub(crate) const CHUNK_OBJECT_PALETTE: u32 = 1 << 1;

/// Per-chunk persistent GPU transform entry (`@group(1) @binding(2)`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct ChunkTransformGpu {
    pub(crate) whole: [i32; 3],
    /// `ObjectUniforms::flags` bits: rotated, palette colours (chunks are never scaled).
    pub(crate) object_flags: u32,
    pub(crate) frac: [u32; 3],
    /// Bit 0 = visible (`1` = drawn, `0` = clipped by vertex shader); bit 1 = pickable;
    /// bit 2 = ghost; bits 3..=7 = 5-bit quantized opacity (`0` = 1.0, `1..=31` = `(k-1)/30`);
    /// bits 8..=31 = 24-bit [`MaterialId`] index.
    pub(crate) flags: u32,
    /// Unit quaternion `(x, y, z, w)`, read only when [`CHUNK_OBJECT_ROTATED`] is set.
    pub(crate) rotation: [f32; 4],
}

impl ChunkTransformGpu {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        origin_rel: Vec3,
        visible: bool,
        pickable: bool,
        ghost: bool,
        opacity: f32,
        material_id: MaterialId,
        extra: ChunkGpuExtra,
    ) -> Self {
        let (wx, fx) = to_q32_32(origin_rel.x);
        let (wy, fy) = to_q32_32(origin_rel.y);
        let (wz, fz) = to_q32_32(origin_rel.z);
        let ghost_bit = if ghost { CHUNK_FLAG_GHOST } else { 0 };
        let op_bits = (pack_chunk_opacity(opacity) & 31) << 3;
        let mat_bits = (material_id.index().min(MAX_MATERIAL_ID)) << 8;
        let object_flags = (if extra.rotation.is_some() {
            CHUNK_OBJECT_ROTATED
        } else {
            0
        }) | (if extra.palette {
            CHUNK_OBJECT_PALETTE
        } else {
            0
        });
        Self {
            whole: [wx, wy, wz],
            object_flags,
            frac: [fx, fy, fz],
            flags: u32::from(visible) | (u32::from(pickable) << 1) | ghost_bit | op_bits | mat_bits,
            rotation: extra.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]),
        }
    }
}

/// Returns the storage-transform WGSL source prepended with the shared Q32.32 subtraction helper.
pub(crate) fn storage_wgsl() -> String {
    format!(
        "{}\n{}",
        iletki_wgpu::cull::Q32_SUB_WGSL,
        include_str!("shaders/mesh3d_storage.wgsl")
    )
}

/// Returns whether `device` supports vertex-stage storage buffers for chunk transforms.
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    supports_vertex_storage(device)
}

pub(crate) fn bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iletki-3d storage transforms layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ViewCameraOrigin>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ChunkTransformGpu>() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Bind group layout adding persistent read-only [`MaterialGpu`] storage at `@binding(3)` for
/// scenes with custom materials (zero extra bind-group switches in the hot draw loop).
pub(crate) fn bind_layout_with_materials(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iletki-3d storage transforms + materials layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ViewCameraOrigin>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ChunkTransformGpu>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<MaterialGpu>() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Persistent GPU storage buffer holding every chunk's Q32.32 fixed-point origin and visibility.
#[derive(Default)]
pub(crate) struct ChunkTransformTable {
    anchor: Option<Vec3>,
    out_of_range: bool,
    cpu: Vec<ChunkTransformGpu>,
    extras: Vec<ChunkGpuExtra>,
    dirty: Vec<usize>,
    dirty_flags: Vec<bool>,
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    generation: u64,
}

impl ChunkTransformTable {
    fn max_capacity(device: &wgpu::Device) -> usize {
        let limits = device.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        usize::try_from(bytes / size_of::<ChunkTransformGpu>() as u64).unwrap_or(usize::MAX)
    }

    pub(crate) fn fits_binding(&self, device: &wgpu::Device) -> bool {
        self.cpu.len().max(1) <= Self::max_capacity(device)
    }

    pub(crate) fn anchor(&self) -> Vec3 {
        self.anchor.unwrap_or(Vec3::ZERO)
    }

    pub(crate) fn in_range_for_camera(&self, camera_pos: Vec3) -> bool {
        !self.out_of_range && in_q32_range(camera_pos - self.anchor())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mark_chunk(
        &mut self,
        index: usize,
        origin: Vec3,
        visible: bool,
        pickable: bool,
        ghost: bool,
        opacity: f32,
        material_id: MaterialId,
    ) {
        if self.anchor.is_none() && origin.is_finite() {
            self.anchor = Some(origin);
        }
        let rel = origin - self.anchor();
        if !in_q32_range(rel) {
            self.out_of_range = true;
        }
        self.set_raw(
            index,
            ChunkTransformGpu::new(
                rel,
                visible,
                pickable,
                ghost,
                opacity,
                material_id,
                self.extras.get(index).copied().unwrap_or_default(),
            ),
        );
    }

    pub(crate) fn clear_chunk(&mut self, index: usize) {
        if let Some(extra) = self.extras.get_mut(index) {
            *extra = ChunkGpuExtra::default();
        }
        self.set_raw(index, ChunkTransformGpu::default());
    }

    /// Records the rotation and colour source used by the next [`Self::mark_chunk`] of `index`.
    pub(crate) fn set_extra(&mut self, index: usize, extra: ChunkGpuExtra) {
        if index >= self.extras.len() {
            if extra == ChunkGpuExtra::default() {
                return;
            }
            self.extras
                .resize(index.saturating_add(1), ChunkGpuExtra::default());
        }
        if let Some(slot) = self.extras.get_mut(index) {
            *slot = extra;
        }
    }

    fn set_raw(&mut self, index: usize, transform: ChunkTransformGpu) {
        if index >= self.cpu.len() {
            let new_len = index.saturating_add(1);
            self.cpu.resize(new_len, ChunkTransformGpu::default());
            self.dirty_flags.resize(new_len, false);
        }
        if let Some(slot) = self.cpu.get_mut(index) {
            *slot = transform;
        }
        if let Some(flag) = self.dirty_flags.get_mut(index)
            && !*flag
        {
            *flag = true;
            self.dirty.push(index);
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// Synchronizes only modified chunk transforms to the GPU buffer.
    pub(crate) fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let needed = self.cpu.len().max(1);
        let reallocate = self.buffer.is_none() || self.capacity < needed;
        if reallocate {
            let stride = size_of::<ChunkTransformGpu>() as u64;
            // Spare capacity must not turn a table that fits into an invalid storage binding.
            let capacity = needed
                .max(MIN_TRANSFORM_CAPACITY)
                .checked_next_power_of_two()
                .unwrap_or(needed)
                .min(Self::max_capacity(device));
            let byte_size = (capacity as u64).saturating_mul(stride);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d chunk transforms storage"),
                size: byte_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !self.cpu.is_empty() {
                queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&self.cpu));
            }
            self.buffer = Some(buffer);
            self.capacity = capacity;
            self.generation = self.generation.wrapping_add(1);
            for idx in self.dirty.drain(..) {
                if let Some(flag) = self.dirty_flags.get_mut(idx) {
                    *flag = false;
                }
            }
            return;
        }

        if self.dirty.is_empty() {
            return;
        }
        let Some(buffer) = &self.buffer else {
            return;
        };

        // Coalesce contiguous or nearby dirty spans into minimal queue.write_buffer calls.
        let gap_limit = if self.dirty.len() > 16 {
            DIRTY_SPAN_GAP
        } else {
            0
        };
        self.dirty.sort_unstable();
        let mut span_start: Option<usize> = None;
        let mut span_end: usize = 0;
        let stride = size_of::<ChunkTransformGpu>() as u64;

        let flush_span = |start: usize, end: usize| {
            if let Some(slice) = self.cpu.get(start..end) {
                queue.write_buffer(buffer, (start as u64) * stride, bytemuck::cast_slice(slice));
            }
        };

        for idx in self.dirty.drain(..) {
            if let Some(flag) = self.dirty_flags.get_mut(idx) {
                *flag = false;
            }
            match span_start {
                Some(_) if idx <= span_end.saturating_add(gap_limit) => {
                    span_end = idx + 1;
                }
                Some(start) => {
                    flush_span(start, span_end);
                    span_start = Some(idx);
                    span_end = idx + 1;
                }
                None => {
                    span_start = Some(idx);
                    span_end = idx + 1;
                }
            }
        }
        if let Some(start) = span_start {
            flush_span(start, span_end);
        }
    }
}

/// Per-viewport uniform + bind group referencing the shared [`ChunkTransformTable`] and optional
/// persistent [`MaterialTable`].
pub(crate) struct StorageViewBinding {
    origin_buf: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    bound_generation: u64,
    material_bind_group: Option<wgpu::BindGroup>,
    bound_material_transform_gen: u64,
    bound_material_gen: u64,
    last_origin: Option<ViewCameraOrigin>,
}

impl StorageViewBinding {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let origin_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d view camera origin"),
            size: size_of::<ViewCameraOrigin>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            origin_buf,
            bind_group: None,
            bound_generation: 0,
            material_bind_group: None,
            bound_material_transform_gen: 0,
            bound_material_gen: 0,
            last_origin: None,
        }
    }

    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        table: &ChunkTransformTable,
        camera_pos: Vec3,
    ) {
        let origin = ViewCameraOrigin::from_vec3(camera_pos - table.anchor());
        let changed = self
            .last_origin
            .is_none_or(|prev| bytemuck::bytes_of(&prev) != bytemuck::bytes_of(&origin));
        if changed {
            queue.write_buffer(&self.origin_buf, 0, bytemuck::bytes_of(&origin));
            self.last_origin = Some(origin);
        }
        if (self.bind_group.is_none() || self.bound_generation != table.generation())
            && let Some(transforms_buf) = table.buffer()
        {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d storage view binding"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.origin_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: transforms_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bound_generation = table.generation();
        }
    }

    pub(crate) fn update_materials(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        table: &ChunkTransformTable,
        materials: &MaterialTable,
    ) {
        if !materials.has_custom_materials() {
            self.material_bind_group = None;
            return;
        }
        if (self.material_bind_group.is_none()
            || self.bound_material_transform_gen != table.generation()
            || self.bound_material_gen != materials.ssbo_generation())
            && let (Some(transforms_buf), Some(materials_buf)) = (table.buffer(), materials.ssbo())
        {
            self.material_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d storage view + materials binding"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.origin_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: transforms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: materials_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bound_material_transform_gen = table.generation();
            self.bound_material_gen = materials.ssbo_generation();
        }
    }

    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }

    pub(crate) fn material_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.material_bind_group.as_ref()
    }
}

struct IndirectPageGroup {
    geometry: Arc<GeometryPage>,
    indexed: bool,
    first_arg: u32,
    arg_count: u32,
}

struct RepeatedMaskGroup {
    geometry: Arc<GeometryPage>,
    elements: u32,
    indexed: bool,
    first_instance: u32,
    instance_count: u32,
}

#[derive(Default)]
struct IndirectMaskState {
    active: bool,
    direct: Vec<usize>,
    groups: Vec<IndirectPageGroup>,
    indexed_args: Vec<DrawIndexedIndirectArgs>,
    non_indexed_args: Vec<DrawIndirectArgs>,
    indexed_buf: Option<wgpu::Buffer>,
    indexed_capacity: usize,
    non_indexed_buf: Option<wgpu::Buffer>,
    non_indexed_capacity: usize,
    // Instanced mask groups for repeated geometry pages (1 draw call per page).
    rep_groups: Vec<RepeatedMaskGroup>,
    rep_entries: Vec<(u32, u32)>,
    rep_chunk_ids: Vec<u32>,
    rep_counts: Vec<u32>,
    rep_offsets: Vec<u32>,
    rep_buf: Option<wgpu::Buffer>,
    rep_capacity: usize,
    // Reusable scratch for zero-per-chunk-Arc::clone unordered mask builds: (page_idx, base_vertex, start, end).
    page_table: Vec<Arc<GeometryPage>>,
    page_index: HashMap<usize, u32>,
    raw_ranges: Vec<(u32, i32, u32, u32)>,
}

impl IndirectMaskState {
    fn reset(&mut self) {
        self.active = false;
        self.direct.clear();
        self.groups.clear();
        self.indexed_args.clear();
        self.non_indexed_args.clear();
        self.rep_groups.clear();
        self.rep_entries.clear();
        self.rep_chunk_ids.clear();
        self.page_table.clear();
        self.page_index.clear();
        self.raw_ranges.clear();
    }
}

/// Instanced picking pipelines for repeated / prototype storage geometry.
#[derive(Clone, Copy, Default)]
pub(crate) struct RepeatedPickPipelines<'a> {
    /// Per-vertex prototype pick IDs only (`slot`: instance, `id`: vertex).
    pub(crate) vert: Option<&'a wgpu::RenderPipeline>,
    /// Per-instance uniform pick IDs only (`slot`: instance, `id`: instance).
    pub(crate) inst: Option<&'a wgpu::RenderPipeline>,
    /// Composed per-instance + per-vertex pick IDs (`slot`: instance, `inst_id`: instance, `vert_id`: vertex).
    pub(crate) composed: Option<&'a wgpu::RenderPipeline>,
}

/// Retained draw list for storage-buffer packed geometry (zero per-frame uniform copies).
#[derive(Default)]
pub(crate) struct StorageDraws {
    commands: Vec<StorageDraw>,
    section_gap_end: Option<u32>,
    indirect: IndirectMaskState,
    proto_slots: Vec<u32>,
    proto_slots_buf: Option<(wgpu::Buffer, usize)>,
    /// Packed `[chunk_slot, pick_id_lo, pick_id_hi]` per instance so picking uses <= 3 vertex buffers.
    proto_pick_insts: Vec<[u32; 3]>,
    proto_pick_buf: Option<(wgpu::Buffer, usize)>,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    section_gap_vertices: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    face_switches: usize,
}

enum StorageDraw {
    CullFaces(bool),
    Direct(usize),
    Packed {
        geometry: Arc<GeometryPage>,
        elements: Range<u32>,
        base_vertex: i32,
        /// `None` for regular vertex-stream draw; `Some(range)` for repeated instanced draw.
        instances: Option<Range<u32>>,
    },
    PackedProto {
        geometry: Arc<GeometryPage>,
        elements: u32,
        /// Range into `StorageDraws::proto_slots`.
        instances: Range<u32>,
        /// Optional range into `StorageDraws::proto_pick_ids` for per-instance pick IDs.
        pick_ids: Option<Range<u32>>,
    },
}

impl StorageDraws {
    pub(crate) fn clear(&mut self) {
        self.commands.clear();
        self.section_gap_end = None;
        self.indirect.reset();
        self.proto_slots.clear();
        self.proto_pick_insts.clear();
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        {
            self.section_gap_vertices = 0;
            self.face_switches = 0;
        }
    }

    pub(crate) fn has_packed(&self) -> bool {
        !self.indirect.rep_groups.is_empty()
            || (self.indirect.active && !self.indirect.groups.is_empty())
            || self.commands.iter().any(|cmd| {
                matches!(
                    cmd,
                    StorageDraw::Packed { .. } | StorageDraw::PackedProto { .. }
                )
            })
    }

    pub(crate) fn has_direct(&self) -> bool {
        !self.indirect.direct.is_empty()
            || self
                .commands
                .iter()
                .any(|cmd| matches!(cmd, StorageDraw::Direct(_)))
    }

    pub(crate) fn can_record_bundle(&self) -> bool {
        !self.indirect.active
            && self.indirect.rep_groups.is_empty()
            && self.proto_slots.is_empty()
            && !self.has_direct()
            && !self.commands.iter().any(|cmd| {
                matches!(
                    cmd,
                    StorageDraw::Packed { geometry, .. } if geometry.is_single_chunk()
                )
            })
    }

    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) fn count(&self) -> usize {
        let base = if self.indirect.active {
            self.indirect
                .direct
                .len()
                .saturating_add(self.indirect.groups.len())
        } else {
            self.commands.len().saturating_sub(self.face_switches)
        };
        base.saturating_add(self.indirect.rep_groups.len())
    }

    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) fn section_gap_vertices(&self) -> usize {
        self.section_gap_vertices
    }

    /// Stages a clipped element gap after an active raster draw.
    fn stage_section_gap(&mut self, geometry: &VertexRange) {
        let VertexRange::Packed {
            page,
            elements,
            base_vertex,
            ..
        } = geometry
        else {
            return;
        };
        let Some(StorageDraw::Packed {
            geometry: previous_page,
            elements: previous,
            base_vertex: prev_base_vertex,
            instances: None,
        }) = self.commands.last()
        else {
            return;
        };
        if *prev_base_vertex == *base_vertex
            && self.section_gap_end.unwrap_or(previous.end) == elements.start
            && elements.end.saturating_sub(previous.end) <= MAX_SECTION_GAP_ELEMENTS
            && Arc::ptr_eq(previous_page, page)
        {
            self.section_gap_end = Some(elements.end);
        }
    }

    #[inline]
    pub(crate) fn push_color(
        &mut self,
        geometry: &VertexRange,
        draw_index: usize,
        clipped: bool,
        bridge_sections: bool,
        repeat: bool,
    ) {
        if !clipped {
            self.push_inner(geometry, draw_index, repeat);
        } else if bridge_sections {
            self.stage_section_gap(geometry);
        }
    }

    pub(crate) fn switch_face_culling(&mut self, enabled: bool) {
        self.commands.push(StorageDraw::CullFaces(enabled));
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        {
            self.face_switches = self.face_switches.saturating_add(1);
        }
    }

    pub(crate) fn push(&mut self, geometry: &VertexRange, draw_index: usize) {
        self.push_inner(geometry, draw_index, false);
    }

    /// Appends a prototype instance draw for GPU picking, optionally supplying a per-instance
    /// packed [`iletki_core::PickId`] (`[object, (layer << 16) | sub]`).
    pub(crate) fn push_prototype_pick(
        &mut self,
        geometry: &VertexRange,
        chunk_slot: usize,
        inst_pick: Option<[u32; 2]>,
    ) {
        let VertexRange::Packed { page, .. } = geometry else {
            return;
        };
        let repeated_elems = page.repeated_elements();
        if !page.is_prototype() || repeated_elems == 0 {
            return;
        }
        if inst_pick.is_none() && page.picks().is_none() {
            return;
        }
        let Ok(slot_u32) = u32::try_from(chunk_slot) else {
            return;
        };
        let Ok(inst_idx) = u32::try_from(self.proto_slots.len()) else {
            return;
        };
        self.proto_slots.push(slot_u32);
        let pick_idx = if let Some(id) = inst_pick {
            let Ok(idx) = u32::try_from(self.proto_pick_insts.len()) else {
                self.proto_slots.pop();
                return;
            };
            self.proto_pick_insts.push([slot_u32, id[0], id[1]]);
            Some(idx)
        } else {
            None
        };
        self.section_gap_end = None;
        if let Some(StorageDraw::PackedProto {
            geometry: prev_page,
            instances,
            pick_ids,
            ..
        }) = self.commands.last_mut()
            && Arc::ptr_eq(prev_page, page)
            && instances.end == inst_idx
        {
            match (pick_ids.as_mut(), pick_idx) {
                (Some(pr), Some(pidx)) if pr.end == pidx => {
                    instances.end = inst_idx.saturating_add(1);
                    pr.end = pidx.saturating_add(1);
                    return;
                }
                (None, None) => {
                    instances.end = inst_idx.saturating_add(1);
                    return;
                }
                _ => {}
            }
        }
        self.commands.push(StorageDraw::PackedProto {
            geometry: page.clone(),
            elements: repeated_elems,
            instances: inst_idx..inst_idx.saturating_add(1),
            pick_ids: pick_idx.map(|i| i..i.saturating_add(1)),
        });
    }

    /// Uploads dynamic per-instance chunk slots (and optional per-instance pick IDs) queued by
    /// prototype instances on CPU-culled or picking passes.
    pub(crate) fn upload_proto_buffers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.proto_slots.is_empty() {
            let needed = self.proto_slots.len();
            if self
                .proto_slots_buf
                .as_ref()
                .is_none_or(|(_, cap)| *cap < needed)
            {
                let capacity = needed.max(64).next_power_of_two();
                let byte_size = (capacity as u64).saturating_mul(4);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-3d prototype instance slots"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.proto_slots_buf = Some((buf, capacity));
            }
            if let Some((buf, _)) = &self.proto_slots_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.proto_slots));
            }
        }
        if !self.proto_pick_insts.is_empty() {
            let needed = self.proto_pick_insts.len();
            if self
                .proto_pick_buf
                .as_ref()
                .is_none_or(|(_, cap)| *cap < needed)
            {
                let capacity = needed.max(64).next_power_of_two();
                let byte_size = (capacity as u64).saturating_mul(size_of::<[u32; 3]>() as u64);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-3d prototype instance pick IDs"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.proto_pick_buf = Some((buf, capacity));
            }
            if let Some((buf, _)) = &self.proto_pick_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.proto_pick_insts));
            }
        }
    }

    fn push_inner(&mut self, geometry: &VertexRange, draw_index: usize, repeat: bool) {
        self.indirect.active = false;
        let gap_end = self.section_gap_end.take();
        if let VertexRange::Paged(paged) = geometry {
            for slice in &paged.slices {
                if slice.elements.end > slice.elements.start {
                    self.push_paged_slice_subrange(
                        &slice.page,
                        slice.base_vertex,
                        slice.elements.clone(),
                    );
                }
            }
            return;
        }
        let VertexRange::Packed {
            page,
            elements,
            base_vertex,
            slot,
        } = geometry
        else {
            self.commands.push(StorageDraw::Direct(draw_index));
            return;
        };
        let repeated_elems = page.repeated_elements();
        if repeat && page.is_prototype() && repeated_elems != 0 {
            let Ok(chunk_slot) = u32::try_from(*slot) else {
                return;
            };
            let Ok(inst_idx) = u32::try_from(self.proto_slots.len()) else {
                return;
            };
            self.proto_slots.push(chunk_slot);
            if let Some(StorageDraw::PackedProto {
                geometry: prev_page,
                instances,
                pick_ids: None,
                ..
            }) = self.commands.last_mut()
                && Arc::ptr_eq(prev_page, page)
                && instances.end == inst_idx
            {
                instances.end = inst_idx.saturating_add(1);
                return;
            }
            self.commands.push(StorageDraw::PackedProto {
                geometry: page.clone(),
                elements: repeated_elems,
                instances: inst_idx..inst_idx.saturating_add(1),
                pick_ids: None,
            });
            return;
        }
        if repeat && repeated_elems != 0 && page.repeated_chunk_ids().is_some() {
            let inst = *slot as u32;
            if let Some(StorageDraw::Packed {
                geometry: prev_page,
                instances: Some(range),
                ..
            }) = self.commands.last_mut()
                && Arc::ptr_eq(prev_page, page)
                && range.end == inst
            {
                range.end = inst.saturating_add(1);
                return;
            }
            self.commands.push(StorageDraw::Packed {
                geometry: page.clone(),
                elements: 0..repeated_elems,
                base_vertex: 0,
                instances: Some(inst..inst.saturating_add(1)),
            });
            return;
        }

        if let Some(StorageDraw::Packed {
            geometry: prev_page,
            elements: range,
            base_vertex: prev_base_vertex,
            instances: None,
        }) = self.commands.last_mut()
            && Arc::ptr_eq(prev_page, page)
            && *prev_base_vertex == *base_vertex
            && gap_end.unwrap_or(range.end) == elements.start
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            if let Some(end) = gap_end {
                self.section_gap_vertices = self
                    .section_gap_vertices
                    .saturating_add((end - range.end) as usize);
            }
            range.end = elements.end;
            return;
        }
        self.commands.push(StorageDraw::Packed {
            geometry: page.clone(),
            elements: elements.clone(),
            base_vertex: *base_vertex,
            instances: None,
        });
    }

    /// Appends a subrange of a packed `geometry` without cloning the page `Arc` unless a new
    /// draw command is started.
    pub(crate) fn push_packed_subrange(&mut self, geometry: &VertexRange, subrange: Range<u32>) {
        let VertexRange::Packed {
            page,
            elements,
            base_vertex,
            ..
        } = geometry
        else {
            return;
        };
        let len = elements.end.saturating_sub(elements.start);
        if subrange.start >= subrange.end || subrange.end > len {
            return;
        }
        let start = elements.start.saturating_add(subrange.start);
        let end = elements.start.saturating_add(subrange.end);
        self.indirect.active = false;
        self.section_gap_end = None;
        if let Some(StorageDraw::Packed {
            geometry: prev_page,
            elements: range,
            base_vertex: prev_base_vertex,
            instances: None,
        }) = self.commands.last_mut()
            && Arc::ptr_eq(prev_page, page)
            && *prev_base_vertex == *base_vertex
            && range.end == start
        {
            range.end = end;
            return;
        }
        self.commands.push(StorageDraw::Packed {
            geometry: page.clone(),
            elements: start..end,
            base_vertex: *base_vertex,
            instances: None,
        });
    }

    /// Appends a subrange of a single-chunk paged slice, coalescing adjacent ranges on the same
    /// page and base vertex.
    pub(crate) fn push_paged_slice_subrange(
        &mut self,
        page: &Arc<GeometryPage>,
        base_vertex: i32,
        range: Range<u32>,
    ) {
        if range.start >= range.end {
            return;
        }
        self.indirect.active = false;
        self.section_gap_end = None;
        if let Some(StorageDraw::Packed {
            geometry: prev_page,
            elements: prev_range,
            base_vertex: prev_base_vertex,
            instances: None,
        }) = self.commands.last_mut()
            && Arc::ptr_eq(prev_page, page)
            && *prev_base_vertex == base_vertex
            && prev_range.end == range.start
        {
            prev_range.end = range.end;
            return;
        }
        self.commands.push(StorageDraw::Packed {
            geometry: page.clone(),
            elements: range,
            base_vertex,
            instances: None,
        });
    }

    /// Stages a pre-indexed packed draw span without cloning `Arc<GeometryPage>`, coalescing
    /// contiguous ranges on the same page and base vertex immediately on the fly.
    #[inline]
    pub(crate) fn push_staged_packed_span(
        &mut self,
        page_idx: u32,
        base_vertex: i32,
        start: u32,
        end: u32,
    ) {
        if start >= end {
            return;
        }
        if let Some((prev_page, prev_bv, _, prev_end)) = self.indirect.raw_ranges.last_mut()
            && *prev_page == page_idx
            && *prev_bv == base_vertex
            && *prev_end == start
        {
            *prev_end = end;
            return;
        }
        self.indirect
            .raw_ranges
            .push((page_idx, base_vertex, start, end));
    }

    /// Stages a direct (non-packed) draw index alongside staged packed spans.
    #[inline]
    pub(crate) fn push_staged_direct(&mut self, draw_index: usize) {
        self.indirect.direct.push(draw_index);
    }

    fn flush_staged_to_commands(&mut self, pages: &[Arc<GeometryPage>]) {
        self.indirect.active = false;
        for &slot in &self.indirect.direct {
            self.commands.push(StorageDraw::Direct(slot));
        }
        self.indirect.direct.clear();
        for &(page_idx, base_vertex, start, end) in &self.indirect.raw_ranges {
            let Some(page) = pages.get(page_idx as usize) else {
                continue;
            };
            self.commands.push(StorageDraw::Packed {
                geometry: page.clone(),
                elements: start..end,
                base_vertex,
                instances: None,
            });
        }
        self.indirect.raw_ranges.clear();
    }

    /// Groups pre-coalesced staged packed spans by `page_idx` in O(N) time (preserving caller
    /// order within each page) so each active geometry page binds at most once, packing into
    /// per-page `multi_draw_indexed_indirect` groups when the draw count reaches `min_indirect_draws`.
    pub(crate) fn finish_grouped_packed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pages: &[Arc<GeometryPage>],
        min_indirect_draws: usize,
    ) {
        if self.indirect.raw_ranges.is_empty() {
            if !self.indirect.direct.is_empty() {
                self.flush_staged_to_commands(pages);
            }
            return;
        }
        let use_indirect = self.indirect.raw_ranges.len() >= min_indirect_draws
            && device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        if !use_indirect {
            self.flush_staged_to_commands(pages);
            return;
        }

        let num_pages = pages.len();
        self.indirect.rep_counts.clear();
        self.indirect.rep_counts.resize(num_pages, 0);
        for &(page_idx, _, start, end) in &self.indirect.raw_ranges {
            if start < end
                && let Some(count) = self.indirect.rep_counts.get_mut(page_idx as usize)
            {
                *count = count.saturating_add(1);
            }
        }

        self.indirect.rep_offsets.clear();
        self.indirect.rep_offsets.resize(num_pages, 0);
        let mut running_indexed: u32 = 0;
        let mut running_non_indexed: u32 = 0;
        for (page_idx, &count) in self.indirect.rep_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let Some(page) = pages.get(page_idx) else {
                continue;
            };
            let indexed = page.indices().is_some();
            let first_arg = if indexed {
                let Some(next) = running_indexed.checked_add(count) else {
                    self.indirect.groups.clear();
                    self.flush_staged_to_commands(pages);
                    return;
                };
                let first = running_indexed;
                running_indexed = next;
                first
            } else {
                let Some(next) = running_non_indexed.checked_add(count) else {
                    self.indirect.groups.clear();
                    self.flush_staged_to_commands(pages);
                    return;
                };
                let first = running_non_indexed;
                running_non_indexed = next;
                first
            };
            if let Some(off) = self.indirect.rep_offsets.get_mut(page_idx) {
                *off = first_arg;
            }
            self.indirect.groups.push(IndirectPageGroup {
                geometry: page.clone(),
                indexed,
                first_arg,
                arg_count: count,
            });
        }

        if self.indirect.groups.is_empty() {
            for &slot in &self.indirect.direct {
                self.commands.push(StorageDraw::Direct(slot));
            }
            self.indirect.reset();
            return;
        }

        self.indirect
            .indexed_args
            .resize(running_indexed as usize, DrawIndexedIndirectArgs::zeroed());
        self.indirect
            .non_indexed_args
            .resize(running_non_indexed as usize, DrawIndirectArgs::zeroed());
        for &(page_idx, base_vertex, start, end) in &self.indirect.raw_ranges {
            let count = end.saturating_sub(start);
            if count == 0 {
                continue;
            }
            let Some(page) = pages.get(page_idx as usize) else {
                continue;
            };
            let Some(cursor) = self.indirect.rep_offsets.get_mut(page_idx as usize) else {
                continue;
            };
            let slot = *cursor as usize;
            *cursor = cursor.saturating_add(1);
            if page.indices().is_some() {
                if let Some(dst) = self.indirect.indexed_args.get_mut(slot) {
                    *dst = DrawIndexedIndirectArgs {
                        index_count: count,
                        instance_count: 1,
                        first_index: start,
                        base_vertex,
                        first_instance: 0,
                    };
                }
            } else if let Some(dst) = self.indirect.non_indexed_args.get_mut(slot) {
                *dst = DrawIndirectArgs {
                    vertex_count: count,
                    instance_count: 1,
                    first_vertex: start,
                    first_instance: 0,
                };
            }
        }
        self.indirect.raw_ranges.clear();
        self.upload_indirect_buffers(device, queue);
        self.indirect.active = true;
    }

    fn upload_indirect_buffers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.indirect.indexed_args.is_empty() {
            let needed = self.indirect.indexed_args.len();
            if self.indirect.indexed_buf.is_none() || self.indirect.indexed_capacity < needed {
                let capacity = needed.max(64).next_power_of_two();
                let byte_size = (capacity as u64).saturating_mul(DRAW_INDEXED_STRIDE);
                self.indirect.indexed_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-3d mask indirect indexed args"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.indirect.indexed_capacity = capacity;
            }
            if let Some(buf) = &self.indirect.indexed_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.indirect.indexed_args));
            }
        }

        if !self.indirect.non_indexed_args.is_empty() {
            let needed = self.indirect.non_indexed_args.len();
            if self.indirect.non_indexed_buf.is_none()
                || self.indirect.non_indexed_capacity < needed
            {
                let capacity = needed.max(64).next_power_of_two();
                let byte_size = (capacity as u64).saturating_mul(DRAW_NON_INDEXED_STRIDE);
                self.indirect.non_indexed_buf =
                    Some(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("iletki-3d mask indirect args"),
                        size: byte_size,
                        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                self.indirect.non_indexed_capacity = capacity;
            }
            if let Some(buf) = &self.indirect.non_indexed_buf {
                queue.write_buffer(
                    buf,
                    0,
                    bytemuck::cast_slice(&self.indirect.non_indexed_args),
                );
            }
        }
    }

    /// Rebuilds an order-independent draw list directly from `(chunk_slot, geometry)` pairs without
    /// per-chunk `Arc::clone` refcount traffic, coalesces contiguous ranges per geometry page, and
    /// uploads per-page multi-draw indirect buffers when supported and worthwhile.
    pub(crate) fn rebuild_unordered<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        items: impl Iterator<Item = (usize, &'a VertexRange)>,
    ) {
        self.clear();
        let mut last_ptr: usize = 0;
        let mut last_page_idx: u32 = 0;

        for (slot_index, geometry) in items {
            match geometry {
                VertexRange::Packed {
                    page,
                    elements,
                    base_vertex,
                    ..
                } => {
                    let is_repeated = page.is_repeated_instanced();
                    if !is_repeated && elements.end <= elements.start {
                        continue;
                    }
                    let ptr = Arc::as_ptr(page) as usize;
                    let page_idx = if ptr == last_ptr {
                        last_page_idx
                    } else if let Some(&existing) = self.indirect.page_index.get(&ptr) {
                        last_ptr = ptr;
                        last_page_idx = existing;
                        existing
                    } else {
                        let Ok(idx) = u32::try_from(self.indirect.page_table.len()) else {
                            continue;
                        };
                        self.indirect.page_table.push(page.clone());
                        self.indirect.page_index.insert(ptr, idx);
                        last_ptr = ptr;
                        last_page_idx = idx;
                        idx
                    };
                    if is_repeated {
                        if let Ok(slot_u32) = u32::try_from(slot_index) {
                            self.indirect.rep_entries.push((page_idx, slot_u32));
                        }
                    } else {
                        self.indirect.raw_ranges.push((
                            page_idx,
                            *base_vertex,
                            elements.start,
                            elements.end,
                        ));
                    }
                }
                VertexRange::Paged(paged) => {
                    for slice in &paged.slices {
                        if slice.elements.end <= slice.elements.start {
                            continue;
                        }
                        let ptr = Arc::as_ptr(&slice.page) as usize;
                        let page_idx = if ptr == last_ptr {
                            last_page_idx
                        } else if let Some(&existing) = self.indirect.page_index.get(&ptr) {
                            last_ptr = ptr;
                            last_page_idx = existing;
                            existing
                        } else {
                            let Ok(idx) = u32::try_from(self.indirect.page_table.len()) else {
                                continue;
                            };
                            self.indirect.page_table.push(slice.page.clone());
                            self.indirect.page_index.insert(ptr, idx);
                            last_ptr = ptr;
                            last_page_idx = idx;
                            idx
                        };
                        self.indirect.raw_ranges.push((
                            page_idx,
                            slice.base_vertex,
                            slice.elements.start,
                            slice.elements.end,
                        ));
                    }
                }
                VertexRange::Direct(_)
                | VertexRange::DirectIndexed { .. }
                | VertexRange::DirectPage(_) => {
                    self.indirect.direct.push(slot_index);
                }
            }
        }

        // Pack repeated-page selections into one instanced draw per page using O(N) counting sort.
        self.pack_repeated_entries(device, queue, None);

        if self.indirect.raw_ranges.is_empty() {
            for &slot in &self.indirect.direct {
                self.commands.push(StorageDraw::Direct(slot));
            }
            self.indirect.direct.clear();
            self.indirect.page_table.clear();
            self.indirect.page_index.clear();
            return;
        }

        // Sort flat 16-byte Copy tuples (page_idx, base_vertex, start, end) and coalesce adjacent ranges.
        self.indirect.raw_ranges.sort_unstable();
        let mut write = 0usize;
        for read in 0..self.indirect.raw_ranges.len() {
            let Some(&(page_idx, base_vertex, start, end)) = self.indirect.raw_ranges.get(read)
            else {
                continue;
            };
            if write > 0
                && let Some((prev_page, prev_bv, _, prev_end)) =
                    self.indirect.raw_ranges.get_mut(write - 1)
                && *prev_page == page_idx
                && *prev_bv == base_vertex
                && start <= *prev_end
            {
                *prev_end = (*prev_end).max(end);
            } else {
                if let Some(dst) = self.indirect.raw_ranges.get_mut(write) {
                    *dst = (page_idx, base_vertex, start, end);
                }
                write += 1;
            }
        }
        self.indirect.raw_ranges.truncate(write);

        let use_indirect = write >= MIN_INDIRECT_DRAWS
            && device
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        if !use_indirect {
            for &slot in &self.indirect.direct {
                self.commands.push(StorageDraw::Direct(slot));
            }
            for &(page_idx, base_vertex, start, end) in &self.indirect.raw_ranges {
                if let Some(page) = self.indirect.page_table.get(page_idx as usize) {
                    self.commands.push(StorageDraw::Packed {
                        geometry: page.clone(),
                        elements: start..end,
                        base_vertex,
                        instances: None,
                    });
                }
            }
            self.indirect.direct.clear();
            self.indirect.page_table.clear();
            self.indirect.page_index.clear();
            self.indirect.raw_ranges.clear();
            return;
        }

        let mut active_page: Option<(u32, usize)> = None;
        for &(page_idx, base_vertex, start, end) in &self.indirect.raw_ranges {
            let count = end.saturating_sub(start);
            if count == 0 {
                continue;
            }
            let Some(page) = self.indirect.page_table.get(page_idx as usize) else {
                continue;
            };
            let indexed = page.indices().is_some();
            let arg_index = if indexed {
                let Ok(idx) = u32::try_from(self.indirect.indexed_args.len()) else {
                    self.indirect.reset();
                    return;
                };
                self.indirect.indexed_args.push(DrawIndexedIndirectArgs {
                    index_count: count,
                    instance_count: 1,
                    first_index: start,
                    base_vertex,
                    first_instance: 0,
                });
                idx
            } else {
                let Ok(idx) = u32::try_from(self.indirect.non_indexed_args.len()) else {
                    self.indirect.reset();
                    return;
                };
                self.indirect.non_indexed_args.push(DrawIndirectArgs {
                    vertex_count: count,
                    instance_count: 1,
                    first_vertex: start,
                    first_instance: 0,
                });
                idx
            };
            if let Some((prev_page, group_idx)) = active_page
                && prev_page == page_idx
                && let Some(group) = self.indirect.groups.get_mut(group_idx)
            {
                group.arg_count = group.arg_count.saturating_add(1);
            } else {
                let group_idx = self.indirect.groups.len();
                self.indirect.groups.push(IndirectPageGroup {
                    geometry: page.clone(),
                    indexed,
                    first_arg: arg_index,
                    arg_count: 1,
                });
                active_page = Some((page_idx, group_idx));
            }
        }
        self.indirect.page_table.clear();
        self.indirect.page_index.clear();
        self.indirect.raw_ranges.clear();

        if self.indirect.groups.is_empty() {
            for &slot in &self.indirect.direct {
                self.commands.push(StorageDraw::Direct(slot));
            }
            self.indirect.reset();
            return;
        }

        self.upload_indirect_buffers(device, queue);
        self.indirect.active = true;
    }

    /// Fast-path mask rebuild for pre-indexed `(repeated_page_idx, chunk_slot)` entries with zero
    /// `HashMap` lookups or per-chunk `GeometryPage` dereferences.
    pub(crate) fn rebuild_repeated_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pages: &[Arc<GeometryPage>],
        entries: impl Iterator<Item = (u32, u32)>,
    ) {
        self.clear();
        if pages.len() == 1
            && let Some(page) = pages.first()
        {
            self.indirect
                .rep_chunk_ids
                .extend(entries.map(|(_, slot)| slot));
            if let Ok(count) = u32::try_from(self.indirect.rep_chunk_ids.len())
                && count > 0
            {
                self.indirect.rep_groups.push(RepeatedMaskGroup {
                    geometry: page.clone(),
                    elements: page.repeated_elements(),
                    indexed: page.indices().is_some(),
                    first_instance: 0,
                    instance_count: count,
                });
                self.upload_repeated_instances(device, queue);
            }
            return;
        }
        self.indirect.rep_entries.extend(entries);
        self.pack_repeated_entries(device, queue, Some(pages));
    }

    fn upload_repeated_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.indirect.rep_chunk_ids.is_empty() {
            return;
        }
        let needed = self.indirect.rep_chunk_ids.len();
        if self.indirect.rep_buf.is_none() || self.indirect.rep_capacity < needed {
            let capacity = needed.max(256).next_power_of_two();
            let byte_size = (capacity as u64).saturating_mul(4);
            self.indirect.rep_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d repeated mask instances"),
                size: byte_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.indirect.rep_capacity = capacity;
        }
        if let Some(buf) = &self.indirect.rep_buf {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.indirect.rep_chunk_ids));
        }
    }

    fn pack_repeated_entries(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        external_pages: Option<&[Arc<GeometryPage>]>,
    ) {
        if self.indirect.rep_entries.is_empty() {
            return;
        }
        let pages = external_pages.unwrap_or(&self.indirect.page_table);
        let num_pages = pages.len();
        self.indirect.rep_counts.clear();
        self.indirect.rep_counts.resize(num_pages, 0);
        for &(page_idx, _) in &self.indirect.rep_entries {
            if let Some(c) = self.indirect.rep_counts.get_mut(page_idx as usize) {
                *c = c.saturating_add(1);
            }
        }
        self.indirect.rep_offsets.clear();
        self.indirect.rep_offsets.resize(num_pages, 0);
        let mut running: u32 = 0;
        for (page_idx, &count) in self.indirect.rep_counts.iter().enumerate() {
            if let Some(off) = self.indirect.rep_offsets.get_mut(page_idx) {
                *off = running;
            }
            if count > 0
                && let Some(page) = pages.get(page_idx)
            {
                self.indirect.rep_groups.push(RepeatedMaskGroup {
                    geometry: page.clone(),
                    elements: page.repeated_elements(),
                    indexed: page.indices().is_some(),
                    first_instance: running,
                    instance_count: count,
                });
                running = running.saturating_add(count);
            }
        }
        self.indirect.rep_chunk_ids.resize(running as usize, 0);
        for &(page_idx, chunk_slot) in &self.indirect.rep_entries {
            if let Some(cursor) = self.indirect.rep_offsets.get_mut(page_idx as usize) {
                if let Some(dst) = self.indirect.rep_chunk_ids.get_mut(*cursor as usize) {
                    *dst = chunk_slot;
                }
                *cursor = cursor.saturating_add(1);
            }
        }
        self.indirect.rep_entries.clear();
        self.upload_repeated_instances(device, queue);
    }

    /// Records packed/repeated draws into a reusable [`wgpu::RenderBundleEncoder`] for static
    /// opaque scenes (`can_record_bundle()` must hold). Caller must bind `@group(0)` on `enc`
    /// prior to calling this method.
    pub(crate) fn record_bundle<'a>(
        &'a self,
        enc: &mut wgpu::RenderBundleEncoder<'a>,
        storage_bg: &'a wgpu::BindGroup,
        pipelines: &PaintPipelines<'a>,
    ) {
        if self.commands.is_empty() || !self.can_record_bundle() {
            return;
        }
        let mut group_bound = false;
        let mut bound_page: Option<(*const GeometryPage, bool)> = None;
        let base = *pipelines;
        let mut pipelines = base;
        for command in &self.commands {
            if let StorageDraw::CullFaces(enabled) = command {
                pipelines = base.for_faces(*enabled);
                bound_page = None;
                continue;
            }
            let StorageDraw::Packed {
                geometry,
                elements,
                base_vertex,
                instances,
            } = command
            else {
                continue;
            };
            if !group_bound {
                enc.set_bind_group(1, storage_bg, &[]);
                group_bound = true;
            }
            let is_repeated = instances.is_some();
            let page_key = (Arc::as_ptr(geometry), is_repeated);
            if bound_page != Some(page_key) {
                let is_flat = geometry.kind() == PageKind::IndexedFlat;
                let slots = if is_repeated {
                    let pipeline = if is_flat {
                        pipelines.repeated_flat.or(pipelines.repeated_smooth)
                    } else {
                        pipelines.repeated_smooth
                    };
                    let (Some(pipeline), Some(slots)) = (pipeline, geometry.repeated_chunk_ids())
                    else {
                        continue;
                    };
                    enc.set_pipeline(pipeline);
                    slots
                } else {
                    let Some(pipeline) = (if is_flat {
                        pipelines.flat.or(pipelines.smooth)
                    } else {
                        pipelines.smooth
                    }) else {
                        continue;
                    };
                    enc.set_pipeline(pipeline);
                    geometry.slots()
                };
                let slot_binding = geometry.bind_vertices_bundle(enc);
                enc.set_vertex_buffer(slot_binding, slots.slice(..));
                if let Some(indices) = geometry.indices() {
                    enc.set_index_buffer(indices.slice(..), geometry.index_format());
                }
                bound_page = Some(page_key);
            }
            let inst_range = instances.clone().unwrap_or(0..1);
            if geometry.indices().is_some() {
                enc.draw_indexed(elements.clone(), *base_vertex, inst_range);
            } else {
                enc.draw(elements.clone(), inst_range);
            }
        }
    }

    /// Replays a retained edge list as wide edges ([`crate::wide_edges`]): each packed range
    /// draws indexed four-vertex quads using `pattern` `(index_buffer, segment_capacity)`, pulled
    /// from the page bound at `@group(2)` by `page_group`. `page` and `repeated` are the wide
    /// pipelines for normal and repeated pages; `direct` draws a chunk with its own buffer. Pages
    /// without a group are skipped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint_wide_edges<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pattern: (&wgpu::Buffer, u32),
        page: Option<&wgpu::RenderPipeline>,
        repeated: Option<&wgpu::RenderPipeline>,
        page_group: impl Fn(&GeometryPage) -> Option<&'a wgpu::BindGroup>,
        mut direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        let (index_buf, pattern_segments) = pattern;
        let mut group_bound = false;
        let mut bound_page: Option<(*const GeometryPage, bool)> = None;
        for command in &self.commands {
            match command {
                StorageDraw::CullFaces(_) => continue,
                StorageDraw::Direct(index) => {
                    group_bound = false;
                    bound_page = None;
                    direct(pass, *index);
                }
                StorageDraw::Packed {
                    geometry,
                    elements,
                    instances,
                    ..
                } => {
                    if !group_bound {
                        pass.set_bind_group(1, storage_bg, &[]);
                        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        group_bound = true;
                    }
                    let is_repeated = instances.is_some();
                    let page_key = (Arc::as_ptr(geometry), is_repeated);
                    if bound_page != Some(page_key) {
                        let Some(group) = page_group(geometry) else {
                            continue;
                        };
                        if is_repeated {
                            let (Some(slots), Some(rep_pl)) =
                                (geometry.repeated_chunk_ids(), repeated)
                            else {
                                continue;
                            };
                            pass.set_pipeline(rep_pl);
                            pass.set_vertex_buffer(0, slots.slice(..));
                        } else {
                            let Some(page_pl) = page else {
                                continue;
                            };
                            pass.set_pipeline(page_pl);
                        }
                        pass.set_bind_group(2, group, &[]);
                        bound_page = Some(page_key);
                    }
                    let first_seg = elements.start / 2;
                    let segs = elements.end.saturating_sub(elements.start) / 2;
                    crate::wide_edges::draw_indexed_quads(
                        pass,
                        first_seg,
                        segs,
                        pattern_segments,
                        instances.clone().unwrap_or(0..1),
                    );
                }
                StorageDraw::PackedProto {
                    geometry,
                    elements,
                    instances,
                    ..
                } => {
                    let (Some(group), Some(rep_pl), Some((slots_buf, _))) = (
                        page_group(geometry),
                        repeated,
                        self.proto_slots_buf.as_ref(),
                    ) else {
                        continue;
                    };
                    if !group_bound {
                        pass.set_bind_group(1, storage_bg, &[]);
                        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        group_bound = true;
                    }
                    let count = instances.end.saturating_sub(instances.start);
                    if count == 0 {
                        continue;
                    }
                    let byte_start = u64::from(instances.start).saturating_mul(4);
                    let byte_end = u64::from(instances.end).saturating_mul(4);
                    pass.set_pipeline(rep_pl);
                    pass.set_bind_group(2, group, &[]);
                    pass.set_vertex_buffer(0, slots_buf.slice(byte_start..byte_end));
                    bound_page = None;
                    crate::wide_edges::draw_indexed_quads(
                        pass,
                        0,
                        *elements / 2,
                        pattern_segments,
                        0..count,
                    );
                }
            }
        }
    }

    /// Replays the retained draw list into `pass` with a single `@group(1)` storage binding.
    pub(crate) fn paint(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        picking: bool,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        self.paint_inner(
            pass,
            storage_bg,
            pipelines,
            None,
            crate::gpu_cull::PagedRenderContext::default(),
            picking,
            picking,
            direct,
        );
    }

    /// Replays the retained draw list with uniform-color pipeline lookup and expanded streams
    /// for single-chunk paged geometries.
    pub(crate) fn paint_with_paged(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        paged_ctx: crate::gpu_cull::PagedRenderContext<'_>,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        self.paint_inner(
            pass, storage_bg, pipelines, None, paged_ctx, false, false, direct,
        );
    }

    /// Counts the paged draws that pick from one id per draw and from a per-vertex stream.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    fn count_paged_picks(&self) {
        let mut counts = [0usize; 2];
        let mut add = |geometry: &GeometryPage| {
            if geometry.is_single_chunk() {
                if geometry.single_chunk_pick().is_some() {
                    counts[0] += 1;
                } else if geometry.picks().is_some() {
                    counts[1] += 1;
                }
            }
        };
        // The same lists `paint_inner` draws: commands follow the groups when both exist.
        if self.indirect.active {
            self.indirect.groups.iter().for_each(|g| add(&g.geometry));
        }
        for command in &self.commands {
            if let StorageDraw::Packed { geometry, .. } = command {
                add(geometry);
            }
        }
        iletki_wgpu::profiling::count("scene.pick_paged_uniform_draws", counts[0]);
        iletki_wgpu::profiling::count("scene.pick_paged_stream_draws", counts[1]);
    }

    /// Replays the retained picking draw list into `pass`, including hardware-instanced prototype
    /// picks with per-vertex, per-instance, or composed pick IDs.
    pub(crate) fn paint_picking(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        repeated_pick: Option<&RepeatedPickPipelines<'_>>,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        self.count_paged_picks();
        self.paint_inner(
            pass,
            storage_bg,
            pipelines,
            repeated_pick,
            crate::gpu_cull::PagedRenderContext::default(),
            true,
            true,
            direct,
        );
    }

    /// Replays the retained draw list binding only position (`@location(0)`) and chunk slot
    /// (`@location(3)`), avoiding normal/color vertex-stream binds and fetches in mask passes.
    pub(crate) fn paint_position_only(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pipeline: Option<&wgpu::RenderPipeline>,
        repeated_pipeline: Option<&wgpu::RenderPipeline>,
        direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        let pipelines = PaintPipelines {
            smooth: pipeline,
            flat: None,
            repeated_smooth: repeated_pipeline,
            repeated_flat: None,
            repeated_slots: None,
            cull: None,
        };
        self.paint_inner(
            pass,
            storage_bg,
            &pipelines,
            None,
            crate::gpu_cull::PagedRenderContext::default(),
            true,
            false,
            direct,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_inner(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        repeated_pick: Option<&RepeatedPickPipelines<'_>>,
        paged_ctx: crate::gpu_cull::PagedRenderContext<'_>,
        position_only: bool,
        picking: bool,
        mut direct: impl FnMut(&mut wgpu::RenderPass<'_>, usize),
    ) {
        if !self.indirect.rep_groups.is_empty()
            && !picking
            && let Some(rep_buf) = self.indirect.rep_buf.as_ref()
            && (pipelines.repeated_smooth.is_some() || pipelines.repeated_flat.is_some())
        {
            pass.set_bind_group(1, storage_bg, &[]);
            let mut active_flat: Option<bool> = None;
            for group in &self.indirect.rep_groups {
                let use_flat = group.geometry.kind() == PageKind::IndexedFlat
                    && pipelines.repeated_flat.is_some();
                if active_flat != Some(use_flat) {
                    let Some(pl) = (if use_flat {
                        pipelines.repeated_flat.or(pipelines.repeated_smooth)
                    } else {
                        pipelines.repeated_smooth
                    }) else {
                        continue;
                    };
                    pass.set_pipeline(pl);
                    active_flat = Some(use_flat);
                }
                let slot_binding = if position_only {
                    group.geometry.bind_position(pass);
                    1
                } else {
                    group.geometry.bind_vertices(pass)
                };
                let byte_start = u64::from(group.first_instance).saturating_mul(4);
                let byte_end = u64::from(group.first_instance.saturating_add(group.instance_count))
                    .saturating_mul(4);
                pass.set_vertex_buffer(slot_binding, rep_buf.slice(byte_start..byte_end));
                if group.indexed {
                    if let Some(indices) = group.geometry.indices() {
                        pass.set_index_buffer(indices.slice(..), group.geometry.index_format());
                        pass.draw_indexed(0..group.elements, 0, 0..group.instance_count);
                    }
                } else {
                    pass.draw(0..group.elements, 0..group.instance_count);
                }
            }
        }
        if self.indirect.active {
            for &index in &self.indirect.direct {
                direct(pass, index);
            }
            if !self.indirect.groups.is_empty() {
                pass.set_bind_group(1, storage_bg, &[]);
                let mut active_key: Option<(bool, bool, bool, u8)> = None;
                for group in &self.indirect.groups {
                    let is_single = group.geometry.is_single_chunk();
                    let use_flat = group.geometry.kind() == PageKind::IndexedFlat
                        && if is_single {
                            pipelines.repeated_flat.is_some()
                        } else {
                            pipelines.flat.is_some()
                        };
                    let mut use_uniform_color = false;
                    let pick_mode: u8 = if picking && is_single {
                        let Some(rep_pick) = repeated_pick else {
                            continue;
                        };
                        if let Some(sc_pick) = group.geometry.single_chunk_pick() {
                            let Some(pl) = rep_pick.inst else {
                                continue;
                            };
                            if active_key != Some((false, true, false, 1)) {
                                pass.set_pipeline(pl);
                                active_key = Some((false, true, false, 1));
                            }
                            group.geometry.bind_position(pass);
                            pass.set_vertex_buffer(1, sc_pick.slice(..));
                            1
                        } else if let Some(vert_picks) = group.geometry.picks() {
                            let Some(pl) = rep_pick.vert else {
                                continue;
                            };
                            if active_key != Some((false, true, false, 2)) {
                                pass.set_pipeline(pl);
                                active_key = Some((false, true, false, 2));
                            }
                            group.geometry.bind_position(pass);
                            pass.set_vertex_buffer(1, group.geometry.slots().slice(..));
                            pass.set_vertex_buffer(2, vert_picks.slice(..));
                            2
                        } else {
                            continue;
                        }
                    } else {
                        let base_pl = if is_single {
                            let Some(pl) = (if use_flat {
                                pipelines.repeated_flat.or(pipelines.repeated_smooth)
                            } else {
                                pipelines.repeated_smooth
                            }) else {
                                continue;
                            };
                            pl
                        } else {
                            let Some(pl) = (if use_flat {
                                pipelines.flat.or(pipelines.smooth)
                            } else {
                                pipelines.smooth
                            }) else {
                                continue;
                            };
                            pl
                        };
                        let uniform_pl = if !position_only
                            && !picking
                            && is_single
                            && group.geometry.is_uniform_color()
                        {
                            paged_ctx
                                .root
                                .and_then(|r| r.uniform_color_variant(base_pl))
                        } else {
                            None
                        };
                        use_uniform_color = uniform_pl.is_some();
                        let pipeline = uniform_pl.unwrap_or(base_pl);
                        let key = (use_flat, is_single, use_uniform_color, 0);
                        if active_key != Some(key) {
                            pass.set_pipeline(pipeline);
                            active_key = Some(key);
                        }
                        let slot_binding = if position_only {
                            group.geometry.bind_position(pass);
                            1
                        } else if is_single && use_uniform_color {
                            if !group.geometry.bind_vertices_uniform_color(pass) {
                                continue;
                            }
                            3
                        } else if is_single {
                            let Some(binding) = group
                                .geometry
                                .bind_vertices_with_expanded(pass, paged_ctx.expanded)
                            else {
                                continue;
                            };
                            binding
                        } else {
                            group.geometry.bind_vertices(pass)
                        };
                        pass.set_vertex_buffer(slot_binding, group.geometry.slots().slice(..));
                        if picking {
                            let Some(picks) = group.geometry.picks() else {
                                continue;
                            };
                            pass.set_vertex_buffer(slot_binding + 1, picks.slice(..));
                        }
                        0
                    };
                    let _ = (use_uniform_color, pick_mode);
                    if group.indexed {
                        if let (Some(indices), Some(buf)) =
                            (group.geometry.indices(), self.indirect.indexed_buf.as_ref())
                        {
                            pass.set_index_buffer(indices.slice(..), group.geometry.index_format());
                            let offset =
                                u64::from(group.first_arg).saturating_mul(DRAW_INDEXED_STRIDE);
                            pass.multi_draw_indexed_indirect(buf, offset, group.arg_count);
                        }
                    } else if let Some(buf) = self.indirect.non_indexed_buf.as_ref() {
                        let offset =
                            u64::from(group.first_arg).saturating_mul(DRAW_NON_INDEXED_STRIDE);
                        pass.multi_draw_indirect(buf, offset, group.arg_count);
                    }
                }
            }
            if self.commands.is_empty() {
                return;
            }
        }

        let mut group_bound = false;
        let mut bound_page: Option<(*const GeometryPage, bool, bool, bool, u8)> = None;

        let base = *pipelines;
        let mut pipelines = base;
        for command in &self.commands {
            match command {
                StorageDraw::CullFaces(enabled) => {
                    pipelines = base.for_faces(*enabled);
                    bound_page = None;
                }
                StorageDraw::Direct(index) => {
                    group_bound = false;
                    bound_page = None;
                    direct(pass, *index);
                }
                StorageDraw::Packed {
                    geometry,
                    elements,
                    base_vertex,
                    instances,
                } => {
                    if !group_bound {
                        pass.set_bind_group(1, storage_bg, &[]);
                        group_bound = true;
                    }
                    let is_repeated = instances.is_some();
                    let is_single = geometry.is_single_chunk();
                    let use_rep = is_repeated || is_single;
                    let pick_mode: u8 = if picking && is_single {
                        if geometry.single_chunk_pick().is_some() {
                            1
                        } else if geometry.picks().is_some() {
                            2
                        } else {
                            continue;
                        }
                    } else {
                        0
                    };
                    let is_flat = geometry.kind() == PageKind::IndexedFlat;
                    let base_pl_opt = if picking && is_single {
                        repeated_pick.and_then(|rp| if pick_mode == 1 { rp.inst } else { rp.vert })
                    } else if use_rep {
                        if is_flat {
                            pipelines.repeated_flat.or(pipelines.repeated_smooth)
                        } else {
                            pipelines.repeated_smooth
                        }
                    } else if is_flat {
                        pipelines.flat.or(pipelines.smooth)
                    } else {
                        pipelines.smooth
                    };
                    let Some(base_pl) = base_pl_opt else {
                        continue;
                    };
                    let uniform_pl =
                        if !position_only && !picking && is_single && geometry.is_uniform_color() {
                            paged_ctx
                                .root
                                .and_then(|r| r.uniform_color_variant(base_pl))
                        } else {
                            None
                        };
                    let use_uniform_color = uniform_pl.is_some();
                    let page_key = (
                        Arc::as_ptr(geometry),
                        is_repeated,
                        is_single,
                        use_uniform_color,
                        pick_mode,
                    );
                    if bound_page != Some(page_key) {
                        if picking && is_single {
                            pass.set_pipeline(base_pl);
                            geometry.bind_position(pass);
                            if pick_mode == 1 {
                                let Some(sc_pick) = geometry.single_chunk_pick() else {
                                    continue;
                                };
                                pass.set_vertex_buffer(1, sc_pick.slice(..));
                            } else {
                                let Some(vert_picks) = geometry.picks() else {
                                    continue;
                                };
                                pass.set_vertex_buffer(1, geometry.slots().slice(..));
                                pass.set_vertex_buffer(2, vert_picks.slice(..));
                            }
                        } else {
                            let slots = if is_repeated {
                                let Some(s) = geometry.repeated_chunk_ids() else {
                                    continue;
                                };
                                s
                            } else {
                                geometry.slots()
                            };
                            pass.set_pipeline(uniform_pl.unwrap_or(base_pl));
                            let slot_binding = if position_only {
                                geometry.bind_position(pass);
                                1
                            } else if is_single && use_uniform_color {
                                if !geometry.bind_vertices_uniform_color(pass) {
                                    continue;
                                }
                                3
                            } else if is_single {
                                let Some(binding) =
                                    geometry.bind_vertices_with_expanded(pass, paged_ctx.expanded)
                                else {
                                    continue;
                                };
                                binding
                            } else {
                                geometry.bind_vertices(pass)
                            };
                            pass.set_vertex_buffer(slot_binding, slots.slice(..));
                            if picking {
                                let Some(picks) = geometry.picks() else {
                                    continue;
                                };
                                pass.set_vertex_buffer(slot_binding + 1, picks.slice(..));
                            }
                        }
                        if let Some(indices) = geometry.indices() {
                            pass.set_index_buffer(indices.slice(..), geometry.index_format());
                        }
                        bound_page = Some(page_key);
                    }
                    let inst_range = instances.clone().unwrap_or(0..1);
                    if geometry.indices().is_some() {
                        pass.draw_indexed(elements.clone(), *base_vertex, inst_range);
                    } else {
                        pass.draw(elements.clone(), inst_range);
                    }
                }
                StorageDraw::PackedProto {
                    geometry,
                    elements,
                    instances,
                    pick_ids,
                } => {
                    let count = instances.end.saturating_sub(instances.start);
                    if count == 0 {
                        continue;
                    }
                    let Some((slots_buf, _)) = self.proto_slots_buf.as_ref() else {
                        continue;
                    };
                    if !group_bound {
                        pass.set_bind_group(1, storage_bg, &[]);
                        group_bound = true;
                    }
                    let slot_start = u64::from(instances.start).saturating_mul(4);
                    let slot_end = u64::from(instances.end).saturating_mul(4);
                    if picking {
                        let Some(rep_pick) = repeated_pick else {
                            continue;
                        };
                        match (pick_ids.as_ref(), geometry.picks()) {
                            (Some(pr), Some(vert_picks)) => {
                                let (Some(pl), Some((pick_buf, _))) =
                                    (rep_pick.composed, self.proto_pick_buf.as_ref())
                                else {
                                    continue;
                                };
                                let stride = size_of::<[u32; 3]>() as u64;
                                let p_start = u64::from(pr.start).saturating_mul(stride);
                                let p_end = u64::from(pr.end).saturating_mul(stride);
                                pass.set_pipeline(pl);
                                geometry.bind_position(pass);
                                pass.set_vertex_buffer(1, pick_buf.slice(p_start..p_end));
                                pass.set_vertex_buffer(2, vert_picks.slice(..));
                            }
                            (Some(pr), None) => {
                                let (Some(pl), Some((pick_buf, _))) =
                                    (rep_pick.inst, self.proto_pick_buf.as_ref())
                                else {
                                    continue;
                                };
                                let stride = size_of::<[u32; 3]>() as u64;
                                let p_start = u64::from(pr.start).saturating_mul(stride);
                                let p_end = u64::from(pr.end).saturating_mul(stride);
                                pass.set_pipeline(pl);
                                geometry.bind_position(pass);
                                pass.set_vertex_buffer(1, pick_buf.slice(p_start..p_end));
                            }
                            (None, Some(vert_picks)) => {
                                let Some(pl) = rep_pick.vert else {
                                    continue;
                                };
                                pass.set_pipeline(pl);
                                geometry.bind_position(pass);
                                pass.set_vertex_buffer(1, slots_buf.slice(slot_start..slot_end));
                                pass.set_vertex_buffer(2, vert_picks.slice(..));
                            }
                            (None, None) => continue,
                        }
                    } else {
                        let is_flat = geometry.kind() == PageKind::IndexedFlat;
                        let Some(pipeline) = (if is_flat {
                            pipelines.repeated_flat.or(pipelines.repeated_smooth)
                        } else {
                            pipelines.repeated_smooth
                        }) else {
                            continue;
                        };
                        pass.set_pipeline(pipeline);
                        let slot_binding = if position_only {
                            geometry.bind_position(pass);
                            1
                        } else {
                            geometry.bind_vertices(pass)
                        };
                        pass.set_vertex_buffer(slot_binding, slots_buf.slice(slot_start..slot_end));
                    }
                    bound_page = None;
                    if let Some(indices) = geometry.indices() {
                        pass.set_index_buffer(indices.slice(..), geometry.index_format());
                        pass.draw_indexed(0..*elements, 0, 0..count);
                    } else {
                        pass.draw(0..*elements, 0..count);
                    }
                }
            }
        }
    }
}
