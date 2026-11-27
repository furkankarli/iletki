//! Persistent Q32.32 camera-relative object storage table (`PbrObjectTable`) plus single-buffer
//! dynamic-offset uniform fallback for OpenGL / WebGL2 backends.

use bytemuck::{Pod, Zeroable};
use iletki_core::Vec3;
use iletki_wgpu::cull::{ViewCameraOrigin, in_q32_range, to_q32_32};
use iletki_wgpu::wgpu;
use std::num::NonZeroU64;

const MIN_OBJECT_CAPACITY: usize = 256;
const DIRTY_SPAN_GAP: usize = 16;

/// Object flag bit: mesh is currently visible.
pub(crate) const OBJ_FLAG_VISIBLE: u32 = 1 << 0;
/// Object flag bit: mesh participates in 64-bit GPU picking.
pub(crate) const OBJ_FLAG_PICKABLE: u32 = 1 << 1;
/// Object flag bit: mesh uses `PbrObjectGpu.pick_id` instead of per-vertex pick buffer.
pub(crate) const OBJ_FLAG_UNIFORM_PICK: u32 = 1 << 2;

/// Persistent 48-byte GPU object transform and uniform pick payload (`@group(3) @binding(1)`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct PbrObjectGpu {
    pub(crate) whole: [i32; 3],
    pub(crate) flags: u32,
    pub(crate) frac: [u32; 3],
    pub(crate) pick_lo: u32,
    pub(crate) scale: [f32; 3],
    pub(crate) pick_hi: u32,
}

impl PbrObjectGpu {
    pub(crate) fn new(
        origin_rel: Vec3,
        scale: [f32; 3],
        visible: bool,
        pickable: bool,
        uniform_pick_id: Option<[u32; 2]>,
    ) -> Self {
        let (wx, fx) = to_q32_32(origin_rel.x);
        let (wy, fy) = to_q32_32(origin_rel.y);
        let (wz, fz) = to_q32_32(origin_rel.z);
        let (pick_lo, pick_hi, uniform_bit) = match uniform_pick_id {
            Some([lo, hi]) => (lo, hi, OBJ_FLAG_UNIFORM_PICK),
            None => (0, 0, 0),
        };
        let flags = (if visible { OBJ_FLAG_VISIBLE } else { 0 })
            | (if pickable { OBJ_FLAG_PICKABLE } else { 0 })
            | uniform_bit;
        Self {
            whole: [wx, wy, wz],
            flags,
            frac: [fx, fy, fz],
            pick_lo,
            scale,
            pick_hi,
        }
    }
}

/// 48-byte dynamic-offset uniform object record for OpenGL / WebGL2 fallback (`@group(3) @binding(0)`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct PbrObjectUniform {
    pub(crate) offset_rel: [f32; 3],
    pub(crate) flags: u32,
    pub(crate) scale: [f32; 3],
    pub(crate) pick_lo: u32,
    pub(crate) pick_hi: u32,
    pub(crate) _pad: [u32; 3],
}

impl PbrObjectUniform {
    pub(crate) fn new(
        offset_rel: [f32; 3],
        scale: [f32; 3],
        visible: bool,
        pickable: bool,
        uniform_pick_id: Option<[u32; 2]>,
    ) -> Self {
        let (pick_lo, pick_hi, uniform_bit) = match uniform_pick_id {
            Some([lo, hi]) => (lo, hi, OBJ_FLAG_UNIFORM_PICK),
            None => (0, 0, 0),
        };
        let flags = (if visible { OBJ_FLAG_VISIBLE } else { 0 })
            | (if pickable { OBJ_FLAG_PICKABLE } else { 0 })
            | uniform_bit;
        Self {
            offset_rel,
            flags,
            scale,
            pick_lo,
            pick_hi,
            _pad: [0; 3],
        }
    }
}

/// Bind group layout for storage-backed camera-relative transforms (`@group(3)` in PBR / `@group(1)` in shadow).
pub(crate) fn storage_bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iletki-pbr storage objects layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ViewCameraOrigin>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<PbrObjectGpu>() as u64),
                },
                count: None,
            },
        ],
    })
}

/// Bind group layout for OpenGL / WebGL2 dynamic-offset uniform object fallback.
pub(crate) fn dynamic_uniform_bind_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iletki-pbr dynamic uniform object layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(size_of::<PbrObjectUniform>() as u64),
            },
            count: None,
        }],
    })
}

/// Scene-wide persistent GPU storage table of [`PbrObjectGpu`] with dirty-span coalesced sync.
#[derive(Default)]
pub(crate) struct PbrObjectTable {
    anchor: Option<Vec3>,
    out_of_range: bool,
    cpu: Vec<PbrObjectGpu>,
    dirty: Vec<usize>,
    dirty_flags: Vec<bool>,
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    generation: u64,
}

impl PbrObjectTable {
    pub(crate) fn anchor(&self) -> Vec3 {
        self.anchor.unwrap_or(Vec3::ZERO)
    }

    pub(crate) fn in_range_for_camera(&self, camera_pos: Vec3) -> bool {
        !self.out_of_range && in_q32_range(camera_pos - self.anchor())
    }

    pub(crate) fn mark_object(
        &mut self,
        index: usize,
        origin: Vec3,
        scale: [f32; 3],
        visible: bool,
        pickable: bool,
        uniform_pick_id: Option<[u32; 2]>,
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
            PbrObjectGpu::new(rel, scale, visible, pickable, uniform_pick_id),
        );
    }

    pub(crate) fn clear_object(&mut self, index: usize) {
        self.set_raw(index, PbrObjectGpu::default());
    }

    fn set_raw(&mut self, index: usize, entry: PbrObjectGpu) {
        if index >= self.cpu.len() {
            let new_len = index.saturating_add(1);
            self.cpu.resize(new_len, PbrObjectGpu::default());
            self.dirty_flags.resize(new_len, false);
        }
        if let Some(slot) = self.cpu.get_mut(index) {
            *slot = entry;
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

    pub(crate) fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let needed = self.cpu.len().max(1);
        let reallocate = self.buffer.is_none() || self.capacity < needed;
        if reallocate {
            let capacity = needed.max(MIN_OBJECT_CAPACITY).next_power_of_two();
            let byte_size = (capacity as u64).saturating_mul(size_of::<PbrObjectGpu>() as u64);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr object transforms storage"),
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
        let gap_limit = if self.dirty.len() > 16 {
            DIRTY_SPAN_GAP
        } else {
            0
        };
        self.dirty.sort_unstable();
        let stride = size_of::<PbrObjectGpu>() as u64;
        let flush = |start: usize, end: usize| {
            if let Some(slice) = self.cpu.get(start..end) {
                queue.write_buffer(buffer, (start as u64) * stride, bytemuck::cast_slice(slice));
            }
        };
        let mut span_start: Option<usize> = None;
        let mut span_end = 0usize;
        for idx in self.dirty.drain(..) {
            if let Some(flag) = self.dirty_flags.get_mut(idx) {
                *flag = false;
            }
            match span_start {
                Some(_) if idx <= span_end.saturating_add(gap_limit) => {
                    span_end = idx + 1;
                }
                Some(start) => {
                    flush(start, span_end);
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
            flush(start, span_end);
        }
    }
}

/// Per-viewport uniform camera origin + bind group for storage-backed PBR objects.
pub(crate) struct PbrStorageViewBinding {
    origin_buf: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    bound_generation: u64,
    last_origin: Option<ViewCameraOrigin>,
}

impl PbrStorageViewBinding {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let origin_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-pbr view camera origin"),
            size: size_of::<ViewCameraOrigin>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            origin_buf,
            bind_group: None,
            bound_generation: 0,
            last_origin: None,
        }
    }

    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        table: &PbrObjectTable,
        camera_pos: Vec3,
    ) {
        let origin = ViewCameraOrigin::from_vec3(camera_pos - table.anchor());
        if self.last_origin != Some(origin) {
            queue.write_buffer(&self.origin_buf, 0, bytemuck::bytes_of(&origin));
            self.last_origin = Some(origin);
        }
        if (self.bind_group.is_none() || self.bound_generation != table.generation())
            && let Some(obj_buf) = table.buffer()
        {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-pbr storage view binding"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.origin_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: obj_buf.as_entire_binding(),
                    },
                ],
            }));
            self.bound_generation = table.generation();
        }
    }

    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }
}

/// Single dynamic-offset uniform buffer fallback for OpenGL / WebGL2 (1 `write_buffer` + 1 `BindGroup`).
pub(crate) struct DynamicObjectUniforms {
    stride: usize,
    cpu: Vec<u8>,
    buffer: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    capacity_slots: usize,
}

impl DynamicObjectUniforms {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(32) as usize;
        let raw = size_of::<PbrObjectUniform>();
        let stride = raw.div_ceil(align).saturating_mul(align);
        Self {
            stride,
            cpu: Vec::new(),
            buffer: None,
            bind_group: None,
            capacity_slots: 0,
        }
    }

    pub(crate) fn stride(&self) -> u32 {
        self.stride as u32
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        uniforms: &[PbrObjectUniform],
    ) {
        let count = uniforms.len().max(1);
        let needed_bytes = count.saturating_mul(self.stride);
        if self.buffer.is_none() || self.capacity_slots < count {
            let cap = count.max(32).next_power_of_two();
            let buf_bytes = (cap as u64).saturating_mul(self.stride as u64);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr dynamic object uniforms"),
                size: buf_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-pbr dynamic object bg"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: NonZeroU64::new(size_of::<PbrObjectUniform>() as u64),
                    }),
                }],
            });
            self.buffer = Some(buffer);
            self.bind_group = Some(bind_group);
            self.capacity_slots = cap;
        }
        if uniforms.is_empty() {
            return;
        }
        self.cpu.clear();
        self.cpu.resize(needed_bytes, 0);
        let rec_bytes = size_of::<PbrObjectUniform>();
        for (i, u) in uniforms.iter().enumerate() {
            let off = i.saturating_mul(self.stride);
            if let Some(dst) = self.cpu.get_mut(off..off.saturating_add(rec_bytes)) {
                dst.copy_from_slice(bytemuck::bytes_of(u));
            }
        }
        if let Some(buf) = &self.buffer {
            queue.write_buffer(buf, 0, &self.cpu);
        }
    }

    pub(crate) fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }
}
