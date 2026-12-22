//! Shared GPU culling, Q32.32 camera-relative origin math, spatial 128-triangle clustering, and
//! conservative Reversed-Z Hi-Z shader primitives for `iletki-3d`, `iletki-pbr`, and `iletki-points`.
//!
//! Keeping these helpers in `iletki-wgpu` preserves the crate DAG (`iletki-pbr` and `iletki-points`
//! do not depend on `iletki-3d`) and guarantees every 3D/PBR/point-cloud layer uses the exact same
//! frustum, clip-plane, Q32.32 subtraction, and full-resolution `1x1` Hi-Z math as the viewport Hi-Z pyramid.

use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, Camera, Frustum, MAX_CLIP_PLANES, Vec2, Vec3};
use std::ops::Range;

/// Safe range for Q32.32 signed differences without `i32` overflow (`+/- 536,870 km` from anchor).
pub const MAX_Q32_COORD: f64 = 536_870_912.0;

/// Byte stride of one `DrawIndexedIndirectArgs` record (`5 * 4 = 20` bytes).
pub const DRAW_INDEXED_INDIRECT_STRIDE: u64 = 20;

/// Byte stride of one `DrawIndirectArgs` record (`4 * 4 = 16` bytes).
pub const DRAW_INDIRECT_STRIDE: u64 = 16;

/// Target triangles per spatial meshlet cluster (standard hardware meshlet granularity).
pub const CLUSTER_TRIS: usize = 128;

/// Target vertices/indices per spatial meshlet cluster (`3 * CLUSTER_TRIS`).
pub const CLUSTER_VERTICES: usize = CLUSTER_TRIS * 3;

/// Minimum triangle count to spatially reorder and cluster an opaque mesh.
pub const MIN_CLUSTER_TRIS: usize = 256;

/// Sentinel cutoff disabling normal-cone backface culling for a cluster (`dot <= 1.0 < 2.0`).
pub const CONE_DISABLED_CUTOFF: f32 = 2.0;

/// Stack-cached normal buffer capacity for [`compute_cluster_info_by`] (supports up to 512-tri clusters).
const MAX_CLUSTER_NORMAL_CACHE: usize = 512;
/// Minimum `cos(half_angle)` for a cluster normal cone to be worth culling (~84.3 degrees).
const MIN_CONE_COS: f64 = 0.1;
/// Conservative angular & spatial margins absorbing `f32` rounding in GPU shaders.
const CONE_CUTOFF_EPS: f64 = 1e-3;
const CONE_RADIUS_EPS: f64 = 1e-4;

/// Shared WGSL exact 64-bit Q32.32 fixed-point subtraction (`sub_q32_32`).
pub const Q32_SUB_WGSL: &str = include_str!("shaders/q32_sub.wgsl");

/// Shared WGSL frustum/clip-plane AABB tests, normal-cone backface test, and indirect draw structs.
pub const CULL_COMMON_WGSL: &str = include_str!("shaders/cull_common.wgsl");

/// Shared WGSL conservative full-resolution `1x1` Reversed-Z Hi-Z occlusion tests.
pub const CULL_HIZ_WGSL: &str = include_str!("shaders/cull_hiz.wgsl");

/// Per-viewport Q32.32 fixed-point camera origin relative to a scene anchor.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default, PartialEq, Eq)]
pub struct ViewCameraOrigin {
    /// Whole integer part of `(camera_pos - anchor)`.
    pub cam_whole: [i32; 3],
    /// Struct alignment padding.
    pub _pad0: u32,
    /// Unsigned fractional part scaled by `2^32`.
    pub cam_frac: [u32; 3],
    /// Struct alignment padding.
    pub _pad1: u32,
}

impl ViewCameraOrigin {
    /// Converts a camera-minus-anchor vector in meters/world units into Q32.32 fixed-point.
    #[must_use]
    pub fn from_vec3(v: Vec3) -> Self {
        let (wx, fx) = to_q32_32(v.x);
        let (wy, fy) = to_q32_32(v.y);
        let (wz, fz) = to_q32_32(v.z);
        Self {
            cam_whole: [wx, wy, wz],
            _pad0: 0,
            cam_frac: [fx, fy, fz],
            _pad1: 0,
        }
    }
}

/// GPU-layout `DrawIndexedIndirect` argument record (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default, PartialEq, Eq)]
pub struct DrawIndexedIndirectArgs {
    /// Number of indices to draw.
    pub index_count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// First index offset within the index buffer.
    pub first_index: u32,
    /// Signed base vertex added to each index.
    pub base_vertex: i32,
    /// First instance index (must be `0` on core WebGPU without indirect first-instance).
    pub first_instance: u32,
}

/// GPU-layout `DrawIndirect` argument record (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default, PartialEq, Eq)]
pub struct DrawIndirectArgs {
    /// Number of vertices to draw.
    pub vertex_count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// First vertex offset within the vertex buffer.
    pub first_vertex: u32,
    /// First instance index (must be `0` on core WebGPU without indirect first-instance).
    pub first_instance: u32,
}

/// Returns whether every coordinate of `v` is finite and strictly inside [`MAX_Q32_COORD`].
#[inline]
#[must_use]
pub fn in_q32_range(v: Vec3) -> bool {
    v.is_finite()
        && v.x.abs() < MAX_Q32_COORD
        && v.y.abs() < MAX_Q32_COORD
        && v.z.abs() < MAX_Q32_COORD
}

/// Encodes a finite `f64` inside `(-MAX_Q32_COORD, MAX_Q32_COORD)` as signed Q32.32 `(whole, frac)`.
///
/// Out-of-range or non-finite inputs safely map to `(0, 0)`.
#[inline]
#[must_use]
pub fn to_q32_32(v: f64) -> (i32, u32) {
    if !v.is_finite() || v.abs() >= MAX_Q32_COORD {
        return (0, 0);
    }
    let floor = v.floor();
    let scaled = ((v - floor) * 4_294_967_296.0).round();
    if scaled >= 4_294_967_296.0 {
        ((floor as i32).saturating_add(1), 0)
    } else if scaled <= 0.0 {
        (floor as i32, 0)
    } else {
        (floor as i32, scaled as u32)
    }
}

/// Returns whether `device` supports read-only vertex-stage storage buffers (`>= 1 MiB`) for
/// persistent camera-relative object/chunk transforms.
///
/// OpenGL / WebGL2 return `false` and stay on uniform-buffer fallbacks.
#[must_use]
pub fn supports_vertex_storage(device: &wgpu::Device) -> bool {
    let info = device.adapter_info();
    let limits = device.limits();
    info.backend != wgpu::Backend::Gl
        && limits.max_storage_buffers_per_shader_stage >= 1
        && limits.max_storage_buffer_binding_size >= (1024 * 1024)
        && limits.max_buffer_size >= (1024 * 1024)
}

/// Returns whether `device` supports single- or two-phase compute culling using at least
/// `min_storage_buffers` storage bindings per compute stage and vertex-stage storage reads.
#[must_use]
pub fn supports_compute_cull(device: &wgpu::Device, min_storage_buffers: u32) -> bool {
    if !supports_vertex_storage(device) {
        return false;
    }
    let limits = device.limits();
    limits.max_compute_workgroups_per_dimension >= 1024
        && limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_storage_buffers_per_shader_stage >= min_storage_buffers
}

/// Returns whether `device` supports compute culling paired with
/// [`wgpu::Features::MULTI_DRAW_INDIRECT_COUNT`].
#[must_use]
pub fn supports_indirect_count_cull(device: &wgpu::Device, min_storage_buffers: u32) -> bool {
    supports_compute_cull(device, min_storage_buffers)
        && device
            .features()
            .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
}

/// Creates the standard `@group(1) @binding(0)` compute bind-group layout for sampling the
/// viewport Reversed-Z Hi-Z pyramid (`R32Float`, non-filterable 2D texture).
#[must_use]
pub fn create_hiz_sample_layout(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    })
}

/// Creates a compute bind group binding `hiz_view` at `@binding(0)` for [`create_hiz_sample_layout`].
#[must_use]
pub fn create_hiz_sample_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    hiz_view: &wgpu::TextureView,
    label: &str,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(hiz_view),
        }],
    })
}

/// Computes a 2D compute dispatch grid `(wg_x, wg_y, wg_x * workgroup_size)` that stays within
/// `max_wg_x` workgroups per dimension (clamped to `[1, 65_535]`).
#[must_use]
pub fn dispatch_grid_2d(count: u32, workgroup_size: u32, max_wg_x: u32) -> (u32, u32, u32) {
    let wg_size = workgroup_size.max(1);
    let cap = max_wg_x.clamp(1, 65_535);
    let total_wgs = count.div_ceil(wg_size).max(1);
    let wg_x = total_wgs.min(cap);
    let wg_y = total_wgs.div_ceil(wg_x).max(1);
    (wg_x, wg_y, wg_x.saturating_mul(wg_size))
}

/// Packs the camera's finite Reversed-Z camera-relative frustum planes into GPU uniform layout.
#[must_use]
pub fn pack_frustum_planes(camera: &Camera, logical_size: Vec2) -> ([[f32; 4]; 6], u32) {
    let projection = camera.view_proj_relative(logical_size);
    let raw_frustum = Frustum::from_view_proj_reverse_z(projection);
    let mut frustum = [[0.0_f32; 4]; 6];
    let mut frustum_count = 0u32;
    for plane in raw_frustum.planes.into_iter().flatten() {
        let coeff = [
            plane.normal.x as f32,
            plane.normal.y as f32,
            plane.normal.z as f32,
            plane.d as f32,
        ];
        if coeff.into_iter().all(f32::is_finite)
            && let Some(dst) = frustum.get_mut(frustum_count as usize)
        {
            *dst = coeff;
            frustum_count += 1;
        }
    }
    (frustum, frustum_count)
}

/// Packs a tight camera-relative sub-frustum around pixel rectangle `[rx, ry, rw, rh]` (expanded
/// by 1 pixel on each side for conservative raster coverage), falling back to full frustum planes
/// if `active_px` or `pick_rect` has zero extent.
#[must_use]
pub fn pack_pick_subfrustum_planes(
    camera: &Camera,
    logical_size: Vec2,
    active_px: [u32; 2],
    pick_rect: [u32; 4],
) -> ([[f32; 4]; 6], u32) {
    let [rx, ry, rw, rh] = pick_rect;
    if active_px[0] == 0 || active_px[1] == 0 || rw == 0 || rh == 0 {
        return pack_frustum_planes(camera, logical_size);
    }
    let projection = camera.view_proj_relative(logical_size);
    let aw = f64::from(active_px[0]);
    let ah = f64::from(active_px[1]);
    let x0 = f64::from(rx.saturating_sub(1));
    let y0 = f64::from(ry.saturating_sub(1));
    let x1 = f64::from(rx.saturating_add(rw).saturating_add(1).min(active_px[0]));
    let y1 = f64::from(ry.saturating_add(rh).saturating_add(1).min(active_px[1]));
    let nx0 = (x0 / aw) * 2.0 - 1.0;
    let nx1 = (x1 / aw) * 2.0 - 1.0;
    let ny1 = 1.0 - (y0 / ah) * 2.0;
    let ny0 = 1.0 - (y1 / ah) * 2.0;
    let r0 = [
        projection.c0.x,
        projection.c1.x,
        projection.c2.x,
        projection.c3.x,
    ];
    let r1 = [
        projection.c0.y,
        projection.c1.y,
        projection.c2.y,
        projection.c3.y,
    ];
    let r2 = [
        projection.c0.z,
        projection.c1.z,
        projection.c2.z,
        projection.c3.z,
    ];
    let r3 = [
        projection.c0.w,
        projection.c1.w,
        projection.c2.w,
        projection.c3.w,
    ];
    let sub_planes = [
        [
            r0[0] - nx0 * r3[0],
            r0[1] - nx0 * r3[1],
            r0[2] - nx0 * r3[2],
            r0[3] - nx0 * r3[3],
        ],
        [
            nx1 * r3[0] - r0[0],
            nx1 * r3[1] - r0[1],
            nx1 * r3[2] - r0[2],
            nx1 * r3[3] - r0[3],
        ],
        [
            r1[0] - ny0 * r3[0],
            r1[1] - ny0 * r3[1],
            r1[2] - ny0 * r3[2],
            r1[3] - ny0 * r3[3],
        ],
        [
            ny1 * r3[0] - r1[0],
            ny1 * r3[1] - r1[1],
            ny1 * r3[2] - r1[2],
            ny1 * r3[3] - r1[3],
        ],
        r2,
        [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
    ];
    let mut frustum = [[0.0_f32; 4]; 6];
    let mut frustum_count = 0u32;
    for p in sub_planes {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len.is_finite() && len > 1e-12 {
            let inv = 1.0 / len;
            let coeff = [
                (p[0] * inv) as f32,
                (p[1] * inv) as f32,
                (p[2] * inv) as f32,
                (p[3] * inv) as f32,
            ];
            if coeff.into_iter().all(f32::is_finite)
                && let Some(dst) = frustum.get_mut(frustum_count as usize)
            {
                *dst = coeff;
                frustum_count += 1;
            }
        }
    }
    (frustum, frustum_count)
}

/// Packs the camera's active section clip planes in camera-relative `f32` coordinates.
#[must_use]
pub fn pack_clip_planes(camera: &Camera) -> ([[f32; 4]; MAX_CLIP_PLANES], u32) {
    let cam_pos = camera.position_3d();
    let mut clip_planes = [[0.0_f32; 4]; MAX_CLIP_PLANES];
    let mut clip_plane_count = 0u32;
    for plane in camera.clip_planes() {
        let coeff = plane.to_camera_relative_f32(cam_pos);
        let [x, y, z, d] = coeff;
        if d.is_finite()
            && [x, y, z]
                .into_iter()
                .all(|n| n == 0.0 || (n.is_normal() && n.abs() <= 1.0))
            && let Some(dst) = clip_planes.get_mut(clip_plane_count as usize)
        {
            *dst = coeff;
            clip_plane_count += 1;
        }
    }
    (clip_planes, clip_plane_count)
}

/// Computes four front-loaded depth-band cut distances along `fwd` from `cam_pos` across `bounds`
/// for Phase-1 front-to-back Early-Z draw ordering.
#[must_use]
pub fn compute_depth_cuts(bounds: Bounds3, cam_pos: Vec3, fwd: Vec3) -> [f32; 4] {
    if bounds.is_empty() || !cam_pos.is_finite() || !fwd.is_finite() {
        return [f32::MAX; 4];
    }
    let xs = [bounds.min.x, bounds.max.x];
    let ys = [bounds.min.y, bounds.max.y];
    let zs = [bounds.min.z, bounds.max.z];
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for x in xs {
        for y in ys {
            for z in zs {
                let d = (Vec3::new(x, y, z) - cam_pos).dot(fwd);
                if d.is_finite() {
                    z_min = z_min.min(d);
                    z_max = z_max.max(d);
                }
            }
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() || z_max <= 0.0 {
        return [f32::MAX; 4];
    }
    let z_near = z_min.max(0.0);
    let span = (z_max - z_near).max(1e-3);
    let cut = |frac: f64| -> f32 {
        let v = (z_near + span * frac) as f32;
        if v.is_finite() { v } else { f32::MAX }
    };
    [cut(0.08), cut(0.22), cut(0.48), f32::MAX]
}

/// Computes `(nearest_aabb_dist_sq, center_dist_sq)` from `cam_pos` to `bounds` for deterministic
/// front-to-back bucket or octree-leaf ordering.
#[must_use]
pub fn bucket_distance_key(bounds: Bounds3, cam_pos: Vec3) -> (f64, f64) {
    if bounds.is_empty() || !cam_pos.is_finite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let cx = cam_pos.x.clamp(bounds.min.x, bounds.max.x);
    let cy = cam_pos.y.clamp(bounds.min.y, bounds.max.y);
    let cz = cam_pos.z.clamp(bounds.min.z, bounds.max.z);
    let near_d2 = (Vec3::new(cx, cy, cz) - cam_pos).length_squared();
    let center_d2 = bounds
        .center()
        .map_or(f64::INFINITY, |c| (c - cam_pos).length_squared());
    (
        if near_d2.is_finite() {
            near_d2
        } else {
            f64::INFINITY
        },
        if center_d2.is_finite() {
            center_d2
        } else {
            f64::INFINITY
        },
    )
}

/// Tight spatial and directional bounds for a contiguous triangle cluster inside a chunk.
#[derive(Debug, Clone, Copy)]
pub struct ClusterInfo {
    /// Start element offset within the chunk's vertex/index stream.
    pub start: u32,
    /// Number of elements (`3 * tri_count`) in this cluster.
    pub count: u32,
    /// Tight chunk-local AABB (`Bounds3::EMPTY` if any vertex is non-finite / untrusted).
    pub bounds: Bounds3,
    /// Unit average outward geometric normal axis (valid only when `cone_cutoff < 1.0`).
    pub cone_axis: [f32; 3],
    /// Conservative `sin(half_angle) + eps`, or [`CONE_DISABLED_CUTOFF`] when non-cullable.
    pub cone_cutoff: f32,
    /// Conservative `bounding_radius * cos(half_angle) + eps` in chunk-local units.
    pub cone_radius_cos: f32,
}

impl ClusterInfo {
    /// Returns the element range `start..start + count`.
    #[inline]
    #[must_use]
    pub const fn range(&self) -> Range<u32> {
        self.start..self.start.saturating_add(self.count)
    }

    /// Conservative CPU normal-cone backface test matching [`CULL_COMMON_WGSL`].
    ///
    /// Returns `true` ONLY when every triangle in the cluster is provably strictly backfacing.
    /// Caller must ensure `backface_culling && closed_solid && clip_planes.is_empty()`.
    #[inline]
    #[must_use]
    pub fn is_backfacing(
        &self,
        offset_rel: [f32; 3],
        cam_forward: [f32; 3],
        is_perspective: bool,
    ) -> bool {
        if self.cone_cutoff >= 1.0 || self.bounds.is_empty() {
            return false;
        }
        let ax = self.cone_axis[0];
        let ay = self.cone_axis[1];
        let az = self.cone_axis[2];
        if is_perspective {
            let cx = ((self.bounds.min.x + self.bounds.max.x) * 0.5) as f32 + offset_rel[0];
            let cy = ((self.bounds.min.y + self.bounds.max.y) * 0.5) as f32 + offset_rel[1];
            let cz = ((self.bounds.min.z + self.bounds.max.z) * 0.5) as f32 + offset_rel[2];
            let dist = (cx * cx + cy * cy + cz * cz).sqrt();
            let dot = cx * ax + cy * ay + cz * az;
            dot > dist * self.cone_cutoff + self.cone_radius_cos
        } else {
            let dot = cam_forward[0] * ax + cam_forward[1] * ay + cam_forward[2] * az;
            dot > self.cone_cutoff
        }
    }
}

/// Expands a 10-bit integer `[0, 1023]` by inserting two zero bits between each input bit.
#[inline]
const fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Computes the 30-bit 3D Morton Z-order code for 10-bit quantized coordinates `(x, y, z)`.
#[inline]
#[must_use]
pub const fn morton30(x: u32, y: u32, z: u32) -> u32 {
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

#[inline]
fn quantize_10(val: f64, min: f64, inv_span: f64) -> u32 {
    if inv_span <= 0.0 || !val.is_finite() {
        return 0;
    }
    let u = ((val - min) * inv_span).clamp(0.0, 1.0);
    ((u * 1023.0 + 0.5) as u32).min(1023)
}

/// Stably sorts `(morton30_key, payload)` pairs by ascending 30-bit key in `O(N)` time using a
/// 3-pass 10-bit LSD radix sort.
///
/// For small slices or keys using the upper two bits (`>= 1 << 30`), falls back to a stable
/// comparison sort so output order always matches stable ascending key order.
pub fn sort_morton30_stable(pairs: &mut [(u32, u32)]) {
    const RADIX_LEN: usize = 1024;
    const RADIX_MASK: u32 = 0x3ff;
    const RADIX_THRESHOLD: usize = 512;

    if pairs.len() < RADIX_THRESHOLD {
        pairs.sort_by_key(|&(code, _)| code);
        return;
    }

    let mut c0 = [0u32; RADIX_LEN];
    let mut c1 = [0u32; RADIX_LEN];
    let mut c2 = [0u32; RADIX_LEN];
    let mut overflow = false;
    for &(code, _) in pairs.iter() {
        if (code >> 30) != 0 {
            overflow = true;
            break;
        }
        if let Some(slot) = c0.get_mut((code & RADIX_MASK) as usize) {
            *slot = slot.wrapping_add(1);
        }
        if let Some(slot) = c1.get_mut(((code >> 10) & RADIX_MASK) as usize) {
            *slot = slot.wrapping_add(1);
        }
        if let Some(slot) = c2.get_mut(((code >> 20) & RADIX_MASK) as usize) {
            *slot = slot.wrapping_add(1);
        }
    }
    if overflow || u32::try_from(pairs.len()).is_err() {
        pairs.sort_by_key(|&(code, _)| code);
        return;
    }

    let prefix_sum = |counts: &mut [u32; RADIX_LEN]| -> bool {
        let mut sum = 0u32;
        let mut non_zero_bins = 0u32;
        for c in counts.iter_mut() {
            let n = *c;
            if n != 0 {
                non_zero_bins += 1;
            }
            *c = sum;
            sum = sum.wrapping_add(n);
        }
        non_zero_bins > 1
    };
    let run0 = prefix_sum(&mut c0);
    let run1 = prefix_sum(&mut c1);
    let run2 = prefix_sum(&mut c2);
    if !run0 && !run1 && !run2 {
        return;
    }

    let mut scratch = vec![(0u32, 0u32); pairs.len()];
    let mut in_scratch = false;

    let scatter =
        |src: &[(u32, u32)], dst: &mut [(u32, u32)], offsets: &mut [u32; RADIX_LEN], shift: u32| {
            for &pair in src {
                let bin = ((pair.0 >> shift) & RADIX_MASK) as usize;
                if let Some(pos) = offsets.get_mut(bin) {
                    let idx = *pos as usize;
                    *pos = pos.wrapping_add(1);
                    if let Some(out) = dst.get_mut(idx) {
                        *out = pair;
                    }
                }
            }
        };

    if run0 {
        scatter(pairs, &mut scratch, &mut c0, 0);
        in_scratch = true;
    }
    if run1 {
        if in_scratch {
            scatter(&scratch, pairs, &mut c1, 10);
            in_scratch = false;
        } else {
            scatter(pairs, &mut scratch, &mut c1, 10);
            in_scratch = true;
        }
    }
    if run2 {
        if in_scratch {
            scatter(&scratch, pairs, &mut c2, 20);
            in_scratch = false;
        } else {
            scatter(pairs, &mut scratch, &mut c2, 20);
            in_scratch = true;
        }
    }
    if in_scratch {
        pairs.copy_from_slice(&scratch);
    }
}

/// Computes tight bounds and a mathematically conservative outward normal cone for a slice of
/// triangle vertices (`3 * k` vertices) using caller-provided position extraction `pos`.
#[must_use]
pub fn compute_cluster_info_by<V>(
    start: u32,
    vertices: &[V],
    pos: impl Fn(&V) -> [f32; 3],
) -> ClusterInfo {
    let count = u32::try_from(vertices.len()).unwrap_or(0);
    let mut bounds = Bounds3::EMPTY;
    let mut sum_n = Vec3::ZERO;
    let mut non_degenerate = 0usize;
    let (tris, _) = vertices.as_chunks::<3>();
    let cache_normals = tris.len() <= MAX_CLUSTER_NORMAL_CACHE;
    let mut cached_normals = [Vec3::ZERO; MAX_CLUSTER_NORMAL_CACHE];

    for [v0, v1, v2] in tris {
        let a = pos(v0);
        let b = pos(v1);
        let c = pos(v2);
        let p0 = Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let p1 = Vec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let p2 = Vec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            return ClusterInfo {
                start,
                count,
                bounds: Bounds3::EMPTY,
                cone_axis: [0.0, 0.0, 0.0],
                cone_cutoff: CONE_DISABLED_CUTOFF,
                cone_radius_cos: 0.0,
            };
        }
        bounds.include(p0);
        bounds.include(p1);
        bounds.include(p2);

        let g = (p1 - p0).cross(p2 - p0);
        let len_sq = g.length_squared();
        if len_sq > 1e-24 && len_sq.is_finite() {
            let n = g / len_sq.sqrt();
            sum_n += n;
            if cache_normals && let Some(dst) = cached_normals.get_mut(non_degenerate) {
                *dst = n;
            }
            non_degenerate += 1;
        }
    }

    if non_degenerate == 0 || bounds.is_empty() {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    let Some(axis) = sum_n.normalized() else {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    };

    let mut min_dot = 1.0_f64;
    if cache_normals {
        for n in cached_normals.iter().take(non_degenerate) {
            min_dot = min_dot.min(n.dot(axis));
        }
    } else {
        for [v0, v1, v2] in tris {
            let a = pos(v0);
            let b = pos(v1);
            let c = pos(v2);
            let p0 = Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
            let p1 = Vec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
            let p2 = Vec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
            let g = (p1 - p0).cross(p2 - p0);
            let len_sq = g.length_squared();
            if len_sq > 1e-24 && len_sq.is_finite() {
                let n = g / len_sq.sqrt();
                min_dot = min_dot.min(n.dot(axis));
            }
        }
    }

    if !min_dot.is_finite() || min_dot <= MIN_CONE_COS {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    let cos_alpha = min_dot.clamp(MIN_CONE_COS, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let cutoff = sin_alpha + CONE_CUTOFF_EPS;
    if !cutoff.is_finite() || cutoff >= 1.0 {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    // Tight bounding-sphere radius around the AABB center plus a small f32 safety margin.
    let center = (bounds.min + bounds.max) * 0.5;
    let mut max_r2 = 0.0_f64;
    for v in vertices {
        let a = pos(v);
        let p = Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        max_r2 = max_r2.max((p - center).length_squared());
    }
    let radius = max_r2.sqrt();
    let radius_cos = radius * cos_alpha + CONE_RADIUS_EPS;
    let ax = axis.to_f32();
    let cutoff_f32 = cutoff as f32;
    let radius_cos_f32 = radius_cos as f32;

    if !ax[0].is_finite()
        || !ax[1].is_finite()
        || !ax[2].is_finite()
        || !cutoff_f32.is_finite()
        || !radius_cos_f32.is_finite()
    {
        return ClusterInfo {
            start,
            count,
            bounds,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: CONE_DISABLED_CUTOFF,
            cone_radius_cos: 0.0,
        };
    }

    ClusterInfo {
        start,
        count,
        bounds,
        cone_axis: ax,
        cone_cutoff: cutoff_f32,
        cone_radius_cos: radius_cos_f32,
    }
}

/// Spatially reorders an opaque triangle list (and optional parallel pick IDs) along a 30-bit 3D
/// Morton Z-order curve and partitions it into 128-triangle spatial clusters with tight AABBs and
/// conservative normal cones.
///
/// Returns `None` if the mesh is smaller than [`MIN_CLUSTER_TRIS`], is not a triangle list, or
/// contains non-finite coordinates (leaving `vertices` and `pick_ids` untouched).
#[must_use]
pub fn cluster_triangles_by<V: Copy>(
    vertices: &mut [V],
    pick_ids: &mut [[u32; 2]],
    hint_bounds: Bounds3,
    pos: impl Fn(&V) -> [f32; 3],
) -> Option<Box<[ClusterInfo]>> {
    if !vertices.len().is_multiple_of(3) {
        return None;
    }
    let tri_count = vertices.len() / 3;
    if tri_count < MIN_CLUSTER_TRIS || u32::try_from(vertices.len()).is_err() {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for v in vertices.iter() {
        let a = pos(v);
        if !a[0].is_finite() || !a[1].is_finite() || !a[2].is_finite() {
            return None;
        }
        min_x = min_x.min(a[0]);
        min_y = min_y.min(a[1]);
        min_z = min_z.min(a[2]);
        max_x = max_x.max(a[0]);
        max_y = max_y.max(a[1]);
        max_z = max_z.max(a[2]);
    }
    let mut bounds = if min_x <= max_x {
        Bounds3::from_corners(
            Vec3::new(f64::from(min_x), f64::from(min_y), f64::from(min_z)),
            Vec3::new(f64::from(max_x), f64::from(max_y), f64::from(max_z)),
        )
    } else {
        Bounds3::EMPTY
    };
    if bounds.is_empty() {
        bounds = hint_bounds;
    }
    if bounds.is_empty() {
        return None;
    }

    let extent = bounds.max - bounds.min;
    let inv_x = if extent.x > 1e-12 {
        1.0 / extent.x
    } else {
        0.0
    };
    let inv_y = if extent.y > 1e-12 {
        1.0 / extent.y
    } else {
        0.0
    };
    let inv_z = if extent.z > 1e-12 {
        1.0 / extent.z
    } else {
        0.0
    };

    let mut order: Vec<(u32, u32)> = Vec::with_capacity(tri_count);
    let (tris, _) = vertices.as_chunks::<3>();
    for (tri_idx, [v0, v1, v2]) in tris.iter().enumerate() {
        let a = pos(v0);
        let b = pos(v1);
        let c = pos(v2);
        let cx = (f64::from(a[0]) + f64::from(b[0]) + f64::from(c[0])) * (1.0 / 3.0);
        let cy = (f64::from(a[1]) + f64::from(b[1]) + f64::from(c[1])) * (1.0 / 3.0);
        let cz = (f64::from(a[2]) + f64::from(b[2]) + f64::from(c[2])) * (1.0 / 3.0);
        let qx = quantize_10(cx, bounds.min.x, inv_x);
        let qy = quantize_10(cy, bounds.min.y, inv_y);
        let qz = quantize_10(cz, bounds.min.z, inv_z);
        order.push((morton30(qx, qy, qz), tri_idx as u32));
    }

    // Deterministic tie-breaking on original triangle index preserves repeatable layouts.
    sort_morton30_stable(&mut order);

    let mut sorted_verts: Vec<V> = Vec::with_capacity(vertices.len());
    let has_picks = pick_ids.len() == vertices.len();
    let mut sorted_picks: Vec<[u32; 2]> = if has_picks {
        Vec::with_capacity(pick_ids.len())
    } else {
        Vec::new()
    };

    for &(_, tri_idx) in &order {
        let base = (tri_idx as usize).saturating_mul(3);
        if let Some(tri) = vertices.get(base..base.saturating_add(3)) {
            sorted_verts.extend_from_slice(tri);
        }
        if has_picks && let Some(pids) = pick_ids.get(base..base.saturating_add(3)) {
            sorted_picks.extend_from_slice(pids);
        }
    }

    if sorted_verts.len() != vertices.len() {
        return None;
    }
    vertices.copy_from_slice(&sorted_verts);
    if has_picks && sorted_picks.len() == pick_ids.len() {
        pick_ids.copy_from_slice(&sorted_picks);
    }

    let cluster_count = vertices.len().div_ceil(CLUSTER_VERTICES);
    let mut clusters = Vec::with_capacity(cluster_count);
    for (idx, chunk) in vertices.chunks(CLUSTER_VERTICES).enumerate() {
        let start = (idx.saturating_mul(CLUSTER_VERTICES)) as u32;
        clusters.push(compute_cluster_info_by(start, chunk, &pos));
    }
    Some(clusters.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q32_32_roundtrip_preserves_sub_millimeter_precision_at_utm_scale() {
        let utm_x = 661_234.567_891_23_f64;
        let cam_x = 661_234.567_000_00_f64;
        assert!(in_q32_range(Vec3::new(utm_x, -utm_x, 0.0)));
        assert!(!in_q32_range(Vec3::new(MAX_Q32_COORD, 0.0, 0.0)));
        assert!(!in_q32_range(Vec3::new(f64::NAN, 0.0, 0.0)));

        let (aw, af) = to_q32_32(utm_x);
        let (bw, bf) = to_q32_32(cam_x);
        let a_i64 = (i64::from(aw) << 32) | i64::from(af);
        let b_i64 = (i64::from(bw) << 32) | i64::from(bf);
        let diff = (a_i64 - b_i64) as f64 / 4_294_967_296.0;
        assert!((diff - (utm_x - cam_x)).abs() < 1e-9);

        // Negative values and hostile inputs never panic.
        let (nw, nf) = to_q32_32(-0.25);
        assert_eq!((nw, nf), (-1, 0xc000_0000));
        assert_eq!(to_q32_32(f64::NAN), (0, 0));
        assert_eq!(to_q32_32(f64::INFINITY), (0, 0));
        assert_eq!(to_q32_32(MAX_Q32_COORD), (0, 0));
    }

    #[test]
    fn depth_cuts_and_bucket_distance_key_handle_hostile_inputs() {
        assert_eq!(
            compute_depth_cuts(Bounds3::EMPTY, Vec3::ZERO, Vec3::Y),
            [f32::MAX; 4]
        );
        let bounds =
            Bounds3::from_corners(Vec3::new(-10.0, 0.0, -5.0), Vec3::new(10.0, 100.0, 5.0));
        assert_eq!(
            compute_depth_cuts(bounds, Vec3::new(f64::NAN, 0.0, 0.0), Vec3::Y),
            [f32::MAX; 4]
        );
        let cuts = compute_depth_cuts(bounds, Vec3::ZERO, Vec3::Y);
        assert!(cuts[0] > 0.0 && cuts[0] < cuts[1] && cuts[1] < cuts[2] && cuts[2] < 100.0);
        assert_eq!(cuts[3], f32::MAX);

        let k_empty = bucket_distance_key(Bounds3::EMPTY, Vec3::ZERO);
        let k_nan = bucket_distance_key(bounds, Vec3::new(f64::NAN, 0.0, 0.0));
        assert_eq!(k_empty, (f64::INFINITY, f64::INFINITY));
        assert_eq!(k_nan, (f64::INFINITY, f64::INFINITY));
    }

    #[test]
    fn generic_clustering_works_on_plain_positions() {
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(MIN_CLUSTER_TRIS * 3);
        for i in 0..MIN_CLUSTER_TRIS {
            let x = (i % 16) as f32;
            let y = (i / 16) as f32;
            verts.push([x, y, 0.0]);
            verts.push([x + 0.5, y, 0.0]);
            verts.push([x, y + 0.5, 0.0]);
        }
        let mut picks = Vec::new();
        let clusters = cluster_triangles_by(&mut verts, &mut picks, Bounds3::EMPTY, |p| *p)
            .expect("generic position clustering must succeed");
        assert_eq!(clusters.len(), 2);
        for c in clusters.iter() {
            assert!(c.cone_cutoff < 0.05);
            assert!((c.cone_axis[2] - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn dispatch_grid_2d_respects_caps_and_zero() {
        assert_eq!(dispatch_grid_2d(0, 64, 65_535), (1, 1, 64));
        assert_eq!(dispatch_grid_2d(100, 64, 65_535), (2, 1, 128));
        assert_eq!(dispatch_grid_2d(100_000, 64, 1024), (1024, 2, 65_536));
    }

    #[test]
    fn sort_morton30_stable_matches_reference_including_ties_and_overflow_keys() {
        // Large mixed-key slice exercising all 3 radix passes and tie preservation.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut pairs: Vec<(u32, u32)> = (0..4096u32)
            .map(|i| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = if i % 7 == 0 {
                    // Force heavy ties across all radix bands.
                    ((rng >> 32) as u32) & 0x3ff
                } else {
                    ((rng >> 34) as u32) & 0x3fff_ffff
                };
                (code, i)
            })
            .collect();
        let mut expected = pairs.clone();
        expected.sort_unstable_by_key(|&(code, idx)| (code, idx));
        sort_morton30_stable(&mut pairs);
        assert_eq!(pairs, expected);

        // Single-band constant keys (early-out path) and hostile >= 2^30 keys (fallback path).
        let mut const_keys: Vec<(u32, u32)> = (0..1024u32).map(|i| (42, i)).collect();
        let const_expected = const_keys.clone();
        sort_morton30_stable(&mut const_keys);
        assert_eq!(const_keys, const_expected);

        let mut hostile: Vec<(u32, u32)> = (0..1024u32).map(|i| (u32::MAX - (i % 19), i)).collect();
        let mut hostile_expected = hostile.clone();
        hostile_expected.sort_by_key(|&(code, _)| code);
        sort_morton30_stable(&mut hostile);
        assert_eq!(hostile, hostile_expected);
    }
}
