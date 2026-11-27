//! GPU-instanced 3D layer (`InstancedMesh3DLayer`) for drawing 100,000+ repeated CAD blocks,
//! structural columns, bolts, trees or markers in a single draw call with per-instance 64-bit GPU
//! picking, flat provoking-vertex prototype indexing, opt-in mirror-safe hardware backface culling,
//! single-dispatch tile-culled GPU compute culling, opt-in two-phase Hi-Z occlusion culling, and
//! multi-viewport support.

use crate::provoking::{self, DedupScratch, FlatSupport};
use crate::section::SectionAa;
use crate::storage_batch;
use crate::vertex::{Mesh3D, Vertex3D};
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, DrawPhase, DrawPhaseMask, Frustum, MAX_CLIP_PLANES, PickId, Vec3, ViewportId,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, GpuCullCtx, LayerRevision, PICK_ID_FORMAT, PaintCtx, PassHookCtx,
    PassHookMask, PassHookStage, PrepareCtx, ViewportLayer, ViewportLifetime,
};
use std::num::NonZeroU64;

const MIN_GPU_CULL_INSTANCES: u32 = 4096;
const INST_FLAG_BOUNDS_TRUSTED: u32 = 1 << 0;
const INST_FLAG_SPLIT_MIRRORED: u32 = 1 << 1;
const INST_FLAG_REVERSE_TILES: u32 = 1 << 2;
const INST_FLAG_REVERSE_LANES: u32 = 1 << 3;

const TILE_FLAG_FINITE: u32 = 1 << 0;
const TILE_FLAG_HAS_NORMAL: u32 = 1 << 1;
const TILE_FLAG_HAS_MIRRORED: u32 = 1 << 2;

const DRAW_ARGS_BUF_BYTES: u64 = 64;
const MIRRORED_ARGS_OFFSET: u64 = 32;
const WORKGROUP_SIZE: u32 = 64;
const MAX_DISPATCH_X: u32 = 65_535;

const STORAGE_PICK_SUFFIX: &str = r#"
@group(1) @binding(2)
var<storage, read> pick_ids: array<vec2<u32>>;

@vertex
fn vs_inst_pick_storage(v: VertIn, idx_in: InstIndexIn) -> PickOut {
    let ci = color_insts[idx_in.inst_idx];
    let pos_rel = v.position * ci.scale_pad.xyz + ci.offset_color.xyz + batch.offset_rel;
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = pick_ids[idx_in.inst_idx];
    return out;
}

@vertex
fn vs_inst_pick_direct_storage(v: VertIn, @builtin(instance_index) inst_idx: u32) -> PickOut {
    let ci = color_insts[inst_idx];
    let pos_rel = v.position * ci.scale_pad.xyz + ci.offset_color.xyz + batch.offset_rel;
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = pick_ids[inst_idx];
    return out;
}
"#;

const CULL_TILE_SINGLE_SUFFIX: &str = r#"
@group(0) @binding(0)
var<uniform> u: InstCullUniforms;

@group(0) @binding(1)
var<storage, read> color_insts: array<ColorInstGpu>;

@group(0) @binding(2)
var<storage, read> tiles: array<InstTileGpu>;

@group(0) @binding(3)
var<storage, read_write> draw_args: array<atomic<u32>>;

@group(0) @binding(4)
var<storage, read_write> visible_indices: array<u32>;

var<workgroup> wg_tile_cls: u32;
var<workgroup> wg_tile_len: u32;
var<workgroup> wg_counts: array<atomic<u32>, 2>;
var<workgroup> wg_bases: array<u32, 2>;

@compute @workgroup_size(64, 1, 1)
fn cull_inst_tile_single(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let wg_linear = wgid.y * u.tile_wg_x + wgid.x;
    let rev = (u.flags & INST_FLAG_REVERSE_TILES) != 0u;
    let t = select(wg_linear, u.tile_count - 1u - wg_linear, rev && wg_linear < u.tile_count);

    if (lid.x < 2u) {
        atomicStore(&wg_counts[lid.x], 0u);
    }
    if (lid.x == 0u) {
        var cls: u32 = TILE_OUTSIDE;
        var tlen: u32 = 0u;
        if (wg_linear < u.tile_count) {
            let tile = tiles[t];
            tlen = tile.count;
            if ((tile.flags & TILE_FLAG_FINITE) == 0u || (u.flags & INST_FLAG_BOUNDS_TRUSTED) == 0u) {
                let split = (u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u;
                let has_n = (tile.flags & TILE_FLAG_HAS_NORMAL) != 0u;
                let has_m = (tile.flags & TILE_FLAG_HAS_MIRRORED) != 0u;
                if (!split || (has_n && !has_m)) {
                    cls = TILE_INSIDE_NORMAL;
                } else if (has_m && !has_n) {
                    cls = TILE_INSIDE_MIRRORED;
                } else {
                    cls = TILE_STRADDLING;
                }
            } else {
                let bmin = tile.bmin + u.batch_offset_rel;
                let bmax = tile.bmax + u.batch_offset_rel;
                let plane_cls = classify_tile_planes(u, bmin, bmax);
                if (plane_cls == 2u) {
                    let split = (u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u;
                    let has_n = (tile.flags & TILE_FLAG_HAS_NORMAL) != 0u;
                    let has_m = (tile.flags & TILE_FLAG_HAS_MIRRORED) != 0u;
                    if (!split || (has_n && !has_m)) {
                        cls = TILE_INSIDE_NORMAL;
                    } else if (has_m && !has_n) {
                        cls = TILE_INSIDE_MIRRORED;
                    } else {
                        cls = TILE_STRADDLING;
                    }
                } else if (plane_cls == 1u) {
                    cls = TILE_STRADDLING;
                }
            }
            if (cls == TILE_INSIDE_NORMAL) {
                wg_bases[0u] = atomicAdd(&draw_args[1u], tlen);
            } else if (cls == TILE_INSIDE_MIRRORED) {
                wg_bases[1u] = atomicAdd(&draw_args[9u], tlen);
            }
        }
        wg_tile_cls = cls;
        wg_tile_len = tlen;
    }
    workgroupBarrier();

    let cls = wg_tile_cls;
    let tlen = wg_tile_len;
    let rev_lane = (u.flags & INST_FLAG_REVERSE_LANES) != 0u;
    var straddle_emit = false;
    var bucket: u32 = 0u;
    var idx: u32 = 0u;
    var local_slot: u32 = 0u;

    if (cls != TILE_OUTSIDE && lid.x < tlen) {
        let lane = select(lid.x, tlen - 1u - lid.x, rev_lane);
        idx = t * 64u + lane;
        if (cls == TILE_INSIDE_NORMAL) {
            visible_indices[wg_bases[0u] + lid.x] = idx;
        } else if (cls == TILE_INSIDE_MIRRORED) {
            visible_indices[u.normal_capacity + wg_bases[1u] + lid.x] = idx;
        } else {
            let ci = color_insts[idx];
            let scale = ci.scale_pad.xyz;
            let a = u.proto_min * scale;
            let c = u.proto_max * scale;
            let bmin = min(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
            let bmax = max(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
            if (test_aabb_planes(u, bmin, bmax)) {
                straddle_emit = true;
                if ((u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u
                    && (scale.x * scale.y * scale.z) < 0.0)
                {
                    bucket = 1u;
                }
            }
        }
    }

    if (straddle_emit) {
        local_slot = atomicAdd(&wg_counts[bucket], 1u);
    }
    workgroupBarrier();

    if (lid.x < 2u) {
        let cnt = atomicLoad(&wg_counts[lid.x]);
        if (cnt > 0u) {
            let word = select(1u, 9u, lid.x == 1u);
            wg_bases[lid.x] = atomicAdd(&draw_args[word], cnt);
        }
    }
    workgroupBarrier();

    if (straddle_emit) {
        let out_base = select(0u, u.normal_capacity, bucket == 1u);
        visible_indices[out_base + wg_bases[bucket] + local_slot] = idx;
    }
}
"#;

const CULL_HIZ_COMMON_SUFFIX: &str = r#"
@group(0) @binding(0)
var<uniform> u: InstCullUniforms;

@group(0) @binding(1)
var<storage, read> color_insts: array<ColorInstGpu>;

@group(0) @binding(2)
var<storage, read_write> vis_state: array<u32>;

@group(0) @binding(3)
var<storage, read_write> draw_args: array<atomic<u32>>;

@group(0) @binding(4)
var<storage, read_write> visible_indices: array<u32>;

var<workgroup> wg_counts: array<atomic<u32>, 2>;
var<workgroup> wg_bases: array<u32, 2>;

fn emit_workgroup_compacted(lid: u32, emit: bool, bucket: u32, idx: u32) {
    if (lid < 2u) {
        atomicStore(&wg_counts[lid], 0u);
    }
    workgroupBarrier();

    var local_slot: u32 = 0u;
    if (emit) {
        local_slot = atomicAdd(&wg_counts[bucket], 1u);
    }
    workgroupBarrier();

    if (lid < 2u) {
        let cnt = atomicLoad(&wg_counts[lid]);
        if (cnt > 0u) {
            let word = select(1u, 9u, lid == 1u);
            wg_bases[lid] = atomicAdd(&draw_args[word], cnt);
        } else {
            wg_bases[lid] = 0u;
        }
    }
    workgroupBarrier();

    if (emit) {
        let out_base = select(0u, u.normal_capacity, bucket == 1u);
        visible_indices[out_base + wg_bases[bucket] + local_slot] = idx;
    }
}
"#;

const CULL_PHASE1_SUFFIX: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn cull_inst_phase1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    var emit = false;
    var bucket: u32 = 0u;
    if (idx < u.instance_count) {
        let ci = color_insts[idx];
        let scale = ci.scale_pad.xyz;
        let a = u.proto_min * scale;
        let c = u.proto_max * scale;
        let bmin = min(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
        let bmax = max(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
        if (!test_aabb_planes(u, bmin, bmax)) {
            vis_state[idx] = 0u;
        } else {
            let prev_vis = (vis_state[idx] & VIS_PREV) != 0u;
            if (prev_vis) {
                emit = true;
                if ((u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u
                    && (scale.x * scale.y * scale.z) < 0.0)
                {
                    bucket = 1u;
                }
                vis_state[idx] = VIS_PREV | VIS_DRAWN_P1 | VIS_PASSED_FS;
            } else {
                vis_state[idx] = VIS_PASSED_FS;
            }
        }
    }
    emit_workgroup_compacted(lid.x, emit, bucket, idx);
}
"#;

const CULL_PHASE2_SUFFIX: &str = r#"
@group(1) @binding(0)
var hiz_tex: texture_2d<f32>;

@compute @workgroup_size(64, 1, 1)
fn cull_inst_phase2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    var emit = false;
    var bucket: u32 = 0u;
    if (idx < u.instance_count) {
        let state = vis_state[idx];
        if ((state & VIS_PASSED_FS) != 0u) {
            let ci = color_insts[idx];
            let scale = ci.scale_pad.xyz;
            var vis = true;
            if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) != 0u) {
                let a = u.proto_min * scale;
                let c = u.proto_max * scale;
                let bmin = min(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
                let bmax = max(a, c) + ci.offset_color.xyz + u.batch_offset_rel;
                if (bounds_finite(bmin, bmax)) {
                    var near_or_behind = false;
                    var min_x = 1e30;
                    var max_x = -1e30;
                    var min_y = 1e30;
                    var max_y = -1e30;
                    var max_z = -1e30;

                    for (var corner_i: u32 = 0u; corner_i < 8u; corner_i = corner_i + 1u) {
                        let corner = vec3<f32>(
                            select(bmin.x, bmax.x, (corner_i & 1u) != 0u),
                            select(bmin.y, bmax.y, (corner_i & 2u) != 0u),
                            select(bmin.z, bmax.z, (corner_i & 4u) != 0u),
                        );
                        let clip = u.view_proj * vec4<f32>(corner, 1.0);
                        if (clip.w <= 1e-6 || clip.z > clip.w) {
                            near_or_behind = true;
                            break;
                        }
                        let inv_w = 1.0 / clip.w;
                        let nx = clip.x * inv_w;
                        let ny = clip.y * inv_w;
                        let nz = clip.z * inv_w;
                        min_x = min(min_x, nx);
                        max_x = max(max_x, nx);
                        min_y = min(min_y, ny);
                        max_y = max(max_y, ny);
                        max_z = max(max_z, nz);
                    }

                    if (!near_or_behind) {
                        if (max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 || max_z < 0.0) {
                            vis = false;
                        } else {
                            let aw = u.active_w;
                            let ah = u.active_h;
                            let u0 = clamp(min_x * 0.5 + 0.5, 0.0, 1.0);
                            let u1 = clamp(max_x * 0.5 + 0.5, 0.0, 1.0);
                            let v0 = clamp(0.5 - max_y * 0.5, 0.0, 1.0);
                            let v1 = clamp(0.5 - min_y * 0.5, 0.0, 1.0);
                            let px0 = u32(max(floor(u0 * f32(aw) - 0.05), 0.0));
                            let py0 = u32(max(floor(v0 * f32(ah) - 0.05), 0.0));
                            let px1 = min(u32(floor(u1 * f32(aw) + 0.05)), aw - 1u);
                            let py1 = min(u32(floor(v1 * f32(ah) + 0.05)), ah - 1u);

                            let max_mip = max(textureNumLevels(hiz_tex), 1u) - 1u;
                            let hx0 = px0;
                            let hy0 = py0;
                            let hx1 = px1;
                            let hy1 = py1;
                            let span = max(hx1 - hx0, hy1 - hy0);
                            var mip: u32 = min(select(0u, 30u - countLeadingZeros(span), span > 3u), max_mip);
                            if (mip < max_mip && (((hx1 >> mip) - (hx0 >> mip)) > 3u || ((hy1 >> mip) - (hy0 >> mip)) > 3u)) {
                                mip = mip + 1u;
                            }
                            let tx0 = i32(hx0 >> mip);
                            let tx1 = i32(hx1 >> mip);
                            let ty0 = i32(hy0 >> mip);
                            let ty1 = i32(hy1 >> mip);
                            let obj_z = max(max_z, 0.0) * 1.0002 + 1e-6;
                            var hiz_min = 1.0;
                            for (var ty: i32 = ty0; ty <= ty1; ty = ty + 1) {
                                for (var tx: i32 = tx0; tx <= tx1; tx = tx + 1) {
                                    let d = textureLoad(hiz_tex, vec2<i32>(tx, ty), i32(mip)).r;
                                    hiz_min = min(hiz_min, d);
                                    if (hiz_min <= obj_z) {
                                        break;
                                    }
                                }
                                if (hiz_min <= obj_z) {
                                    break;
                                }
                            }
                            vis = obj_z >= hiz_min;
                        }
                    }
                }
            }
            vis_state[idx] = select(0u, VIS_PREV, vis);
            if (vis && (state & VIS_DRAWN_P1) == 0u) {
                emit = true;
                if ((u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u
                    && (scale.x * scale.y * scale.z) < 0.0)
                {
                    bucket = 1u;
                }
            }
        }
    }
    emit_workgroup_compacted(lid.x, emit, bucket, idx);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchUniforms {
    offset_rel: [f32; 3],
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorInstGpu {
    offset_color: [f32; 4],
    scale_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstTileGpu {
    bmin: [f32; 3],
    flags: u32,
    bmax: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstCullUniforms {
    view_proj: [[f32; 4]; 4],
    frustum: [[f32; 4]; 6],
    clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    proto_min: [f32; 3],
    frustum_count: u32,
    proto_max: [f32; 3],
    clip_plane_count: u32,
    batch_offset_rel: [f32; 3],
    instance_count: u32,
    active_w: u32,
    active_h: u32,
    normal_capacity: u32,
    flags: u32,
    dispatch_x_threads: u32,
    tile_count: u32,
    tile_wg_x: u32,
    _pad0: u32,
}

/// One GPU instance payload (36 bytes): local offset relative to the batch's `f64` world origin,
/// scale, RGBA color and 64-bit [`PickId`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq)]
pub struct Instance3D {
    /// Local offset from [`InstancedMesh3DLayer::origin`].
    pub offset: [f32; 3],
    /// Non-uniform scale `(sx, sy, sz)`.
    pub scale: [f32; 3],
    /// RGBA color bytes.
    pub color: [u8; 4],
    /// Packed 64-bit [`PickId`].
    pub pick_id: [u32; 2],
}

impl Instance3D {
    /// Creates an instance from a local offset relative to the batch origin.
    #[must_use]
    pub fn new(offset: [f32; 3], scale: [f32; 3], color: [u8; 4], pick_id: PickId) -> Self {
        Self {
            offset,
            scale,
            color,
            pick_id: pick_id.to_rg32u(),
        }
    }
}

fn supports_gpu_cull(device: &wgpu::Device) -> bool {
    if !storage_batch::supports(device) {
        return false;
    }
    let limits = device.limits();
    limits.max_compute_workgroups_per_dimension >= 1024
        && limits.max_compute_invocations_per_workgroup >= WORKGROUP_SIZE
        && limits.max_storage_buffers_per_shader_stage >= 5
}

fn dispatch_grid(count: u32) -> (u32, u32, u32) {
    let total_wgs = count.div_ceil(WORKGROUP_SIZE).max(1);
    let wg_x = total_wgs.min(MAX_DISPATCH_X);
    let wg_y = total_wgs.div_ceil(wg_x).max(1);
    (wg_x, wg_y, wg_x.saturating_mul(WORKGROUP_SIZE))
}

fn tile_dispatch_grid(tile_count: u32, max_wg_x: u32) -> (u32, u32) {
    let cap = max_wg_x.clamp(1, MAX_DISPATCH_X);
    let total = tile_count.max(1);
    let wg_x = total.min(cap);
    let wg_y = total.div_ceil(wg_x).max(1);
    (wg_x, wg_y)
}

#[allow(clippy::too_many_arguments)]
fn build_cull_uniforms(
    camera: &Camera,
    logical_size: iletki_core::Vec2,
    dpi_scale: f32,
    active_px: [u32; 2],
    batch_offset_rel: [f32; 3],
    proto_bounds: Option<([f32; 3], [f32; 3])>,
    tile_axis: Option<[f32; 3]>,
    lane_axis: Option<[f32; 3]>,
    instance_count: u32,
    tile_count: u32,
    normal_capacity: u32,
    max_wg_x: u32,
    split_mirrored: bool,
    pick_rect: Option<[u32; 4]>,
) -> InstCullUniforms {
    let cam_data = camera.to_uniform_data(logical_size, dpi_scale);
    let cam_pos = camera.position_3d();
    let projection = camera.view_proj_relative(logical_size);
    let fwd_v = camera.forward_3d();
    let axis_backwards = |axis: Option<[f32; 3]>| -> bool {
        if let Some(a) = axis
            && fwd_v.is_finite()
        {
            (f64::from(a[0]) * fwd_v.x + f64::from(a[1]) * fwd_v.y + f64::from(a[2]) * fwd_v.z)
                < 0.0
        } else {
            false
        }
    };
    let reverse_tiles = axis_backwards(tile_axis);
    let reverse_lanes = axis_backwards(lane_axis);

    let mut frustum = [[0.0_f32; 4]; 6];
    let mut frustum_count = 0u32;

    if let Some([rx, ry, rw, rh]) = pick_rect
        && active_px[0] > 0
        && active_px[1] > 0
        && rw > 0
        && rh > 0
    {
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
    } else {
        let raw_frustum = Frustum::from_view_proj_reverse_z(projection);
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
    }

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

    let (proto_min, proto_max, trusted_flag) = match proto_bounds {
        Some((min, max)) => (min, max, INST_FLAG_BOUNDS_TRUSTED),
        None => ([0.0; 3], [0.0; 3], 0),
    };
    let flags = trusted_flag
        | if split_mirrored {
            INST_FLAG_SPLIT_MIRRORED
        } else {
            0
        }
        | if reverse_tiles {
            INST_FLAG_REVERSE_TILES
        } else {
            0
        }
        | if reverse_lanes {
            INST_FLAG_REVERSE_LANES
        } else {
            0
        };
    let (_, _, dispatch_x_threads) = dispatch_grid(instance_count);
    let (tile_wg_x, _) = tile_dispatch_grid(tile_count, max_wg_x);

    InstCullUniforms {
        view_proj: cam_data.view_proj_rel,
        frustum,
        clip_planes,
        proto_min,
        frustum_count,
        proto_max,
        clip_plane_count,
        batch_offset_rel,
        instance_count,
        active_w: active_px[0].max(1),
        active_h: active_px[1].max(1),
        normal_capacity,
        flags,
        dispatch_x_threads,
        tile_count,
        tile_wg_x,
        _pad0: 0,
    }
}

struct InstLitVariants {
    lit: wgpu::RenderPipeline,
    lit_unclipped: wgpu::RenderPipeline,
    lit_cull_back: wgpu::RenderPipeline,
    lit_cull_front: wgpu::RenderPipeline,
    section_lit: Option<wgpu::RenderPipeline>,
}

struct InstStoragePipelines {
    color_batch_layout: wgpu::BindGroupLayout,
    pick_batch_layout: wgpu::BindGroupLayout,
    opaque: InstLitVariants,
    blended: InstLitVariants,
    pick: wgpu::RenderPipeline,
    pick_unclipped: wgpu::RenderPipeline,
    pick_direct: wgpu::RenderPipeline,
    pick_direct_unclipped: wgpu::RenderPipeline,
    tile_single_layout: wgpu::BindGroupLayout,
    hiz_group0_layout: wgpu::BindGroupLayout,
    cull_hiz_layout: wgpu::BindGroupLayout,
    cull_tile_single: wgpu::ComputePipeline,
    cull_phase1: wgpu::ComputePipeline,
    cull_phase2: wgpu::ComputePipeline,
    max_wg_x: u32,
}

struct InstPipelines {
    format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa: u32,
    proto_flat: bool,
    batch_layout: wgpu::BindGroupLayout,
    opaque: InstLitVariants,
    blended: InstLitVariants,
    pick: wgpu::RenderPipeline,
    pick_unclipped: wgpu::RenderPipeline,
    storage: Option<InstStoragePipelines>,
}

struct InstCullView {
    instance_generation: u64,
    uniform_buf: wgpu::Buffer,
    pick_uniform_buf: wgpu::Buffer,
    draw_args_buf: wgpu::Buffer,
    visible_indices_buf: wgpu::Buffer,
    vis_state_buf: Option<wgpu::Buffer>,
    tile_single_bg: wgpu::BindGroup,
    pick_tile_single_bg: wgpu::BindGroup,
    hiz_group0_bg: Option<wgpu::BindGroup>,
    cached_hiz: Option<(u64, wgpu::BindGroup)>,
}

impl InstCullView {
    fn new(
        device: &wgpu::Device,
        st: &InstStoragePipelines,
        color_inst_buf: &wgpu::Buffer,
        tile_bounds_buf: &wgpu::Buffer,
        instance_count: u32,
        instance_generation: u64,
        initial_uniforms: &InstCullUniforms,
    ) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d inst cull uniforms"),
            contents: bytemuck::bytes_of(initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pick_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d inst pick cull uniforms"),
            contents: bytemuck::bytes_of(initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let draw_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d inst cull draw args"),
            size: DRAW_ARGS_BUF_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vis_bytes = u64::from(instance_count.max(1)).saturating_mul(4);
        let visible_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d inst cull visible indices"),
            size: vis_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });

        let make_single_bg = |label, u_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &st.tile_single_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: color_inst_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tile_bounds_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: draw_args_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: visible_indices_buf.as_entire_binding(),
                    },
                ],
            })
        };

        let tile_single_bg = make_single_bg("iletki-3d inst tile single bg", &uniform_buf);
        let pick_tile_single_bg =
            make_single_bg("iletki-3d inst pick tile single bg", &pick_uniform_buf);

        Self {
            instance_generation,
            uniform_buf,
            pick_uniform_buf,
            draw_args_buf,
            visible_indices_buf,
            vis_state_buf: None,
            tile_single_bg,
            pick_tile_single_bg,
            hiz_group0_bg: None,
            cached_hiz: None,
        }
    }

    fn ensure_hiz_state(
        &mut self,
        device: &wgpu::Device,
        st: &InstStoragePipelines,
        color_inst_buf: &wgpu::Buffer,
        instance_count: u32,
    ) {
        if self.hiz_group0_bg.is_some() {
            return;
        }
        let vis_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d inst cull vis state"),
            size: u64::from(instance_count.max(1)).saturating_mul(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d inst hiz cull bg"),
            layout: &st.hiz_group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: color_inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vis_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.draw_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.visible_indices_buf.as_entire_binding(),
                },
            ],
        });
        self.vis_state_buf = Some(vis_state_buf);
        self.hiz_group0_bg = Some(bg);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorCullMode {
    Direct,
    SinglePassPreScene,
    TwoPhaseHiZ,
}

const MAX_FACE_BUCKET_INDICES: usize = 12_288;

/// Partitioned prototype indices by exact axis-aligned outward face normal (`+X, -X, +Y, -Y, +Z, -Z`)
/// plus `other` (non-axis-aligned triangles, never culled). Positive non-uniform instance scales
/// preserve exact `±X/±Y/±Z` plane normals, so any bucket whose outward half-space lies entirely
/// behind the camera across the batch AABB is guaranteed back-facing for every instance.
struct ProtoFaceBuckets {
    buckets: [Vec<u16>; 7],
    all_indices: Vec<u16>,
    has_cullable: bool,
}

impl ProtoFaceBuckets {
    fn build(vertices: &[Vertex3D], indices: &[u32]) -> Option<Self> {
        if indices.len() > MAX_FACE_BUCKET_INDICES
            || indices.is_empty()
            || !indices.len().is_multiple_of(3)
            || vertices.len() > usize::from(u16::MAX)
        {
            return None;
        }
        let mut buckets: [Vec<u16>; 7] = std::array::from_fn(|_| Vec::new());
        let mut all_indices = Vec::with_capacity(indices.len());
        let mut has_cullable = false;
        let (tris, _) = indices.as_chunks::<3>();
        for &[i0, i1, i2] in tris {
            let (Some(v0), Some(v1), Some(v2)) = (
                vertices.get(i0 as usize),
                vertices.get(i1 as usize),
                vertices.get(i2 as usize),
            ) else {
                return None;
            };
            let p0 = Vec3::new(
                f64::from(v0.position[0]),
                f64::from(v0.position[1]),
                f64::from(v0.position[2]),
            );
            let p1 = Vec3::new(
                f64::from(v1.position[0]),
                f64::from(v1.position[1]),
                f64::from(v1.position[2]),
            );
            let p2 = Vec3::new(
                f64::from(v2.position[0]),
                f64::from(v2.position[1]),
                f64::from(v2.position[2]),
            );
            let n = (p1 - p0).cross(p2 - p0);
            let len = n.length();
            let bucket = if len.is_finite() && len > 1e-12 {
                let u = n / len;
                let eps = 1e-6;
                if u.x > 1.0 - eps && u.y.abs() < eps && u.z.abs() < eps {
                    has_cullable = true;
                    0
                } else if u.x < -1.0 + eps && u.y.abs() < eps && u.z.abs() < eps {
                    has_cullable = true;
                    1
                } else if u.y > 1.0 - eps && u.x.abs() < eps && u.z.abs() < eps {
                    has_cullable = true;
                    2
                } else if u.y < -1.0 + eps && u.x.abs() < eps && u.z.abs() < eps {
                    has_cullable = true;
                    3
                } else if u.z > 1.0 - eps && u.x.abs() < eps && u.y.abs() < eps {
                    has_cullable = true;
                    4
                } else if u.z < -1.0 + eps && u.x.abs() < eps && u.y.abs() < eps {
                    has_cullable = true;
                    5
                } else {
                    6
                }
            } else {
                6
            };
            let u0 = i0 as u16;
            let u1 = i1 as u16;
            let u2 = i2 as u16;
            all_indices.extend_from_slice(&[u0, u1, u2]);
            if let Some(dst) = buckets.get_mut(bucket) {
                dst.extend_from_slice(&[u0, u1, u2]);
            }
        }
        has_cullable.then_some(Self {
            buckets,
            all_indices,
            has_cullable,
        })
    }

    /// Returns a 6-bit mask of visible axis buckets (bits 0..6 = `+X,-X,+Y,-Y,+Z,-Z`).
    fn visible_mask(camera: &Camera, origin: Vec3, local_bounds: Bounds3) -> u8 {
        let mut mask = 0x3Fu8;
        let is_persp = matches!(
            camera.projection,
            iletki_core::Projection::Perspective3D { .. }
        );
        if is_persp {
            let cam_local = camera.position_3d() - origin;
            if !cam_local.is_finite() {
                return mask;
            }
            let eps = 1e-4;
            if cam_local.x < local_bounds.min.x - eps {
                mask &= !(1 << 0);
            }
            if cam_local.x > local_bounds.max.x + eps {
                mask &= !(1 << 1);
            }
            if cam_local.y < local_bounds.min.y - eps {
                mask &= !(1 << 2);
            }
            if cam_local.y > local_bounds.max.y + eps {
                mask &= !(1 << 3);
            }
            if cam_local.z < local_bounds.min.z - eps {
                mask &= !(1 << 4);
            }
            if cam_local.z > local_bounds.max.z + eps {
                mask &= !(1 << 5);
            }
        } else {
            let fwd = camera.forward_3d();
            if !fwd.is_finite() {
                return mask;
            }
            let eps = 1e-5;
            if fwd.x > eps {
                mask &= !(1 << 0);
            }
            if fwd.x < -eps {
                mask &= !(1 << 1);
            }
            if fwd.y > eps {
                mask &= !(1 << 2);
            }
            if fwd.y < -eps {
                mask &= !(1 << 3);
            }
            if fwd.z > eps {
                mask &= !(1 << 4);
            }
            if fwd.z < -eps {
                mask &= !(1 << 5);
            }
        }
        mask
    }

    fn build_index_bytes(&self, visible_mask: u8) -> (Vec<u16>, u32) {
        let mut out = Vec::with_capacity(self.all_indices.len() + 1);
        for (bit, bucket) in self.buckets.iter().enumerate() {
            if bit == 6 || (visible_mask & (1u8 << bit)) != 0 {
                out.extend_from_slice(bucket);
            }
        }
        let count = u32::try_from(out.len()).unwrap_or(0);
        if !out.len().is_multiple_of(2) {
            out.push(0);
        }
        if out.is_empty() {
            out.extend_from_slice(&[0, 0]);
        }
        (out, count)
    }
}

struct ViewportBinding {
    id: ViewportId,
    lifetime: ViewportLifetime,
    buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    color_storage_bg: Option<(u64, wgpu::BindGroup)>,
    pick_storage_bg: Option<(u64, wgpu::BindGroup)>,
    cull: Option<InstCullView>,
    color_cull_mode: ColorCullMode,
    color_split_mirrored: bool,
    color_has_clips: bool,
    pick_cull_requested: bool,
    pick_cull_encoded: bool,
    pick_has_clips: bool,
    active_face_mask: u8,
    active_index_buf: Option<wgpu::Buffer>,
    active_index_count: u32,
    active_args_template: Option<wgpu::Buffer>,
}

/// GPU-instanced 3D mesh layer rendering up to millions of copies of a prototype [`Mesh3D`]
/// with `f64` world-origin precision, per-instance 64-bit GPU picking, opt-in mirror-safe
/// hardware backface culling, and automatic single-dispatch GPU compute tile/frustum/clip culling
/// on capable backends.
pub struct InstancedMesh3DLayer {
    layer_id: u16,
    revision: LayerRevision,
    prepared_origin: Option<Vec3>,
    /// Shared `f64` anchor for all instance offsets (subtracted from camera position in `f64`).
    pub origin: Vec3,
    closed_solid: bool,
    occlusion_culling: bool,
    flat_support: Option<Option<FlatSupport>>,
    proto_flat: bool,
    prototype: Option<Mesh3D>,
    proto_bounds: Option<([f32; 3], [f32; 3])>,
    proto_face_buckets: Option<ProtoFaceBuckets>,
    local_bounds: Option<Bounds3>,
    tile_axis: Option<[f32; 3]>,
    lane_axis: Option<[f32; 3]>,
    pending_instances: Option<Vec<Instance3D>>,
    vertex_buf: Option<wgpu::Buffer>,
    vertex_count: u32,
    index_buf: Option<wgpu::Buffer>,
    index_format: wgpu::IndexFormat,
    index_count: u32,
    args_template_buf: Option<wgpu::Buffer>,
    instance_buf: Option<wgpu::Buffer>,
    color_inst_buf: Option<wgpu::Buffer>,
    pick_inst_buf: Option<wgpu::Buffer>,
    tile_bounds_buf: Option<wgpu::Buffer>,
    tile_count: u32,
    instance_count: u32,
    normal_count: u32,
    mirrored_count: u32,
    all_scale_positive: bool,
    all_opaque: bool,
    instance_generation: u64,
    pipelines: Option<InstPipelines>,
    use_antialiased_section: bool,
    per_viewport: Vec<ViewportBinding>,
}

impl std::fmt::Debug for InstancedMesh3DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InstancedMesh3DLayer")
            .field("layer_id", &self.layer_id)
            .field("origin", &self.origin)
            .field("closed_solid", &self.closed_solid)
            .field("occlusion_culling", &self.occlusion_culling)
            .field("vertex_count", &self.vertex_count)
            .field("instance_count", &self.instance_count)
            .finish()
    }
}

impl InstancedMesh3DLayer {
    /// Creates a new instanced 3D layer anchored at `origin` with prototype geometry `prototype`.
    #[must_use]
    pub fn new(layer_id: u16, origin: Vec3, prototype: Mesh3D) -> Self {
        let closed_solid = prototype.closed_solid;
        Self {
            layer_id,
            revision: LayerRevision::new(),
            prepared_origin: None,
            origin: if origin.is_finite() {
                origin
            } else {
                Vec3::ZERO
            },
            closed_solid,
            occlusion_culling: false,
            flat_support: None,
            proto_flat: false,
            prototype: Some(prototype),
            proto_bounds: None,
            proto_face_buckets: None,
            local_bounds: None,
            tile_axis: None,
            lane_axis: None,
            pending_instances: None,
            vertex_buf: None,
            vertex_count: 0,
            index_buf: None,
            index_format: wgpu::IndexFormat::Uint16,
            index_count: 0,
            args_template_buf: None,
            instance_buf: None,
            color_inst_buf: None,
            pick_inst_buf: None,
            tile_bounds_buf: None,
            tile_count: 0,
            instance_count: 0,
            normal_count: 0,
            mirrored_count: 0,
            all_scale_positive: false,
            all_opaque: true,
            instance_generation: 0,
            pipelines: None,
            use_antialiased_section: false,
            per_viewport: Vec::new(),
        }
    }

    /// Enables or disables opt-in hardware backface culling for closed outward-wound (CCW)
    /// prototype solids (`false` by default for two-sided CAD rendering).
    ///
    /// Automatically suspends whenever any camera clip plane is active so cut solid interiors
    /// remain visible. Mirrored instances (`scale.x * scale.y * scale.z < 0.0`) are safely handled
    /// with `Face::Front` winding reversal on the GPU-culled path (or left unculled on mixed
    /// direct batches).
    pub fn set_closed_solid(&mut self, closed: bool) {
        if self.closed_solid != closed {
            self.closed_solid = closed;
            self.revision.mark_static();
        }
    }

    /// Returns whether opt-in hardware backface culling is enabled for this layer's prototype.
    #[must_use]
    pub const fn closed_solid(&self) -> bool {
        self.closed_solid
    }

    /// Enables or disables opt-in two-phase Hi-Z occlusion culling (`false` by default).
    ///
    /// When `false` (default), large batches (`>= 4096` instances) run single-dispatch tile-level
    /// GPU compute frustum + clip-plane culling with automatic front-to-back reversal and zero
    /// MSAA store/reload overhead. Enable `true` for densely occluded interior scenes where
    /// foreground walls or slabs hide most instances behind them.
    pub fn set_occlusion_culling(&mut self, enabled: bool) {
        if self.occlusion_culling != enabled {
            self.occlusion_culling = enabled;
            self.revision.mark_static();
        }
    }

    /// Returns whether opt-in two-phase Hi-Z occlusion culling is enabled.
    #[must_use]
    pub const fn occlusion_culling(&self) -> bool {
        self.occlusion_culling
    }

    /// Replaces the instance list (uploaded on the next `prepare`).
    pub fn set_instances(&mut self, instances: Vec<Instance3D>) {
        self.pending_instances = Some(instances);
        self.revision.mark_static();
    }

    /// Returns the number of uploaded instances.
    #[must_use]
    pub const fn instance_count(&self) -> u32 {
        self.instance_count
    }

    fn elem_count(&self) -> u32 {
        if self.index_buf.is_some() {
            self.index_count
        } else {
            self.vertex_count
        }
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        let section_aa = SectionAa::for_viewport(ctx);
        if self.pipelines.as_ref().is_some_and(|p| {
            p.format == ctx.color_format
                && p.depth_format == ctx.depth_format
                && p.msaa == ctx.msaa_samples
                && p.proto_flat == self.proto_flat
                && (section_aa.is_none() || p.opaque.section_lit.is_some())
        }) {
            return;
        }
        let use_either = self
            .flat_support
            .flatten()
            .is_some_and(|support| support.use_either);
        let raw_wgsl = format!(
            "{CAMERA_WGSL}\n{}",
            include_str!("shaders/instanced3d.wgsl")
        );
        let wgsl = if self.proto_flat {
            provoking::make_flat_color_wgsl(&raw_wgsl, use_either)
        } else {
            provoking::adapt_flat_sampling(&raw_wgsl, use_either)
        };
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-3d instanced shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
            });
        let batch_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-3d instanced batch layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-3d instanced pipeline layout"),
                bind_group_layouts: &[Some(ctx.camera_bind_group_layout), Some(&batch_layout)],
                immediate_size: 0,
            });
        let vert_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<Vertex3D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
        };
        let inst_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<Instance3D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                2 => Float32x3,
                3 => Float32x3,
                4 => Uint32,
                5 => Uint32x2
            ],
        };

        let make_lit = |layout: &wgpu::PipelineLayout,
                        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                        shader: &wgpu::ShaderModule,
                        vertex: &str,
                        fragment: &str,
                        cull_mode: Option<wgpu::Face>,
                        blend: Option<wgpu::BlendState>| {
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("iletki-3d instanced lit"),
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
                        targets: &[Some(wgpu::ColorTargetState {
                            format: ctx.color_format,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: ctx.depth_format,
                        depth_write_enabled: Some(true),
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
        };
        let make_lit_variants = |layout: &wgpu::PipelineLayout,
                                 buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                                 base_shader: &wgpu::ShaderModule,
                                 sec_shader: Option<&wgpu::ShaderModule>,
                                 vertex: &str,
                                 vertex_front: &str,
                                 vertex_back: &str,
                                 sec_sampled_vs: &str,
                                 sec_raster_vs: &str,
                                 blend: Option<wgpu::BlendState>| {
            let section_lit = section_aa.zip(sec_shader).map(|(aa, sec)| match aa {
                SectionAa::Sampled => make_lit(
                    layout,
                    buffers,
                    sec,
                    sec_sampled_vs,
                    "fs_inst_sampled",
                    None,
                    blend,
                ),
                SectionAa::Raster => make_lit(
                    layout,
                    buffers,
                    sec,
                    sec_raster_vs,
                    "fs_inst_raster",
                    None,
                    blend,
                ),
            });
            let use_fast = blend.is_none() && self.proto_flat;
            InstLitVariants {
                lit: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    vertex,
                    "fs_inst_lit",
                    None,
                    blend,
                ),
                lit_unclipped: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    vertex,
                    "fs_inst_lit_unclipped",
                    None,
                    blend,
                ),
                lit_cull_back: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    if use_fast { vertex_front } else { vertex },
                    if use_fast {
                        "fs_inst_lit_fast_front"
                    } else {
                        "fs_inst_lit_unclipped"
                    },
                    Some(wgpu::Face::Back),
                    blend,
                ),
                lit_cull_front: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    if use_fast { vertex_back } else { vertex },
                    if use_fast {
                        "fs_inst_lit_fast_back"
                    } else {
                        "fs_inst_lit_unclipped"
                    },
                    Some(wgpu::Face::Front),
                    blend,
                ),
                section_lit,
            }
        };
        let make_pick = |layout: &wgpu::PipelineLayout,
                         buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                         shader: &wgpu::ShaderModule,
                         vertex: &str,
                         fragment: &str| {
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("iletki-3d instanced pick"),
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
                        targets: &[Some(wgpu::ColorTargetState {
                            format: PICK_ID_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..wgpu::PrimitiveState::default()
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
        };

        let direct_buffers = [Some(vert_layout.clone()), Some(inst_layout)];
        let direct_sec_shader = section_aa.map(|aa| {
            let mut src = aa.shader_source(
                &wgsl,
                include_str!("shaders/instanced3d_sampled.wgsl"),
                include_str!("shaders/instanced3d_raster.wgsl"),
            );
            if self.proto_flat {
                src = provoking::make_flat_color_wgsl(&src, use_either);
            } else {
                src = provoking::adapt_flat_sampling(&src, use_either);
            }
            ctx.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d instanced section shader"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        });
        let opaque = make_lit_variants(
            &pipeline_layout,
            &direct_buffers,
            &shader,
            direct_sec_shader.as_ref(),
            "vs_inst_color",
            "vs_inst_color_front",
            "vs_inst_color_back",
            "vs_inst_sampled",
            "vs_inst_raster",
            None,
        );
        let blended = make_lit_variants(
            &pipeline_layout,
            &direct_buffers,
            &shader,
            direct_sec_shader.as_ref(),
            "vs_inst_color",
            "vs_inst_color_front",
            "vs_inst_color_back",
            "vs_inst_sampled",
            "vs_inst_raster",
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let pick = make_pick(
            &pipeline_layout,
            &direct_buffers,
            &shader,
            "vs_inst_pick",
            "fs_inst_pick",
        );
        let pick_unclipped = make_pick(
            &pipeline_layout,
            &direct_buffers,
            &shader,
            "vs_inst_pick",
            "fs_inst_pick_unclipped",
        );

        let storage = supports_gpu_cull(ctx.device).then(|| {
            let st_wgsl = format!(
                "{wgsl}\n{}",
                include_str!("shaders/instanced3d_storage.wgsl")
            );
            let st_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d instanced storage shader"),
                    source: wgpu::ShaderSource::Wgsl(st_wgsl.as_str().into()),
                });
            let st_pick_wgsl = format!("{st_wgsl}\n{STORAGE_PICK_SUFFIX}");
            let st_pick_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d instanced storage pick shader"),
                    source: wgpu::ShaderSource::Wgsl(st_pick_wgsl.as_str().into()),
                });
            let uniform_vs_entry = wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<BatchUniforms>() as u64),
                },
                count: None,
            };
            let color_inst_vs_entry = wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<ColorInstGpu>() as u64),
                },
                count: None,
            };
            let pick_inst_vs_entry = wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<[u32; 2]>() as u64),
                },
                count: None,
            };
            let color_batch_layout =
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("iletki-3d instanced storage color layout"),
                        entries: &[uniform_vs_entry, color_inst_vs_entry],
                    });
            let pick_batch_layout =
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("iletki-3d instanced storage pick layout"),
                        entries: &[uniform_vs_entry, color_inst_vs_entry, pick_inst_vs_entry],
                    });
            let st_color_pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("iletki-3d instanced storage color pipeline layout"),
                        bind_group_layouts: &[
                            Some(ctx.camera_bind_group_layout),
                            Some(&color_batch_layout),
                        ],
                        immediate_size: 0,
                    });
            let st_pick_pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("iletki-3d instanced storage pick pipeline layout"),
                        bind_group_layouts: &[
                            Some(ctx.camera_bind_group_layout),
                            Some(&pick_batch_layout),
                        ],
                        immediate_size: 0,
                    });
            let idx_layout = wgpu::VertexBufferLayout {
                array_stride: size_of::<u32>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![2 => Uint32],
            };
            let st_buffers = [Some(vert_layout.clone()), Some(idx_layout)];
            let st_direct_pick_buffers = [Some(vert_layout)];
            let st_sec_shader = section_aa.map(|aa| {
                let sampled_extra = concat!(
                    include_str!("shaders/instanced3d_sampled.wgsl"),
                    "\n",
                    include_str!("shaders/instanced3d_storage_sampled.wgsl")
                );
                let raster_extra = concat!(
                    include_str!("shaders/instanced3d_raster.wgsl"),
                    "\n",
                    include_str!("shaders/instanced3d_storage_raster.wgsl")
                );
                let mut src = aa.shader_source(&st_wgsl, sampled_extra, raster_extra);
                if self.proto_flat {
                    src = provoking::make_flat_color_wgsl(&src, use_either);
                } else {
                    src = provoking::adapt_flat_sampling(&src, use_either);
                }
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("iletki-3d instanced storage section shader"),
                        source: wgpu::ShaderSource::Wgsl(src.into()),
                    })
            });
            let st_opaque = make_lit_variants(
                &st_color_pipeline_layout,
                &st_buffers,
                &st_shader,
                st_sec_shader.as_ref(),
                "vs_inst_color_storage",
                "vs_inst_color_storage_front",
                "vs_inst_color_storage_back",
                "vs_inst_sampled_storage",
                "vs_inst_raster_storage",
                None,
            );
            let st_blended = make_lit_variants(
                &st_color_pipeline_layout,
                &st_buffers,
                &st_shader,
                st_sec_shader.as_ref(),
                "vs_inst_color_storage",
                "vs_inst_color_storage_front",
                "vs_inst_color_storage_back",
                "vs_inst_sampled_storage",
                "vs_inst_raster_storage",
                Some(wgpu::BlendState::ALPHA_BLENDING),
            );
            let st_pick = make_pick(
                &st_pick_pipeline_layout,
                &st_buffers,
                &st_pick_shader,
                "vs_inst_pick_storage",
                "fs_inst_pick",
            );
            let st_pick_unclipped = make_pick(
                &st_pick_pipeline_layout,
                &st_buffers,
                &st_pick_shader,
                "vs_inst_pick_storage",
                "fs_inst_pick_unclipped",
            );
            let st_pick_direct = make_pick(
                &st_pick_pipeline_layout,
                &st_direct_pick_buffers,
                &st_pick_shader,
                "vs_inst_pick_direct_storage",
                "fs_inst_pick",
            );
            let st_pick_direct_unclipped = make_pick(
                &st_pick_pipeline_layout,
                &st_direct_pick_buffers,
                &st_pick_shader,
                "vs_inst_pick_direct_storage",
                "fs_inst_pick_unclipped",
            );

            let uniform_cs_entry = wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<InstCullUniforms>() as u64),
                },
                count: None,
            };
            let storage_entry = |binding, read_only, min_bytes| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(min_bytes),
                },
                count: None,
            };

            let tile_single_layout =
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("iletki-3d inst tile single cull layout"),
                        entries: &[
                            uniform_cs_entry,
                            storage_entry(1, true, size_of::<ColorInstGpu>() as u64),
                            storage_entry(2, true, size_of::<InstTileGpu>() as u64),
                            storage_entry(3, false, DRAW_ARGS_BUF_BYTES),
                            storage_entry(4, false, 4),
                        ],
                    });
            let hiz_group0_layout =
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("iletki-3d inst hiz cull layout"),
                        entries: &[
                            uniform_cs_entry,
                            storage_entry(1, true, size_of::<ColorInstGpu>() as u64),
                            storage_entry(2, false, 4),
                            storage_entry(3, false, DRAW_ARGS_BUF_BYTES),
                            storage_entry(4, false, 4),
                        ],
                    });
            let cull_hiz_layout =
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("iletki-3d inst cull hiz tex layout"),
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
                    });

            let cull_common = include_str!("shaders/instanced3d_cull.wgsl");
            let single_mod = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d inst tile single cull shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!("{cull_common}\n{CULL_TILE_SINGLE_SUFFIX}").into(),
                    ),
                });
            let p1_mod = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d inst cull phase1 shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!("{cull_common}\n{CULL_HIZ_COMMON_SUFFIX}\n{CULL_PHASE1_SUFFIX}")
                            .into(),
                    ),
                });
            let p2_mod = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("iletki-3d inst cull phase2 shader"),
                    source: wgpu::ShaderSource::Wgsl(
                        format!("{cull_common}\n{CULL_HIZ_COMMON_SUFFIX}\n{CULL_PHASE2_SUFFIX}")
                            .into(),
                    ),
                });

            let single_pl_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("iletki-3d inst tile single pipeline layout"),
                        bind_group_layouts: &[Some(&tile_single_layout)],
                        immediate_size: 0,
                    });
            let p1_layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("iletki-3d inst cull phase1 layout"),
                    bind_group_layouts: &[Some(&hiz_group0_layout)],
                    immediate_size: 0,
                });
            let p2_layout = ctx
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("iletki-3d inst cull phase2 layout"),
                    bind_group_layouts: &[Some(&hiz_group0_layout), Some(&cull_hiz_layout)],
                    immediate_size: 0,
                });

            let make_compute = |label, layout: &wgpu::PipelineLayout, module, entry| {
                ctx.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(layout),
                        module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
            };

            let cull_tile_single = make_compute(
                "iletki-3d inst cull tile single",
                &single_pl_layout,
                &single_mod,
                "cull_inst_tile_single",
            );
            let cull_phase1 = make_compute(
                "iletki-3d inst cull phase1",
                &p1_layout,
                &p1_mod,
                "cull_inst_phase1",
            );
            let cull_phase2 = make_compute(
                "iletki-3d inst cull phase2",
                &p2_layout,
                &p2_mod,
                "cull_inst_phase2",
            );

            let max_wg_x = ctx
                .device
                .limits()
                .max_compute_workgroups_per_dimension
                .clamp(1, MAX_DISPATCH_X);

            InstStoragePipelines {
                color_batch_layout,
                pick_batch_layout,
                opaque: st_opaque,
                blended: st_blended,
                pick: st_pick,
                pick_unclipped: st_pick_unclipped,
                pick_direct: st_pick_direct,
                pick_direct_unclipped: st_pick_direct_unclipped,
                tile_single_layout,
                hiz_group0_layout,
                cull_hiz_layout,
                cull_tile_single,
                cull_phase1,
                cull_phase2,
                max_wg_x,
            }
        });

        self.per_viewport.clear();
        self.pipelines = Some(InstPipelines {
            format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            proto_flat: self.proto_flat,
            batch_layout,
            opaque,
            blended,
            pick,
            pick_unclipped,
            storage,
        });
    }

    fn encode_tile_single_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        st: &InstStoragePipelines,
        template: &wgpu::Buffer,
        cull: &InstCullView,
        for_pick: bool,
    ) {
        encoder.copy_buffer_to_buffer(template, 0, &cull.draw_args_buf, 0, DRAW_ARGS_BUF_BYTES);
        let bg = if for_pick {
            &cull.pick_tile_single_bg
        } else {
            &cull.tile_single_bg
        };
        let (wg_x, wg_y) = tile_dispatch_grid(self.tile_count, st.max_wg_x);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if for_pick {
                "iletki-3d inst pick tile cull"
            } else {
                "iletki-3d inst tile cull"
            }),
            timestamp_writes: None,
        });
        pass.set_pipeline(&st.cull_tile_single);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    fn draw_indirect_color(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vbuf: &wgpu::Buffer,
        st: &InstStoragePipelines,
        binding: &ViewportBinding,
    ) {
        let (Some((_, storage_bg)), Some(cull)) = (&binding.color_storage_bg, &binding.cull) else {
            return;
        };
        let variants = if self.all_opaque {
            &st.opaque
        } else {
            &st.blended
        };
        let has_clips = binding.color_has_clips;
        pass.set_bind_group(1, storage_bg, &[]);
        pass.set_vertex_buffer(0, vbuf.slice(..));
        let use_active_ib = binding.active_index_buf.is_some() && binding.active_face_mask != 0x3F;
        if use_active_ib && binding.active_index_count == 0 {
            return;
        }
        if let Some(ibuf) = if use_active_ib {
            binding.active_index_buf.as_ref()
        } else {
            self.index_buf.as_ref()
        } {
            pass.set_index_buffer(ibuf.slice(..), self.index_format);
        }

        let issue = |pass: &mut wgpu::RenderPass<'_>, args_offset: u64| {
            if self.index_buf.is_some() {
                pass.draw_indexed_indirect(&cull.draw_args_buf, args_offset);
            } else {
                pass.draw_indirect(&cull.draw_args_buf, args_offset);
            }
        };

        if binding.color_split_mirrored {
            let normal_end = u64::from(self.normal_count).saturating_mul(4);
            let total_end = u64::from(self.instance_count).saturating_mul(4);
            if self.normal_count > 0 {
                pass.set_pipeline(&variants.lit_cull_back);
                pass.set_vertex_buffer(1, cull.visible_indices_buf.slice(0..normal_end));
                issue(pass, 0);
            }
            if self.mirrored_count > 0 {
                pass.set_pipeline(&variants.lit_cull_front);
                pass.set_vertex_buffer(1, cull.visible_indices_buf.slice(normal_end..total_end));
                issue(pass, MIRRORED_ARGS_OFFSET);
            }
            return;
        }

        let pl = if has_clips {
            variants
                .section_lit
                .as_ref()
                .filter(|_| self.use_antialiased_section)
                .unwrap_or(&variants.lit)
        } else if self.closed_solid {
            if self.mirrored_count == 0 {
                &variants.lit_cull_back
            } else if self.normal_count == 0 {
                &variants.lit_cull_front
            } else {
                &variants.lit_unclipped
            }
        } else {
            &variants.lit_unclipped
        };
        pass.set_pipeline(pl);
        pass.set_vertex_buffer(1, cull.visible_indices_buf.slice(..));
        issue(pass, 0);
    }
}

impl<W> ViewportLayer<W> for InstancedMesh3DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        if self.instance_count > 0
            || self
                .pending_instances
                .as_ref()
                .is_some_and(|v| !v.is_empty())
        {
            DrawPhaseMask::OPAQUE.union(DrawPhaseMask::PICKING)
        } else {
            DrawPhaseMask::NONE
        }
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn uses_gpu_culling(&self, viewport_id: ViewportId) -> bool {
        self.pipelines.as_ref().is_some_and(|p| p.storage.is_some())
            && self.args_template_buf.is_some()
            && self.per_viewport.iter().any(|b| {
                b.id == viewport_id
                    && b.color_cull_mode == ColorCullMode::TwoPhaseHiZ
                    && b.cull.as_ref().is_some_and(|c| c.hiz_group0_bg.is_some())
            })
    }

    fn pass_hooks(&self, viewport_id: ViewportId) -> PassHookMask {
        if self.pipelines.as_ref().is_some_and(|p| p.storage.is_some())
            && self.args_template_buf.is_some()
            && self.per_viewport.iter().any(|b| {
                b.id == viewport_id
                    && b.color_cull_mode == ColorCullMode::SinglePassPreScene
                    && b.cull.is_some()
            })
        {
            PassHookMask::PRE_SCENE
        } else {
            PassHookMask::NONE
        }
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage != PassHookStage::PreScene {
            return;
        }
        let (Some(st), Some(template)) = (
            self.pipelines.as_ref().and_then(|p| p.storage.as_ref()),
            self.args_template_buf.as_ref(),
        ) else {
            return;
        };
        let Some(binding) = self.per_viewport.iter().find(|b| {
            b.id == ctx.viewport_id && b.color_cull_mode == ColorCullMode::SinglePassPreScene
        }) else {
            return;
        };
        let Some(cull) = &binding.cull else {
            return;
        };
        let active_tpl = if binding.active_face_mask != 0x3F {
            binding.active_args_template.as_ref().unwrap_or(template)
        } else {
            template
        };
        self.encode_tile_single_pass(encoder, st, active_tpl, cull, false);
    }

    fn encode_gpu_cull_phase1(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        let (Some(st), Some(template)) = (
            self.pipelines.as_ref().and_then(|p| p.storage.as_ref()),
            self.args_template_buf.as_ref(),
        ) else {
            return;
        };
        let Some(binding) = self
            .per_viewport
            .iter()
            .find(|b| b.id == ctx.viewport_id && b.color_cull_mode == ColorCullMode::TwoPhaseHiZ)
        else {
            return;
        };
        let Some(cull) = &binding.cull else {
            return;
        };
        let Some(hiz_bg0) = &cull.hiz_group0_bg else {
            return;
        };
        let active_tpl = if binding.active_face_mask != 0x3F {
            binding.active_args_template.as_ref().unwrap_or(template)
        } else {
            template
        };
        encoder.copy_buffer_to_buffer(active_tpl, 0, &cull.draw_args_buf, 0, DRAW_ARGS_BUF_BYTES);
        let (wg_x, wg_y, _) = dispatch_grid(self.instance_count);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-3d inst cull phase1"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&st.cull_phase1);
        pass.set_bind_group(0, hiz_bg0, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    fn encode_gpu_cull_phase2(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        hiz_view: &wgpu::TextureView,
        _hiz_size: [u32; 2],
        _hiz_mip_count: u32,
        hiz_generation: u64,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        let (Some(st), Some(template)) = (
            self.pipelines.as_ref().and_then(|p| p.storage.as_ref()),
            self.args_template_buf.as_ref(),
        ) else {
            return;
        };
        let Some(binding) = self
            .per_viewport
            .iter_mut()
            .find(|b| b.id == ctx.viewport_id && b.color_cull_mode == ColorCullMode::TwoPhaseHiZ)
        else {
            return;
        };
        let Some(cull) = binding.cull.as_mut() else {
            return;
        };
        let active_tpl = if binding.active_face_mask != 0x3F {
            binding.active_args_template.as_ref().unwrap_or(template)
        } else {
            template
        };
        encoder.copy_buffer_to_buffer(active_tpl, 0, &cull.draw_args_buf, 0, DRAW_ARGS_BUF_BYTES);
        let rebuild_hiz = cull
            .cached_hiz
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != hiz_generation);
        if rebuild_hiz {
            let hiz_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d inst cull hiz bg"),
                layout: &st.cull_hiz_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hiz_view),
                }],
            });
            cull.cached_hiz = Some((hiz_generation, hiz_bg));
        }
        let (Some(hiz_bg0), Some((_, hiz_bg))) = (&cull.hiz_group0_bg, &cull.cached_hiz) else {
            return;
        };
        let (wg_x, wg_y, _) = dispatch_grid(self.instance_count);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-3d inst cull phase2"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&st.cull_phase2);
        pass.set_bind_group(0, hiz_bg0, &[]);
        pass.set_bind_group(1, hiz_bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    fn encode_pick_prepare(&mut self, encoder: &mut wgpu::CommandEncoder, ctx: &GpuCullCtx<'_, W>) {
        let (Some(st), Some(template)) = (
            self.pipelines.as_ref().and_then(|p| p.storage.as_ref()),
            self.args_template_buf.as_ref(),
        ) else {
            return;
        };
        let Some(idx) = self
            .per_viewport
            .iter()
            .position(|b| b.id == ctx.viewport_id && b.pick_cull_requested)
        else {
            return;
        };
        if let Some(cull) = self.per_viewport.get(idx).and_then(|b| b.cull.as_ref()) {
            self.encode_tile_single_pass(encoder, st, template, cull, true);
        }
        if let Some(binding) = self.per_viewport.get_mut(idx) {
            binding.pick_cull_encoded = true;
        }
    }

    fn paint_phase2(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        if phase != DrawPhase::Opaque || self.vertex_count == 0 || self.instance_count == 0 {
            return;
        }
        let (Some(st), Some(vbuf)) = (
            self.pipelines.as_ref().and_then(|p| p.storage.as_ref()),
            self.vertex_buf.as_ref(),
        ) else {
            return;
        };
        let Some(binding) = self
            .per_viewport
            .iter()
            .find(|b| b.id == ctx.viewport_id && b.color_cull_mode == ColorCullMode::TwoPhaseHiZ)
        else {
            return;
        };
        self.draw_indirect_color(pass, vbuf, st, binding);
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.per_viewport
            .retain(|binding| binding.lifetime.is_alive());
        if self.prepared_origin != Some(self.origin) {
            self.prepared_origin = Some(self.origin);
            self.revision.mark_static();
        }
        let flat_support = *self
            .flat_support
            .get_or_insert_with(|| provoking::detect_flat_support(ctx.device, ctx.queue));
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        self.use_antialiased_section = ctx.supports_section_antialiasing() && has_clip_planes;
        let has_storage_cull = supports_gpu_cull(ctx.device);

        if let Some(proto) = &self.prototype
            && !ctx.uploads.reserve(size_of_val(proto.vertices.as_slice()))
        {
            return true;
        }
        if let Some(proto) = self.prototype.take() {
            self.revision.mark_static();
            self.vertex_count = u32::try_from(proto.vertices.len()).unwrap_or(0);
            self.index_buf = None;
            self.index_count = 0;
            self.proto_flat = false;
            self.proto_face_buckets = None;
            self.args_template_buf = None;

            if proto.vertices.is_empty() {
                self.proto_bounds = None;
                self.vertex_buf = None;
            } else {
                let mut bmin = [f32::INFINITY; 3];
                let mut bmax = [f32::NEG_INFINITY; 3];
                let mut all_finite = true;
                for v in &proto.vertices {
                    let [x, y, z] = v.position;
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        bmin[0] = bmin[0].min(x);
                        bmin[1] = bmin[1].min(y);
                        bmin[2] = bmin[2].min(z);
                        bmax[0] = bmax[0].max(x);
                        bmax[1] = bmax[1].max(y);
                        bmax[2] = bmax[2].max(z);
                    } else {
                        all_finite = false;
                        break;
                    }
                }
                self.proto_bounds = (all_finite && bmin[0] <= bmax[0]).then_some((bmin, bmax));

                // Flat provoking-vertex deduplication (~3x fewer VS invocations on flat CAD
                // prototypes, bit-exact shading) with exact-record fallback for smooth meshes.
                let mut scratch = DedupScratch::default();
                let mut indexed = false;
                if proto.vertices.len() >= 6 && proto.vertices.len().is_multiple_of(3) {
                    if let Some(flat) = flat_support
                        && provoking::is_flat_eligible(&proto.vertices, None)
                        && provoking::build_provoking_indexed(
                            &proto.vertices,
                            None,
                            flat.corner,
                            &mut scratch,
                        )
                        && scratch.vertices.len() < proto.vertices.len()
                    {
                        self.proto_flat = true;
                        indexed = true;
                    } else if provoking::build_exact_indexed(&proto.vertices, None, &mut scratch)
                        && scratch.vertices.len() < proto.vertices.len()
                    {
                        indexed = true;
                    }
                }

                if indexed {
                    self.vertex_buf = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d instanced proto vertices (indexed)"),
                            contents: bytemuck::cast_slice(&scratch.vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        },
                    ));
                    self.index_count = u32::try_from(scratch.indices.len()).unwrap_or(0);
                    if scratch.vertices.len() <= usize::from(u16::MAX) {
                        let mut idx16: Vec<u16> =
                            scratch.indices.iter().map(|&i| i as u16).collect();
                        if !idx16.len().is_multiple_of(2) {
                            idx16.push(0);
                        }
                        self.index_format = wgpu::IndexFormat::Uint16;
                        self.index_buf = Some(ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("iletki-3d instanced proto indices u16"),
                                contents: bytemuck::cast_slice(&idx16),
                                usage: wgpu::BufferUsages::INDEX,
                            },
                        ));
                        self.proto_face_buckets =
                            ProtoFaceBuckets::build(&scratch.vertices, &scratch.indices);
                    } else {
                        self.index_format = wgpu::IndexFormat::Uint32;
                        self.index_buf = Some(ctx.device.create_buffer_init(
                            &wgpu::util::BufferInitDescriptor {
                                label: Some("iletki-3d instanced proto indices u32"),
                                contents: bytemuck::cast_slice(&scratch.indices),
                                usage: wgpu::BufferUsages::INDEX,
                            },
                        ));
                    }
                } else {
                    self.vertex_buf = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d instanced proto vertices"),
                            contents: bytemuck::cast_slice(&proto.vertices),
                            usage: wgpu::BufferUsages::VERTEX,
                        },
                    ));
                }

                let elem = self.elem_count();
                if elem > 0 {
                    let template: [u32; 16] =
                        [elem, 0, 0, 0, 0, 0, 0, 0, elem, 0, 0, 0, 0, 0, 0, 0];
                    self.args_template_buf = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d inst cull args template"),
                            contents: bytemuck::cast_slice(&template),
                            usage: wgpu::BufferUsages::COPY_SRC,
                        },
                    ));
                }
            }
            ctx.uploads.finish_upload();
        }

        self.ensure_pipelines(ctx);
        if self.pipelines.is_none() {
            return false;
        }

        let pending = self
            .pending_instances
            .as_ref()
            .is_some_and(|instances| !ctx.uploads.reserve(size_of_val(instances.as_slice())));
        if !pending && let Some(insts) = self.pending_instances.take() {
            self.revision.mark_static();
            self.instance_count = u32::try_from(insts.len()).unwrap_or(0);
            self.normal_count = 0;
            self.mirrored_count = 0;
            self.all_scale_positive = true;
            self.all_opaque = true;
            self.local_bounds = None;
            self.tile_axis = None;
            self.lane_axis = None;
            self.instance_buf = None;
            self.color_inst_buf = None;
            self.pick_inst_buf = None;
            self.tile_bounds_buf = None;
            self.tile_count = 0;

            let mut global_min = [f32::INFINITY; 3];
            let mut global_max = [f32::NEG_INFINITY; 3];
            let mut global_finite = self.proto_bounds.is_some();

            let use_storage_layout =
                has_storage_cull && self.instance_count >= MIN_GPU_CULL_INSTANCES;
            if use_storage_layout {
                let n = insts.len();
                let t_count = n.div_ceil(WORKGROUP_SIZE as usize);
                let mut color_insts = Vec::with_capacity(n);
                let mut pick_insts = Vec::with_capacity(n);
                let mut tiles = Vec::with_capacity(t_count);
                let pb = self.proto_bounds;

                for chunk in insts.chunks(WORKGROUP_SIZE as usize) {
                    let mut tmin = [f32::INFINITY; 3];
                    let mut tmax = [f32::NEG_INFINITY; 3];
                    let mut tfinite = pb.is_some();
                    let mut has_normal = false;
                    let mut has_mirrored = false;

                    for inst in chunk {
                        if inst.color[3] < 255 {
                            self.all_opaque = false;
                        }
                        if !(inst.scale[0] > 0.0 && inst.scale[1] > 0.0 && inst.scale[2] > 0.0) {
                            self.all_scale_positive = false;
                        }
                        let det = inst.scale[0] * inst.scale[1] * inst.scale[2];
                        if det < 0.0 {
                            self.mirrored_count = self.mirrored_count.saturating_add(1);
                            has_mirrored = true;
                        } else {
                            self.normal_count = self.normal_count.saturating_add(1);
                            has_normal = true;
                        }
                        if let Some((pmin, pmax)) = pb {
                            let ax = pmin[0] * inst.scale[0];
                            let ay = pmin[1] * inst.scale[1];
                            let az = pmin[2] * inst.scale[2];
                            let cx = pmax[0] * inst.scale[0];
                            let cy = pmax[1] * inst.scale[1];
                            let cz = pmax[2] * inst.scale[2];
                            let ix0 = ax.min(cx) + inst.offset[0];
                            let iy0 = ay.min(cy) + inst.offset[1];
                            let iz0 = az.min(cz) + inst.offset[2];
                            let ix1 = ax.max(cx) + inst.offset[0];
                            let iy1 = ay.max(cy) + inst.offset[1];
                            let iz1 = az.max(cz) + inst.offset[2];
                            if ix0.is_finite()
                                && iy0.is_finite()
                                && iz0.is_finite()
                                && ix1.is_finite()
                                && iy1.is_finite()
                                && iz1.is_finite()
                            {
                                tmin[0] = tmin[0].min(ix0);
                                tmin[1] = tmin[1].min(iy0);
                                tmin[2] = tmin[2].min(iz0);
                                tmax[0] = tmax[0].max(ix1);
                                tmax[1] = tmax[1].max(iy1);
                                tmax[2] = tmax[2].max(iz1);
                            } else {
                                tfinite = false;
                            }
                        }
                        color_insts.push(ColorInstGpu {
                            offset_color: [
                                inst.offset[0],
                                inst.offset[1],
                                inst.offset[2],
                                f32::from_bits(u32::from_le_bytes(inst.color)),
                            ],
                            scale_pad: [inst.scale[0], inst.scale[1], inst.scale[2], 0.0],
                        });
                        pick_insts.push(inst.pick_id);
                    }

                    let mut tflags = 0u32;
                    if tfinite && tmin[0] <= tmax[0] {
                        tflags |= TILE_FLAG_FINITE;
                        global_min[0] = global_min[0].min(tmin[0]);
                        global_min[1] = global_min[1].min(tmin[1]);
                        global_min[2] = global_min[2].min(tmin[2]);
                        global_max[0] = global_max[0].max(tmax[0]);
                        global_max[1] = global_max[1].max(tmax[1]);
                        global_max[2] = global_max[2].max(tmax[2]);
                    } else {
                        global_finite = false;
                        tmin = [0.0; 3];
                        tmax = [0.0; 3];
                    }
                    if has_normal {
                        tflags |= TILE_FLAG_HAS_NORMAL;
                    }
                    if has_mirrored {
                        tflags |= TILE_FLAG_HAS_MIRRORED;
                    }
                    tiles.push(InstTileGpu {
                        bmin: tmin,
                        flags: tflags,
                        bmax: tmax,
                        count: u32::try_from(chunk.len()).unwrap_or(0),
                    });
                }

                // Compute linear-index covariance across tiles (primary progression axis, e.g. +Y
                // for row-major grids) and wrap-safe normalized adjacent-step mean (lane axis, +X).
                let t_len = tiles.len();
                if t_len >= 2 {
                    let denom = (t_len - 1) as f64;
                    let mut cov = [0.0_f64; 3];
                    for (ti, tile) in tiles.iter().enumerate() {
                        if (tile.flags & TILE_FLAG_FINITE) != 0 {
                            let w = (ti as f64 / denom) * 2.0 - 1.0;
                            cov[0] += w * 0.5 * (f64::from(tile.bmin[0]) + f64::from(tile.bmax[0]));
                            cov[1] += w * 0.5 * (f64::from(tile.bmin[1]) + f64::from(tile.bmax[1]));
                            cov[2] += w * 0.5 * (f64::from(tile.bmin[2]) + f64::from(tile.bmax[2]));
                        }
                    }
                    let ax = [cov[0] as f32, cov[1] as f32, cov[2] as f32];
                    if ax.into_iter().all(f32::is_finite) {
                        self.tile_axis = Some(ax);
                    }
                }
                let sample_step = (insts.len() / 512).max(1);
                let mut lane_sum = [0.0_f64; 3];
                let mut k = 0usize;
                while k + 1 < insts.len() {
                    if let (Some(a), Some(b)) = (insts.get(k), insts.get(k + 1)) {
                        let dx = f64::from(b.offset[0]) - f64::from(a.offset[0]);
                        let dy = f64::from(b.offset[1]) - f64::from(a.offset[1]);
                        let dz = f64::from(b.offset[2]) - f64::from(a.offset[2]);
                        let len = (dx * dx + dy * dy + dz * dz).sqrt();
                        if len.is_finite() && len > 1e-6 {
                            let inv = 1.0 / len;
                            lane_sum[0] += dx * inv;
                            lane_sum[1] += dy * inv;
                            lane_sum[2] += dz * inv;
                        }
                    }
                    k = k.saturating_add(sample_step);
                }
                let lax = [lane_sum[0] as f32, lane_sum[1] as f32, lane_sum[2] as f32];
                if lax.into_iter().all(f32::is_finite) {
                    self.lane_axis = Some(lax);
                }

                self.tile_count = u32::try_from(tiles.len()).unwrap_or(0);
                self.color_inst_buf = Some(ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("iletki-3d instances color storage"),
                        contents: bytemuck::cast_slice(&color_insts),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
                self.pick_inst_buf = Some(ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("iletki-3d instances pick storage"),
                        contents: bytemuck::cast_slice(&pick_insts),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
                self.tile_bounds_buf = Some(ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("iletki-3d instances tile bounds"),
                        contents: bytemuck::cast_slice(&tiles),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
            } else {
                for inst in &insts {
                    if inst.color[3] < 255 {
                        self.all_opaque = false;
                    }
                    if !(inst.scale[0] > 0.0 && inst.scale[1] > 0.0 && inst.scale[2] > 0.0) {
                        self.all_scale_positive = false;
                    }
                    let det = inst.scale[0] * inst.scale[1] * inst.scale[2];
                    if det < 0.0 {
                        self.mirrored_count = self.mirrored_count.saturating_add(1);
                    } else {
                        self.normal_count = self.normal_count.saturating_add(1);
                    }
                }
                if self.instance_count > 0 {
                    self.instance_buf = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d instances"),
                            contents: bytemuck::cast_slice(&insts),
                            usage: wgpu::BufferUsages::VERTEX,
                        },
                    ));
                }
                global_finite = false;
            }

            if global_finite && global_min[0] <= global_max[0] {
                self.local_bounds = Some(Bounds3::from_corners(
                    Vec3::new(
                        f64::from(global_min[0]),
                        f64::from(global_min[1]),
                        f64::from(global_min[2]),
                    ),
                    Vec3::new(
                        f64::from(global_max[0]),
                        f64::from(global_max[1]),
                        f64::from(global_max[2]),
                    ),
                ));
            }
            self.instance_generation = self.instance_generation.wrapping_add(1);
            ctx.uploads.finish_upload();
        }

        let Some(p) = &self.pipelines else {
            return pending;
        };

        // Per-ViewportId uniform buffer and GPU culling buffers so 4-way quad views never clobber!
        let vp_id = ctx.viewport_id;
        let vp_idx = if let Some(idx) = self.per_viewport.iter().position(|b| b.id == vp_id) {
            idx
        } else {
            let buf = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("iletki-3d instanced batch uniforms"),
                    contents: bytemuck::bytes_of(&BatchUniforms::zeroed()),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-3d instanced batch bg"),
                layout: &p.batch_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            let idx = self.per_viewport.len();
            self.per_viewport.push(ViewportBinding {
                id: vp_id,
                lifetime: ctx.viewport_lifetime(),
                buf,
                bg,
                color_storage_bg: None,
                pick_storage_bg: None,
                cull: None,
                color_cull_mode: ColorCullMode::Direct,
                color_split_mirrored: false,
                color_has_clips: false,
                pick_cull_requested: false,
                pick_cull_encoded: false,
                pick_has_clips: false,
                active_face_mask: 0x3F,
                active_index_buf: None,
                active_index_count: 0,
                active_args_template: None,
            });
            idx
        };

        let offset_rel = (self.origin - ctx.camera.position_3d()).to_f32();
        let batch_u = BatchUniforms {
            offset_rel,
            _pad: 0.0,
        };
        let picking = ctx.picking_rect_px();
        let can_gpu_cull = p.storage.is_some()
            && self.color_inst_buf.is_some()
            && self.pick_inst_buf.is_some()
            && self.tile_bounds_buf.is_some()
            && self.args_template_buf.is_some()
            && self.instance_count >= MIN_GPU_CULL_INSTANCES
            && self.elem_count() > 0;

        if let Some(binding) = self.per_viewport.get_mut(vp_idx) {
            ctx.queue
                .write_buffer(&binding.buf, 0, bytemuck::bytes_of(&batch_u));

            if can_gpu_cull
                && let (Some(st), Some(cbuf), Some(pbuf), Some(tbuf)) = (
                    p.storage.as_ref(),
                    self.color_inst_buf.as_ref(),
                    self.pick_inst_buf.as_ref(),
                    self.tile_bounds_buf.as_ref(),
                )
            {
                let need_color_bg = binding
                    .color_storage_bg
                    .as_ref()
                    .is_none_or(|(g, _)| *g != self.instance_generation);
                if need_color_bg {
                    let sbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("iletki-3d instanced storage color bg"),
                        layout: &st.color_batch_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: binding.buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cbuf.as_entire_binding(),
                            },
                        ],
                    });
                    binding.color_storage_bg = Some((self.instance_generation, sbg));
                }
                let need_pick_bg = binding
                    .pick_storage_bg
                    .as_ref()
                    .is_none_or(|(g, _)| *g != self.instance_generation);
                if need_pick_bg {
                    let pbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("iletki-3d instanced storage pick bg"),
                        layout: &st.pick_batch_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: binding.buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cbuf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pbuf.as_entire_binding(),
                            },
                        ],
                    });
                    binding.pick_storage_bg = Some((self.instance_generation, pbg));
                }

                let split_mirrored = picking.is_none()
                    && self.closed_solid
                    && !has_clip_planes
                    && self.normal_count > 0
                    && self.mirrored_count > 0;

                let cull_u = build_cull_uniforms(
                    ctx.camera,
                    ctx.logical_size,
                    ctx.dpi_scale,
                    ctx.active_px,
                    offset_rel,
                    self.proto_bounds,
                    self.tile_axis,
                    self.lane_axis,
                    self.instance_count,
                    self.tile_count,
                    self.normal_count,
                    st.max_wg_x,
                    split_mirrored,
                    picking,
                );

                let need_cull_view = binding
                    .cull
                    .as_ref()
                    .is_none_or(|c| c.instance_generation != self.instance_generation);
                if need_cull_view {
                    binding.cull = Some(InstCullView::new(
                        ctx.device,
                        st,
                        cbuf,
                        tbuf,
                        self.instance_count,
                        self.instance_generation,
                        &cull_u,
                    ));
                }

                if let Some(cull) = binding.cull.as_mut() {
                    if picking.is_some() {
                        ctx.queue.write_buffer(
                            &cull.pick_uniform_buf,
                            0,
                            bytemuck::bytes_of(&cull_u),
                        );
                        binding.pick_cull_requested = true;
                        binding.pick_cull_encoded = false;
                        binding.pick_has_clips = has_clip_planes;
                    } else {
                        ctx.queue
                            .write_buffer(&cull.uniform_buf, 0, bytemuck::bytes_of(&cull_u));
                        let use_hiz = self.occlusion_culling && ctx.supports_gpu_culling();
                        if use_hiz {
                            cull.ensure_hiz_state(ctx.device, st, cbuf, self.instance_count);
                            binding.color_cull_mode = ColorCullMode::TwoPhaseHiZ;
                        } else {
                            binding.color_cull_mode = ColorCullMode::SinglePassPreScene;
                        }
                        binding.color_split_mirrored = split_mirrored;
                        binding.color_has_clips = has_clip_planes;

                        // Whole-batch axis-aligned outward face-bucket culling for positive-scaled
                        // closed solids without clip planes (zero extra draw calls, 100% general).
                        let desired_mask = if self.closed_solid
                            && !has_clip_planes
                            && self.all_scale_positive
                            && self.mirrored_count == 0
                            && let (Some(fb), Some(lbounds)) =
                                (&self.proto_face_buckets, self.local_bounds)
                            && fb.has_cullable
                        {
                            ProtoFaceBuckets::visible_mask(ctx.camera, self.origin, lbounds)
                        } else {
                            0x3F
                        };
                        if desired_mask != binding.active_face_mask {
                            binding.active_face_mask = desired_mask;
                            if desired_mask != 0x3F
                                && let Some(fb) = &self.proto_face_buckets
                            {
                                let (idx16, idx_count) = fb.build_index_bytes(desired_mask);
                                let tpl: [u32; 16] = [
                                    idx_count, 0, 0, 0, 0, 0, 0, 0, idx_count, 0, 0, 0, 0, 0, 0, 0,
                                ];
                                let bytes = bytemuck::cast_slice(&idx16);
                                let cap_bytes = u64::try_from(fb.all_indices.len().div_ceil(2) * 4)
                                    .unwrap_or(4)
                                    .max(4);
                                if binding.active_index_buf.is_none() {
                                    binding.active_index_buf =
                                        Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                                            label: Some("iletki-3d inst active face indices"),
                                            size: cap_bytes,
                                            usage: wgpu::BufferUsages::INDEX
                                                | wgpu::BufferUsages::COPY_DST,
                                            mapped_at_creation: false,
                                        }));
                                }
                                if binding.active_args_template.is_none() {
                                    binding.active_args_template =
                                        Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                                            label: Some("iletki-3d inst active args template"),
                                            size: DRAW_ARGS_BUF_BYTES,
                                            usage: wgpu::BufferUsages::COPY_SRC
                                                | wgpu::BufferUsages::COPY_DST,
                                            mapped_at_creation: false,
                                        }));
                                }
                                if let Some(ib) = &binding.active_index_buf {
                                    ctx.queue.write_buffer(ib, 0, bytes);
                                }
                                if let Some(tb) = &binding.active_args_template {
                                    ctx.queue.write_buffer(tb, 0, bytemuck::cast_slice(&tpl));
                                }
                                binding.active_index_count = idx_count;
                            }
                        }
                    }
                }
            } else if picking.is_some() {
                binding.pick_cull_requested = false;
                binding.pick_cull_encoded = false;
                binding.pick_has_clips = has_clip_planes;
            } else {
                binding.color_cull_mode = ColorCullMode::Direct;
                binding.color_split_mirrored = false;
                binding.color_has_clips = has_clip_planes;
            }
        }
        pending
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if self.vertex_count == 0 || self.instance_count == 0 {
            return;
        }
        let (Some(p), Some(vbuf)) = (&self.pipelines, &self.vertex_buf) else {
            return;
        };
        let Some(binding) = self.per_viewport.iter().find(|b| b.id == ctx.viewport_id) else {
            return;
        };
        match phase {
            DrawPhase::Opaque => {
                if binding.color_cull_mode != ColorCullMode::Direct
                    && let Some(st) = p.storage.as_ref()
                {
                    self.draw_indirect_color(pass, vbuf, st, binding);
                    return;
                }
                let Some(ibuf) = &self.instance_buf else {
                    return;
                };
                let variants = if self.all_opaque {
                    &p.opaque
                } else {
                    &p.blended
                };
                let has_clips = binding.color_has_clips;
                let lit = if has_clips {
                    variants
                        .section_lit
                        .as_ref()
                        .filter(|_| self.use_antialiased_section)
                        .unwrap_or(&variants.lit)
                } else if self.closed_solid {
                    if self.mirrored_count == 0 {
                        &variants.lit_cull_back
                    } else if self.normal_count == 0 {
                        &variants.lit_cull_front
                    } else {
                        &variants.lit_unclipped
                    }
                } else {
                    &variants.lit_unclipped
                };
                pass.set_pipeline(lit);
                pass.set_bind_group(1, &binding.bg, &[]);
                pass.set_vertex_buffer(0, vbuf.slice(..));
                pass.set_vertex_buffer(1, ibuf.slice(..));
                if let Some(idx_buf) = &self.index_buf {
                    pass.set_index_buffer(idx_buf.slice(..), self.index_format);
                    pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
                } else {
                    pass.draw(0..self.vertex_count, 0..self.instance_count);
                }
            }
            DrawPhase::Picking => {
                if let (Some(st), Some((_, pick_bg))) =
                    (p.storage.as_ref(), &binding.pick_storage_bg)
                {
                    if binding.pick_cull_encoded
                        && let Some(cull) = &binding.cull
                    {
                        let pick_pl = if binding.pick_has_clips {
                            &st.pick
                        } else {
                            &st.pick_unclipped
                        };
                        pass.set_pipeline(pick_pl);
                        pass.set_bind_group(1, pick_bg, &[]);
                        pass.set_vertex_buffer(0, vbuf.slice(..));
                        pass.set_vertex_buffer(1, cull.visible_indices_buf.slice(..));
                        if let Some(idx_buf) = &self.index_buf {
                            pass.set_index_buffer(idx_buf.slice(..), self.index_format);
                            pass.draw_indexed_indirect(&cull.draw_args_buf, 0);
                        } else {
                            pass.draw_indirect(&cull.draw_args_buf, 0);
                        }
                        return;
                    }
                    let pick_pl = if binding.pick_has_clips {
                        &st.pick_direct
                    } else {
                        &st.pick_direct_unclipped
                    };
                    pass.set_pipeline(pick_pl);
                    pass.set_bind_group(1, pick_bg, &[]);
                    pass.set_vertex_buffer(0, vbuf.slice(..));
                    if let Some(idx_buf) = &self.index_buf {
                        pass.set_index_buffer(idx_buf.slice(..), self.index_format);
                        pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
                    } else {
                        pass.draw(0..self.vertex_count, 0..self.instance_count);
                    }
                    return;
                }
                let Some(ibuf) = &self.instance_buf else {
                    return;
                };
                let pick_pl = if binding.pick_has_clips {
                    &p.pick
                } else {
                    &p.pick_unclipped
                };
                pass.set_pipeline(pick_pl);
                pass.set_bind_group(1, &binding.bg, &[]);
                pass.set_vertex_buffer(0, vbuf.slice(..));
                pass.set_vertex_buffer(1, ibuf.slice(..));
                if let Some(idx_buf) = &self.index_buf {
                    pass.set_index_buffer(idx_buf.slice(..), self.index_format);
                    pass.draw_indexed(0..self.index_count, 0, 0..self.instance_count);
                } else {
                    pass.draw(0..self.vertex_count, 0..self.instance_count);
                }
            }
            _ => {}
        }
    }
}
