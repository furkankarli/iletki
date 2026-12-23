//! GPU-driven frustum, section-plane and conservative two-phase Reversed-Z Hi-Z culling.
//!
//! Capability-gated to native/WebGPU backends with [`wgpu::Features::MULTI_DRAW_INDIRECT_COUNT`],
//! compute shaders and vertex-stage storage buffers. Scenes made solely of repeated instanced
//! pages (or small scenes below [`MIN_GPU_CULL_CHUNKS`]) stay on the retained `StorageDraws` path.
//!
//! Hidden edges ([`crate::HiddenEdgeStyle`]) get their own indirect list: every edge item that
//! passes the frustum and section tests, without Hi-Z occlusion (a hidden edge is exactly the
//! part an occluder covers). Its buffers exist only while a view draws hidden edges.

use crate::cluster::CONE_DISABLED_CUTOFF;
use crate::face_batch::{GeometryPage, PageKind, PaintPipelines, VertexRange};
use crate::objects::FaceRanges;
use crate::storage_batch::{ChunkTransformGpu, ChunkTransformTable, ViewCameraOrigin};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, Camera, MAX_CLIP_PLANES, Vec3};
use iletki_wgpu::cull::{
    CULL_COMMON_WGSL, CULL_HIZ_WGSL, DRAW_INDEXED_INDIRECT_STRIDE as DRAW_INDEXED_STRIDE,
    DRAW_INDIRECT_STRIDE as DRAW_NON_INDEXED_STRIDE, Q32_SUB_WGSL, bucket_distance_key,
    compute_depth_cuts, create_hiz_sample_bind_group, create_hiz_sample_layout, pack_clip_planes,
    pack_frustum_planes, supports_indirect_count_cull,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

const MIN_GPU_CULL_ITEMS: usize = 1024;
/// Fewest vertices or indices in the pages of large chunks for which GPU culling pays for itself.
/// Below it they draw in submission order with the other chunks left out of GPU culling.
pub(crate) const MIN_CULLED_PAGE_ELEMENTS: usize = 2_000_000;
const P1_DEPTH_BANDS: u32 = 4;

const FLAG_TRUSTED: u32 = 1 << 0;
const FLAG_TRANSLUCENT: u32 = 1 << 1;
const FLAG_FACE_INDEXED: u32 = 1 << 2;
const FLAG_HAS_FACES: u32 = 1 << 3;
const FLAG_HAS_EDGES: u32 = 1 << 4;
const FLAG_EDGE_INDEXED: u32 = 1 << 5;
const FLAG_FACE_REPEATED: u32 = 1 << 6;
const FLAG_EDGE_REPEATED: u32 = 1 << 7;
const FLAG_CLOSED_SOLID: u32 = 1 << 8;
/// Draws the item in submission order: the last fragment wins at equal depth, so any other order
/// changes which face shows where surfaces meet. Ordered buckets fill whole workgroups.
const FLAG_KEEP_ORDER: u32 = 1 << 9;

const CULL_FLAG_BACKFACE: u32 = 1 << 0;
const CULL_FLAG_PERSPECTIVE: u32 = 1 << 1;

/// Hidden-edge list: one indexed indirect draw per edge item that passes the frustum and section
/// tests (`vis_state` of Phase 1), whatever the Hi-Z says. Runs after Phase 1, before Phase 2
/// rewrites `vis_state`. Hidden edges are always indexed four-vertex quads (six indices/segment).
/// Uses 4 storage buffers (`items`, `vis_u32`, `hidden_counts`, `hidden_out_u32`) to fit
/// `max_storage_buffers_per_shader_stage == 4`.
const HIDDEN_SUFFIX: &str = r#"
struct HiddenEdgeParams {
    repeated_count: u32,
    instances_off: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(1)
var<uniform> hidden_params: HiddenEdgeParams;

@group(0) @binding(2)
var<storage, read> items: array<ChunkCullItem>;

@group(0) @binding(3)
var<storage, read> vis_u32: array<u32>;

@group(0) @binding(4)
var<storage, read_write> hidden_counts: array<atomic<u32>>;

@group(0) @binding(5)
var<storage, read_write> hidden_out_u32: array<u32>;

fn write_hidden_arg(
    dst: u32,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let o = dst * 5u;
    hidden_out_u32[o] = index_count;
    hidden_out_u32[o + 1u] = instance_count;
    hidden_out_u32[o + 2u] = first_index;
    hidden_out_u32[o + 3u] = bitcast<u32>(base_vertex);
    hidden_out_u32[o + 4u] = first_instance;
}

var<workgroup> wg_hidden_bucket: atomic<u32>;
var<workgroup> wg_hidden_uniform: atomic<u32>;
var<workgroup> wg_hidden_count: atomic<u32>;
var<workgroup> wg_hidden_base: u32;

@compute @workgroup_size(64, 1, 1)
fn cull_hidden_edges(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.x;
    var is_active = false;
    var item: ChunkCullItem;
    var idx_count: u32 = 0u;
    if (idx < u.item_count && (vis_u32[idx] & CULL_VIS_PASSED_FS) != 0u) {
        item = items[idx];
        // Edge pages are never indexed; an indexed one would have no wide-edge pipeline.
        if ((item.flags & FLAG_HAS_EDGES) != 0u && (item.flags & FLAG_EDGE_INDEXED) == 0u) {
            idx_count = (item.edge_count >> 1u) * 6u;
            is_active = idx_count != 0u;
        }
    }

    if (lid.x == 0u) {
        atomicStore(&wg_hidden_bucket, 0xffffffffu);
        atomicStore(&wg_hidden_uniform, 1u);
        atomicStore(&wg_hidden_count, 0u);
        wg_hidden_base = 0u;
    }
    workgroupBarrier();

    if (is_active) {
        atomicMin(&wg_hidden_bucket, item.edge_bucket);
    }
    workgroupBarrier();

    let shared_bucket = atomicLoad(&wg_hidden_bucket);
    if (is_active && item.edge_bucket != shared_bucket) {
        atomicStore(&wg_hidden_uniform, 0u);
    }
    workgroupBarrier();

    let is_uniform = atomicLoad(&wg_hidden_uniform) != 0u && shared_bucket != 0xffffffffu;
    var local_slot: u32 = 0u;
    if (is_uniform && is_active) {
        local_slot = atomicAdd(&wg_hidden_count, 1u);
    }
    workgroupBarrier();

    if (is_uniform && lid.x == 0u) {
        let c = atomicLoad(&wg_hidden_count);
        if (c > 0u) {
            wg_hidden_base = atomicAdd(&hidden_counts[shared_bucket], c);
        }
    }
    workgroupBarrier();

    if (is_active) {
        var slot: u32 = 0u;
        if (is_uniform) {
            slot = wg_hidden_base + local_slot;
        } else {
            slot = atomicAdd(&hidden_counts[item.edge_bucket], 1u);
        }
        if ((item.flags & FLAG_EDGE_REPEATED) != 0u) {
            hidden_out_u32[hidden_params.instances_off + item.hidden_edge_instance_base + slot] =
                item.chunk_index;
            if (slot == 0u) {
                // `first_instance` names the count until `cull_hidden_finalize`.
                write_hidden_arg(item.hidden_edge_base, idx_count, 0u, 0u, 0, item.edge_bucket);
            }
        } else {
            // Encode the segment offset in `first_index` with `base_vertex = 0`: DX12
            // `multi_draw_indexed_indirect_count` does not forward `base_vertex` into
            // `@builtin(vertex_index)`.
            write_hidden_arg(
                item.hidden_edge_base + slot,
                idx_count,
                1u,
                (item.edge_first >> 1u) * 6u,
                0,
                0u,
            );
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cull_hidden_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= hidden_params.repeated_count) {
        return;
    }
    let o = idx * 5u;
    if (hidden_out_u32[o] != 0u) {
        let bucket = hidden_out_u32[o + 4u];
        hidden_out_u32[o + 1u] = atomicLoad(&hidden_counts[bucket]);
        hidden_out_u32[o + 4u] = 0u;
    }
}
"#;

/// Storage bindings for Phase 1 & Phase 2 GPU culling: 4 storage buffers total so GPU culling
/// runs on downlevel devices (`max_storage_buffers_per_shader_stage == 4`).
const MAIN_BINDINGS_WGSL: &str = r#"
@group(0) @binding(1)
var<storage, read> chunk_transforms: array<ChunkTransformGpu>;

@group(0) @binding(2)
var<storage, read> items: array<ChunkCullItem>;

@group(0) @binding(3)
var<storage, read_write> bucket_counts: array<atomic<u32>>;

@group(0) @binding(4)
var<storage, read_write> out_u32: array<u32>;

// Ordered draw lists. `bucket_counts` continues after the bucket and band counters with the emitted
// items of every workgroup, then of every 64 workgroups. Sums do not depend on the order in which
// invocations add, so neither do the slots.
fn count_ordered(wg: u32, n: u32) {
    let base = u.bucket_count * 5u;
    let wg_count = (u.item_count + 63u) >> 6u;
    atomicAdd(&bucket_counts[base + wg], n);
    atomicAdd(&bucket_counts[base + wg_count + (wg >> 6u)], n);
}

// Word after the ordered counts: `0xffffffff - i` for the first ordered item `i` that phase 2 adds
// to the opaque faces, or 0 if there is none.
fn first_revealed_word() -> u32 {
    let wg_count = (u.item_count + 63u) >> 6u;
    return u.bucket_count * 5u + wg_count + ((wg_count + 63u) >> 6u);
}

// Emitted items in workgroups `[first, wg)`.
fn ordered_base(first: u32, wg: u32) -> u32 {
    let base = u.bucket_count * 5u;
    let wg_count = (u.item_count + 63u) >> 6u;
    var sum = 0u;
    var i = first;
    while (i < wg) {
        if ((i & 63u) == 0u && i + 64u <= wg) {
            sum += atomicLoad(&bucket_counts[base + wg_count + (i >> 6u)]);
            i += 64u;
        } else {
            sum += atomicLoad(&bucket_counts[base + i]);
            i += 1u;
        }
    }
    return sum;
}

fn write_indexed_arg(
    dst: u32,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let o = u.out_indexed_off + dst * 5u;
    out_u32[o] = index_count;
    out_u32[o + 1u] = instance_count;
    out_u32[o + 2u] = first_index;
    out_u32[o + 3u] = bitcast<u32>(base_vertex);
    out_u32[o + 4u] = first_instance;
}

fn write_non_indexed_arg(
    dst: u32,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let o = u.out_non_indexed_off + dst * 4u;
    out_u32[o] = vertex_count;
    out_u32[o + 1u] = instance_count;
    out_u32[o + 2u] = first_vertex;
    out_u32[o + 3u] = first_instance;
}

fn emit_draw_at_slot(
    slot: u32,
    indirect_base: u32,
    first: u32,
    count: u32,
    base_vertex: i32,
    indexed: bool,
) {
    let dst = indirect_base + slot;
    if (indexed) {
        write_indexed_arg(dst, count, 1u, first, base_vertex, 0u);
    } else {
        write_non_indexed_arg(dst, count, 1u, first, 0u);
    }
}

fn emit_repeated_at_slot(
    slot: u32,
    bucket: u32,
    inst_base: u32,
    arg_idx: u32,
    elem_count: u32,
    chunk_index: u32,
    indexed: bool,
) {
    out_u32[u.out_repeated_off + inst_base + slot] = chunk_index;
    if (slot == 0u) {
        if (indexed) {
            write_indexed_arg(arg_idx, elem_count, 0u, 0u, 0, bucket);
        } else {
            write_non_indexed_arg(arg_idx, elem_count, 0u, 0u, bucket);
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HiddenEdgeParams {
    repeated_count: u32,
    instances_off: u32,
    _pad: [u32; 2],
}

#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
const CULL_VIS_CULLED_HIDDEN: u32 = 1 << 16;
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
const CULL_VIS_CULLED_FRUSTUM: u32 = 1 << 17;
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
const CULL_VIS_CULLED_CONE: u32 = 1 << 18;
#[cfg(all(any(test, feature = "profiling"), not(target_arch = "wasm32")))]
const CULL_VIS_CULLED_HIZ: u32 = 1 << 19;
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
const CULL_VIS_DIAG_P1: u32 = 1 << 20;
#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
const CULL_VIS_DIAG_P2: u32 = 1 << 21;

#[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
fn cull_stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("ILETKI_PROFILE_CULL_STATS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

const PHASE1_SUFFIX: &str = r#"
fn phase1_cull_reason(item: ChunkCullItem, t: ChunkTransformGpu, offset_rel: vec3<f32>) -> u32 {
    let bounds = item_bounds_rel(item, t, offset_rel);
    let bmin = bounds[0];
    let bmax = bounds[1];
    if (!cull_test_aabb_planes(
        bmin,
        bmax,
        u.frustum,
        u.frustum_count,
        u.clip_planes,
        u.clip_plane_count,
    )) {
        return CULL_VIS_CULLED_FRUSTUM;
    }
    if ((u.cull_flags & CULL_FLAG_BACKFACE) != 0u
        && u.clip_plane_count == 0u
        && (item.flags & FLAG_CLOSED_SOLID) != 0u
        && (item.flags & FLAG_HAS_EDGES) == 0u
        && cull_test_normal_cone_backfacing(
            bmin,
            bmax,
            item_cone_axis(item, t),
            item.cone_cutoff,
            item.cone_radius_cos,
            1.0,
            u.cam_forward.xyz,
            (u.cull_flags & CULL_FLAG_PERSPECTIVE) != 0u,
        ))
    {
        return CULL_VIS_CULLED_CONE;
    }
    return 0u;
}

var<workgroup> wg_bucket: atomic<u32>;
var<workgroup> wg_uniform: atomic<u32>;
var<workgroup> wg_band_counts: array<atomic<u32>, 4>;
var<workgroup> wg_band_bases: array<u32, 4>;
var<workgroup> wg_ordered_mask: array<atomic<u32>, 2>;

// Slot of an emitted ordered item: the emitted items of its bucket before it.
fn ordered_slot(item: ChunkCullItem, wg: u32, lane: u32) -> u32 {
    let lo = atomicLoad(&wg_ordered_mask[0]);
    let hi = atomicLoad(&wg_ordered_mask[1]);
    // `edge_indirect_base` holds the first workgroup of an ordered bucket.
    return ordered_base(item.edge_indirect_base, wg) + popcnt_below64(lo, hi, lane);
}

@compute @workgroup_size(64, 1, 1)
fn cull_phase1_count(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.x;
    var is_active = false;
    var my_bucket: u32 = 0xffffffffu;
    var my_band: u32 = 0u;
    if (idx < u.item_count) {
        let item = items[idx];
        let t = chunk_transforms[item.chunk_index];
        // An ordered item that comes into view draws in phase 1 with the others, in its place.
        let kept = select(0u, CULL_VIS_PREV, (item.flags & FLAG_KEEP_ORDER) != 0u);
        if ((t.flags & 1u) == 0u) {
            out_u32[idx] = CULL_VIS_CULLED_HIDDEN | kept;
        } else {
            let offset_rel = sub_q32_32(t.whole, t.frac, u.cam_whole, u.cam_frac);
            let trusted = (item.flags & FLAG_TRUSTED) != 0u;
            var reason: u32 = 0u;
            if (trusted) {
                reason = phase1_cull_reason(item, t, offset_rel);
            }
            if (reason != 0u) {
                out_u32[idx] = reason | kept;
            } else {
                let prev_vis = (out_u32[idx] & CULL_VIS_PREV) != 0u;
                let translucent = (item.flags & FLAG_TRANSLUCENT) != 0u;
                let has_faces = (item.flags & FLAG_HAS_FACES) != 0u;
                if (prev_vis && !translucent && has_faces) {
                    var band: u32 = 0u;
                    if (trusted && (item.flags & FLAG_KEEP_ORDER) == 0u) {
                        let center_rel = item_center_rel(item, t, offset_rel);
                        let depth_z = dot(center_rel, u.cam_forward.xyz);
                        band = select(0u, 1u, depth_z >= u.depth_cuts.x)
                            + select(0u, 1u, depth_z >= u.depth_cuts.y)
                            + select(0u, 1u, depth_z >= u.depth_cuts.z);
                    }
                    is_active = true;
                    my_bucket = item.face_bucket;
                    my_band = band;
                    if ((item.flags & FLAG_KEEP_ORDER) != 0u) {
                        count_ordered(idx >> 6u, 1u);
                    }
                    out_u32[idx] = CULL_VIS_PREV
                        | CULL_VIS_DRAWN_P1
                        | CULL_VIS_PASSED_FS
                        | CULL_VIS_DIAG_P1
                        | (band << 8u);
                } else {
                    out_u32[idx] = CULL_VIS_PASSED_FS;
                }
            }
        }
    }

    if (lid.x == 0u) {
        atomicStore(&wg_bucket, 0xffffffffu);
        atomicStore(&wg_uniform, 1u);
    }
    if (lid.x < 4u) {
        atomicStore(&wg_band_counts[lid.x], 0u);
    }
    workgroupBarrier();

    if (is_active) {
        atomicMin(&wg_bucket, my_bucket);
    }
    workgroupBarrier();

    let shared_bucket = atomicLoad(&wg_bucket);
    if (is_active && my_bucket != shared_bucket) {
        atomicStore(&wg_uniform, 0u);
    }
    workgroupBarrier();

    let is_uniform = atomicLoad(&wg_uniform) != 0u && shared_bucket != 0xffffffffu;
    if (is_uniform && is_active) {
        atomicAdd(&wg_band_counts[my_band], 1u);
    }
    workgroupBarrier();

    if (is_uniform) {
        if (lid.x < 4u) {
            let c = atomicLoad(&wg_band_counts[lid.x]);
            if (c > 0u) {
                atomicAdd(&bucket_counts[u.bucket_count + shared_bucket * 4u + lid.x], c);
            }
        }
    } else if (is_active) {
        atomicAdd(&bucket_counts[u.bucket_count + my_bucket * 4u + my_band], 1u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cull_phase1_prefix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= u.bucket_count) {
        return;
    }
    let base = u.bucket_count + b * 4u;
    let c0 = atomicLoad(&bucket_counts[base]);
    let c1 = atomicLoad(&bucket_counts[base + 1u]);
    let c2 = atomicLoad(&bucket_counts[base + 2u]);
    let c3 = atomicLoad(&bucket_counts[base + 3u]);
    atomicStore(&bucket_counts[base], 0u);
    atomicStore(&bucket_counts[base + 1u], c0);
    atomicStore(&bucket_counts[base + 2u], c0 + c1);
    atomicStore(&bucket_counts[base + 3u], c0 + c1 + c2);
    atomicStore(&bucket_counts[b], c0 + c1 + c2 + c3);
}

@compute @workgroup_size(64, 1, 1)
fn cull_phase1_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.x;
    var is_active = false;
    var my_bucket: u32 = 0xffffffffu;
    var my_band: u32 = 0u;
    var item: ChunkCullItem;
    if (idx < u.item_count) {
        let state = out_u32[idx];
        if ((state & CULL_VIS_DRAWN_P1) != 0u) {
            is_active = true;
            my_band = (state >> 8u) & 3u;
            item = items[idx];
            my_bucket = item.face_bucket;
        }
    }

    if (lid.x == 0u) {
        atomicStore(&wg_bucket, 0xffffffffu);
        atomicStore(&wg_uniform, 1u);
    }
    if (lid.x < 4u) {
        atomicStore(&wg_band_counts[lid.x], 0u);
    }
    if (lid.x < 2u) {
        atomicStore(&wg_ordered_mask[lid.x], 0u);
    }
    workgroupBarrier();

    if (is_active) {
        atomicMin(&wg_bucket, my_bucket);
        atomicOr(&wg_ordered_mask[lid.x >> 5u], 1u << (lid.x & 31u));
    }
    workgroupBarrier();

    let shared_bucket = atomicLoad(&wg_bucket);
    if (is_active && my_bucket != shared_bucket) {
        atomicStore(&wg_uniform, 0u);
    }
    workgroupBarrier();

    let is_uniform = atomicLoad(&wg_uniform) != 0u && shared_bucket != 0xffffffffu;
    var local_slot: u32 = 0u;
    if (is_uniform && is_active) {
        local_slot = atomicAdd(&wg_band_counts[my_band], 1u);
    }
    workgroupBarrier();

    if (is_uniform && lid.x < 4u) {
        let c = atomicLoad(&wg_band_counts[lid.x]);
        if (c > 0u) {
            wg_band_bases[lid.x] =
                atomicAdd(&bucket_counts[u.bucket_count + shared_bucket * 4u + lid.x], c);
        } else {
            wg_band_bases[lid.x] = 0u;
        }
    }
    workgroupBarrier();

    if (is_active) {
        var slot: u32 = 0u;
        if (is_uniform) {
            slot = wg_band_bases[my_band] + local_slot;
        } else {
            slot = atomicAdd(&bucket_counts[u.bucket_count + item.face_bucket * 4u + my_band], 1u);
        }
        if ((item.flags & FLAG_KEEP_ORDER) != 0u) {
            slot = ordered_slot(item, idx >> 6u, lid.x);
        }
        let dst = item.face_indirect_base + slot;
        if ((item.flags & FLAG_FACE_REPEATED) != 0u) {
            out_u32[u.out_repeated_off + dst] = item.chunk_index;
            if (slot == 0u) {
                let total = atomicLoad(&bucket_counts[item.face_bucket]);
                if ((item.flags & FLAG_FACE_INDEXED) != 0u) {
                    write_indexed_arg(item.face_first, item.face_count, total, 0u, 0, 0u);
                } else {
                    write_non_indexed_arg(item.face_first, item.face_count, total, 0u, 0u);
                }
            }
        } else if ((item.flags & FLAG_FACE_INDEXED) != 0u) {
            write_indexed_arg(dst, item.face_count, 1u, item.face_first, item.face_base_vertex, 0u);
        } else {
            write_non_indexed_arg(dst, item.face_count, 1u, item.face_first, 0u);
        }
    }
}

// At equal depth the last draw shows, so an ordered item that phase 2 adds would cover the items
// after it that phase 1 drew. Those are drawn again after it. The depth is final by then, so every
// sample ends with its last item. Without a sample where a new item has the depth of phase 1, there
// is nothing to repair.
@compute @workgroup_size(64, 1, 1)
fn cull_phase2_ordered_redraw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + (u.ordered_first_wg << 6u);
    let tie_word = first_revealed_word() + 1u;
    let ties = atomicLoad(&bucket_counts[tie_word]) | atomicLoad(&bucket_counts[tie_word + 1u]);
    if (idx >= u.item_count || ties == 0u) {
        return;
    }
    let first = 0xffffffffu - atomicLoad(&bucket_counts[first_revealed_word()]);
    let state = out_u32[idx];
    if (idx > first
        && (items[idx].flags & FLAG_KEEP_ORDER) != 0u
        && (state & CULL_VIS_DIAG_P1) != 0u
        && (state & CULL_VIS_PREV) != 0u)
    {
        out_u32[idx] = state | CULL_VIS_REDRAW;
        count_ordered(idx >> 6u, 1u);
        atomicAdd(&bucket_counts[items[idx].face_bucket], 1u);
    }
}

// Emits the ordered items that phase 2 found visible, and those it draws again.
@compute @workgroup_size(64, 1, 1)
fn cull_phase2_ordered_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.x + (u.ordered_first_wg << 6u);
    var emit = false;
    if (idx < u.item_count) {
        emit = (items[idx].flags & FLAG_KEEP_ORDER) != 0u
            && (out_u32[idx] & (CULL_VIS_DIAG_P2 | CULL_VIS_REDRAW)) != 0u;
    }
    if (lid.x < 2u) {
        atomicStore(&wg_ordered_mask[lid.x], 0u);
    }
    workgroupBarrier();
    if (emit) {
        atomicOr(&wg_ordered_mask[lid.x >> 5u], 1u << (lid.x & 31u));
    }
    workgroupBarrier();
    if (emit) {
        let item = items[idx];
        let slot = ordered_slot(item, idx >> 6u, lid.x);
        let indexed = (item.flags & FLAG_FACE_INDEXED) != 0u;
        if ((item.flags & FLAG_FACE_REPEATED) != 0u) {
            // `cull_phase2_finalize` ran before, and the count of the bucket is known.
            out_u32[u.out_repeated_off + item.face_indirect_base + slot] = item.chunk_index;
            if (slot == 0u) {
                let total = atomicLoad(&bucket_counts[item.face_bucket]);
                if (indexed) {
                    write_indexed_arg(item.face_first, item.face_count, total, 0u, 0, 0u);
                } else {
                    write_non_indexed_arg(item.face_first, item.face_count, total, 0u, 0u);
                }
            }
        } else {
            emit_draw_at_slot(
                slot,
                item.face_indirect_base,
                item.face_first,
                item.face_count,
                item.face_base_vertex,
                indexed,
            );
        }
    }
}

const CULL_WG_BOUNDARY: u32 = 0xffffffffu;

// Returns a 32-bit mask with bits `[a, b)` set (`0 <= a <= b <= 32`), safe against `<< 32u`.
fn bitmask32(a: u32, b: u32) -> u32 {
    if (a >= b || a >= 32u) {
        return 0u;
    }
    let len = min(b, 32u) - a;
    let ones = select((1u << len) - 1u, 0xffffffffu, len >= 32u);
    return ones << a;
}

fn mask_range64(lo_lane: u32, hi_lane: u32) -> vec2<u32> {
    let lo_m = bitmask32(lo_lane, min(hi_lane, 32u));
    var hi_m: u32 = 0u;
    if (hi_lane > 32u) {
        let hi_a = select(0u, lo_lane - 32u, lo_lane > 32u);
        hi_m = bitmask32(hi_a, min(hi_lane - 32u, 32u));
    }
    return vec2<u32>(lo_m, hi_m);
}

// Exact count of set bits strictly below `lane` (`0 <= lane < 64`), zero `<< 32u` shift UB.
fn popcnt_below64(mask_lo: u32, mask_hi: u32, lane: u32) -> u32 {
    if (lane < 32u) {
        if (lane == 0u) {
            return 0u;
        }
        return countOneBits(mask_lo & ((1u << lane) - 1u));
    }
    let h = lane - 32u;
    if (h == 0u) {
        return countOneBits(mask_lo);
    }
    return countOneBits(mask_lo) + countOneBits(mask_hi & ((1u << h) - 1u));
}

var<workgroup> lds_seg_tag: array<u32, 256>;
var<workgroup> lds_seg_sum: array<u32, 256>;

// Level-1 parallel segmented scan over 256-workgroup blocks of middle uniform edged workgroups.
@compute @workgroup_size(256, 1, 1)
fn cull_phase2_edge_block_scan(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let w = wid.x * 256u + tid;
    var tag: u32 = CULL_WG_BOUNDARY;
    var cnt: u32 = 0u;
    if (w < u.edge_wg_count) {
        let wg_off = u.out_edge_meta_off + w * 4u;
        tag = out_u32[wg_off];
        if (tag != CULL_WG_BOUNDARY) {
            cnt = countOneBits(out_u32[wg_off + 1u]) + countOneBits(out_u32[wg_off + 2u]);
        }
    }
    lds_seg_tag[tid] = tag;
    lds_seg_sum[tid] = cnt;
    workgroupBarrier();

    // Middle uniform runs of each bucket are contiguous and monotonically ordered by `edge_bucket`,
    // so `lds_seg_tag[tid - off] == tag != CULL_WG_BOUNDARY` holds iff all lanes in `[tid-off..tid]`
    // belong to the same bucket.
    for (var off: u32 = 1u; off < 256u; off = off << 1u) {
        var s = lds_seg_sum[tid];
        if (tid >= off && tag != CULL_WG_BOUNDARY && lds_seg_tag[tid - off] == tag) {
            s = s + lds_seg_sum[tid - off];
        }
        workgroupBarrier();
        lds_seg_sum[tid] = s;
        workgroupBarrier();
    }

    if (w < u.edge_wg_count && tag != CULL_WG_BOUNDARY) {
        out_u32[u.out_edge_meta_off + w * 4u + 3u] = lds_seg_sum[tid] - cnt;
    }
    if (tid == 255u) {
        let blk_off = u.out_edge_meta_off + u.edge_wg_count * 4u + wid.x * 3u;
        out_u32[blk_off] = tag;
        out_u32[blk_off + 1u] = lds_seg_sum[255u];
        if (wid.x == 0u) {
            out_u32[blk_off + 2u] = 0u;
        }
    }
}

// Level-2 segmented scan over `num_blocks <= 256` block tails (covers up to 65,536 workgroups).
@compute @workgroup_size(256, 1, 1)
fn cull_phase2_edge_block_carry(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let num_blocks = (u.edge_wg_count + 255u) >> 8u;
    let blk_base = u.out_edge_meta_off + u.edge_wg_count * 4u;
    var tag: u32 = CULL_WG_BOUNDARY;
    var s0: u32 = 0u;
    if (tid < num_blocks) {
        let off = blk_base + tid * 3u;
        tag = out_u32[off];
        s0 = out_u32[off + 1u];
    }
    lds_seg_tag[tid] = tag;
    lds_seg_sum[tid] = s0;
    workgroupBarrier();

    for (var off: u32 = 1u; off < 256u; off = off << 1u) {
        var s = lds_seg_sum[tid];
        if (tid >= off && tag != CULL_WG_BOUNDARY && lds_seg_tag[tid - off] == tag) {
            s = s + lds_seg_sum[tid - off];
        }
        workgroupBarrier();
        lds_seg_sum[tid] = s;
        workgroupBarrier();
    }

    if (tid < num_blocks) {
        var carry: u32 = 0u;
        if (tid > 0u) {
            let head_tag = out_u32[u.out_edge_meta_off + (tid * 256u) * 4u];
            if (head_tag != CULL_WG_BOUNDARY && head_tag == lds_seg_tag[tid - 1u]) {
                carry = lds_seg_sum[tid - 1u];
            }
        }
        out_u32[blk_base + tid * 3u + 2u] = carry;
    }
}

// O(1) per-bucket finalize: combines leading slice + middle uniform run + trailing slice.
@compute @workgroup_size(64, 1, 1)
fn cull_phase2_edge_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= u.bucket_count) {
        return;
    }
    let r_off = u.out_edge_ranges_off + b * 4u;
    let item_start = out_u32[r_off];
    let item_end = out_u32[r_off + 1u];
    if (item_start >= item_end) {
        return;
    }
    let w_first = item_start >> 6u;
    let w_last = (item_end - 1u) >> 6u;

    let f_off = u.out_edge_meta_off + w_first * 4u;
    let f_lo = item_start & 63u;
    let f_hi = min(item_end - (w_first << 6u), 64u);
    let f_mask = mask_range64(f_lo, f_hi);
    let c_lead = countOneBits(out_u32[f_off + 1u] & f_mask.x)
        + countOneBits(out_u32[f_off + 2u] & f_mask.y);

    var c_mid: u32 = 0u;
    if (w_last >= w_first + 2u) {
        let w_mid_last = w_last - 1u;
        let m_off = u.out_edge_meta_off + w_mid_last * 4u;
        let m_cnt = countOneBits(out_u32[m_off + 1u]) + countOneBits(out_u32[m_off + 2u]);
        let m_blk = w_mid_last >> 8u;
        let head_tag = out_u32[u.out_edge_meta_off + (m_blk << 8u) * 4u];
        var blk_carry: u32 = 0u;
        if (head_tag == b) {
            blk_carry = out_u32[u.out_edge_meta_off + u.edge_wg_count * 4u + m_blk * 3u + 2u];
        }
        c_mid = blk_carry + out_u32[m_off + 3u] + m_cnt;
    }

    var c_trail: u32 = 0u;
    if (w_last > w_first) {
        let l_off = u.out_edge_meta_off + w_last * 4u;
        let l_hi = min(item_end - (w_last << 6u), 64u);
        let l_mask = mask_range64(0u, l_hi);
        c_trail = countOneBits(out_u32[l_off + 1u] & l_mask.x)
            + countOneBits(out_u32[l_off + 2u] & l_mask.y);
    }

    out_u32[r_off + 2u] = c_lead;
    out_u32[r_off + 3u] = c_mid;
    atomicStore(&bucket_counts[b], c_lead + c_mid + c_trail);
}

// Barrier-free O(1) deterministic scatter using full 32-bit slot indices and hardware popcount.
@compute @workgroup_size(64, 1, 1)
fn cull_phase2_edge_scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    if (wid.x >= u.edge_wg_count || idx >= u.item_count) {
        return;
    }
    let wg_off = u.out_edge_meta_off + wid.x * 4u;
    let mask_lo = out_u32[wg_off + 1u];
    let mask_hi = out_u32[wg_off + 2u];
    var emitted = false;
    if (lid.x < 32u) {
        emitted = ((mask_lo >> lid.x) & 1u) != 0u;
    } else {
        emitted = ((mask_hi >> (lid.x - 32u)) & 1u) != 0u;
    }
    if (!emitted) {
        return;
    }

    let item = items[idx];
    let tag = out_u32[wg_off];
    var edge_slot: u32 = 0u;
    if (tag != CULL_WG_BOUNDARY) {
        let r_off = u.out_edge_ranges_off + tag * 4u;
        let c_lead = out_u32[r_off + 2u];
        let blk = wid.x >> 8u;
        let head_tag = out_u32[u.out_edge_meta_off + (blk << 8u) * 4u];
        var blk_carry: u32 = 0u;
        if (head_tag == tag) {
            blk_carry = out_u32[u.out_edge_meta_off + u.edge_wg_count * 4u + blk * 3u + 2u];
        }
        edge_slot = c_lead + blk_carry + out_u32[wg_off + 3u]
            + popcnt_below64(mask_lo, mask_hi, lid.x);
    } else {
        let b = item.edge_bucket;
        let r_off = u.out_edge_ranges_off + b * 4u;
        let item_start = out_u32[r_off];
        let item_end = out_u32[r_off + 1u];
        let wg_base = wid.x << 6u;
        var lo_lane: u32 = 0u;
        if (item_start > wg_base) {
            lo_lane = item_start - wg_base;
        }
        let hi_lane = min(item_end - wg_base, 64u);
        let sm = mask_range64(lo_lane, hi_lane);
        let local_rank = popcnt_below64(mask_lo & sm.x, mask_hi & sm.y, lid.x);
        if (wid.x == (item_start >> 6u)) {
            edge_slot = local_rank;
        } else {
            edge_slot = out_u32[r_off + 2u] + out_u32[r_off + 3u] + local_rank;
        }
    }

    // Pulled edges: `edge_vertex_scale` indices per edge vertex (1: lines, 3: quads).
    let wide_edge_indexed = u.edge_vertex_scale > 0u && (item.flags & FLAG_EDGE_INDEXED) == 0u;
    if (wide_edge_indexed) {
        let segment_indices = 2u * u.edge_vertex_scale;
        let edge_idx_count = (item.edge_count >> 1u) * segment_indices;
        if ((item.flags & FLAG_EDGE_REPEATED) != 0u) {
            emit_repeated_at_slot(
                edge_slot,
                item.edge_bucket,
                item.edge_indirect_base,
                u.wide_edge_indexed_base + item.hidden_edge_base,
                edge_idx_count,
                item.chunk_index,
                true,
            );
        } else {
            // Encode the segment offset in `first_index` with `base_vertex = 0` so DX12
            // `multi_draw_indexed_indirect_count` supplies exact `@builtin(vertex_index)`.
            emit_draw_at_slot(
                edge_slot,
                u.wide_edge_indexed_base + item.hidden_edge_base,
                (item.edge_first >> 1u) * segment_indices,
                edge_idx_count,
                0,
                true,
            );
        }
    } else {
        let edge_scale = max(u.edge_vertex_scale, 1u);
        if ((item.flags & FLAG_EDGE_REPEATED) != 0u) {
            // `edge_first` is the argument index of a repeated bucket, not a vertex.
            emit_repeated_at_slot(
                edge_slot,
                item.edge_bucket,
                item.edge_indirect_base,
                item.edge_first,
                item.edge_count * edge_scale,
                item.chunk_index,
                (item.flags & FLAG_EDGE_INDEXED) != 0u,
            );
        } else {
            emit_draw_at_slot(
                edge_slot,
                item.edge_indirect_base,
                item.edge_first * edge_scale,
                item.edge_count * edge_scale,
                0,
                (item.flags & FLAG_EDGE_INDEXED) != 0u,
            );
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cull_phase2_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < u.repeated_indexed_count) {
        let o = u.out_indexed_off + idx * 5u;
        if (out_u32[o] != 0u) {
            let bucket = out_u32[o + 4u];
            out_u32[o + 1u] = atomicLoad(&bucket_counts[bucket]);
            out_u32[o + 4u] = 0u;
        }
    }
    if (idx < u.repeated_non_indexed_count) {
        let o = u.out_non_indexed_off + idx * 4u;
        if (out_u32[o] != 0u) {
            let bucket = out_u32[o + 3u];
            out_u32[o + 1u] = atomicLoad(&bucket_counts[bucket]);
            out_u32[o + 3u] = 0u;
        }
    }
    if (idx < u.wide_edge_repeated_count) {
        let dst = u.wide_edge_indexed_base + idx;
        let o = u.out_indexed_off + dst * 5u;
        if (out_u32[o] != 0u) {
            let bucket = out_u32[o + 4u];
            out_u32[o + 1u] = atomicLoad(&bucket_counts[bucket]);
            out_u32[o + 4u] = 0u;
        }
    }
}
"#;

const PHASE2_SUFFIX: &str = r#"
@group(1) @binding(0)
var hiz_tex: texture_2d<f32>;

var<workgroup> wg_p2_bucket: atomic<u32>;
var<workgroup> wg_p2_uniform: atomic<u32>;
var<workgroup> wg_p2_count: atomic<u32>;
var<workgroup> wg_p2_base: u32;
var<workgroup> wg_p2_mask_lo: atomic<u32>;
var<workgroup> wg_p2_mask_hi: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn cull_phase2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let idx = gid.x;
    var item: ChunkCullItem;
    var face_emit = false;
    var edge_emit = false;

    if (idx < u.item_count) {
        let state = out_u32[idx];
        if ((state & CULL_VIS_PASSED_FS) != 0u) {
            item = items[idx];
            let has_faces = (item.flags & FLAG_HAS_FACES) != 0u;
            let has_edges = (item.flags & FLAG_HAS_EDGES) != 0u;
            let translucent = (item.flags & FLAG_TRANSLUCENT) != 0u;
            let trusted = (item.flags & FLAG_TRUSTED) != 0u;

            var face_vis = true;
            var edge_vis = true;
            if (trusted) {
                let t = chunk_transforms[item.chunk_index];
                let offset_rel = sub_q32_32(t.whole, t.frac, u.cam_whole, u.cam_frac);
                let bounds = item_bounds_rel(item, t, offset_rel);
                let bmin = bounds[0];
                let bmax = bounds[1];
                let tight_edge = u.edge_vertex_scale > 1u && (item.flags & FLAG_EDGE_INDEXED) == 0u;
                let edge_pull_mul = select(1.0008, 1.00004, tight_edge);
                let edge_pull_add = select(1e-5, 2e-6, tight_edge);
                let hiz_res = cull_test_hiz_aabb_dual_pull(
                    hiz_tex,
                    u.view_proj,
                    bmin,
                    bmax,
                    u.active_w,
                    u.active_h,
                    has_edges,
                    edge_pull_mul,
                    edge_pull_add,
                );
                face_vis = hiz_res.face;
                edge_vis = hiz_res.edge;
            }

            face_emit = has_faces && face_vis && (state & CULL_VIS_DRAWN_P1) == 0u;
            if (has_edges && edge_vis) {
                let wide_edge_indexed =
                    u.edge_vertex_scale > 0u && (item.flags & FLAG_EDGE_INDEXED) == 0u;
                if (wide_edge_indexed) {
                    edge_emit = (item.edge_count >> 1u) != 0u;
                } else {
                    edge_emit = true;
                }
            }
            var diag = state & CULL_VIS_DIAG_P1;
            if (!face_vis) {
                diag |= CULL_VIS_CULLED_HIZ;
            } else if (face_emit) {
                diag |= CULL_VIS_DIAG_P2;
            }
            out_u32[idx] = select(0u, CULL_VIS_PREV, face_vis && !translucent) | diag;
            if (face_emit && (item.flags & FLAG_KEEP_ORDER) != 0u) {
                // `cull_phase2_ordered_scatter` emits it once every count is known.
                count_ordered(idx >> 6u, 1u);
                atomicAdd(&bucket_counts[item.face_bucket], 1u);
                if (!translucent) {
                    atomicMax(&bucket_counts[first_revealed_word()], 0xffffffffu - idx);
                }
                face_emit = false;
            }
        }
    }

    // Channel 1: workgroup-compacted face draws.
    if (lid.x == 0u) {
        atomicStore(&wg_p2_bucket, 0xffffffffu);
        atomicStore(&wg_p2_uniform, 1u);
        atomicStore(&wg_p2_count, 0u);
        wg_p2_base = 0u;
    }
    workgroupBarrier();

    if (face_emit) {
        atomicMin(&wg_p2_bucket, item.face_bucket);
    }
    workgroupBarrier();

    let shared_face_bucket = atomicLoad(&wg_p2_bucket);
    if (face_emit && item.face_bucket != shared_face_bucket) {
        atomicStore(&wg_p2_uniform, 0u);
    }
    workgroupBarrier();

    let face_uniform = atomicLoad(&wg_p2_uniform) != 0u && shared_face_bucket != 0xffffffffu;
    var face_local_slot: u32 = 0u;
    if (face_uniform && face_emit) {
        face_local_slot = atomicAdd(&wg_p2_count, 1u);
    }
    workgroupBarrier();

    if (face_uniform && lid.x == 0u) {
        let c = atomicLoad(&wg_p2_count);
        if (c > 0u) {
            wg_p2_base = atomicAdd(&bucket_counts[shared_face_bucket], c);
        }
    }
    workgroupBarrier();

    if (face_emit) {
        var face_slot: u32 = 0u;
        if (face_uniform) {
            face_slot = wg_p2_base + face_local_slot;
        } else {
            face_slot = atomicAdd(&bucket_counts[item.face_bucket], 1u);
        }
        if ((item.flags & FLAG_FACE_REPEATED) != 0u) {
            emit_repeated_at_slot(
                face_slot,
                item.face_bucket,
                item.face_indirect_base,
                item.face_first,
                item.face_count,
                item.chunk_index,
                (item.flags & FLAG_FACE_INDEXED) != 0u,
            );
        } else {
            emit_draw_at_slot(
                face_slot,
                item.face_indirect_base,
                item.face_first,
                item.face_count,
                item.face_base_vertex,
                (item.flags & FLAG_FACE_INDEXED) != 0u,
            );
        }
    }

    // Keep both barriers outside the edge-group branch. DX12 WARP can crash
    // when they are conditional, even though wid.x is uniform within a group.
    // Only groups with allocated edge metadata may publish a visibility mask.
    if (lid.x == 0u) {
        atomicStore(&wg_p2_mask_lo, 0u);
        atomicStore(&wg_p2_mask_hi, 0u);
    }
    workgroupBarrier();
    if (edge_emit) {
        if (lid.x < 32u) {
            atomicOr(&wg_p2_mask_lo, 1u << lid.x);
        } else {
            atomicOr(&wg_p2_mask_hi, 1u << (lid.x - 32u));
        }
    }
    workgroupBarrier();
    if (wid.x < u.edge_wg_count) {
        if (lid.x == 0u) {
            let wg_off = u.out_edge_meta_off + wid.x * 4u;
            out_u32[wg_off + 1u] = atomicLoad(&wg_p2_mask_lo);
            out_u32[wg_off + 2u] = atomicLoad(&wg_p2_mask_hi);
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CullViewUniforms {
    pub(crate) view_proj: [[f32; 4]; 4],
    pub(crate) frustum: [[f32; 4]; 6],
    pub(crate) clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    pub(crate) cam_forward: [f32; 4],
    pub(crate) depth_cuts: [f32; 4],
    pub(crate) cam_whole: [i32; 3],
    pub(crate) frustum_count: u32,
    pub(crate) cam_frac: [u32; 3],
    pub(crate) clip_plane_count: u32,
    pub(crate) item_count: u32,
    pub(crate) active_w: u32,
    pub(crate) active_h: u32,
    pub(crate) bucket_count: u32,
    pub(crate) repeated_indexed_count: u32,
    pub(crate) repeated_non_indexed_count: u32,
    pub(crate) cull_flags: u32,
    /// Vertices drawn per edge vertex: `0` or `1` for hardware lines, `> 1` for indexed wide quads.
    pub(crate) edge_vertex_scale: u32,
    pub(crate) wide_edge_indexed_base: u32,
    pub(crate) wide_edge_repeated_count: u32,
    pub(crate) out_indexed_off: u32,
    pub(crate) out_non_indexed_off: u32,
    pub(crate) out_repeated_off: u32,
    pub(crate) out_edge_ranges_off: u32,
    pub(crate) out_edge_meta_off: u32,
    pub(crate) edge_wg_count: u32,
    /// First workgroup with items that keep submission order.
    pub(crate) ordered_first_wg: u32,
    pub(crate) _pad: [u32; 3],
}

/// Word offsets of the sub-regions packed inside a single `out_u32` GPU cull buffer.
#[derive(Clone, Copy)]
struct CullOutLayout {
    indexed_off: u32,
    non_indexed_off: u32,
    repeated_off: u32,
    edge_ranges_off: u32,
    edge_meta_off: u32,
    total_bytes: u64,
}

impl CullViewUniforms {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        camera: &Camera,
        logical_size: iletki_core::Vec2,
        dpi_scale: f32,
        active_px: [u32; 2],
        anchor: Vec3,
        cull_sections: bool,
        backface_culling: bool,
        scene: &GpuCullScene,
    ) -> Self {
        let item_count = scene.item_count;
        let scene_bounds = scene.world_bounds;
        let bucket_count = scene.bucket_count;
        let cam_data = camera.to_uniform_data(logical_size, dpi_scale);
        let cam_pos = camera.position_3d();
        let origin = ViewCameraOrigin::from_vec3(cam_pos - anchor);
        let fwd = camera.forward_3d();
        let cam_forward = if fwd.is_finite() {
            [fwd.x as f32, fwd.y as f32, fwd.z as f32, 0.0]
        } else {
            [0.0, 0.0, -1.0, 0.0]
        };
        let depth_cuts = compute_depth_cuts(scene_bounds, cam_pos, fwd);

        let (frustum, frustum_count) = pack_frustum_planes(camera, logical_size);
        let (clip_planes, clip_plane_count) = if cull_sections {
            pack_clip_planes(camera)
        } else {
            ([[0.0_f32; 4]; MAX_CLIP_PLANES], 0)
        };

        let mut cull_flags = 0u32;
        if backface_culling && camera.clip_planes().is_empty() {
            cull_flags |= CULL_FLAG_BACKFACE;
        }
        if (cam_data.flags & 1) != 0 {
            cull_flags |= CULL_FLAG_PERSPECTIVE;
        }

        let layout = scene.out_layout().unwrap_or(CullOutLayout {
            indexed_off: 4,
            non_indexed_off: 12,
            repeated_off: 16,
            edge_ranges_off: 20,
            edge_meta_off: 20,
            total_bytes: 80,
        });

        Self {
            view_proj: cam_data.view_proj_rel,
            frustum,
            clip_planes,
            cam_forward,
            depth_cuts,
            cam_whole: origin.cam_whole,
            frustum_count,
            cam_frac: origin.cam_frac,
            clip_plane_count,
            item_count,
            active_w: active_px[0].max(1),
            active_h: active_px[1].max(1),
            bucket_count,
            repeated_indexed_count: scene.repeated_indexed_count,
            repeated_non_indexed_count: scene.repeated_non_indexed_count,
            cull_flags,
            edge_vertex_scale: 0,
            wide_edge_indexed_base: scene.total_indexed,
            wide_edge_repeated_count: scene.hidden_repeated_count,
            out_indexed_off: layout.indexed_off,
            out_non_indexed_off: layout.non_indexed_off,
            out_repeated_off: layout.repeated_off,
            out_edge_ranges_off: layout.edge_ranges_off,
            out_edge_meta_off: layout.edge_meta_off,
            edge_wg_count: scene.edge_item_count.div_ceil(64),
            ordered_first_wg: scene.ordered_wgs.start,
            _pad: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct ChunkCullItem {
    local_min: [f32; 3],
    chunk_index: u32,
    local_max: [f32; 3],
    flags: u32,
    face_bucket: u32,
    face_first: u32,
    face_count: u32,
    face_indirect_base: u32,
    edge_bucket: u32,
    edge_first: u32,
    edge_count: u32,
    edge_indirect_base: u32,
    cone_axis: [f32; 3],
    cone_cutoff: f32,
    cone_radius_cos: f32,
    face_base_vertex: i32,
    /// First hidden-edge draw of the edge bucket (its single draw when repeated).
    hidden_edge_base: u32,
    /// First hidden-edge instance of a repeated edge bucket.
    hidden_edge_instance_base: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BucketKind {
    OpaqueFace,
    TranslucentFace,
    Edge,
}

pub(crate) struct GpuCullBucket {
    pub(crate) page: Arc<GeometryPage>,
    pub(crate) kind: BucketKind,
    pub(crate) closed_solid: bool,
    pub(crate) indexed: bool,
    pub(crate) flat: bool,
    pub(crate) repeated_elements: u32,
    pub(crate) indirect_base: u32,
    pub(crate) instance_base: u32,
    pub(crate) max_draws: u32,
    pub(crate) world_bounds: Bounds3,
    /// Edge buckets: first hidden-edge draw, and first instance when repeated.
    pub(crate) hidden_base: u32,
    pub(crate) hidden_instance_base: u32,
}

/// Optional uniform-color pipeline lookup & expanded-buffer table for single-chunk paged draws.
#[derive(Clone, Copy, Default)]
pub(crate) struct PagedRenderContext<'a> {
    pub(crate) root: Option<&'a crate::shading::ScenePipelines>,
    pub(crate) expanded: Option<&'a std::collections::HashMap<usize, wgpu::Buffer>>,
}

/// Returns whether `vbuf` is handled by GPU culling (as opposed to `extra_chunks`).
pub(crate) fn face_in_gpu_cull(
    vbuf: &VertexRange,
    has_face_ranges: bool,
    cull_pages: bool,
) -> bool {
    (cull_pages && matches!(vbuf, VertexRange::Paged(_)))
        || matches!(
            vbuf,
            VertexRange::Packed { page, .. }
                if page.repeated_elements() == 0
                    || (page.is_repeated_instanced() && !has_face_ranges)
        )
}

/// Returns whether `ebuf` is handled by GPU culling (as opposed to `extra_chunks`).
pub(crate) fn edge_in_gpu_cull(ebuf: &VertexRange) -> bool {
    matches!(
        ebuf,
        VertexRange::Packed { page, .. }
            if page.repeated_elements() == 0 || page.is_repeated_instanced()
    )
}

/// Returns whether `device` supports compute GPU culling + `multi_draw_*_indirect_count`.
///
/// All GPU culling passes use at most four storage buffers per shader stage, matching
/// `wgpu::Limits::downlevel_defaults()`.
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    // The block scan and carry kernels each use 256 lanes and two shared u32 arrays.
    let limits = device.limits();
    supports_indirect_count_cull(device, 4)
        && limits.max_compute_workgroup_size_x >= 256
        && limits.max_compute_invocations_per_workgroup >= 256
        && limits.max_compute_workgroup_storage_size >= 2 * 256 * 4
}

/// Shared compute pipelines and bind group layouts for GPU culling.
pub(crate) struct GpuCullPipelines {
    group0_layout: wgpu::BindGroupLayout,
    hiz_layout: wgpu::BindGroupLayout,
    phase1_count_pipeline: wgpu::ComputePipeline,
    phase1_prefix_pipeline: wgpu::ComputePipeline,
    phase1_scatter_pipeline: wgpu::ComputePipeline,
    phase2_ordered_redraw_pipeline: wgpu::ComputePipeline,
    phase2_ordered_scatter_pipeline: wgpu::ComputePipeline,
    phase2_pipeline: wgpu::ComputePipeline,
    phase2_edge_block_scan_pipeline: wgpu::ComputePipeline,
    phase2_edge_block_carry_pipeline: wgpu::ComputePipeline,
    phase2_edge_finalize_pipeline: wgpu::ComputePipeline,
    phase2_edge_scatter_pipeline: wgpu::ComputePipeline,
    phase2_finalize_pipeline: wgpu::ComputePipeline,
    /// Made the first time a view draws hidden edges.
    hidden: Option<HiddenCullPipelines>,
}

struct HiddenCullPipelines {
    layout: wgpu::BindGroupLayout,
    emit: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
}

impl HiddenCullPipelines {
    fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let entry = |binding, ty, min_bytes: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(min_bytes),
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        // Four storage buffers: fits `wgpu::Limits::downlevel_defaults()`.
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d gpu cull hidden edges layout"),
            entries: &[
                entry(
                    0,
                    wgpu::BufferBindingType::Uniform,
                    size_of::<CullViewUniforms>() as u64,
                ),
                entry(
                    1,
                    wgpu::BufferBindingType::Uniform,
                    size_of::<HiddenEdgeParams>() as u64,
                ),
                entry(2, storage(true), size_of::<ChunkCullItem>() as u64),
                entry(3, storage(true), 4),
                entry(4, storage(false), 4),
                entry(5, storage(false), DRAW_INDEXED_STRIDE),
            ],
        });
        let common = include_str!("shaders/gpu_cull.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d gpu cull hidden edges"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{common}\n{HIDDEN_SUFFIX}").into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d gpu cull hidden edges pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |label, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache,
            })
        };
        Self {
            emit: make("iletki-3d gpu cull hidden edges", "cull_hidden_edges"),
            finalize: make(
                "iletki-3d gpu cull hidden edges finalize",
                "cull_hidden_finalize",
            ),
            layout,
        }
    }
}

impl GpuCullPipelines {
    pub(crate) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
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
        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-3d gpu cull group0 layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<CullViewUniforms>() as u64),
                    },
                    count: None,
                },
                storage_entry(1, true, size_of::<ChunkTransformGpu>() as u64),
                storage_entry(2, true, size_of::<ChunkCullItem>() as u64),
                storage_entry(3, false, 4),
                storage_entry(4, false, 4),
            ],
        });
        let hiz_layout = create_hiz_sample_layout(device, "iletki-3d gpu cull hiz layout");

        let common = include_str!("shaders/gpu_cull.wgsl");
        let p1_src = format!(
            "{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{common}\n{MAIN_BINDINGS_WGSL}\n{PHASE1_SUFFIX}"
        );
        let p2_src = format!(
            "{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{CULL_HIZ_WGSL}\n{common}\n{MAIN_BINDINGS_WGSL}\n{PHASE2_SUFFIX}"
        );
        let p1_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d gpu cull phase1"),
            source: wgpu::ShaderSource::Wgsl(p1_src.into()),
        });
        let p2_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-3d gpu cull phase2"),
            source: wgpu::ShaderSource::Wgsl(p2_src.into()),
        });

        let p1_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d gpu cull phase1 layout"),
            bind_group_layouts: &[Some(&group0_layout)],
            immediate_size: 0,
        });
        let p2_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-3d gpu cull phase2 layout"),
            bind_group_layouts: &[Some(&group0_layout), Some(&hiz_layout)],
            immediate_size: 0,
        });

        let make_p1_with = |label, entry, zero_initialize_workgroup_memory| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&p1_layout),
                module: &p1_mod,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory,
                    ..Default::default()
                },
                cache,
            })
        };
        let make_p1 = |label, entry| make_p1_with(label, entry, true);
        // Every invocation writes its element of both arrays before the first barrier, so they need
        // no zeroing. Zeroing 256 elements makes FXC (DX12) take over a second per entry point.
        let make_p1_unzeroed = |label, entry| make_p1_with(label, entry, false);
        let phase1_count_pipeline = make_p1("iletki-3d gpu cull phase1 count", "cull_phase1_count");
        let phase1_prefix_pipeline =
            make_p1("iletki-3d gpu cull phase1 prefix", "cull_phase1_prefix");
        let phase1_scatter_pipeline =
            make_p1("iletki-3d gpu cull phase1 scatter", "cull_phase1_scatter");
        let phase2_ordered_redraw_pipeline = make_p1(
            "iletki-3d gpu cull phase2 ordered redraw",
            "cull_phase2_ordered_redraw",
        );
        let phase2_ordered_scatter_pipeline = make_p1(
            "iletki-3d gpu cull phase2 ordered scatter",
            "cull_phase2_ordered_scatter",
        );
        let phase2_edge_block_scan_pipeline = make_p1_unzeroed(
            "iletki-3d gpu cull phase2 edge block scan",
            "cull_phase2_edge_block_scan",
        );
        let phase2_edge_block_carry_pipeline = make_p1_unzeroed(
            "iletki-3d gpu cull phase2 edge block carry",
            "cull_phase2_edge_block_carry",
        );
        let phase2_edge_finalize_pipeline = make_p1(
            "iletki-3d gpu cull phase2 edge finalize",
            "cull_phase2_edge_finalize",
        );
        let phase2_edge_scatter_pipeline = make_p1(
            "iletki-3d gpu cull phase2 edge scatter",
            "cull_phase2_edge_scatter",
        );
        let phase2_finalize_pipeline =
            make_p1("iletki-3d gpu cull phase2 finalize", "cull_phase2_finalize");
        let phase2_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("iletki-3d gpu cull phase2 pipeline"),
            layout: Some(&p2_layout),
            module: &p2_mod,
            entry_point: Some("cull_phase2"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache,
        });

        Self {
            group0_layout,
            hiz_layout,
            phase1_count_pipeline,
            phase1_prefix_pipeline,
            phase1_scatter_pipeline,
            phase2_ordered_redraw_pipeline,
            phase2_ordered_scatter_pipeline,
            phase2_pipeline,
            phase2_edge_block_scan_pipeline,
            phase2_edge_block_carry_pipeline,
            phase2_edge_finalize_pipeline,
            phase2_edge_scatter_pipeline,
            phase2_finalize_pipeline,
            hidden: None,
        }
    }

    /// Makes the hidden-edge pipelines, once.
    pub(crate) fn ensure_hidden(
        &mut self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        if self.hidden.is_none() {
            self.hidden = Some(HiddenCullPipelines::new(device, cache));
        }
    }
}

/// Chunk metadata snapshot passed to [`GpuCullScene::build`].
pub(crate) struct CullChunkInput<'a> {
    pub(crate) chunk_index: usize,
    pub(crate) origin: Vec3,
    pub(crate) local_bounds: Bounds3,
    pub(crate) trusted: bool,
    pub(crate) translucent: bool,
    pub(crate) closed_solid: bool,
    pub(crate) vertex_buf: Option<&'a VertexRange>,
    pub(crate) face_ranges: Option<&'a FaceRanges>,
    pub(crate) edge_buf: Option<&'a VertexRange>,
}

/// Scene-wide GPU culling table shared across all viewports (rebuilt only on geometry changes).
pub(crate) struct GpuCullScene {
    pub(crate) generation: u64,
    pub(crate) buckets: Vec<GpuCullBucket>,
    pub(crate) bucket_count: u32,
    pub(crate) world_bounds: Bounds3,
    pub(crate) item_count: u32,
    pub(crate) total_indexed: u32,
    pub(crate) total_non_indexed: u32,
    pub(crate) repeated_indexed_count: u32,
    pub(crate) repeated_non_indexed_count: u32,
    pub(crate) total_repeated_instances: u32,
    /// Hidden-edge draws (repeated edge buckets first, one draw each) and instances.
    pub(crate) hidden_draws: u32,
    pub(crate) hidden_repeated_count: u32,
    pub(crate) hidden_instances: u32,
    pub(crate) has_edges: bool,
    /// Number of leading items in `items_buf` that carry `FLAG_HAS_EDGES`.
    pub(crate) edge_item_count: u32,
    /// Whether any item draws in submission order ([`FLAG_KEEP_ORDER`]).
    pub(crate) has_ordered: bool,
    /// Whether the pages of large chunks are among the items.
    pub(crate) cull_pages: bool,
    /// Workgroups of `items_buf` that hold those items.
    ordered_wgs: std::ops::Range<u32>,
    /// Whether the opaque buckets draw in submission order instead of front to back.
    submission_order: bool,
    pub(crate) extra_chunks: Vec<usize>,
    /// Per-bucket static `[item_start, item_end, 0, 0]` spans in `items_buf` for O(1) 3-region
    /// deterministic Phase-2 edge prefix + popcount scatter.
    edge_bucket_ranges: Vec<[u32; 4]>,
    /// Per-edged-workgroup static `[tag, 0, 0, 0]` metadata (`tag = bucket` for middle uniform
    /// workgroups `w_first + 1 .. w_last`, `u32::MAX` for boundary workgroups).
    edge_wg_init: Vec<[u32; 4]>,
    items_buf: wgpu::Buffer,
    /// Constant 1-draw indirect count buffer for repeated buckets so every indirect call in the
    /// pass uses `multi_draw_*_indirect_count` (works around Mesa Lavapipe leaking a previous
    /// zero-count `vkCmdDrawIndexedIndirectCount` into a subsequent `vkCmdDrawIndirect`).
    one_draw_count_buf: wgpu::Buffer,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) paged_pages: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) paged_slices: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) paged_clusters: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) paged_metadata_bytes: usize,
}

impl GpuCullScene {
    pub(crate) fn has_repeated(&self) -> bool {
        self.repeated_indexed_count != 0 || self.repeated_non_indexed_count != 0
    }

    pub(crate) fn include_world_bounds(&mut self, min: Vec3, max: Vec3) {
        if min.is_finite() && max.is_finite() {
            self.world_bounds.include(min);
            self.world_bounds.include(max);
        }
    }

    pub(crate) fn update_world_bounds(&mut self, bounds: Bounds3) {
        self.world_bounds = bounds;
    }
}

/// Maximum workgroups covered by the 2-level 256×256 hierarchical segmented edge scan
/// (`65,536 × 64 = 4,194,304` edged items); scenes above this fall back cleanly to CPU culling.
const MAX_EDGE_SCAN_WGS: u32 = 256 * 256;

fn cull_dispatch_fits_limits(
    item_count: u32,
    bucket_count: u32,
    edge_item_count: u32,
    max_workgroups_per_dimension: u32,
) -> bool {
    let item_wgs = item_count.div_ceil(64);
    let bucket_wgs = bucket_count.div_ceil(64);
    let edge_wgs = edge_item_count.div_ceil(64);
    item_wgs <= max_workgroups_per_dimension
        && bucket_wgs <= max_workgroups_per_dimension
        && edge_wgs <= max_workgroups_per_dimension
        && edge_wgs <= MAX_EDGE_SCAN_WGS
}

fn compute_cull_out_layout(
    item_count: u32,
    bucket_count: u32,
    edge_item_count: u32,
    total_indexed: u32,
    total_non_indexed: u32,
    total_repeated_instances: u32,
    hidden_draws: u32,
) -> Option<CullOutLayout> {
    let align4 = |n: u32| n.checked_add(3).map(|v| v & !3);
    let vis_words = item_count.max(1);
    let indexed_off = align4(vis_words)?;
    let indexed_draws = total_indexed.checked_add(hidden_draws)?.max(1);
    let indexed_words = indexed_draws.checked_mul(5)?;
    let non_indexed_off = align4(indexed_off.checked_add(indexed_words)?)?;
    let non_indexed_words = total_non_indexed.max(1).checked_mul(4)?;
    let repeated_off = align4(non_indexed_off.checked_add(non_indexed_words)?)?;
    let repeated_words = total_repeated_instances.max(1);
    let edge_ranges_off = align4(repeated_off.checked_add(repeated_words)?)?;
    let edge_ranges_words = if edge_item_count != 0 {
        bucket_count.checked_mul(4)?
    } else {
        0
    };
    let edge_meta_off = align4(edge_ranges_off.checked_add(edge_ranges_words)?)?;
    let edge_meta_words = if edge_item_count != 0 {
        let edge_wgs = edge_item_count.div_ceil(64);
        let num_blocks = edge_wgs.div_ceil(256);
        edge_wgs
            .checked_mul(4)?
            .checked_add(num_blocks.checked_mul(3)?)?
    } else {
        0
    };
    let total_words = edge_meta_off.checked_add(edge_meta_words)?;
    let total_bytes = u64::from(total_words).checked_mul(4)?;
    Some(CullOutLayout {
        indexed_off,
        non_indexed_off,
        repeated_off,
        edge_ranges_off,
        edge_meta_off,
        total_bytes,
    })
}

impl GpuCullScene {
    fn out_layout(&self) -> Option<CullOutLayout> {
        compute_cull_out_layout(
            self.item_count,
            self.bucket_count,
            self.edge_item_count,
            self.total_indexed,
            self.total_non_indexed,
            self.total_repeated_instances,
            self.hidden_draws,
        )
    }

    pub(crate) fn build<'a>(
        device: &wgpu::Device,
        generation: u64,
        chunks: impl Iterator<Item = CullChunkInput<'a>>,
        min_culled_page_elements: usize,
    ) -> Option<Self> {
        let chunks: Vec<_> = chunks.collect();
        // Scenes with few chunks besides the large ones draw them all in submission order, as they
        // do without GPU culling.
        let submission_order = !reaches_gpu_cull_minimum(&chunks);
        let cull_pages = page_elements(&chunks) >= min_culled_page_elements;
        if submission_order && !faces_keep_submission_order(&chunks, cull_pages) {
            return None;
        }
        let order_flag = if submission_order { FLAG_KEEP_ORDER } else { 0 };
        let mut buckets: Vec<GpuCullBucket> = Vec::new();
        let mut bucket_map: HashMap<(usize, BucketKind, bool), u32> = HashMap::new();
        let mut last_face_bucket: Option<((usize, BucketKind, bool), u32)> = None;
        let mut last_edge_bucket: Option<((usize, BucketKind, bool), u32)> = None;
        let mut items: Vec<ChunkCullItem> = Vec::with_capacity(chunks.len());
        let mut extra_chunks: Vec<usize> = Vec::new();
        let mut packed_chunk_count = 0usize;
        let mut has_edges = false;
        let mut scene_world_bounds = Bounds3::EMPTY;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let (mut paged_pages, mut paged_slices, mut paged_clusters, mut paged_metadata_bytes) =
            (0usize, 0usize, 0usize, 0usize);

        let mut get_or_add_bucket = |page: &Arc<GeometryPage>,
                                     kind: BucketKind,
                                     closed_solid: bool,
                                     repeated_elements: u32,
                                     draw_count: u32,
                                     world_bounds: Bounds3|
         -> Option<u32> {
            let key = (Arc::as_ptr(page) as usize, kind, closed_solid);
            let cache_slot = if kind == BucketKind::Edge {
                &mut last_edge_bucket
            } else {
                &mut last_face_bucket
            };
            let existing = if let Some((ck, cid)) = *cache_slot
                && ck == key
            {
                Some(cid)
            } else if kind != BucketKind::Edge && (submission_order || page.is_single_chunk()) {
                // Only neighbours share an ordered bucket.
                None
            } else {
                bucket_map.get(&key).copied()
            };
            if let Some(id) = existing {
                *cache_slot = Some((key, id));
                let bucket = buckets.get_mut(id as usize)?;
                bucket.max_draws = bucket.max_draws.checked_add(draw_count)?;
                if !world_bounds.is_empty() {
                    bucket.world_bounds.include(world_bounds.min);
                    bucket.world_bounds.include(world_bounds.max);
                }
                return Some(id);
            }
            let id = u32::try_from(buckets.len()).ok()?;
            buckets.push(GpuCullBucket {
                page: Arc::clone(page),
                kind,
                closed_solid,
                indexed: page.indices().is_some(),
                flat: page.kind() == PageKind::IndexedFlat,
                repeated_elements,
                indirect_base: 0,
                instance_base: 0,
                max_draws: draw_count,
                world_bounds,
                hidden_base: 0,
                hidden_instance_base: 0,
            });
            bucket_map.insert(key, id);
            *cache_slot = Some((key, id));
            Some(id)
        };

        for input in chunks {
            let chunk_index = u32::try_from(input.chunk_index).ok()?;
            let mut is_extra = false;
            let mut has_packed_item = false;
            let mut single_face_item: Option<usize> = None;
            let chunk_world_bounds = if input.trusted && !input.local_bounds.is_empty() {
                Bounds3::from_corners(
                    input.origin + input.local_bounds.min,
                    input.origin + input.local_bounds.max,
                )
            } else {
                Bounds3::EMPTY
            };
            if !chunk_world_bounds.is_empty() {
                scene_world_bounds.include(chunk_world_bounds.min);
                scene_world_bounds.include(chunk_world_bounds.max);
            }

            if let Some(vbuf) = input.vertex_buf {
                match vbuf {
                    VertexRange::Packed {
                        page,
                        elements,
                        base_vertex,
                        ..
                    } if page.repeated_elements() == 0
                        || (page.is_repeated_instanced() && input.face_ranges.is_none()) =>
                    {
                        let rep_elems = if page.is_repeated_instanced() {
                            page.repeated_elements()
                        } else {
                            0
                        };
                        let kind = if input.translucent {
                            BucketKind::TranslucentFace
                        } else {
                            BucketKind::OpaqueFace
                        };
                        let bucket_closed = kind == BucketKind::OpaqueFace
                            && input.closed_solid
                            && !input.translucent;
                        let indexed_flag = if page.indices().is_some() {
                            FLAG_FACE_INDEXED
                        } else {
                            0
                        };
                        let trans_flag = if input.translucent {
                            FLAG_TRANSLUCENT
                        } else {
                            0
                        };
                        let rep_flag = if rep_elems != 0 {
                            FLAG_FACE_REPEATED
                        } else {
                            0
                        };
                        let closed_flag = if bucket_closed { FLAG_CLOSED_SOLID } else { 0 };
                        has_packed_item = true;
                        if let Some(ranges) = input.face_ranges {
                            let non_empty_clusters = u32::try_from(
                                ranges
                                    .iter_clusters()
                                    .filter(|c| !c.range().is_empty())
                                    .count(),
                            )
                            .ok()?;
                            if non_empty_clusters > 0 {
                                // Resolve the shared page bucket once per chunk instead of per cluster.
                                let bucket = get_or_add_bucket(
                                    page,
                                    kind,
                                    bucket_closed,
                                    0,
                                    non_empty_clusters,
                                    chunk_world_bounds,
                                )?;
                                items.reserve(non_empty_clusters as usize);
                                for cluster in ranges.iter_clusters() {
                                    let sub_range = cluster.range();
                                    let sub_bounds = cluster.bounds;
                                    let start = elements.start.saturating_add(sub_range.start);
                                    let count = sub_range.end.saturating_sub(sub_range.start);
                                    if count == 0 {
                                        continue;
                                    }
                                    let trusted = input.trusted && !sub_bounds.is_empty();
                                    let flags = FLAG_HAS_FACES
                                        | order_flag
                                        | indexed_flag
                                        | trans_flag
                                        | closed_flag
                                        | if trusted { FLAG_TRUSTED } else { 0 };
                                    items.push(ChunkCullItem {
                                        local_min: sub_bounds.min.to_f32(),
                                        chunk_index,
                                        local_max: sub_bounds.max.to_f32(),
                                        flags,
                                        face_bucket: bucket,
                                        face_first: start,
                                        face_count: count,
                                        cone_axis: cluster.cone_axis,
                                        cone_cutoff: cluster.cone_cutoff,
                                        cone_radius_cos: cluster.cone_radius_cos,
                                        face_base_vertex: *base_vertex,
                                        ..ChunkCullItem::default()
                                    });
                                }
                            }
                        } else {
                            let count = if rep_elems != 0 {
                                rep_elems
                            } else {
                                elements.end.saturating_sub(elements.start)
                            };
                            if count > 0 {
                                let bucket = get_or_add_bucket(
                                    page,
                                    kind,
                                    bucket_closed,
                                    rep_elems,
                                    1,
                                    chunk_world_bounds,
                                )?;
                                let trusted = input.trusted && !input.local_bounds.is_empty();
                                let flags = FLAG_HAS_FACES
                                    | order_flag
                                    | indexed_flag
                                    | trans_flag
                                    | rep_flag
                                    | closed_flag
                                    | if trusted { FLAG_TRUSTED } else { 0 };
                                // Ordered items sort by face, so their edges get an item of their own.
                                single_face_item = (!submission_order).then_some(items.len());
                                items.push(ChunkCullItem {
                                    local_min: input.local_bounds.min.to_f32(),
                                    chunk_index,
                                    local_max: input.local_bounds.max.to_f32(),
                                    flags,
                                    face_bucket: bucket,
                                    face_first: elements.start,
                                    face_count: count,
                                    cone_cutoff: CONE_DISABLED_CUTOFF,
                                    face_base_vertex: *base_vertex,
                                    ..ChunkCullItem::default()
                                });
                            }
                        }
                    }
                    VertexRange::Paged(paged) if cull_pages => {
                        let kind = if input.translucent {
                            BucketKind::TranslucentFace
                        } else {
                            BucketKind::OpaqueFace
                        };
                        let bucket_closed = kind == BucketKind::OpaqueFace
                            && input.closed_solid
                            && !input.translucent;
                        let trans_flag = if input.translucent {
                            FLAG_TRANSLUCENT
                        } else {
                            0
                        };
                        let closed_flag = if bucket_closed { FLAG_CLOSED_SOLID } else { 0 };
                        has_packed_item = true;
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            paged_pages = paged_pages.saturating_add(paged.pages.len());
                            paged_slices = paged_slices.saturating_add(paged.slices.len());
                            paged_clusters = paged_clusters.saturating_add(paged.cluster_count);
                            paged_metadata_bytes =
                                paged_metadata_bytes.saturating_add(paged.metadata_bytes);
                        }
                        for slice in &paged.slices {
                            let non_empty_clusters = u32::try_from(
                                slice.clusters.iter().filter(|c| c.count != 0).count(),
                            )
                            .ok()?;
                            if non_empty_clusters == 0 {
                                continue;
                            }
                            let indexed_flag = if slice.page.indices().is_some() {
                                FLAG_FACE_INDEXED
                            } else {
                                0
                            };
                            let bucket = get_or_add_bucket(
                                &slice.page,
                                kind,
                                bucket_closed,
                                0,
                                non_empty_clusters,
                                chunk_world_bounds,
                            )?;
                            items.reserve(non_empty_clusters as usize);
                            for cluster in &slice.clusters {
                                if cluster.count == 0 {
                                    continue;
                                }
                                let sub_bounds = cluster.bounds;
                                let start = slice.elements.start.saturating_add(cluster.start);
                                let trusted = input.trusted && !sub_bounds.is_empty();
                                let flags = FLAG_HAS_FACES
                                    | FLAG_KEEP_ORDER
                                    | indexed_flag
                                    | trans_flag
                                    | closed_flag
                                    | if trusted { FLAG_TRUSTED } else { 0 };
                                items.push(ChunkCullItem {
                                    local_min: sub_bounds.min.to_f32(),
                                    chunk_index,
                                    local_max: sub_bounds.max.to_f32(),
                                    flags,
                                    face_bucket: bucket,
                                    face_first: start,
                                    face_count: cluster.count,
                                    cone_axis: cluster.cone_axis,
                                    cone_cutoff: cluster.cone_cutoff,
                                    cone_radius_cos: cluster.cone_radius_cos,
                                    face_base_vertex: slice.base_vertex,
                                    ..ChunkCullItem::default()
                                });
                            }
                        }
                    }
                    _ => {
                        is_extra = true;
                    }
                }
            }

            if let Some(ebuf) = input.edge_buf {
                match ebuf {
                    VertexRange::Packed { page, elements, .. }
                        if page.repeated_elements() == 0 || page.is_repeated_instanced() =>
                    {
                        let rep_elems = if page.is_repeated_instanced() {
                            page.repeated_elements()
                        } else {
                            0
                        };
                        let count = if rep_elems != 0 {
                            rep_elems
                        } else {
                            elements.end.saturating_sub(elements.start)
                        };
                        if count > 0 {
                            has_edges = true;
                            has_packed_item = true;
                            let bucket = get_or_add_bucket(
                                page,
                                BucketKind::Edge,
                                false,
                                rep_elems,
                                1,
                                chunk_world_bounds,
                            )?;
                            let edge_idx_flag = if page.indices().is_some() {
                                FLAG_EDGE_INDEXED
                            } else {
                                0
                            };
                            let edge_rep_flag = if rep_elems != 0 {
                                FLAG_EDGE_REPEATED
                            } else {
                                0
                            };
                            if let Some(item_idx) = single_face_item
                                && let Some(item) = items.get_mut(item_idx)
                            {
                                item.flags |= FLAG_HAS_EDGES | edge_idx_flag | edge_rep_flag;
                                item.edge_bucket = bucket;
                                item.edge_first = elements.start;
                                item.edge_count = count;
                            } else {
                                let trusted = input.trusted && !input.local_bounds.is_empty();
                                let flags = FLAG_HAS_EDGES
                                    | edge_idx_flag
                                    | edge_rep_flag
                                    | if trusted { FLAG_TRUSTED } else { 0 };
                                items.push(ChunkCullItem {
                                    local_min: input.local_bounds.min.to_f32(),
                                    chunk_index,
                                    local_max: input.local_bounds.max.to_f32(),
                                    flags,
                                    edge_bucket: bucket,
                                    edge_first: elements.start,
                                    edge_count: count,
                                    cone_cutoff: CONE_DISABLED_CUTOFF,
                                    ..ChunkCullItem::default()
                                });
                            }
                        }
                    }
                    _ => {
                        has_edges = true;
                        is_extra = true;
                    }
                }
            }

            if has_packed_item {
                packed_chunk_count = packed_chunk_count.saturating_add(1);
            }
            if is_extra {
                extra_chunks.push(input.chunk_index);
            }
        }

        if (packed_chunk_count < MIN_GPU_CULL_ITEMS && items.len() < MIN_GPU_CULL_ITEMS)
            || items.is_empty()
        {
            return None;
        }

        // Assign repeated buckets to the front [0..repeated_*_count] (1 indirect draw each +
        // compacted instance slice), then assign non-repeated multi-draw indirect ranges after them.
        let mut total_indexed = 0u32;
        let mut total_non_indexed = 0u32;
        let mut repeated_indexed_count = 0u32;
        let mut repeated_non_indexed_count = 0u32;
        let mut total_repeated_instances = 0u32;

        for bucket in &mut buckets {
            if bucket.repeated_elements != 0 {
                if bucket.indexed {
                    bucket.indirect_base = total_indexed;
                    total_indexed = total_indexed.checked_add(1)?;
                    repeated_indexed_count = repeated_indexed_count.checked_add(1)?;
                } else {
                    bucket.indirect_base = total_non_indexed;
                    total_non_indexed = total_non_indexed.checked_add(1)?;
                    repeated_non_indexed_count = repeated_non_indexed_count.checked_add(1)?;
                }
                bucket.instance_base = total_repeated_instances;
                total_repeated_instances =
                    total_repeated_instances.checked_add(bucket.max_draws)?;
            }
        }
        for bucket in &mut buckets {
            if bucket.repeated_elements == 0 {
                if bucket.indexed {
                    bucket.indirect_base = total_indexed;
                    total_indexed = total_indexed.checked_add(bucket.max_draws)?;
                } else {
                    bucket.indirect_base = total_non_indexed;
                    total_non_indexed = total_non_indexed.checked_add(bucket.max_draws)?;
                }
            }
        }

        // The hidden-edge list mirrors the edge buckets, compacted: repeated buckets first (for
        // `cull_hidden_finalize`), then one draw per item of every other edge bucket.
        let mut hidden_draws = 0u32;
        let mut hidden_repeated_count = 0u32;
        let mut hidden_instances = 0u32;
        for bucket in &mut buckets {
            if bucket.kind == BucketKind::Edge && bucket.repeated_elements != 0 {
                bucket.hidden_base = hidden_draws;
                hidden_draws = hidden_draws.checked_add(1)?;
                hidden_repeated_count = hidden_repeated_count.checked_add(1)?;
                bucket.hidden_instance_base = hidden_instances;
                hidden_instances = hidden_instances.checked_add(bucket.max_draws)?;
            }
        }
        for bucket in &mut buckets {
            if bucket.kind == BucketKind::Edge && bucket.repeated_elements == 0 {
                bucket.hidden_base = hidden_draws;
                hidden_draws = hidden_draws.checked_add(bucket.max_draws)?;
            }
        }

        for item in &mut items {
            if (item.flags & FLAG_HAS_FACES) != 0
                && let Some(bucket) = buckets.get(item.face_bucket as usize)
            {
                if (item.flags & FLAG_FACE_REPEATED) != 0 {
                    item.face_first = bucket.indirect_base;
                    item.face_indirect_base = bucket.instance_base;
                } else {
                    item.face_indirect_base = bucket.indirect_base;
                }
            }
            if (item.flags & FLAG_HAS_EDGES) != 0
                && let Some(bucket) = buckets.get(item.edge_bucket as usize)
            {
                if (item.flags & FLAG_EDGE_REPEATED) != 0 {
                    item.edge_first = bucket.indirect_base;
                    item.edge_indirect_base = bucket.instance_base;
                } else {
                    item.edge_indirect_base = bucket.indirect_base;
                }
                item.hidden_edge_base = bucket.hidden_base;
                item.hidden_edge_instance_base = bucket.hidden_instance_base;
            }
        }

        // Place all edged items first in contiguous `(edge_bucket, chunk_index)` order so Phase-2
        // deterministic edge prefix scans touch one short workgroup run per bucket (at most 2
        // mixed boundary workgroups) and `cull_phase2_edge_scatter` / `cull_hidden_edges` only
        // dispatch edged workgroups; group remaining face-only clusters by `(face_bucket, chunk)`,
        // with those that keep submission order last, so their passes dispatch only their workgroups.
        items.sort_unstable_by_key(|item| {
            let no_edges = (item.flags & FLAG_HAS_EDGES) == 0;
            let ordered = (item.flags & FLAG_KEEP_ORDER) != 0;
            if no_edges {
                (
                    true,
                    ordered,
                    item.face_bucket,
                    item.chunk_index,
                    item.face_first,
                )
            } else {
                (
                    false,
                    false,
                    item.edge_bucket,
                    item.chunk_index,
                    item.edge_first,
                )
            }
        });
        let has_ordered = align_ordered_items(&mut items)?;
        let ordered_wgs = ordered_workgroups(&items)?;

        let bucket_count = u32::try_from(buckets.len()).ok()?;
        let item_count = u32::try_from(items.len()).ok()?;
        let edge_item_count =
            u32::try_from(items.partition_point(|item| (item.flags & FLAG_HAS_EDGES) != 0)).ok()?;
        let limits = device.limits();
        let max_ssbo = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if !cull_dispatch_fits_limits(
            item_count,
            bucket_count,
            edge_item_count,
            limits.max_compute_workgroups_per_dimension,
        ) {
            return None;
        }
        let items_bytes =
            (items.len() as u64).checked_mul(std::mem::size_of::<ChunkCullItem>() as u64)?;
        let out_layout = compute_cull_out_layout(
            item_count,
            bucket_count,
            edge_item_count,
            total_indexed,
            total_non_indexed,
            total_repeated_instances,
            hidden_draws,
        )?;
        let counts_bytes =
            count_words(bucket_count, has_ordered.then_some(item_count)).checked_mul(4)?;
        if items_bytes > max_ssbo || out_layout.total_bytes > max_ssbo || counts_bytes > max_ssbo {
            return None;
        }
        let edge_wgs = edge_item_count.div_ceil(64);
        let mut edge_bucket_ranges = if edge_item_count != 0 {
            vec![[u32::MAX, 0u32, 0u32, 0u32]; buckets.len()]
        } else {
            Vec::new()
        };
        let mut edge_wg_init = if edge_wgs != 0 {
            vec![[u32::MAX, 0u32, 0u32, 0u32]; edge_wgs as usize]
        } else {
            Vec::new()
        };
        if edge_item_count != 0 {
            for (idx, item) in items.iter().take(edge_item_count as usize).enumerate() {
                let i = idx as u32;
                if let Some(r) = edge_bucket_ranges.get_mut(item.edge_bucket as usize) {
                    r[0] = r[0].min(i);
                    r[1] = r[1].max(i.saturating_add(1));
                }
            }
            for (b_idx, r) in edge_bucket_ranges.iter_mut().enumerate() {
                if r[0] == u32::MAX {
                    *r = [0, 0, 0, 0];
                } else if r[0] < r[1] {
                    let w_first = r[0] >> 6;
                    let w_last = (r[1] - 1) >> 6;
                    if w_last >= w_first.saturating_add(2) {
                        for w in (w_first + 1)..w_last {
                            if let Some(meta) = edge_wg_init.get_mut(w as usize) {
                                meta[0] = b_idx as u32;
                            }
                        }
                    }
                }
            }
        }
        let items_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d gpu cull items"),
            contents: bytemuck::cast_slice(&items),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let one_draw_count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d gpu cull repeated draw count"),
            contents: bytemuck::cast_slice(&[1u32]),
            usage: wgpu::BufferUsages::INDIRECT,
        });

        Some(Self {
            generation,
            buckets,
            bucket_count,
            world_bounds: scene_world_bounds,
            item_count,
            total_indexed,
            total_non_indexed,
            repeated_indexed_count,
            repeated_non_indexed_count,
            total_repeated_instances,
            hidden_draws,
            hidden_repeated_count,
            hidden_instances,
            has_edges,
            edge_item_count,
            extra_chunks,
            edge_bucket_ranges,
            edge_wg_init,
            items_buf,
            has_ordered,
            cull_pages,
            ordered_wgs,
            submission_order,
            one_draw_count_buf,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            paged_pages,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            paged_slices,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            paged_clusters,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            paged_metadata_bytes,
        })
    }

    /// Replays Phase 1 indirect draws for `OpaqueFace` buckets front-to-back by bucket distance
    /// (with draws inside each bucket pre-ordered front-to-back across depth bands), then the
    /// pages of large chunks in submission order.
    pub(crate) fn paint_phase1(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        paged_ctx: PagedRenderContext<'_>,
    ) {
        let mut group_bound = false;
        let mut active_pipeline: Option<(bool, bool, bool, bool)> = None;
        let mut bound_page: Option<(*const GeometryPage, bool, bool)> = None;

        for &bucket_idx in &view.opaque_order {
            let Some(bucket) = self.buckets.get(bucket_idx) else {
                continue;
            };
            if bucket.max_draws == 0 {
                continue;
            }
            Self::paint_one_bucket(
                pass,
                view,
                &self.one_draw_count_buf,
                storage_bg,
                pipelines,
                paged_ctx,
                bucket_idx,
                bucket,
                &mut group_bound,
                &mut active_pipeline,
                &mut bound_page,
            );
        }
    }

    /// Replays Phase 2 indirect draws: newly-visible opaque faces, translucent faces, then edges.
    pub(crate) fn paint_phase2(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        face_pipelines: &PaintPipelines<'_>,
        edge_pipelines: Option<&PaintPipelines<'_>>,
        paged_ctx: PagedRenderContext<'_>,
    ) {
        self.paint_buckets(
            pass,
            view,
            storage_bg,
            face_pipelines,
            paged_ctx,
            BucketKind::OpaqueFace,
        );
        self.paint_buckets(
            pass,
            view,
            storage_bg,
            face_pipelines,
            paged_ctx,
            BucketKind::TranslucentFace,
        );
        if self.has_edges
            && let Some(edge_pipelines) = edge_pipelines
        {
            self.paint_buckets(
                pass,
                view,
                storage_bg,
                edge_pipelines,
                PagedRenderContext::default(),
                BucketKind::Edge,
            );
        }
    }

    /// Replays only the GPU-culled 1 px edge buckets (used when visible edges are deferred after
    /// hidden-edge compositing).
    pub(crate) fn paint_phase2_edges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        edge_pipelines: &PaintPipelines<'_>,
    ) {
        if self.has_edges {
            self.paint_buckets(
                pass,
                view,
                storage_bg,
                edge_pipelines,
                PagedRenderContext::default(),
                BucketKind::Edge,
            );
        }
    }

    /// Replays the GPU-culled edge buckets as indexed wide-edge quads ([`crate::wide_edges`]):
    /// each draw uses the shared `index_buf` (`[0, 1, 2, 0, 2, 3] + 4k`), and each page is bound
    /// at `@group(2)` by `page_group`.
    pub(crate) fn paint_wide_edges<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        index_buf: &wgpu::Buffer,
        pipelines: (Option<&wgpu::RenderPipeline>, Option<&wgpu::RenderPipeline>),
        page_group: impl Fn(&GeometryPage) -> Option<&'a wgpu::BindGroup>,
    ) {
        if !self.has_edges {
            return;
        }
        let (page, repeated) = pipelines;
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
        for (bucket_idx, bucket) in self.buckets.iter().enumerate() {
            if bucket.kind != BucketKind::Edge || bucket.max_draws == 0 || bucket.indexed {
                continue;
            }
            let Some(group) = page_group(&bucket.page) else {
                continue;
            };
            let indexed_base_bytes = u64::from(view.out_indexed_off).saturating_mul(4);
            let repeated_base_bytes = u64::from(view.out_repeated_off).saturating_mul(4);
            let indirect_offset = indexed_base_bytes.saturating_add(
                u64::from(self.total_indexed.saturating_add(bucket.hidden_base))
                    .saturating_mul(DRAW_INDEXED_STRIDE),
            );
            if bucket.repeated_elements != 0 {
                let Some(repeated_pl) = repeated else {
                    continue;
                };
                pass.set_pipeline(repeated_pl);
                pass.set_bind_group(1, storage_bg, &[]);
                pass.set_bind_group(2, group, &[]);
                let byte_start = repeated_base_bytes
                    .saturating_add(u64::from(bucket.instance_base).saturating_mul(4));
                let byte_end = repeated_base_bytes.saturating_add(
                    u64::from(bucket.instance_base.saturating_add(bucket.max_draws))
                        .saturating_mul(4),
                );
                pass.set_vertex_buffer(0, view.out_buf.slice(byte_start..byte_end));
                pass.multi_draw_indexed_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    &self.one_draw_count_buf,
                    0,
                    1,
                );
            } else {
                let Some(page_pl) = page else {
                    continue;
                };
                pass.set_pipeline(page_pl);
                pass.set_bind_group(1, storage_bg, &[]);
                pass.set_bind_group(2, group, &[]);
                pass.multi_draw_indexed_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    &view.bucket_counts_buf,
                    (bucket_idx as u64).saturating_mul(4),
                    bucket.max_draws,
                );
            }
        }
    }

    /// Replays the hidden-edge list ([`crate::HiddenEdgeStyle`]) with the hidden quad-edge
    /// pipelines, after every face so they test against the final depth. Draws nothing unless
    /// `view` has the list.
    pub(crate) fn paint_hidden_edges<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        index_buf: &wgpu::Buffer,
        pipelines: (Option<&wgpu::RenderPipeline>, Option<&wgpu::RenderPipeline>),
        page_group: impl Fn(&GeometryPage) -> Option<&'a wgpu::BindGroup>,
    ) {
        let Some(hidden) = view.hidden.as_ref() else {
            return;
        };
        let (page, repeated) = pipelines;
        pass.set_index_buffer(index_buf.slice(..), wgpu::IndexFormat::Uint32);
        for (bucket_idx, bucket) in self.buckets.iter().enumerate() {
            if bucket.kind != BucketKind::Edge || bucket.max_draws == 0 || bucket.indexed {
                continue;
            }
            let Some(group) = page_group(&bucket.page) else {
                continue;
            };
            let indirect_offset = u64::from(bucket.hidden_base).saturating_mul(DRAW_INDEXED_STRIDE);
            pass.set_bind_group(1, storage_bg, &[]);
            pass.set_bind_group(2, group, &[]);
            if bucket.repeated_elements != 0 {
                let Some(repeated_pl) = repeated else {
                    continue;
                };
                pass.set_pipeline(repeated_pl);
                let inst_base_bytes = u64::from(hidden.instances_off).saturating_mul(4);
                let byte_start = inst_base_bytes
                    .saturating_add(u64::from(bucket.hidden_instance_base).saturating_mul(4));
                let byte_end = inst_base_bytes.saturating_add(
                    u64::from(bucket.hidden_instance_base.saturating_add(bucket.max_draws))
                        .saturating_mul(4),
                );
                pass.set_vertex_buffer(0, hidden.out_buf.slice(byte_start..byte_end));
                pass.multi_draw_indexed_indirect_count(
                    &hidden.out_buf,
                    indirect_offset,
                    &self.one_draw_count_buf,
                    0,
                    1,
                );
            } else {
                let Some(page_pl) = page else {
                    continue;
                };
                pass.set_pipeline(page_pl);
                pass.multi_draw_indexed_indirect_count(
                    &hidden.out_buf,
                    indirect_offset,
                    &hidden.counts_buf,
                    (bucket_idx as u64).saturating_mul(4),
                    bucket.max_draws,
                );
            }
        }
    }

    fn paint_buckets(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        paged_ctx: PagedRenderContext<'_>,
        target_kind: BucketKind,
    ) {
        let mut group_bound = false;
        let mut active_pipeline: Option<(bool, bool, bool, bool)> = None;
        let mut bound_page: Option<(*const GeometryPage, bool, bool)> = None;

        for (bucket_idx, bucket) in self.buckets.iter().enumerate() {
            if bucket.kind != target_kind || bucket.max_draws == 0 {
                continue;
            }
            Self::paint_one_bucket(
                pass,
                view,
                &self.one_draw_count_buf,
                storage_bg,
                pipelines,
                paged_ctx,
                bucket_idx,
                bucket,
                &mut group_bound,
                &mut active_pipeline,
                &mut bound_page,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_one_bucket(
        pass: &mut wgpu::RenderPass<'_>,
        view: &GpuCullView,
        one_draw_count_buf: &wgpu::Buffer,
        storage_bg: &wgpu::BindGroup,
        pipelines: &PaintPipelines<'_>,
        paged_ctx: PagedRenderContext<'_>,
        bucket_idx: usize,
        bucket: &GpuCullBucket,
        group_bound: &mut bool,
        active_pipeline: &mut Option<(bool, bool, bool, bool)>,
        bound_page: &mut Option<(*const GeometryPage, bool, bool)>,
    ) {
        let is_repeated = bucket.repeated_elements != 0;
        let is_single = bucket.page.is_single_chunk();
        let use_rep = is_repeated || is_single;
        let cull_set = bucket.closed_solid.then_some(pipelines.cull).flatten();
        let use_cull = cull_set.is_some();
        let (smooth, flat, rep_smooth, rep_flat) = match cull_set {
            Some(c) => (c.smooth, c.flat, c.repeated_smooth, c.repeated_flat),
            None => (
                pipelines.smooth,
                pipelines.flat,
                pipelines.repeated_smooth,
                pipelines.repeated_flat,
            ),
        };
        let use_flat = bucket.flat
            && if use_rep {
                rep_flat.is_some()
            } else {
                flat.is_some()
            };
        let base_pl = if use_rep {
            let Some(pl) = (if use_flat {
                rep_flat.or(rep_smooth)
            } else {
                rep_smooth
            }) else {
                return;
            };
            pl
        } else {
            let Some(pl) = (if use_flat { flat.or(smooth) } else { smooth }) else {
                return;
            };
            pl
        };
        let uniform_pl = if is_single && bucket.page.is_uniform_color() {
            paged_ctx
                .root
                .and_then(|r| r.uniform_color_variant(base_pl))
        } else {
            None
        };
        let use_uniform_color = uniform_pl.is_some();
        let pipeline = uniform_pl.unwrap_or(base_pl);
        if !*group_bound {
            pass.set_bind_group(1, storage_bg, &[]);
            *group_bound = true;
        }
        let key = (use_flat, use_rep, use_cull, use_uniform_color);
        if *active_pipeline != Some(key) {
            pass.set_pipeline(pipeline);
            *active_pipeline = Some(key);
        }
        let page_key = (Arc::as_ptr(&bucket.page), is_repeated, use_uniform_color);
        let indexed_base_bytes = u64::from(view.out_indexed_off).saturating_mul(4);
        let non_indexed_base_bytes = u64::from(view.out_non_indexed_off).saturating_mul(4);
        let repeated_base_bytes = u64::from(view.out_repeated_off).saturating_mul(4);
        if is_repeated {
            let slot_binding = bucket.page.bind_vertices(pass);
            let byte_start = repeated_base_bytes
                .saturating_add(u64::from(bucket.instance_base).saturating_mul(4));
            let byte_end = repeated_base_bytes.saturating_add(
                u64::from(bucket.instance_base.saturating_add(bucket.max_draws)).saturating_mul(4),
            );
            pass.set_vertex_buffer(slot_binding, view.out_buf.slice(byte_start..byte_end));
            if let Some(indices) = bucket.page.indices() {
                pass.set_index_buffer(indices.slice(..), bucket.page.index_format());
                let indirect_offset = indexed_base_bytes.saturating_add(
                    u64::from(bucket.indirect_base).saturating_mul(DRAW_INDEXED_STRIDE),
                );
                pass.multi_draw_indexed_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    one_draw_count_buf,
                    0,
                    1,
                );
            } else {
                let indirect_offset = non_indexed_base_bytes.saturating_add(
                    u64::from(bucket.indirect_base).saturating_mul(DRAW_NON_INDEXED_STRIDE),
                );
                pass.multi_draw_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    one_draw_count_buf,
                    0,
                    1,
                );
            }
            *bound_page = None;
        } else {
            if *bound_page != Some(page_key) {
                let slot_binding = if is_single && use_uniform_color {
                    if !bucket.page.bind_vertices_uniform_color(pass) {
                        return;
                    }
                    3
                } else if is_single {
                    let Some(binding) = bucket
                        .page
                        .bind_vertices_with_expanded(pass, paged_ctx.expanded)
                    else {
                        return;
                    };
                    binding
                } else {
                    bucket.page.bind_vertices(pass)
                };
                pass.set_vertex_buffer(slot_binding, bucket.page.slots().slice(..));
                if let Some(indices) = bucket.page.indices() {
                    pass.set_index_buffer(indices.slice(..), bucket.page.index_format());
                }
                *bound_page = Some(page_key);
            }
            let count_offset = (bucket_idx as u64).saturating_mul(4);
            if bucket.page.indices().is_some() {
                let indirect_offset = indexed_base_bytes.saturating_add(
                    u64::from(bucket.indirect_base).saturating_mul(DRAW_INDEXED_STRIDE),
                );
                pass.multi_draw_indexed_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    &view.bucket_counts_buf,
                    count_offset,
                    bucket.max_draws,
                );
            } else {
                let indirect_offset = non_indexed_base_bytes.saturating_add(
                    u64::from(bucket.indirect_base).saturating_mul(DRAW_NON_INDEXED_STRIDE),
                );
                pass.multi_draw_indirect_count(
                    &view.out_buf,
                    indirect_offset,
                    &view.bucket_counts_buf,
                    count_offset,
                    bucket.max_draws,
                );
            }
        }
    }
}

/// Per-viewport persistent GPU culling buffers (independent Hi-Z visibility per split view).
pub(crate) struct GpuCullView {
    scene_generation: u64,
    transforms_generation: u64,
    uniform_buf: wgpu::Buffer,
    bucket_counts_buf: wgpu::Buffer,
    /// Packed `u32` buffer holding `vis_state | indexed_args | non_indexed_args | repeated_instances`.
    out_buf: wgpu::Buffer,
    out_indexed_off: u32,
    out_non_indexed_off: u32,
    out_repeated_off: u32,
    group0_bg: wgpu::BindGroup,
    cached_hiz: Option<(u64, wgpu::BindGroup)>,
    /// Only with ordered items.
    ties: Option<TieQuery>,
    opaque_order: Vec<usize>,
    opaque_sort_scratch: Vec<(f64, f64, usize)>,
    /// The hidden-edge list, only while the view draws hidden edges.
    hidden: Option<HiddenEdgeLists>,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    stats_staging: Option<(wgpu::Buffer, usize)>,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    stats_pending: bool,
}

/// One view's hidden-edge indirect list ([`GpuCullScene::paint_hidden_edges`]).
struct HiddenEdgeLists {
    /// Packed `u32` buffer holding `hidden_args | hidden_instances`.
    out_buf: wgpu::Buffer,
    counts_buf: wgpu::Buffer,
    instances_off: u32,
    bind_group: wgpu::BindGroup,
    repeated_count: u32,
}

impl HiddenEdgeLists {
    fn new(
        device: &wgpu::Device,
        pipelines: &HiddenCullPipelines,
        scene: &GpuCullScene,
        uniform_buf: &wgpu::Buffer,
        main_out_buf: &wgpu::Buffer,
    ) -> Option<Self> {
        let args_words = scene.hidden_draws.max(1).checked_mul(5)?;
        let instances_off = args_words.checked_add(3)? & !3;
        let total_words = instances_off.checked_add(scene.hidden_instances.max(1))?;
        let out_bytes = u64::from(total_words).checked_mul(4)?;
        let limits = device.limits();
        let max_ssbo = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let counts_bytes = u64::from(scene.bucket_count.max(1)).checked_mul(4)?;
        if out_bytes > max_ssbo || counts_bytes > max_ssbo {
            return None;
        }
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d gpu cull hidden edge out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Indexed by edge bucket, like the visible counts.
        let counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d gpu cull hidden edge counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-3d gpu cull hidden edge params"),
            contents: bytemuck::bytes_of(&HiddenEdgeParams {
                repeated_count: scene.hidden_repeated_count,
                instances_off,
                _pad: [0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iletki-3d gpu cull hidden edges"),
            layout: &pipelines.layout,
            entries: &[
                buffer(0, uniform_buf),
                buffer(1, &params_buf),
                buffer(2, &scene.items_buf),
                buffer(3, main_out_buf),
                buffer(4, &counts_buf),
                buffer(5, &out_buf),
            ],
        });
        Some(Self {
            out_buf,
            counts_buf,
            instances_off,
            bind_group,
            repeated_count: scene.hidden_repeated_count,
        })
    }

    /// Bytes of the list's indirect arguments, counts and instances.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    fn bytes(&self) -> u64 {
        self.out_buf.size() + self.counts_buf.size()
    }
}

impl GpuCullView {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_and_update<'a>(
        slot: &'a mut Option<Self>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &GpuCullPipelines,
        scene: &GpuCullScene,
        transforms: &ChunkTransformTable,
        uniforms: &CullViewUniforms,
        cam_pos: Vec3,
        hidden_edges: bool,
    ) -> Option<&'a Self> {
        let transforms_buf = transforms.buffer()?;
        // A scene without edges has no hidden edges to list.
        let hidden_pipelines = pipelines
            .hidden
            .as_ref()
            .filter(|_| hidden_edges && scene.has_edges && scene.hidden_draws != 0);
        let rebuild = slot
            .as_ref()
            .is_none_or(|v| v.scene_generation != scene.generation);
        if rebuild {
            let layout = scene.out_layout()?;
            let limits = device.limits();
            let max_ssbo = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            let counts_bytes = count_words(
                scene.bucket_count,
                scene.has_ordered.then_some(scene.item_count),
            )
            .saturating_mul(4);
            if layout.total_bytes > max_ssbo || counts_bytes > max_ssbo {
                *slot = None;
                return None;
            }
            let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d gpu cull uniforms"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bucket_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d gpu cull bucket counts"),
                size: counts_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST;
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let out_usage = if cull_stats_enabled() {
                out_usage | wgpu::BufferUsages::COPY_SRC
            } else {
                out_usage
            };
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d gpu cull packed output"),
                size: layout.total_bytes,
                usage: out_usage,
                mapped_at_creation: false,
            });
            // Initialize every item to prev_vis = 1 so frame 0 renders full occluders with zero
            // pop-in and converges immediately by frame 1.
            let init_vis = vec![1u32; (scene.item_count as usize).max(1)];
            queue.write_buffer(&out_buf, 0, bytemuck::cast_slice(&init_vis));
            if !scene.edge_bucket_ranges.is_empty() {
                queue.write_buffer(
                    &out_buf,
                    u64::from(layout.edge_ranges_off).saturating_mul(4),
                    bytemuck::cast_slice(&scene.edge_bucket_ranges),
                );
            }
            if !scene.edge_wg_init.is_empty() {
                queue.write_buffer(
                    &out_buf,
                    u64::from(layout.edge_meta_off).saturating_mul(4),
                    bytemuck::cast_slice(&scene.edge_wg_init),
                );
            }
            let group0_bg = make_group0_bg(
                device,
                &pipelines.group0_layout,
                &uniform_buf,
                transforms_buf,
                &scene.items_buf,
                &bucket_counts_buf,
                &out_buf,
            );
            let mut opaque_order: Vec<usize> = scene
                .buckets
                .iter()
                .enumerate()
                .filter_map(|(idx, b)| (b.kind == BucketKind::OpaqueFace).then_some(idx))
                .collect();
            let mut opaque_sort_scratch = Vec::with_capacity(opaque_order.len());
            if !scene.submission_order {
                sort_opaque_order(
                    &mut opaque_order,
                    &mut opaque_sort_scratch,
                    &scene.buckets,
                    cam_pos,
                );
            }
            let hidden = hidden_pipelines
                .and_then(|hp| HiddenEdgeLists::new(device, hp, scene, &uniform_buf, &out_buf));
            *slot = Some(Self {
                scene_generation: scene.generation,
                transforms_generation: transforms.generation(),
                hidden,
                uniform_buf,
                bucket_counts_buf,
                out_buf,
                out_indexed_off: layout.indexed_off,
                out_non_indexed_off: layout.non_indexed_off,
                out_repeated_off: layout.repeated_off,
                group0_bg,
                cached_hiz: None,
                ties: scene
                    .has_ordered
                    .then(|| TieQuery::new(device, counts_bytes)),
                opaque_order,
                opaque_sort_scratch,
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                stats_staging: cull_stats_enabled().then(|| {
                    let count = (scene.item_count as usize).max(1);
                    let buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("iletki-3d gpu cull stats staging"),
                        size: (count as u64).saturating_mul(4),
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    });
                    (buf, count)
                }),
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                stats_pending: false,
            });
            return slot.as_ref();
        }

        let view = slot.as_mut()?;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        view.flush_cull_stats(device);
        queue.write_buffer(&view.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        match (hidden_pipelines, view.hidden.is_some()) {
            (Some(hp), false) => {
                view.hidden =
                    HiddenEdgeLists::new(device, hp, scene, &view.uniform_buf, &view.out_buf);
            }
            (None, true) => view.hidden = None,
            _ => {}
        }
        if !scene.submission_order {
            sort_opaque_order(
                &mut view.opaque_order,
                &mut view.opaque_sort_scratch,
                &scene.buckets,
                cam_pos,
            );
        }
        if view.transforms_generation != transforms.generation() {
            view.group0_bg = make_group0_bg(
                device,
                &pipelines.group0_layout,
                &view.uniform_buf,
                transforms_buf,
                &scene.items_buf,
                &view.bucket_counts_buf,
                &view.out_buf,
            );
            view.transforms_generation = transforms.generation();
        }
        Some(view)
    }

    /// Bytes of this view's hidden-edge list (zero without one).
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub(crate) fn hidden_list_bytes(&self) -> u64 {
        self.hidden.as_ref().map_or(0, HiddenEdgeLists::bytes)
    }

    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    fn flush_cull_stats(&mut self, device: &wgpu::Device) {
        if !self.stats_pending {
            return;
        }
        self.stats_pending = false;
        let Some((staging, count)) = self.stats_staging.as_ref() else {
            return;
        };
        let slice = staging.slice(0..(*count as u64).saturating_mul(4));
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(Ok(())) = rx.recv() {
            if let Ok(data) = slice.get_mapped_range() {
                let mut hidden = 0usize;
                let mut frustum = 0usize;
                let mut cone = 0usize;
                let mut hiz = 0usize;
                let mut p1 = 0usize;
                let mut p2 = 0usize;
                for &bytes in data.as_chunks::<4>().0 {
                    let s = u32::from_le_bytes(bytes);
                    if (s & CULL_VIS_CULLED_HIDDEN) != 0 {
                        hidden += 1;
                    } else if (s & CULL_VIS_CULLED_FRUSTUM) != 0 {
                        frustum += 1;
                    } else if (s & CULL_VIS_CULLED_CONE) != 0 {
                        cone += 1;
                    } else if (s & CULL_VIS_CULLED_HIZ) != 0 {
                        hiz += 1;
                    }
                    if (s & CULL_VIS_DIAG_P1) != 0 {
                        p1 += 1;
                    }
                    if (s & CULL_VIS_DIAG_P2) != 0 {
                        p2 += 1;
                    }
                }
                drop(data);
                iletki_wgpu::profiling::count("gpu_cull.culled_hidden", hidden);
                iletki_wgpu::profiling::count("gpu_cull.culled_frustum", frustum);
                iletki_wgpu::profiling::count("gpu_cull.culled_cone", cone);
                iletki_wgpu::profiling::count("gpu_cull.culled_hiz", hiz);
                iletki_wgpu::profiling::count("gpu_cull.drawn_p1", p1);
                iletki_wgpu::profiling::count("gpu_cull.drawn_p2", p2);
            }
            staging.unmap();
        }
    }

    fn clear_repeated_args(&self, encoder: &mut wgpu::CommandEncoder, scene: &GpuCullScene) {
        let indexed_base_bytes = u64::from(self.out_indexed_off).saturating_mul(4);
        let non_indexed_base_bytes = u64::from(self.out_non_indexed_off).saturating_mul(4);
        if scene.repeated_indexed_count != 0 {
            encoder.clear_buffer(
                &self.out_buf,
                indexed_base_bytes,
                Some(u64::from(scene.repeated_indexed_count).saturating_mul(DRAW_INDEXED_STRIDE)),
            );
        }
        if scene.hidden_repeated_count != 0 {
            encoder.clear_buffer(
                &self.out_buf,
                indexed_base_bytes.saturating_add(
                    u64::from(scene.total_indexed).saturating_mul(DRAW_INDEXED_STRIDE),
                ),
                Some(u64::from(scene.hidden_repeated_count).saturating_mul(DRAW_INDEXED_STRIDE)),
            );
        }
        if scene.repeated_non_indexed_count != 0 {
            encoder.clear_buffer(
                &self.out_buf,
                non_indexed_base_bytes,
                Some(
                    u64::from(scene.repeated_non_indexed_count)
                        .saturating_mul(DRAW_NON_INDEXED_STRIDE),
                ),
            );
        }
    }

    pub(crate) fn encode_phase1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &GpuCullPipelines,
        scene: &GpuCullScene,
    ) {
        encoder.clear_buffer(&self.bucket_counts_buf, 0, None);
        self.clear_repeated_args(encoder, scene);
        let item_wgs = scene.item_count.div_ceil(64);
        let bucket_wgs = scene.bucket_count.div_ceil(64);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let profiling_active = iletki_wgpu::profiling::active();
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let profiling_active = false;
        if !profiling_active {
            // Coalesce count -> prefix -> scatter into one compute pass when not capturing
            // per-dispatch GPU timestamps to cut CommandEncoder::finish() overhead.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iletki-3d gpu cull phase1"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.group0_bg, &[]);
            pass.set_pipeline(&pipelines.phase1_count_pipeline);
            pass.dispatch_workgroups(item_wgs, 1, 1);
            pass.set_pipeline(&pipelines.phase1_prefix_pipeline);
            pass.dispatch_workgroups(bucket_wgs, 1, 1);
            pass.set_pipeline(&pipelines.phase1_scatter_pipeline);
            pass.dispatch_workgroups(item_wgs, 1, 1);
        } else {
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull p1");
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                let timestamp_writes = None;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull phase1 count"),
                    timestamp_writes,
                });
                pass.set_pipeline(&pipelines.phase1_count_pipeline);
                pass.set_bind_group(0, &self.group0_bg, &[]);
                pass.dispatch_workgroups(item_wgs, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull phase1 prefix"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.phase1_prefix_pipeline);
                pass.set_bind_group(0, &self.group0_bg, &[]);
                pass.dispatch_workgroups(bucket_wgs, 1, 1);
            }
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull p1 scatter");
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                let timestamp_writes = None;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull phase1 scatter"),
                    timestamp_writes,
                });
                pass.set_pipeline(&pipelines.phase1_scatter_pipeline);
                pass.set_bind_group(0, &self.group0_bg, &[]);
                pass.dispatch_workgroups(item_wgs, 1, 1);
            }
        }
        let edge_wgs = scene.edge_item_count.div_ceil(64);
        if let (Some(hidden), Some(hp)) = (&self.hidden, &pipelines.hidden)
            && edge_wgs != 0
        {
            encoder.clear_buffer(&hidden.counts_buf, 0, None);
            if hidden.repeated_count != 0 {
                encoder.clear_buffer(
                    &hidden.out_buf,
                    0,
                    Some(u64::from(hidden.repeated_count).saturating_mul(DRAW_INDEXED_STRIDE)),
                );
            }
            if !profiling_active {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull hidden edges"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &hidden.bind_group, &[]);
                pass.set_pipeline(&hp.emit);
                pass.dispatch_workgroups(edge_wgs, 1, 1);
                if hidden.repeated_count != 0 {
                    pass.set_pipeline(&hp.finalize);
                    pass.dispatch_workgroups(hidden.repeated_count.div_ceil(64), 1, 1);
                }
            } else {
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull hidden edges");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("iletki-3d gpu cull hidden edges"),
                        timestamp_writes,
                    });
                    pass.set_pipeline(&hp.emit);
                    pass.set_bind_group(0, &hidden.bind_group, &[]);
                    pass.dispatch_workgroups(edge_wgs, 1, 1);
                }
                if hidden.repeated_count != 0 {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("iletki-3d gpu cull hidden edges finalize"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&hp.finalize);
                    pass.set_bind_group(0, &hidden.bind_group, &[]);
                    pass.dispatch_workgroups(hidden.repeated_count.div_ceil(64), 1, 1);
                }
            }
        }
    }

    pub(crate) fn encode_phase2(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &GpuCullPipelines,
        scene: &GpuCullScene,
        hiz_view: &wgpu::TextureView,
        hiz_generation: u64,
    ) {
        encoder.clear_buffer(&self.bucket_counts_buf, 0, None);
        self.clear_repeated_args(encoder, scene);
        let rebuild_hiz_bg = self
            .cached_hiz
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != hiz_generation);
        if rebuild_hiz_bg {
            let hiz_bg = create_hiz_sample_bind_group(
                device,
                &pipelines.hiz_layout,
                hiz_view,
                "iletki-3d gpu cull hiz binding",
            );
            self.cached_hiz = Some((hiz_generation, hiz_bg));
        }
        let Some((_, hiz_bg)) = &self.cached_hiz else {
            return;
        };
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let profiling_active = iletki_wgpu::profiling::active();
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let profiling_active = false;
        let has_finalize = scene.has_repeated() || scene.hidden_repeated_count != 0;
        let finalize_count = scene
            .repeated_indexed_count
            .max(scene.repeated_non_indexed_count)
            .max(scene.hidden_repeated_count);
        let item_wgs = scene.item_count.div_ceil(64);
        let edge_wgs = scene.edge_item_count.div_ceil(64);
        let edge_blocks = edge_wgs.div_ceil(256);
        let bucket_wgs = scene.bucket_count.div_ceil(64);
        if !profiling_active {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iletki-3d gpu cull phase2"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipelines.phase2_pipeline);
            pass.set_bind_group(0, &self.group0_bg, &[]);
            pass.set_bind_group(1, hiz_bg, &[]);
            pass.dispatch_workgroups(item_wgs, 1, 1);
            if edge_wgs != 0 {
                pass.set_pipeline(&pipelines.phase2_edge_block_scan_pipeline);
                pass.dispatch_workgroups(edge_blocks, 1, 1);
                if edge_blocks > 1 {
                    pass.set_pipeline(&pipelines.phase2_edge_block_carry_pipeline);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                pass.set_pipeline(&pipelines.phase2_edge_finalize_pipeline);
                pass.dispatch_workgroups(bucket_wgs, 1, 1);
                pass.set_pipeline(&pipelines.phase2_edge_scatter_pipeline);
                pass.dispatch_workgroups(edge_wgs, 1, 1);
            }
            if has_finalize {
                pass.set_pipeline(&pipelines.phase2_finalize_pipeline);
                pass.dispatch_workgroups(finalize_count.div_ceil(64), 1, 1);
            }
        } else {
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull p2");
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                let timestamp_writes = None;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull phase2"),
                    timestamp_writes,
                });
                pass.set_pipeline(&pipelines.phase2_pipeline);
                pass.set_bind_group(0, &self.group0_bg, &[]);
                pass.set_bind_group(1, hiz_bg, &[]);
                pass.dispatch_workgroups(item_wgs, 1, 1);
            }
            if edge_wgs != 0 {
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull p2 edge prefix");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("iletki-3d gpu cull phase2 edge prefix"),
                        timestamp_writes,
                    });
                    pass.set_bind_group(0, &self.group0_bg, &[]);
                    pass.set_pipeline(&pipelines.phase2_edge_block_scan_pipeline);
                    pass.dispatch_workgroups(edge_blocks, 1, 1);
                    if edge_blocks > 1 {
                        pass.set_pipeline(&pipelines.phase2_edge_block_carry_pipeline);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    pass.set_pipeline(&pipelines.phase2_edge_finalize_pipeline);
                    pass.dispatch_workgroups(bucket_wgs, 1, 1);
                }
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki gpu cull p2 edge scatter");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.compute_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("iletki-3d gpu cull phase2 edge scatter"),
                        timestamp_writes,
                    });
                    pass.set_bind_group(0, &self.group0_bg, &[]);
                    pass.set_pipeline(&pipelines.phase2_edge_scatter_pipeline);
                    pass.dispatch_workgroups(edge_wgs, 1, 1);
                }
            }
            if has_finalize {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("iletki-3d gpu cull phase2 finalize"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipelines.phase2_finalize_pipeline);
                pass.set_bind_group(0, &self.group0_bg, &[]);
                pass.dispatch_workgroups(finalize_count.div_ceil(64), 1, 1);
            }
        }
        if scene.has_ordered {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iletki-3d gpu cull phase2 ordered"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.group0_bg, &[]);
            pass.set_pipeline(&pipelines.phase2_ordered_scatter_pipeline);
            pass.dispatch_workgroups(scene.ordered_wgs.len() as u32, 1, 1);
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        if let Some((staging, count)) = self.stats_staging.as_ref()
            && !self.stats_pending
        {
            let bytes = (*count as u64).saturating_mul(4);
            encoder.copy_buffer_to_buffer(&self.out_buf, 0, staging, 0, bytes);
            self.stats_pending = true;
        }
    }

    /// Occlusion query for the ordered items that phase 2 adds, tested `Equal` against the depth
    /// of phase 1. `None` without ordered items.
    pub(crate) fn tie_query(&self) -> Option<&wgpu::QuerySet> {
        self.ties.as_ref().map(|ties| &ties.query)
    }

    /// Adds the phase-1 items that the new ordered items of phase 2 would wrongly cover to the
    /// phase-2 draws. Does nothing when the query (`probed`) found no equal depth; without the
    /// query it always adds them.
    pub(crate) fn encode_ordered_redraw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &GpuCullPipelines,
        scene: &GpuCullScene,
        probed: bool,
    ) {
        let Some(ties) = &self.ties else {
            return;
        };
        ties.copy_result(encoder, &self.bucket_counts_buf, probed);
        let item_wgs = scene.ordered_wgs.len() as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-3d gpu cull phase2 ordered redraw"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.group0_bg, &[]);
        pass.set_pipeline(&pipelines.phase2_ordered_redraw_pipeline);
        pass.dispatch_workgroups(item_wgs, 1, 1);
        pass.set_pipeline(&pipelines.phase2_ordered_scatter_pipeline);
        pass.dispatch_workgroups(item_wgs, 1, 1);
    }
}

/// Finds out on the GPU whether an ordered item of phase 2 has the depth of phase 1 anywhere.
pub(crate) struct TieQuery {
    pub(crate) query: wgpu::QuerySet,
    result: wgpu::Buffer,
    /// Stands in for `result` when the query did not run.
    assumed: wgpu::Buffer,
    /// Byte offset of the result in the bucket counter buffer.
    word_offset: u64,
}

impl TieQuery {
    /// The result goes to the last 8 of the `counts_bytes` bytes of the counter buffer.
    pub(crate) fn new(device: &wgpu::Device, counts_bytes: u64) -> Self {
        Self {
            query: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("iletki-3d gpu cull depth ties"),
                ty: wgpu::QueryType::Occlusion,
                count: 1,
            }),
            result: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-3d gpu cull depth ties"),
                size: 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            assumed: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-3d gpu cull assumed depth ties"),
                contents: bytemuck::cast_slice(&[1u32, 0]),
                usage: wgpu::BufferUsages::COPY_SRC,
            }),
            word_offset: counts_bytes.saturating_sub(8),
        }
    }

    /// Copies the query result, or the assumed result if the query did not run, to `counts`.
    pub(crate) fn copy_result(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        counts: &wgpu::Buffer,
        probed: bool,
    ) {
        let source = if probed {
            encoder.resolve_query_set(&self.query, 0..1, &self.result, 0);
            &self.result
        } else {
            &self.assumed
        };
        encoder.copy_buffer_to_buffer(source, 0, counts, self.word_offset, 8);
    }
}

/// Words of the bucket counter buffer: draws and depth bands per bucket, then, for ordered items,
/// emitted items per workgroup and per 64 workgroups, the first item that phase 2 adds and the two
/// words of the depth tie query.
fn count_words(bucket_count: u32, ordered_items: Option<u32>) -> u64 {
    let buckets = u64::from(bucket_count.max(1)).saturating_mul(u64::from(1 + P1_DEPTH_BANDS));
    let workgroups = u64::from(ordered_items.unwrap_or(0).div_ceil(64));
    buckets
        .saturating_add(workgroups)
        .saturating_add(workgroups.div_ceil(64))
        .saturating_add(if ordered_items.is_some() { 3 } else { 0 })
}

/// Whether the chunks reach the GPU culling minimum without the pages of large chunks.
fn reaches_gpu_cull_minimum(chunks: &[CullChunkInput<'_>]) -> bool {
    let (mut packed_chunks, mut items) = (0usize, 0usize);
    for chunk in chunks {
        let has_ranges = chunk.face_ranges.is_some();
        let faces = chunk.vertex_buf.filter(|v| {
            matches!(v, VertexRange::Packed { .. }) && face_in_gpu_cull(v, has_ranges, false)
        });
        let edges = chunk.edge_buf.is_some_and(edge_in_gpu_cull);
        let face_items = faces.map_or(0, |_| {
            chunk.face_ranges.map_or(1, |r| {
                r.iter_clusters().filter(|c| !c.range().is_empty()).count()
            })
        });
        let own_edge_item = edges && (faces.is_none() || has_ranges);
        items = items
            .saturating_add(face_items)
            .saturating_add(usize::from(own_edge_item));
        packed_chunks = packed_chunks.saturating_add(usize::from(faces.is_some() || edges));
    }
    packed_chunks >= MIN_GPU_CULL_ITEMS || items >= MIN_GPU_CULL_ITEMS
}

/// Vertices or indices in the pages of large chunks.
fn page_elements(chunks: &[CullChunkInput<'_>]) -> usize {
    chunks
        .iter()
        .filter_map(|c| match c.vertex_buf {
            Some(VertexRange::Paged(paged)) => Some(&paged.slices),
            _ => None,
        })
        .flatten()
        .fold(0usize, |sum, slice| {
            sum.saturating_add(slice.elements.len())
        })
}

/// Whether drawing the faces left out of GPU culling after the others keeps submission order.
fn faces_keep_submission_order(chunks: &[CullChunkInput<'_>], cull_pages: bool) -> bool {
    chunks
        .iter()
        .filter_map(|c| {
            Some(face_in_gpu_cull(
                c.vertex_buf?,
                c.face_ranges.is_some(),
                cull_pages,
            ))
        })
        .is_sorted_by(|a, b| a >= b)
}

/// Pads sorted `items` so every ordered bucket starts and ends on a workgroup boundary, and stores
/// its first workgroup in the unused `edge_indirect_base`. Returns whether there are ordered items.
fn align_ordered_items(items: &mut Vec<ChunkCullItem>) -> Option<bool> {
    let ordered =
        |item: &ChunkCullItem| ((item.flags & FLAG_KEEP_ORDER) != 0).then_some(item.face_bucket);
    if !items.iter().any(|item| ordered(item).is_some()) {
        return Some(false);
    }
    // Padding has no faces and no edges, so no pass emits it.
    let align = |out: &mut Vec<ChunkCullItem>| {
        out.resize(out.len().next_multiple_of(64), ChunkCullItem::default());
    };
    let mut out: Vec<ChunkCullItem> = Vec::with_capacity(items.len().saturating_add(128));
    let mut current = None;
    let mut first_workgroup = 0u32;
    for mut item in items.drain(..) {
        let bucket = ordered(&item);
        if bucket != current {
            align(&mut out);
            first_workgroup = u32::try_from(out.len() / 64).ok()?;
            current = bucket;
        }
        if bucket.is_some() {
            item.edge_indirect_base = first_workgroup;
        }
        out.push(item);
    }
    *items = out;
    Some(true)
}

/// The workgroups from the first to the last of `items` that keep submission order.
fn ordered_workgroups(items: &[ChunkCullItem]) -> Option<std::ops::Range<u32>> {
    let ordered = |item: &ChunkCullItem| (item.flags & FLAG_KEEP_ORDER) != 0;
    let Some(first) = items.iter().position(ordered) else {
        return Some(0..0);
    };
    let last = items.iter().rposition(ordered)?;
    Some(u32::try_from(first / 64).ok()?..u32::try_from(last / 64 + 1).ok()?)
}

/// Orders the opaque buckets front to back. The pages of large chunks follow in submission order:
/// surfaces of different chunks can meet at exactly the same depth, where the last draw shows, and
/// chunks drawn on their own come in that place and order too.
fn sort_opaque_order(
    order: &mut Vec<usize>,
    scratch: &mut Vec<(f64, f64, usize)>,
    buckets: &[GpuCullBucket],
    cam_pos: Vec3,
) {
    scratch.clear();
    for &idx in order.iter() {
        let (near_d2, center_d2) = buckets
            .get(idx)
            .filter(|bk| !bk.page.is_single_chunk())
            .map_or((f64::INFINITY, f64::INFINITY), |bk| {
                bucket_distance_key(bk.world_bounds, cam_pos)
            });
        scratch.push((near_d2, center_d2, idx));
    }
    scratch.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    order.clear();
    order.extend(scratch.iter().map(|&(_, _, idx)| idx));
}

fn make_group0_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    transforms_buf: &wgpu::Buffer,
    items_buf: &wgpu::Buffer,
    bucket_counts_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iletki-3d gpu cull group0 binding"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: transforms_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: items_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: bucket_counts_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_buckets_fill_whole_workgroups() {
        let item = |bucket, first, flags| ChunkCullItem {
            face_bucket: bucket,
            face_first: first,
            flags: FLAG_HAS_FACES | flags,
            ..ChunkCullItem::default()
        };
        let mut plain: Vec<_> = (0..70).map(|k| item(0, k, 0)).collect();
        assert_eq!(align_ordered_items(&mut plain), Some(false));
        assert_eq!(plain.len(), 70);
        assert_eq!(ordered_workgroups(&plain), Some(0..0));

        let mut items = plain;
        items.extend((0..65).map(|k| item(1, k, FLAG_KEEP_ORDER)));
        items.extend((0..3).map(|k| item(2, k, FLAG_KEEP_ORDER)));
        items.push(item(3, 0, 0));
        assert_eq!(align_ordered_items(&mut items), Some(true));
        assert_eq!(items.iter().filter(|i| i.flags != 0).count(), 139);
        // 70 unordered items take 2 workgroups, the ordered buckets 2 and 1, the last item 1.
        assert_eq!(ordered_workgroups(&items), Some(2..5));
        for group in items.chunks(64) {
            let mut keys: Vec<_> = group
                .iter()
                .filter(|i| i.flags != 0)
                .map(|i| (i.flags & FLAG_KEEP_ORDER, i.face_bucket))
                .collect();
            keys.dedup();
            assert!(keys.len() == 1, "{keys:?}");
        }
        for (at, i) in items.iter().enumerate() {
            if (i.flags & FLAG_KEEP_ORDER) != 0 {
                let first = i.edge_indirect_base as usize * 64;
                assert_eq!(at - first, i.face_first as usize);
            }
        }
        // 5 words per bucket, then 65 workgroups, 2 groups of 64, the first revealed item and the
        // tie query's 2 words.
        assert_eq!(count_words(4, None), 20);
        assert_eq!(count_words(4, Some(64 * 65)), 20 + 65 + 2 + 1 + 2);
    }

    #[test]
    fn depth_cuts_handle_hostile_inputs_and_order_front_loaded_bands() {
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
        assert_eq!(
            compute_depth_cuts(bounds, Vec3::ZERO, Vec3::new(0.0, f64::INFINITY, 0.0)),
            [f32::MAX; 4]
        );
        // Camera looking away from the scene places all corners behind z = 0.
        assert_eq!(
            compute_depth_cuts(bounds, Vec3::new(0.0, -10.0, 0.0), -Vec3::Y),
            [f32::MAX; 4]
        );
        // Normal camera looking down +Y into [0, 100]: strictly increasing front-loaded cuts.
        let cuts = compute_depth_cuts(bounds, Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        assert!(cuts[0].is_finite() && cuts[1].is_finite() && cuts[2].is_finite());
        assert!(cuts[0] > 0.0 && cuts[0] < cuts[1] && cuts[1] < cuts[2] && cuts[2] < 100.0);
        assert_eq!(cuts[3], f32::MAX);
        // Camera inside scene bounds clamps z_near to 0 and keeps cuts positive and ordered.
        let inside = compute_depth_cuts(bounds, Vec3::new(0.0, 40.0, 0.0), Vec3::Y);
        assert!(inside[0] > 0.0 && inside[0] < inside[1] && inside[1] < inside[2]);
    }

    #[test]
    fn bucket_distance_key_orders_near_before_far_and_handles_hostile_bounds() {
        let cam = Vec3::ZERO;
        let inside = Bounds3::from_corners(Vec3::new(-5.0, -5.0, -5.0), Vec3::new(5.0, 5.0, 5.0));
        let inside_far_center =
            Bounds3::from_corners(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 20.0, 1.0));
        let near = Bounds3::from_corners(Vec3::new(-1.0, 4.0, -1.0), Vec3::new(1.0, 6.0, 1.0));
        let far = Bounds3::from_corners(Vec3::new(-1.0, 20.0, -1.0), Vec3::new(1.0, 25.0, 1.0));

        let k_in = bucket_distance_key(inside, cam);
        let k_in2 = bucket_distance_key(inside_far_center, cam);
        let k_near = bucket_distance_key(near, cam);
        let k_far = bucket_distance_key(far, cam);
        let k_empty = bucket_distance_key(Bounds3::EMPTY, cam);
        let k_nan = bucket_distance_key(near, Vec3::new(f64::NAN, 0.0, 0.0));

        assert_eq!(k_in.0, 0.0);
        assert_eq!(k_in2.0, 0.0);
        assert!(k_in.1 < k_in2.1);
        assert!(k_in2.0 < k_near.0);
        assert!(k_near.0 < k_far.0);
        assert_eq!(k_empty, (f64::INFINITY, f64::INFINITY));
        assert_eq!(k_nan, (f64::INFINITY, f64::INFINITY));
    }

    #[test]
    fn edge_scan_dispatch_and_layout_enforce_capacity_and_32bit_overflow_guards() {
        // Exact 2-level hierarchical scan ceiling: 65,536 WGs = 4,194,304 edged items.
        let max_items = MAX_EDGE_SCAN_WGS * 64;
        assert!(cull_dispatch_fits_limits(max_items, 64, max_items, 65_536));
        assert!(!cull_dispatch_fits_limits(
            max_items + 1,
            64,
            max_items + 1,
            u32::MAX
        ));
        // WebGPU minimum max_compute_workgroups_per_dimension == 65,535 caps below 65,536.
        assert!(!cull_dispatch_fits_limits(max_items, 64, max_items, 65_535));
        assert!(cull_dispatch_fits_limits(
            65_535 * 64,
            64,
            65_535 * 64,
            65_535
        ));
        // Zero edged items adds zero edge metadata words.
        let no_edge = compute_cull_out_layout(2048, 16, 0, 2048, 0, 0, 0);
        assert!(no_edge.is_some());
        if let Some(l) = no_edge {
            assert_eq!(l.edge_ranges_off, l.edge_meta_off);
            assert_eq!(l.total_bytes, u64::from(l.edge_meta_off) * 4);
        }
        // Full 4,194,304-item layout stays well within u32 word indexing (no 32-bit overflow).
        let at_cap = compute_cull_out_layout(max_items, 64, max_items, 0, max_items, 0, max_items);
        assert!(at_cap.is_some());
        // Hostile 32-bit overflow inputs return None instead of wrapping or panicking.
        assert!(compute_cull_out_layout(u32::MAX, 1, 0, 0, 0, 0, 0).is_none());
        assert!(compute_cull_out_layout(1024, 1, 0, u32::MAX, 0, 0, 1).is_none());
        assert!(compute_cull_out_layout(1024, 1, 0, u32::MAX / 4, 0, 0, 0).is_none());
        assert!(compute_cull_out_layout(1024, u32::MAX / 2, 1024, 0, 0, 0, 0).is_none());
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../tests/support/edge_scan.rs"]
mod edge_scan;
