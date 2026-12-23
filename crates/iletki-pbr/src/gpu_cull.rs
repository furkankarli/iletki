//! GPU-driven two-phase Reversed-Z Hi-Z culling and 3-cascade CSM orthographic culling for
//! [`crate::PbrScene3DLayer`], built on [`iletki_wgpu::cull`].

use crate::object_table::{PbrObjectGpu, PbrObjectTable};
use crate::page::{PbrBlockRef, PbrGeometryPage};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Camera, MAX_CLIP_PLANES, Vec2, Vec3};
use iletki_wgpu::cull::{
    CULL_COMMON_WGSL, CULL_HIZ_WGSL, DRAW_INDEXED_INDIRECT_STRIDE, Q32_SUB_WGSL,
    create_hiz_sample_bind_group, create_hiz_sample_layout, dispatch_grid_2d, pack_clip_planes,
    pack_frustum_planes, supports_indirect_count_cull,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

/// Minimum spatial cluster items before enabling compute GPU culling + `multi_draw_indexed_indirect_count`.
pub(crate) const MIN_GPU_CULL_ITEMS: usize = 512;

const WORKGROUP_SIZE: u32 = 64;

const ITEM_FLAG_TRUSTED: u32 = 1 << 0;
const ITEM_FLAG_CLOSED_SOLID: u32 = 1 << 1;
const ITEM_FLAG_MIRRORED: u32 = 1 << 2;

const CULL_FLAG_BACKFACE: u32 = 1 << 0;
const CULL_FLAG_PERSPECTIVE: u32 = 1 << 1;

const MAIN_COMMON_BINDINGS: &str = r#"
struct PbrCullUniforms {
    view_proj: mat4x4<f32>,
    frustum: array<vec4<f32>, 6>,
    clip_planes: array<vec4<f32>, 6>,
    cam_forward: vec4<f32>,
    cam_whole: vec3<i32>,
    frustum_count: u32,
    cam_frac: vec3<u32>,
    clip_plane_count: u32,
    item_count: u32,
    active_w: u32,
    active_h: u32,
    bucket_count: u32,
    cull_flags: u32,
    dispatch_x_threads: u32,
    out_indexed_off: u32,
    _pad1: u32,
};

@group(0) @binding(0)
var<uniform> u: PbrCullUniforms;

@group(0) @binding(1)
var<storage, read> objects: array<PbrObjectGpu>;

@group(0) @binding(2)
var<storage, read> items: array<PbrCullItem>;

@group(0) @binding(3)
var<storage, read_write> bucket_counts: array<atomic<u32>>;

@group(0) @binding(4)
var<storage, read_write> out_u32: array<u32>;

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

// Draws keep the order of `items`, the order of the draws without culling: at equal depth the last
// draw shows. After the draws of every bucket, `bucket_counts` holds for each group of 64 items
// (one workgroup) a two-word mask of the emitted items and the emitted items before the group, then
// the emitted items of every 64 groups, the first item that phase 2 adds (as `0xffffffff - i`, or
// 0) and the two words of the depth tie query.
fn group_count() -> u32 {
    return (u.item_count + 63u) >> 6u;
}

fn rank_word(group: u32) -> u32 {
    return u.bucket_count + group_count() * 2u + group;
}

fn block_word(block: u32) -> u32 {
    return u.bucket_count + group_count() * 3u + block;
}

fn first_revealed_word() -> u32 {
    return block_word((group_count() + 63u) >> 6u);
}

var<workgroup> wg_mask: array<atomic<u32>, 2>;

// Adds the items in `wg_mask` to the emitted items of the group of `idx`. Needs a barrier before.
fn emit_group(idx: u32, lane: u32) {
    if (idx >= u.item_count) {
        return;
    }
    let added = vec2<u32>(atomicLoad(&wg_mask[0]), atomicLoad(&wg_mask[1]));
    let group = idx >> 6u;
    let bucket = items[idx].bucket;
    // Items are sorted by bucket, so equal ends mean one bucket.
    let one_bucket = items[group << 6u].bucket
        == items[min((group << 6u) + 63u, u.item_count - 1u)].bucket;
    if (lane == 0u) {
        let w = u.bucket_count + group * 2u;
        let all = vec2<u32>(atomicLoad(&bucket_counts[w]), atomicLoad(&bucket_counts[w + 1u])) | added;
        atomicStore(&bucket_counts[w], all.x);
        atomicStore(&bucket_counts[w + 1u], all.y);
        atomicStore(&bucket_counts[rank_word(group)], countOneBits(all.x) + countOneBits(all.y));
        let n = countOneBits(added.x) + countOneBits(added.y);
        if (n > 0u) {
            atomicAdd(&bucket_counts[block_word(group >> 6u)], n);
            if (one_bucket) {
                atomicAdd(&bucket_counts[bucket], n);
            }
        }
    }
    if (!one_bucket && ((added[lane >> 5u] >> (lane & 31u)) & 1u) != 0u) {
        atomicAdd(&bucket_counts[bucket], 1u);
    }
}
"#;

const MAIN_PHASE1_SUFFIX: &str = r#"
fn test_visible_phase1(item: PbrCullItem, bmin: vec3<f32>, bmax: vec3<f32>, scale: vec3<f32>) -> bool {
    if (!cull_test_aabb_planes(
        bmin,
        bmax,
        u.frustum,
        u.frustum_count,
        u.clip_planes,
        u.clip_plane_count,
    )) {
        return false;
    }
    let uniform_pos_scale = scale.x > 0.0
        && abs(scale.x - scale.y) <= abs(scale.x) * 1e-4
        && abs(scale.y - scale.z) <= abs(scale.x) * 1e-4;
    if ((u.cull_flags & CULL_FLAG_BACKFACE) != 0u
        && u.clip_plane_count == 0u
        && (item.flags & ITEM_FLAG_CLOSED_SOLID) != 0u
        && (item.flags & ITEM_FLAG_MIRRORED) == 0u
        && uniform_pos_scale
        && cull_test_normal_cone_backfacing(
            bmin,
            bmax,
            item.cone_axis,
            item.cone_cutoff,
            item.cone_radius_cos,
            scale.x,
            u.cam_forward.xyz,
            (u.cull_flags & CULL_FLAG_PERSPECTIVE) != 0u,
        ))
    {
        return false;
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cull_pbr_p1_count(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    if (idx < u.item_count) {
        let item = items[idx];
        let obj = objects[item.object_index];
        var visible = (obj.flags & 1u) != 0u;
        if (visible) {
            let bounds = item_world_rel_bounds(item, obj, u.cam_whole, u.cam_frac);
            let trusted =
                (item.flags & ITEM_FLAG_TRUSTED) != 0u && cull_bounds_finite(bounds[0], bounds[1]);
            visible = !trusted || test_visible_phase1(item, bounds[0], bounds[1], obj.scale);
        }
        if (!visible) {
            // An item that comes into view draws in phase 1 with the others, in its place.
            out_u32[idx] = CULL_VIS_PREV;
        } else if ((out_u32[idx] & CULL_VIS_PREV) != 0u) {
            out_u32[idx] = CULL_VIS_PREV | CULL_VIS_DRAWN_P1 | CULL_VIS_PASSED_FS;
            atomicOr(&wg_mask[lid.x >> 5u], 1u << (lid.x & 31u));
        } else {
            out_u32[idx] = CULL_VIS_PASSED_FS;
        }
    }
    workgroupBarrier();
    emit_group(idx, lid.x);
}

var<workgroup> wg_counts: array<u32, 64>;
var<workgroup> wg_base: u32;

// Turns the emitted items of every group into the emitted items before it.
@compute @workgroup_size(64, 1, 1)
fn cull_pbr_rank(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let group = gid.x;
    let in_range = group < group_count();
    var n = 0u;
    if (in_range) {
        n = atomicLoad(&bucket_counts[rank_word(group)]);
    }
    wg_counts[lid.x] = n;
    if (lid.x == 0u) {
        var base = 0u;
        for (var b = 0u; b < (group >> 6u); b++) {
            base += atomicLoad(&bucket_counts[block_word(b)]);
        }
        wg_base = base;
    }
    workgroupBarrier();
    if (in_range) {
        var sum = wg_base;
        for (var i = 0u; i < lid.x; i++) {
            sum += wg_counts[i];
        }
        atomicStore(&bucket_counts[rank_word(group)], sum);
    }
}

fn emitted_mask(idx: u32) -> vec2<u32> {
    let w = u.bucket_count + (idx >> 6u) * 2u;
    return vec2<u32>(atomicLoad(&bucket_counts[w]), atomicLoad(&bucket_counts[w + 1u]));
}

// Emitted items before `idx`.
fn emitted_before(idx: u32, mask: vec2<u32>) -> u32 {
    let bit = idx & 63u;
    let part = (1u << (bit & 31u)) - 1u;
    let below = select(vec2<u32>(mask.x & part, 0u), vec2<u32>(mask.x, mask.y & part), bit >= 32u);
    return atomicLoad(&bucket_counts[rank_word(idx >> 6u)]) + countOneBits(below.x)
        + countOneBits(below.y);
}

@compute @workgroup_size(64, 1, 1)
fn cull_pbr_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    if (idx >= u.item_count) {
        return;
    }
    let mask = emitted_mask(idx);
    if (((mask[(idx >> 5u) & 1u] >> (idx & 31u)) & 1u) == 0u) {
        return;
    }
    // `indirect_base` is also the first item of the bucket.
    let item = items[idx];
    let start = item.indirect_base;
    let dst = start + emitted_before(idx, mask) - emitted_before(start, emitted_mask(start));
    write_indexed_arg(dst, item.index_count, 1u, item.first_index, item.base_vertex, 0u);
}

// Draws the visible phase-1 items after the first one that phase 2 adds again, in order, when the
// tie query found equal depth.
@compute @workgroup_size(64, 1, 1)
fn cull_pbr_p2_redraw(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    if (idx < u.item_count) {
        let w = first_revealed_word();
        let revealed = atomicLoad(&bucket_counts[w]);
        let ties = (atomicLoad(&bucket_counts[w + 1u]) | atomicLoad(&bucket_counts[w + 2u])) != 0u;
        let drawn = CULL_VIS_PREV | CULL_VIS_DRAWN_P1;
        if (ties && revealed != 0u && idx > 0xffffffffu - revealed
            && (out_u32[idx] & drawn) == drawn) {
            atomicOr(&wg_mask[lid.x >> 5u], 1u << (lid.x & 31u));
        }
    }
    workgroupBarrier();
    emit_group(idx, lid.x);
}
"#;

const MAIN_PHASE2_SUFFIX: &str = r#"
@group(1) @binding(0)
var hiz_tex: texture_2d<f32>;

@compute @workgroup_size(64, 1, 1)
fn cull_pbr_p2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * u.dispatch_x_threads + gid.x;
    if (idx < u.item_count) {
        let state = out_u32[idx];
        if ((state & CULL_VIS_PASSED_FS) != 0u) {
            let item = items[idx];
            let obj = objects[item.object_index];
            var vis = true;
            if ((item.flags & ITEM_FLAG_TRUSTED) != 0u) {
                let bounds = item_world_rel_bounds(item, obj, u.cam_whole, u.cam_frac);
                let bmin = bounds[0];
                let bmax = bounds[1];
                if (cull_bounds_finite(bmin, bmax)) {
                    vis = cull_test_hiz_aabb(
                        hiz_tex,
                        u.view_proj,
                        bmin,
                        bmax,
                        u.active_w,
                        u.active_h,
                    );
                }
            }
            out_u32[idx] = select(0u, CULL_VIS_PREV, vis) | (state & CULL_VIS_DRAWN_P1);
            if (vis && (state & CULL_VIS_DRAWN_P1) == 0u) {
                atomicOr(&wg_mask[lid.x >> 5u], 1u << (lid.x & 31u));
                atomicMax(&bucket_counts[first_revealed_word()], 0xffffffffu - idx);
            }
        }
    }
    workgroupBarrier();
    emit_group(idx, lid.x);
}
"#;

const CSM_CULL_SUFFIX: &str = r#"
struct PbrCsmCullUniforms {
    light_vp_0: mat4x4<f32>,
    light_vp_1: mat4x4<f32>,
    light_vp_2: mat4x4<f32>,
    cull_xy_0: vec4<f32>,
    cull_xy_1: vec4<f32>,
    cull_xy_2: vec4<f32>,
    cull_zmax: vec4<f32>,
    cam_whole: vec3<i32>,
    item_count: u32,
    cam_frac: vec3<u32>,
    shadow_bucket_count: u32,
    total_shadow_draws: u32,
    dispatch_x_threads: u32,
    active_mask: u32,
    use_first_instance: u32,
};

@group(0) @binding(0)
var<uniform> cu: PbrCsmCullUniforms;

@group(0) @binding(1)
var<storage, read> objects: array<PbrObjectGpu>;

@group(0) @binding(2)
var<storage, read> items: array<PbrCullItem>;

@group(0) @binding(3)
var<storage, read_write> shadow_args: array<DrawIndexedArgs>;

@group(0) @binding(4)
var<storage, read_write> shadow_counts: array<atomic<u32>>;

fn test_csm_aabb(
    m: mat4x4<f32>,
    cull_xy: vec4<f32>,
    cull_zmax: f32,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> bool {
    let center = (bmin + bmax) * 0.5;
    let ext = abs(bmax - bmin) * 0.5;
    let lc = (m * vec4<f32>(center, 1.0)).xyz;
    let le = abs(m[0].xyz) * ext.x + abs(m[1].xyz) * ext.y + abs(m[2].xyz) * ext.z;
    let eps = le * 1e-4 + vec3<f32>(1e-4);
    return (lc.x + le.x + eps.x) >= cull_xy.x
        && (lc.x - le.x - eps.x) <= cull_xy.y
        && (lc.y + le.y + eps.y) >= cull_xy.z
        && (lc.y - le.y - eps.y) <= cull_xy.w
        && (lc.z + le.z + eps.z) >= 0.0
        && (lc.z - le.z - eps.z) <= cull_zmax;
}

var<workgroup> wg_sb: atomic<u32>;
var<workgroup> wg_sb_uniform: atomic<u32>;
var<workgroup> wg_csm_counts: array<atomic<u32>, 3>;
var<workgroup> wg_csm_bases: array<u32, 3>;
var<workgroup> wg_merge_bits: array<atomic<u32>, 6>;
var<workgroup> wg_sb_arr: array<u32, 64>;
var<workgroup> wg_first: array<u32, 64>;
var<workgroup> wg_end: array<u32, 64>;
var<workgroup> wg_base_v: array<i32, 64>;
var<workgroup> wg_obj: array<u32, 64>;
var<workgroup> wg_vis: array<u32, 64>;

fn find_run_end(h: u32, merge_lo: u32, merge_hi: u32) -> u32 {
    let not_lo = ~merge_lo;
    let not_hi = ~merge_hi;
    if (h < 31u) {
        let m_lo = not_lo & (0xffffffffu << (h + 1u));
        if (m_lo != 0u) {
            return countTrailingZeros(m_lo) - 1u;
        }
        if (not_hi != 0u) {
            return 32u + countTrailingZeros(not_hi) - 1u;
        }
        return 63u;
    }
    if (h == 31u) {
        if (not_hi != 0u) {
            return 32u + countTrailingZeros(not_hi) - 1u;
        }
        return 63u;
    }
    if (h < 63u) {
        let m_hi = not_hi & (0xffffffffu << (h - 31u));
        if (m_hi != 0u) {
            return 32u + countTrailingZeros(m_hi) - 1u;
        }
        return 63u;
    }
    return 63u;
}

@compute @workgroup_size(64, 1, 1)
fn cull_pbr_csm(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * cu.dispatch_x_threads + gid.x;
    let tid = lid.x;
    var vis_mask: u32 = 0u;
    var my_sb: u32 = 0xffffffffu;
    var my_first: u32 = 0u;
    var my_end: u32 = 0u;
    var my_base_v: i32 = 0;
    var my_obj: u32 = 0xffffffffu;
    var my_indirect_base: u32 = 0u;
    if (idx < cu.item_count) {
        let item = items[idx];
        let obj = objects[item.object_index];
        my_sb = item.shadow_bucket;
        my_first = item.first_index;
        my_end = item.first_index + item.index_count;
        my_base_v = item.base_vertex;
        my_obj = item.object_index;
        my_indirect_base = item.shadow_indirect_base;
        if ((obj.flags & 1u) != 0u) {
            let bounds = item_world_rel_bounds(item, obj, cu.cam_whole, cu.cam_frac);
            let bmin = bounds[0];
            let bmax = bounds[1];
            if ((item.flags & ITEM_FLAG_TRUSTED) == 0u || !cull_bounds_finite(bmin, bmax)) {
                vis_mask = cu.active_mask;
            } else {
                if ((cu.active_mask & 1u) != 0u
                    && test_csm_aabb(cu.light_vp_0, cu.cull_xy_0, cu.cull_zmax.x, bmin, bmax))
                {
                    vis_mask = vis_mask | 1u;
                }
                if ((cu.active_mask & 2u) != 0u
                    && test_csm_aabb(cu.light_vp_1, cu.cull_xy_1, cu.cull_zmax.y, bmin, bmax))
                {
                    vis_mask = vis_mask | 2u;
                }
                if ((cu.active_mask & 4u) != 0u
                    && test_csm_aabb(cu.light_vp_2, cu.cull_xy_2, cu.cull_zmax.z, bmin, bmax))
                {
                    vis_mask = vis_mask | 4u;
                }
            }
        }
    }

    wg_sb_arr[tid] = my_sb;
    wg_first[tid] = my_first;
    wg_end[tid] = my_end;
    wg_base_v[tid] = my_base_v;
    wg_obj[tid] = my_obj;
    wg_vis[tid] = vis_mask;
    if (tid == 0u) {
        atomicStore(&wg_sb, 0xffffffffu);
        atomicStore(&wg_sb_uniform, 1u);
    }
    if (tid < 3u) {
        atomicStore(&wg_csm_counts[tid], 0u);
    }
    if (tid < 6u) {
        atomicStore(&wg_merge_bits[tid], 0u);
    }
    workgroupBarrier();

    var merge_mask: u32 = 0u;
    if (tid > 0u && vis_mask != 0u) {
        let p = tid - 1u;
        if (wg_sb_arr[p] == my_sb
            && wg_base_v[p] == my_base_v
            && wg_obj[p] == my_obj
            && wg_end[p] == my_first)
        {
            merge_mask = vis_mask & wg_vis[p];
        }
    }
    let head_mask = vis_mask & (~merge_mask);
    let word_off = tid >> 5u;
    let bit_val = 1u << (tid & 31u);
    if ((merge_mask & 1u) != 0u) {
        atomicOr(&wg_merge_bits[word_off], bit_val);
    }
    if ((merge_mask & 2u) != 0u) {
        atomicOr(&wg_merge_bits[2u + word_off], bit_val);
    }
    if ((merge_mask & 4u) != 0u) {
        atomicOr(&wg_merge_bits[4u + word_off], bit_val);
    }
    if (head_mask != 0u) {
        atomicMin(&wg_sb, my_sb);
    }
    workgroupBarrier();

    let shared_sb = atomicLoad(&wg_sb);
    if (head_mask != 0u && my_sb != shared_sb) {
        atomicStore(&wg_sb_uniform, 0u);
    }
    workgroupBarrier();

    let is_uniform = atomicLoad(&wg_sb_uniform) != 0u && shared_sb != 0xffffffffu;
    var l0: u32 = 0u;
    var l1: u32 = 0u;
    var l2: u32 = 0u;
    if (is_uniform) {
        if ((head_mask & 1u) != 0u) {
            l0 = atomicAdd(&wg_csm_counts[0u], 1u);
        }
        if ((head_mask & 2u) != 0u) {
            l1 = atomicAdd(&wg_csm_counts[1u], 1u);
        }
        if ((head_mask & 4u) != 0u) {
            l2 = atomicAdd(&wg_csm_counts[2u], 1u);
        }
    }
    workgroupBarrier();

    if (is_uniform && tid < 3u) {
        let c = atomicLoad(&wg_csm_counts[tid]);
        if (c > 0u) {
            wg_csm_bases[tid] =
                atomicAdd(&shadow_counts[tid * cu.shadow_bucket_count + shared_sb], c);
        } else {
            wg_csm_bases[tid] = 0u;
        }
    }
    workgroupBarrier();

    if (head_mask != 0u) {
        let first_inst = select(0u, my_obj, cu.use_first_instance != 0u);
        if ((head_mask & 1u) != 0u) {
            let end_tid = find_run_end(
                tid,
                atomicLoad(&wg_merge_bits[0u]),
                atomicLoad(&wg_merge_bits[1u]),
            );
            let run_count = wg_end[end_tid] - my_first;
            var slot = wg_csm_bases[0u] + l0;
            if (!is_uniform) {
                slot = atomicAdd(&shadow_counts[my_sb], 1u);
            }
            shadow_args[my_indirect_base + slot] =
                DrawIndexedArgs(run_count, 1u, my_first, my_base_v, first_inst);
        }
        if ((head_mask & 2u) != 0u) {
            let end_tid = find_run_end(
                tid,
                atomicLoad(&wg_merge_bits[2u]),
                atomicLoad(&wg_merge_bits[3u]),
            );
            let run_count = wg_end[end_tid] - my_first;
            var slot = wg_csm_bases[1u] + l1;
            if (!is_uniform) {
                slot = atomicAdd(&shadow_counts[cu.shadow_bucket_count + my_sb], 1u);
            }
            shadow_args[cu.total_shadow_draws + my_indirect_base + slot] =
                DrawIndexedArgs(run_count, 1u, my_first, my_base_v, first_inst);
        }
        if ((head_mask & 4u) != 0u) {
            let end_tid = find_run_end(
                tid,
                atomicLoad(&wg_merge_bits[4u]),
                atomicLoad(&wg_merge_bits[5u]),
            );
            let run_count = wg_end[end_tid] - my_first;
            var slot = wg_csm_bases[2u] + l2;
            if (!is_uniform) {
                slot = atomicAdd(&shadow_counts[2u * cu.shadow_bucket_count + my_sb], 1u);
            }
            shadow_args[2u * cu.total_shadow_draws + my_indirect_base + slot] =
                DrawIndexedArgs(run_count, 1u, my_first, my_base_v, first_inst);
        }
    }
}
"#;

/// Hardware cull mode selected for a PBR bucket when `backface_culling && clip_planes.is_empty()`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PbrCullFace {
    None,
    Back,
    Front,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PbrCullUniforms {
    view_proj: [[f32; 4]; 4],
    frustum: [[f32; 4]; 6],
    clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
    cam_forward: [f32; 4],
    cam_whole: [i32; 3],
    frustum_count: u32,
    cam_frac: [u32; 3],
    clip_plane_count: u32,
    item_count: u32,
    active_w: u32,
    active_h: u32,
    bucket_count: u32,
    cull_flags: u32,
    dispatch_x_threads: u32,
    out_indexed_off: u32,
    _pad1: u32,
}

impl PbrCullUniforms {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        camera: &Camera,
        logical_size: Vec2,
        dpi_scale: f32,
        active_px: [u32; 2],
        anchor: Vec3,
        backface_culling: bool,
        scene: &PbrCullScene,
        max_wg_x: u32,
    ) -> Self {
        let cam_data = camera.to_uniform_data(logical_size, dpi_scale);
        let cam_pos = camera.position_3d();
        let origin = iletki_wgpu::cull::ViewCameraOrigin::from_vec3(cam_pos - anchor);
        let fwd = camera.forward_3d();
        let cam_forward = if fwd.is_finite() {
            [fwd.x as f32, fwd.y as f32, fwd.z as f32, 0.0]
        } else {
            [0.0, 0.0, -1.0, 0.0]
        };
        let (frustum, frustum_count) = pack_frustum_planes(camera, logical_size);
        let (clip_planes, clip_plane_count) = pack_clip_planes(camera);
        let mut cull_flags = 0u32;
        if backface_culling && camera.clip_planes().is_empty() {
            cull_flags |= CULL_FLAG_BACKFACE;
        }
        if (cam_data.flags & 1) != 0 {
            cull_flags |= CULL_FLAG_PERSPECTIVE;
        }
        let (_, _, dispatch_x_threads) =
            dispatch_grid_2d(scene.item_count, WORKGROUP_SIZE, max_wg_x);
        let out_indexed_off = scene.out_indexed_off().unwrap_or(4);
        Self {
            view_proj: cam_data.view_proj_rel,
            frustum,
            clip_planes,
            cam_forward,
            cam_whole: origin.cam_whole,
            frustum_count,
            cam_frac: origin.cam_frac,
            clip_plane_count,
            item_count: scene.item_count,
            active_w: active_px[0].max(1),
            active_h: active_px[1].max(1),
            bucket_count: scene.bucket_count,
            cull_flags,
            dispatch_x_threads,
            out_indexed_off,
            _pad1: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PbrCsmCullUniforms {
    light_vp_0: [[f32; 4]; 4],
    light_vp_1: [[f32; 4]; 4],
    light_vp_2: [[f32; 4]; 4],
    cull_xy_0: [f32; 4],
    cull_xy_1: [f32; 4],
    cull_xy_2: [f32; 4],
    cull_zmax: [f32; 4],
    cam_whole: [i32; 3],
    item_count: u32,
    cam_frac: [u32; 3],
    shadow_bucket_count: u32,
    total_shadow_draws: u32,
    dispatch_x_threads: u32,
    active_mask: u32,
    use_first_instance: u32,
}

impl PbrCsmCullUniforms {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        light_vp: &[[[f32; 4]; 4]; 3],
        cull_xy: &[[f32; 4]; 3],
        cull_zmax: &[f32; 3],
        active_mask: u8,
        use_first_instance: bool,
        cam_pos: Vec3,
        anchor: Vec3,
        scene: &PbrCullScene,
        max_wg_x: u32,
    ) -> Self {
        let origin = iletki_wgpu::cull::ViewCameraOrigin::from_vec3(cam_pos - anchor);
        let (_, _, dispatch_x_threads) =
            dispatch_grid_2d(scene.item_count, WORKGROUP_SIZE, max_wg_x);
        Self {
            light_vp_0: light_vp[0],
            light_vp_1: light_vp[1],
            light_vp_2: light_vp[2],
            cull_xy_0: cull_xy[0],
            cull_xy_1: cull_xy[1],
            cull_xy_2: cull_xy[2],
            cull_zmax: [cull_zmax[0], cull_zmax[1], cull_zmax[2], 1.0],
            cam_whole: origin.cam_whole,
            item_count: scene.item_count,
            cam_frac: origin.cam_frac,
            shadow_bucket_count: scene.shadow_bucket_count,
            total_shadow_draws: scene.total_shadow_draws,
            dispatch_x_threads,
            active_mask: u32::from(active_mask & 0b111),
            use_first_instance: u32::from(use_first_instance),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PbrCullItem {
    local_min: [f32; 3],
    object_index: u32,
    local_max: [f32; 3],
    flags: u32,
    bucket: u32,
    first_index: u32,
    index_count: u32,
    indirect_base: u32,
    cone_axis: [f32; 3],
    cone_cutoff: f32,
    cone_radius_cos: f32,
    base_vertex: i32,
    shadow_bucket: u32,
    shadow_indirect_base: u32,
}

/// Main-pass draw bucket grouping clusters sharing `(page, material_index, flat, cull_face)`.
pub(crate) struct PbrCullBucket {
    pub(crate) page: Arc<PbrGeometryPage>,
    pub(crate) material_index: usize,
    pub(crate) flat: bool,
    pub(crate) cull_face: PbrCullFace,
    pub(crate) indirect_base: u32,
    pub(crate) max_draws: u32,
}

impl PbrCullBucket {
    fn order_key(&self) -> (u64, usize, bool, u8) {
        (
            self.page.id(),
            self.material_index,
            self.flat,
            self.cull_face as u8,
        )
    }
}

/// Shadow-pass draw bucket grouping all clusters on one [`PbrGeometryPage`] regardless of material.
pub(crate) struct PbrShadowBucket {
    pub(crate) page: Arc<PbrGeometryPage>,
    pub(crate) indirect_base: u32,
    pub(crate) max_draws: u32,
}

/// Returns whether `device` supports PBR two-phase Hi-Z and GPU CSM indirect-count culling.
///
/// Both main and CSM compute passes use four storage buffers per shader stage, fitting
/// `wgpu::Limits::downlevel_defaults()`.
pub(crate) fn supports(device: &wgpu::Device) -> bool {
    supports_indirect_count_cull(device, 4)
}

/// Shared compute pipelines for PBR two-phase Hi-Z and 3-cascade CSM culling.
pub(crate) struct PbrCullPipelines {
    main_group0_layout: wgpu::BindGroupLayout,
    hiz_layout: wgpu::BindGroupLayout,
    csm_group0_layout: wgpu::BindGroupLayout,
    p1_count: wgpu::ComputePipeline,
    rank: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    p2_redraw: wgpu::ComputePipeline,
    p2_hiz: wgpu::ComputePipeline,
    csm_cull: wgpu::ComputePipeline,
    pub(crate) max_wg_x: u32,
}

impl PbrCullPipelines {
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
        let main_group0_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-pbr gpu cull group0 layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(size_of::<PbrCullUniforms>() as u64),
                        },
                        count: None,
                    },
                    storage_entry(1, true, size_of::<PbrObjectGpu>() as u64),
                    storage_entry(2, true, size_of::<PbrCullItem>() as u64),
                    storage_entry(3, false, 4),
                    storage_entry(4, false, 4),
                ],
            });
        let hiz_layout = create_hiz_sample_layout(device, "iletki-pbr gpu cull hiz layout");
        let csm_group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr csm cull group0 layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<PbrCsmCullUniforms>() as u64),
                    },
                    count: None,
                },
                storage_entry(1, true, size_of::<PbrObjectGpu>() as u64),
                storage_entry(2, true, size_of::<PbrCullItem>() as u64),
                storage_entry(3, false, DRAW_INDEXED_INDIRECT_STRIDE),
                storage_entry(4, false, 4),
            ],
        });

        let common = include_str!("shaders/pbr_cull.wgsl");
        let p1_src = format!(
            "{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{common}\n{MAIN_COMMON_BINDINGS}\n{MAIN_PHASE1_SUFFIX}"
        );
        let p2_src = format!(
            "{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{CULL_HIZ_WGSL}\n{common}\n{MAIN_COMMON_BINDINGS}\n{MAIN_PHASE2_SUFFIX}"
        );
        let csm_src = format!("{Q32_SUB_WGSL}\n{CULL_COMMON_WGSL}\n{common}\n{CSM_CULL_SUFFIX}");

        let p1_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-pbr gpu cull phase1"),
            source: wgpu::ShaderSource::Wgsl(p1_src.into()),
        });
        let p2_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-pbr gpu cull phase2"),
            source: wgpu::ShaderSource::Wgsl(p2_src.into()),
        });
        let csm_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iletki-pbr csm cull shader"),
            source: wgpu::ShaderSource::Wgsl(csm_src.into()),
        });

        let p1_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr gpu cull p1 layout"),
            bind_group_layouts: &[Some(&main_group0_layout)],
            immediate_size: 0,
        });
        let p2_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr gpu cull p2 layout"),
            bind_group_layouts: &[Some(&main_group0_layout), Some(&hiz_layout)],
            immediate_size: 0,
        });
        let csm_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr csm cull layout"),
            bind_group_layouts: &[Some(&csm_group0_layout)],
            immediate_size: 0,
        });

        let make = |label, layout: &wgpu::PipelineLayout, module, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache,
            })
        };

        Self {
            main_group0_layout,
            hiz_layout,
            csm_group0_layout,
            p1_count: make(
                "iletki-pbr cull p1 count",
                &p1_layout,
                &p1_mod,
                "cull_pbr_p1_count",
            ),
            rank: make("iletki-pbr cull rank", &p1_layout, &p1_mod, "cull_pbr_rank"),
            scatter: make(
                "iletki-pbr cull scatter",
                &p1_layout,
                &p1_mod,
                "cull_pbr_scatter",
            ),
            p2_redraw: make(
                "iletki-pbr cull p2 redraw",
                &p1_layout,
                &p1_mod,
                "cull_pbr_p2_redraw",
            ),
            p2_hiz: make("iletki-pbr cull p2 hiz", &p2_layout, &p2_mod, "cull_pbr_p2"),
            csm_cull: make("iletki-pbr cull csm", &csm_layout, &csm_mod, "cull_pbr_csm"),
            max_wg_x: device
                .limits()
                .max_compute_workgroups_per_dimension
                .clamp(1, 65_535),
        }
    }
}

/// Input descriptor for building [`PbrCullScene`].
pub(crate) struct PbrCullMeshInput<'a> {
    pub(crate) mesh_index: usize,
    pub(crate) origin: Vec3,
    pub(crate) scale: [f32; 3],
    pub(crate) material_index: usize,
    pub(crate) closed_solid: bool,
    pub(crate) blocks: &'a [PbrBlockRef],
}

/// Scene-wide GPU culling table shared across viewports (rebuilt only on geometry/material changes).
pub(crate) struct PbrCullScene {
    pub(crate) generation: u64,
    pub(crate) buckets: Vec<PbrCullBucket>,
    pub(crate) shadow_buckets: Vec<PbrShadowBucket>,
    pub(crate) bucket_count: u32,
    pub(crate) shadow_bucket_count: u32,
    pub(crate) item_count: u32,
    pub(crate) total_draws: u32,
    pub(crate) total_shadow_draws: u32,
    items_buf: wgpu::Buffer,
}

impl PbrCullScene {
    pub(crate) fn build<'a>(
        device: &wgpu::Device,
        generation: u64,
        meshes: impl Iterator<Item = PbrCullMeshInput<'a>>,
    ) -> Option<Self> {
        let mut buckets: Vec<PbrCullBucket> = Vec::new();
        let mut bucket_map: HashMap<(u64, usize, bool, PbrCullFace), u32> = HashMap::new();
        let mut shadow_buckets: Vec<PbrShadowBucket> = Vec::new();
        let mut shadow_map: HashMap<u64, u32> = HashMap::new();
        let mut items: Vec<PbrCullItem> = Vec::new();

        for input in meshes {
            let det = input.scale[0] * input.scale[1] * input.scale[2];
            let mirrored = det < 0.0;
            let cull_face = if input.closed_solid {
                if mirrored {
                    PbrCullFace::Front
                } else {
                    PbrCullFace::Back
                }
            } else {
                PbrCullFace::None
            };
            let base_flags = (if input.closed_solid {
                ITEM_FLAG_CLOSED_SOLID
            } else {
                0
            }) | (if mirrored { ITEM_FLAG_MIRRORED } else { 0 });

            for block in input.blocks {
                let valid_clusters = block.clusters.iter().filter(|c| c.count > 0).count() as u32;
                if valid_clusters == 0 {
                    continue;
                }
                let page_ptr = block.page.id();
                let flat = block.page.is_flat();
                let bkey = (page_ptr, input.material_index, flat, cull_face);
                let bucket_id = if let Some(&id) = bucket_map.get(&bkey) {
                    if let Some(bk) = buckets.get_mut(id as usize) {
                        bk.max_draws = bk.max_draws.saturating_add(valid_clusters);
                    }
                    id
                } else {
                    let id = buckets.len() as u32;
                    buckets.push(PbrCullBucket {
                        page: Arc::clone(&block.page),
                        material_index: input.material_index,
                        flat,
                        cull_face,
                        indirect_base: 0,
                        max_draws: valid_clusters,
                    });
                    bucket_map.insert(bkey, id);
                    id
                };

                let sb_id = if let Some(&id) = shadow_map.get(&page_ptr) {
                    if let Some(sb) = shadow_buckets.get_mut(id as usize) {
                        sb.max_draws = sb.max_draws.saturating_add(valid_clusters);
                    }
                    id
                } else {
                    let id = shadow_buckets.len() as u32;
                    shadow_buckets.push(PbrShadowBucket {
                        page: Arc::clone(&block.page),
                        indirect_base: 0,
                        max_draws: valid_clusters,
                    });
                    shadow_map.insert(page_ptr, id);
                    id
                };

                items.reserve(valid_clusters as usize);
                for c in block.clusters.iter() {
                    if c.count == 0 {
                        continue;
                    }
                    let trusted = !c.bounds.is_empty() && input.origin.is_finite();
                    let flags = base_flags | if trusted { ITEM_FLAG_TRUSTED } else { 0 };
                    items.push(PbrCullItem {
                        local_min: c.bounds.min.to_f32(),
                        object_index: input.mesh_index as u32,
                        local_max: c.bounds.max.to_f32(),
                        flags,
                        bucket: bucket_id,
                        first_index: block.first_index.saturating_add(c.start),
                        index_count: c.count,
                        indirect_base: 0,
                        cone_axis: c.cone_axis,
                        cone_cutoff: c.cone_cutoff,
                        cone_radius_cos: c.cone_radius_cos,
                        base_vertex: block.base_vertex,
                        shadow_bucket: sb_id,
                        shadow_indirect_base: 0,
                    });
                }
            }
        }

        if items.len() < MIN_GPU_CULL_ITEMS {
            return None;
        }

        // The order in which the opaque draws of a scene without GPU culling are sorted: at equal
        // depth the last draw shows, so both must agree.
        let mut order: Vec<usize> = (0..buckets.len()).collect();
        order.sort_by_key(|&i| buckets.get(i).map(PbrCullBucket::order_key));
        let mut rank = vec![0u32; buckets.len()];
        for (new, &old) in order.iter().enumerate() {
            if let Some(r) = rank.get_mut(old) {
                *r = new as u32;
            }
        }
        buckets.sort_by_key(PbrCullBucket::order_key);
        for item in &mut items {
            item.bucket = rank.get(item.bucket as usize).copied()?;
        }
        items.sort_by_key(|i| (i.bucket, i.base_vertex, i.first_index));

        let mut total_draws = 0u32;
        for bk in &mut buckets {
            bk.indirect_base = total_draws;
            total_draws = total_draws.saturating_add(bk.max_draws);
        }
        let mut total_shadow_draws = 0u32;
        for sb in &mut shadow_buckets {
            sb.indirect_base = total_shadow_draws;
            total_shadow_draws = total_shadow_draws.saturating_add(sb.max_draws);
        }
        for item in &mut items {
            if let Some(bk) = buckets.get(item.bucket as usize) {
                item.indirect_base = bk.indirect_base;
            }
            if let Some(sb) = shadow_buckets.get(item.shadow_bucket as usize) {
                item.shadow_indirect_base = sb.indirect_base;
            }
        }

        let bucket_count = u32::try_from(buckets.len()).ok()?;
        let shadow_bucket_count = u32::try_from(shadow_buckets.len()).ok()?;
        let item_count = u32::try_from(items.len()).ok()?;
        let items_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iletki-pbr gpu cull items"),
            contents: bytemuck::cast_slice(&items),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Some(Self {
            generation,
            buckets,
            shadow_buckets,
            bucket_count,
            shadow_bucket_count,
            item_count,
            total_draws,
            total_shadow_draws,
            items_buf,
        })
    }

    fn out_indexed_off(&self) -> Option<u32> {
        self.item_count.max(1).checked_add(3).map(|v| v & !3)
    }

    fn out_layout(&self) -> Option<(u32, u64)> {
        let indexed_off = self.out_indexed_off()?;
        let args_words = self.total_draws.max(1).checked_mul(5)?;
        let total_words = indexed_off.checked_add(args_words)?;
        let total_bytes = u64::from(total_words).checked_mul(4)?;
        Some((indexed_off, total_bytes))
    }
}

/// Per-viewport persistent GPU culling buffers for PBR main pass and 3-cascade CSM pass.
pub(crate) struct PbrCullView {
    scene_generation: u64,
    objects_generation: u64,
    uniform_buf: wgpu::Buffer,
    uniforms: PbrCullUniforms,
    /// Packed `u32` buffer holding `vis_state | indexed_args`.
    pub(crate) out_buf: wgpu::Buffer,
    pub(crate) out_indexed_off: u32,
    pub(crate) bucket_counts_buf: wgpu::Buffer,
    main_bg: wgpu::BindGroup,
    cached_hiz: Option<(u64, wgpu::BindGroup)>,
    // Lazy 3-cascade CSM GPU cull state (allocated only when shadows are enabled).
    csm_uniform_buf: Option<wgpu::Buffer>,
    pub(crate) shadow_args_buf: Option<wgpu::Buffer>,
    pub(crate) shadow_counts_buf: Option<wgpu::Buffer>,
    csm_bg: Option<wgpu::BindGroup>,
    ties: TieQuery,
}

impl PbrCullView {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_and_update<'a>(
        slot: &'a mut Option<Self>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
        objects: &PbrObjectTable,
        uniforms: &PbrCullUniforms,
    ) -> Option<&'a mut Self> {
        let obj_buf = objects.buffer()?;
        let rebuild = slot
            .as_ref()
            .is_none_or(|v| v.scene_generation != scene.generation);
        if rebuild {
            let (out_indexed_off, out_bytes) = scene.out_layout()?;
            let limits = device.limits();
            let max_ssbo = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            // Draws per bucket, then the words that `group_count` describes in the shader.
            let groups = u64::from(scene.item_count.div_ceil(64));
            let count_words = u64::from(scene.bucket_count) + groups * 3 + groups.div_ceil(64) + 3;
            let counts_bytes = count_words.saturating_mul(4);
            if out_bytes > max_ssbo || counts_bytes > max_ssbo {
                *slot = None;
                return None;
            }
            let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-pbr gpu cull uniforms"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr gpu cull packed output"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let init_vis = vec![1u32; (scene.item_count as usize).max(1)];
            queue.write_buffer(&out_buf, 0, bytemuck::cast_slice(&init_vis));
            let bucket_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr gpu cull bucket counts"),
                size: counts_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let main_bg = make_main_bg(
                device,
                &pipelines.main_group0_layout,
                &uniform_buf,
                obj_buf,
                &scene.items_buf,
                &bucket_counts_buf,
                &out_buf,
            );
            *slot = Some(Self {
                scene_generation: scene.generation,
                objects_generation: objects.generation(),
                uniform_buf,
                out_buf,
                out_indexed_off,
                bucket_counts_buf,
                main_bg,
                cached_hiz: None,
                csm_uniform_buf: None,
                shadow_args_buf: None,
                shadow_counts_buf: None,
                csm_bg: None,
                uniforms: PbrCullUniforms::zeroed(),
                ties: TieQuery::new(device, counts_bytes),
            });
            return slot.as_mut();
        }

        let view = slot.as_mut()?;
        let bytes = bytemuck::bytes_of(uniforms);
        view.ties.wanted = bytemuck::bytes_of(&view.uniforms) != bytes;
        view.uniforms = *uniforms;
        queue.write_buffer(&view.uniform_buf, 0, bytes);
        if view.objects_generation != objects.generation() {
            view.main_bg = make_main_bg(
                device,
                &pipelines.main_group0_layout,
                &view.uniform_buf,
                obj_buf,
                &scene.items_buf,
                &view.bucket_counts_buf,
                &view.out_buf,
            );
            view.csm_bg = None;
            view.objects_generation = objects.generation();
        }
        Some(view)
    }

    pub(crate) fn update_csm(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
        objects: &PbrObjectTable,
        csm_uniforms: &PbrCsmCullUniforms,
    ) {
        let Some(obj_buf) = objects.buffer() else {
            return;
        };
        if self.csm_uniform_buf.is_none() {
            self.csm_uniform_buf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("iletki-pbr csm cull uniforms"),
                    contents: bytemuck::bytes_of(csm_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            ));
            self.shadow_args_buf = Some(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-pbr csm indirect args"),
                    size: u64::from(scene.total_shadow_draws.max(1))
                        .saturating_mul(3)
                        .saturating_mul(DRAW_INDEXED_INDIRECT_STRIDE),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                    mapped_at_creation: false,
                }),
            );
            self.shadow_counts_buf = Some(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-pbr csm bucket counts"),
                    size: u64::from(scene.shadow_bucket_count.max(1))
                        .saturating_mul(3)
                        .saturating_mul(4),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
            self.csm_bg = None;
        } else if let Some(ubuf) = &self.csm_uniform_buf {
            queue.write_buffer(ubuf, 0, bytemuck::bytes_of(csm_uniforms));
        }

        if self.csm_bg.is_none()
            && let (Some(ubuf), Some(args), Some(counts)) = (
                &self.csm_uniform_buf,
                &self.shadow_args_buf,
                &self.shadow_counts_buf,
            )
        {
            self.csm_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iletki-pbr csm cull bg"),
                layout: &pipelines.csm_group0_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: obj_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scene.items_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: counts.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    pub(crate) fn clear_csm_buffers(&mut self) {
        self.csm_uniform_buf = None;
        self.shadow_args_buf = None;
        self.shadow_counts_buf = None;
        self.csm_bg = None;
    }

    pub(crate) fn encode_csm_cull(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
    ) -> bool {
        let (Some(counts), Some(bg)) = (&self.shadow_counts_buf, &self.csm_bg) else {
            return false;
        };
        encoder.clear_buffer(counts, 0, None);
        let (wg_x, wg_y, _) =
            dispatch_grid_2d(scene.item_count, WORKGROUP_SIZE, pipelines.max_wg_x);
        let gpu_timer = crate::trace::PassTimer::new("iletki-pbr csm cull");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("iletki-pbr csm cull"),
            timestamp_writes: gpu_timer.compute_writes(),
        });
        pass.set_pipeline(&pipelines.csm_cull);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        true
    }

    pub(crate) fn encode_phase1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
    ) {
        encoder.clear_buffer(&self.bucket_counts_buf, 0, None);
        let label = "iletki-pbr gpu cull p1";
        let gpu_timer = crate::trace::PassTimer::new(label);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: gpu_timer.compute_writes(),
        });
        pass.set_bind_group(0, &self.main_bg, &[]);
        self.dispatch_items(&mut pass, &pipelines.p1_count, pipelines, scene);
        self.dispatch_args(&mut pass, pipelines, scene);
    }

    fn dispatch_items(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipeline: &wgpu::ComputePipeline,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
    ) {
        let (wg_x, wg_y, _) =
            dispatch_grid_2d(scene.item_count, WORKGROUP_SIZE, pipelines.max_wg_x);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Writes the indirect draws of the items that the previous dispatch emitted.
    fn dispatch_args(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
    ) {
        pass.set_pipeline(&pipelines.rank);
        let groups = scene.item_count.div_ceil(WORKGROUP_SIZE);
        pass.dispatch_workgroups(groups.div_ceil(WORKGROUP_SIZE), 1, 1);
        self.dispatch_items(pass, &pipelines.scatter, pipelines, scene);
    }

    /// The query that tells whether phase 2 adds an item at equal depth, on frames worth its cost.
    pub(crate) fn tie_query(&self) -> Option<&wgpu::QuerySet> {
        self.ties.wanted.then_some(&self.ties.query)
    }

    /// Adds the phase-1 items that the new items of phase 2 would wrongly cover to the phase-2
    /// draws. Adds nothing when the query (`probed`) found no equal depth; without the query it
    /// always adds them.
    pub(crate) fn encode_phase2_order(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
        probed: bool,
    ) {
        let ties = &self.ties;
        let source = if probed {
            encoder.resolve_query_set(&ties.query, 0..1, &ties.result, 0);
            &ties.result
        } else {
            &ties.assumed
        };
        encoder.copy_buffer_to_buffer(source, 0, &self.bucket_counts_buf, ties.word_offset, 8);
        let label = "iletki-pbr gpu cull p2 order";
        let gpu_timer = crate::trace::PassTimer::new(label);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: gpu_timer.compute_writes(),
        });
        pass.set_bind_group(0, &self.main_bg, &[]);
        self.dispatch_items(&mut pass, &pipelines.p2_redraw, pipelines, scene);
        self.dispatch_args(&mut pass, pipelines, scene);
    }

    pub(crate) fn encode_phase2(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PbrCullPipelines,
        scene: &PbrCullScene,
        hiz_view: &wgpu::TextureView,
        hiz_generation: u64,
    ) {
        encoder.clear_buffer(&self.bucket_counts_buf, 0, None);
        let rebuild_hiz = self
            .cached_hiz
            .as_ref()
            .is_none_or(|(g, _)| *g != hiz_generation);
        if rebuild_hiz {
            let bg = create_hiz_sample_bind_group(
                device,
                &pipelines.hiz_layout,
                hiz_view,
                "iletki-pbr gpu cull hiz bg",
            );
            self.cached_hiz = Some((hiz_generation, bg));
        }
        let Some((_, hiz_bg)) = &self.cached_hiz else {
            return;
        };
        let label = "iletki-pbr gpu cull p2 hiz";
        let gpu_timer = crate::trace::PassTimer::new(label);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: gpu_timer.compute_writes(),
        });
        pass.set_bind_group(0, &self.main_bg, &[]);
        pass.set_bind_group(1, hiz_bg, &[]);
        self.dispatch_items(&mut pass, &pipelines.p2_hiz, pipelines, scene);
        self.dispatch_args(&mut pass, pipelines, scene);
    }
}

/// Finds out on the GPU whether an item that phase 2 adds has the depth of phase 1 anywhere.
///
/// Reading a query costs up to 0.2 ms. A view that culls like the frame before rarely adds items in
/// phase 2, and without added items the assumed result draws nothing again.
struct TieQuery {
    query: wgpu::QuerySet,
    wanted: bool,
    result: wgpu::Buffer,
    /// Stands in for `result` when the query did not run.
    assumed: wgpu::Buffer,
    /// Byte offset of the result in the bucket counter buffer.
    word_offset: u64,
}

impl TieQuery {
    fn new(device: &wgpu::Device, counts_bytes: u64) -> Self {
        Self {
            query: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("iletki-pbr gpu cull depth ties"),
                ty: wgpu::QueryType::Occlusion,
                count: 1,
            }),
            wanted: true,
            result: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iletki-pbr gpu cull depth ties"),
                size: 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            assumed: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("iletki-pbr gpu cull assumed depth ties"),
                contents: bytemuck::cast_slice(&[1u32, 0]),
                usage: wgpu::BufferUsages::COPY_SRC,
            }),
            word_offset: counts_bytes.saturating_sub(8),
        }
    }
}

fn make_main_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    obj_buf: &wgpu::Buffer,
    items_buf: &wgpu::Buffer,
    bucket_counts_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iletki-pbr gpu cull group0 bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: obj_buf.as_entire_binding(),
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
