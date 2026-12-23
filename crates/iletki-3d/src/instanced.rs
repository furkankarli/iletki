//! GPU-instanced 3D layer (`InstancedMesh3DLayer`) for drawing 100,000+ repeated CAD blocks,
//! structural columns, bolts, trees or markers in a single draw call with per-instance 64-bit GPU
//! picking, flat provoking-vertex prototype indexing, opt-in mirror-safe hardware backface culling,
//! tile-culled GPU compute culling that keeps the upload order, opt-in two-phase Hi-Z occlusion culling, and
//! multi-viewport support.

use crate::gpu_cull::TieQuery;
use crate::provoking::{self, DedupScratch, FlatSupport};
use crate::section::SectionAa;
use crate::vertex::{Mesh3D, Vertex3D};
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, DrawPhase, DrawPhaseMask, MAX_CLIP_PLANES, PickId, Vec3, ViewportId,
};
use iletki_wgpu::cull::{
    CULL_COMMON_WGSL, CULL_HIZ_WGSL, create_hiz_sample_bind_group, create_hiz_sample_layout,
    dispatch_grid_2d, pack_clip_planes, pack_frustum_planes, pack_pick_subfrustum_planes,
    supports_compute_cull,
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

const TILE_FLAG_FINITE: u32 = 1 << 0;
const TILE_FLAG_HAS_NORMAL: u32 = 1 << 1;
const TILE_FLAG_HAS_MIRRORED: u32 = 1 << 2;

const DRAW_ARGS_BUF_BYTES: u64 = 64;
const MIRRORED_ARGS_OFFSET: u64 = 32;
const WORKGROUP_SIZE: u32 = 64;
const TILES_PER_BLOCK: u32 = 8;
const MAX_DISPATCH_X: u32 = 65_535;

const STORAGE_PICK_SUFFIX: &str = r#"
@group(1) @binding(2)
var<storage, read> pick_ids: array<vec2<u32>>;

@vertex
fn vs_inst_pick_storage(v: VertIn, idx_in: InstIndexIn) -> PickOut {
    let ci = color_insts[idx_in.inst_idx];
    let pos_rel = v.position * ci.scale + ci.offset + batch.offset_rel;
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = pick_ids[idx_in.inst_idx];
    return out;
}

@vertex
fn vs_inst_pick_direct_storage(v: VertIn, @builtin(instance_index) inst_idx: u32) -> PickOut {
    let ci = color_insts[inst_idx];
    let pos_rel = v.position * ci.scale + ci.offset + batch.offset_rel;
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = pick_ids[inst_idx];
    return out;
}
"#;

/// Layout of the `order` buffer, shared by every culling shader.
const CULL_ORDER_WGSL: &str = r#"
// Culled instances keep the upload order: the color pass keeps the last draw at equal depth, so
// another order would show another one of two coinciding surfaces. Every tile of 64 instances has a
// mask of its emitted instances per bucket and the number of instances that its block emits before
// it. A block is 8 tiles and has its emitted instances and those of the blocks before it.
@group(0) @binding(0)
var<uniform> u: InstCullUniforms;

fn tile_word(tile: u32) -> u32 {
    return tile * 6u;
}

fn block_word(block: u32) -> u32 {
    return u.tile_count * 6u + block * 4u;
}

fn block_count() -> u32 {
    return (u.tile_count + 7u) >> 3u;
}

// `0xffffffff - k` for the first position `k` in draw order that phase 2 adds, or 0 if it adds
// nothing. The 2 words of the tie query follow.
fn first_revealed_word() -> u32 {
    return block_word(block_count());
}
"#;

/// Reads instances.
const CULL_INSTANCE_WGSL: &str = r#"
@group(0) @binding(1)
var<storage, read> color_insts: array<ColorInstGpu>;

fn instance_bounds(ci: ColorInstGpu) -> array<vec3<f32>, 2> {
    let a = u.proto_min * ci.scale;
    let c = u.proto_max * ci.scale;
    let offset = ci.offset + u.batch_offset_rel;
    return array<vec3<f32>, 2>(min(a, c) + offset, max(a, c) + offset);
}

fn mirror_bucket(scale: vec3<f32>) -> u32 {
    let split = (u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u;
    return select(0u, 1u, split && (scale.x * scale.y * scale.z) < 0.0);
}
"#;

/// Collects the emitted instances. A workgroup handles a block tile by tile, so its invocations
/// always read neighbouring instances.
const CULL_COUNT_WGSL: &str = r#"
// Emitted instances: 2 words for each tile of the block, for each bucket.
var<workgroup> wg_masks: array<atomic<u32>, 32>;

fn emit(tile: u32, lane: u32, bucket: u32) {
    atomicOr(&wg_masks[bucket * 16u + tile * 2u + (lane >> 5u)], 1u << (lane & 31u));
}

// Every invocation of the workgroup calls this once, after its last `emit`.
fn store_block(block: u32, lane: u32) {
    workgroupBarrier();
    let tile = block * 8u + (lane & 7u);
    if (lane >= 16u || tile >= u.tile_count) {
        return;
    }
    let bucket = lane >> 3u;
    let first = bucket * 16u;
    let at = first + (lane & 7u) * 2u;
    var before = 0u;
    for (var i = first; i < at; i++) {
        before += countOneBits(atomicLoad(&wg_masks[i]));
    }
    let lo = atomicLoad(&wg_masks[at]);
    let hi = atomicLoad(&wg_masks[at + 1u]);
    let w = tile_word(tile);
    order[w + bucket * 2u] = lo;
    order[w + bucket * 2u + 1u] = hi;
    order[w + 4u + bucket] = before;
    if ((lane & 7u) == 7u || tile + 1u == u.tile_count) {
        order[block_word(block) + bucket] = before + countOneBits(lo) + countOneBits(hi);
    }
}
"#;

/// Turns the masks of all tiles into slots in `visible_indices`.
const CULL_SLOTS_WGSL: &str = r#"
@group(0) @binding(3)
var<storage, read_write> draw_args: array<u32>;

@group(0) @binding(4)
var<storage, read_write> visible_indices: array<u32>;

@group(0) @binding(5)
var<storage, read_write> order: array<u32>;

var<workgroup> wg_counts: array<vec2<u32>, 64>;
// Emitted instances of the blocks before this workgroup: every invocation adds up its share.
var<workgroup> wg_earlier: array<vec2<u32>, 64>;

fn emitted_by(block: u32) -> vec2<u32> {
    let w = block_word(block);
    return vec2<u32>(order[w], order[w + 1u]);
}

@compute @workgroup_size(64, 1, 1)
fn rank_blocks(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block = wgid.x * 64u + lid.x;
    let blocks = block_count();
    var earlier = vec2<u32>(0u);
    for (var i = 0u; i < wgid.x; i++) {
        earlier += emitted_by(i * 64u + lid.x);
    }
    wg_earlier[lid.x] = earlier;
    var n = vec2<u32>(0u);
    if (block < blocks) {
        n = emitted_by(block);
    }
    wg_counts[lid.x] = n;
    workgroupBarrier();
    if (block < blocks) {
        var before = vec2<u32>(0u);
        for (var i = 0u; i < 64u; i++) {
            before += wg_earlier[i] + select(vec2<u32>(0u), wg_counts[i], i < lid.x);
        }
        let w = block_word(block);
        order[w + 2u] = before.x;
        order[w + 3u] = before.y;
        if (block + 1u == blocks) {
            draw_args[1] = before.x + n.x;
            draw_args[9] = before.y + n.y;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn scatter_instances(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile = wgid.y * u.tile_wg_x + wgid.x;
    if (tile >= u.tile_count) {
        return;
    }
    let high = lid.x >= 32u;
    let bit = 1u << (lid.x & 31u);
    let w = tile_word(tile);
    let buckets = select(1u, 2u, (u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u);
    for (var bucket = 0u; bucket < buckets; bucket++) {
        let lo = order[w + bucket * 2u];
        let mask = select(lo, order[w + bucket * 2u + 1u], high);
        if ((mask & bit) != 0u) {
            let slot = order[block_word(tile >> 3u) + 2u + bucket]
                + order[w + 4u + bucket]
                + countOneBits(mask & (bit - 1u))
                + select(0u, countOneBits(lo), high);
            visible_indices[bucket * u.normal_capacity + slot] = tile * 64u + lid.x;
        }
    }
}
"#;

const CULL_TILES_WGSL: &str = r#"
@group(0) @binding(2)
var<storage, read> tiles: array<InstTileGpu>;

@group(0) @binding(5)
var<storage, read_write> order: array<u32>;

// Instances of every tile of the block to test, or 0 for tiles that are outside or inside.
var<workgroup> wg_test_count: array<u32, 8>;

fn low_bits(n: u32) -> u32 {
    return select((1u << (n & 31u)) - 1u, 0xffffffffu, n >= 32u);
}

@compute @workgroup_size(64, 1, 1)
fn cull_inst_tiles(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block = wgid.y * u.block_wg_x + wgid.x;
    // One invocation per tile finds the tiles whose instances need a test of their own.
    if (lid.x < 8u && block * 8u + lid.x < u.tile_count) {
        let tile = tiles[block * 8u + lid.x];
        let split = (u.flags & INST_FLAG_SPLIT_MIRRORED) != 0u;
        let has_n = (tile.flags & TILE_FLAG_HAS_NORMAL) != 0u;
        let has_m = (tile.flags & TILE_FLAG_HAS_MIRRORED) != 0u;
        var plane_cls = 2u;
        if ((tile.flags & TILE_FLAG_FINITE) != 0u && (u.flags & INST_FLAG_BOUNDS_TRUSTED) != 0u) {
            let bmin = tile.bmin + u.batch_offset_rel;
            let bmax = tile.bmax + u.batch_offset_rel;
            plane_cls = classify_tile_planes(u, bmin, bmax);
        }
        if (plane_cls == 2u && !(split && has_n && has_m)) {
            let at = select(0u, 16u, split && has_m) + lid.x * 2u;
            atomicStore(&wg_masks[at], low_bits(tile.count));
            atomicStore(&wg_masks[at + 1u], low_bits(max(tile.count, 32u) - 32u));
        } else if (plane_cls != 0u) {
            wg_test_count[lid.x] = tile.count;
        }
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
        if (lid.x < wg_test_count[k]) {
            let ci = color_insts[(block * 8u + k) * 64u + lid.x];
            let bounds = instance_bounds(ci);
            if (test_aabb_planes(u, bounds[0], bounds[1])) {
                emit(k, lid.x, mirror_bucket(ci.scale));
            }
        }
    }
    store_block(block, lid.x);
}
"#;

const CULL_PHASE1_WGSL: &str = r#"
@group(0) @binding(2)
var<storage, read_write> vis_state: array<u32>;

@group(0) @binding(5)
var<storage, read_write> order: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cull_inst_phase1(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block = wgid.y * u.block_wg_x + wgid.x;
    for (var k = 0u; k < 8u; k++) {
        let idx = (block * 8u + k) * 64u + lid.x;
        if (idx >= u.instance_count) {
            break;
        }
        let ci = color_insts[idx];
        let bounds = instance_bounds(ci);
        let prev = vis_state[idx] & CULL_VIS_PREV;
        if (!test_aabb_planes(u, bounds[0], bounds[1])) {
            // Draws in phase 1 when it comes back into view.
            vis_state[idx] = prev;
        } else if (prev != 0u) {
            emit(k, lid.x, mirror_bucket(ci.scale));
            vis_state[idx] = CULL_VIS_PREV | CULL_VIS_DRAWN_P1 | CULL_VIS_PASSED_FS;
        } else {
            vis_state[idx] = CULL_VIS_PASSED_FS;
        }
    }
    store_block(block, lid.x);
}

// Orders the instances that phase 2 adds. When the tie query found equal depth, the visible phase-1
// instances after the first of them draw again.
@compute @workgroup_size(64, 1, 1)
fn cull_inst_redraw(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let block = wgid.y * u.block_wg_x + wgid.x;
    let w = first_revealed_word();
    let revealed = order[w];
    let ties = (order[w + 1u] | order[w + 2u]) != 0u;
    let drawn = select(0u, CULL_VIS_DRAWN_P1, ties);
    for (var k = 0u; k < 8u; k++) {
        let idx = (block * 8u + k) * 64u + lid.x;
        if (revealed == 0u || idx >= u.instance_count) {
            break;
        }
        let state = vis_state[idx];
        if ((state & (CULL_VIS_REVEALED | drawn)) != 0u) {
            let bucket = mirror_bucket(color_insts[idx].scale);
            // An instance that phase 2 adds is never before the first one.
            if (bucket * u.instance_count + idx >= 0xffffffffu - revealed) {
                emit(k, lid.x, bucket);
            }
        }
    }
    store_block(block, lid.x);
}
"#;

const CULL_PHASE2_WGSL: &str = r#"
@group(0) @binding(2)
var<storage, read_write> vis_state: array<u32>;

@group(0) @binding(3)
var<storage, read_write> draw_args: array<atomic<u32>>;

@group(0) @binding(4)
var<storage, read_write> visible_indices: array<u32>;

@group(0) @binding(5)
var<storage, read_write> order: array<atomic<u32>>;

@group(1) @binding(0)
var hiz_tex: texture_2d<f32>;

var<workgroup> wg_counts: array<atomic<u32>, 2>;
var<workgroup> wg_first: atomic<u32>;
var<workgroup> wg_bases: array<u32, 2>;

@compute @workgroup_size(64, 1, 1)
fn cull_inst_phase2(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wgid.y * u.tile_wg_x + wgid.x) * 64u + lid.x;
    var revealed = false;
    var bucket = 0u;
    var slot = 0u;
    if (idx < u.instance_count) {
        let state = vis_state[idx];
        if ((state & CULL_VIS_PASSED_FS) != 0u) {
            let ci = color_insts[idx];
            var vis = true;
            if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) != 0u) {
                let bounds = instance_bounds(ci);
                if (cull_bounds_finite(bounds[0], bounds[1])) {
                    vis = cull_test_hiz_aabb(
                        hiz_tex,
                        u.view_proj,
                        bounds[0],
                        bounds[1],
                        u.active_w,
                        u.active_h,
                    );
                }
            }
            let drawn = state & CULL_VIS_DRAWN_P1;
            revealed = vis && drawn == 0u;
            vis_state[idx] = select(
                0u,
                CULL_VIS_PREV | select(drawn, CULL_VIS_REVEALED, revealed),
                vis,
            );
            bucket = mirror_bucket(ci.scale);
        }
    }
    if (revealed) {
        slot = atomicAdd(&wg_counts[bucket], 1u);
        atomicMax(&wg_first, 0xffffffffu - (bucket * u.instance_count + idx));
    }
    workgroupBarrier();
    // The tie query draws these in any order. `cull_inst_redraw` orders them for the color pass.
    if (lid.x < 2u) {
        let n = atomicLoad(&wg_counts[lid.x]);
        if (n != 0u) {
            wg_bases[lid.x] = atomicAdd(&draw_args[select(1u, 9u, lid.x == 1u)], n);
        }
    } else if (lid.x == 2u && atomicLoad(&wg_first) != 0u) {
        atomicMax(&order[first_revealed_word()], atomicLoad(&wg_first));
    }
    workgroupBarrier();
    if (revealed) {
        visible_indices[bucket * u.normal_capacity + wg_bases[bucket] + slot] = idx;
    }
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
    offset: [f32; 3],
    color: u32,
    scale: [f32; 3],
    _pad: u32,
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
    tile_count: u32,
    tile_wg_x: u32,
    block_wg_x: u32,
    _pad: u32,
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
    supports_compute_cull(device, 5)
}

fn workgroup_grid(count: u32, max_wg_x: u32) -> (u32, u32) {
    let (wg_x, wg_y, _) = dispatch_grid_2d(count, 1, max_wg_x);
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
    instance_count: u32,
    tile_count: u32,
    normal_capacity: u32,
    max_wg_x: u32,
    split_mirrored: bool,
    pick_rect: Option<[u32; 4]>,
) -> InstCullUniforms {
    let cam_data = camera.to_uniform_data(logical_size, dpi_scale);
    let (frustum, frustum_count) = match pick_rect {
        Some(rect) => pack_pick_subfrustum_planes(camera, logical_size, active_px, rect),
        None => pack_frustum_planes(camera, logical_size),
    };
    let (clip_planes, clip_plane_count) = pack_clip_planes(camera);

    let (proto_min, proto_max, trusted_flag) = match proto_bounds {
        Some((min, max)) => (min, max, INST_FLAG_BOUNDS_TRUSTED),
        None => ([0.0; 3], [0.0; 3], 0),
    };
    let flags = trusted_flag
        | if split_mirrored {
            INST_FLAG_SPLIT_MIRRORED
        } else {
            0
        };
    let (tile_wg_x, _) = workgroup_grid(tile_count, max_wg_x);
    let (block_wg_x, _) = workgroup_grid(tile_count.div_ceil(TILES_PER_BLOCK), max_wg_x);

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
        tile_count,
        tile_wg_x,
        block_wg_x,
        _pad: 0,
    }
}

/// What a lit pipeline does with its output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LitOutput {
    Opaque,
    Blended,
    /// Tests for equal depth and writes nothing.
    TieProbe,
}

struct InstLitVariants {
    lit: wgpu::RenderPipeline,
    lit_unclipped: wgpu::RenderPipeline,
    lit_cull_back: wgpu::RenderPipeline,
    lit_cull_front: wgpu::RenderPipeline,
    section_lit: Option<wgpu::RenderPipeline>,
}

impl InstLitVariants {
    fn select(
        &self,
        has_clips: bool,
        use_antialiased_section: bool,
        closed_solid: bool,
        normal_count: u32,
        mirrored_count: u32,
    ) -> &wgpu::RenderPipeline {
        if has_clips {
            self.section_lit
                .as_ref()
                .filter(|_| use_antialiased_section)
                .unwrap_or(&self.lit)
        } else if closed_solid {
            if mirrored_count == 0 {
                &self.lit_cull_back
            } else if normal_count == 0 {
                &self.lit_cull_front
            } else {
                &self.lit_unclipped
            }
        } else {
            &self.lit_unclipped
        }
    }
}

struct InstStoragePipelines {
    color_batch_layout: wgpu::BindGroupLayout,
    pick_batch_layout: wgpu::BindGroupLayout,
    opaque: InstLitVariants,
    blended: InstLitVariants,
    opaque_direct: InstLitVariants,
    blended_direct: InstLitVariants,
    pick: wgpu::RenderPipeline,
    pick_unclipped: wgpu::RenderPipeline,
    pick_direct: wgpu::RenderPipeline,
    pick_direct_unclipped: wgpu::RenderPipeline,
    tile_layout: wgpu::BindGroupLayout,
    slots_layout: wgpu::BindGroupLayout,
    cull_tiles: wgpu::ComputePipeline,
    cull_rank_blocks: wgpu::ComputePipeline,
    cull_scatter: wgpu::ComputePipeline,
    occlusion: Option<InstOcclusionPipelines>,
    max_wg_x: u32,
}

/// Pipelines of the opt-in occlusion culling.
struct InstOcclusionPipelines {
    group0_layout: wgpu::BindGroupLayout,
    hiz_layout: wgpu::BindGroupLayout,
    phase1: wgpu::ComputePipeline,
    phase2: wgpu::ComputePipeline,
    redraw: wgpu::ComputePipeline,
    /// Tests `Equal` against the phase-1 depth and writes nothing.
    ties: InstLitVariants,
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
    order_buf: wgpu::Buffer,
    tile_count: u32,
    tile_bg: wgpu::BindGroup,
    pick_tile_bg: wgpu::BindGroup,
    slots_bg: wgpu::BindGroup,
    pick_slots_bg: wgpu::BindGroup,
    occlusion: Option<InstOcclusionView>,
    /// Uniforms of the last color frame.
    uniforms: Option<InstCullUniforms>,
}

/// Per-view state of the opt-in occlusion culling.
struct InstOcclusionView {
    group0_bg: wgpu::BindGroup,
    cached_hiz: Option<(u64, wgpu::BindGroup)>,
    ties: TieQuery,
    /// Whether the view changed since the last frame. Reading the query costs up to 0.2 ms; an
    /// unchanged view rarely adds instances in phase 2, and without them the assumed result draws
    /// nothing again.
    ask_ties: bool,
}

/// Byte offset of the first revealed instance in the `order` buffer: 6 words per tile and 4 per
/// block come before it.
fn first_revealed_offset(tile_count: u32) -> u64 {
    let blocks = tile_count.div_ceil(TILES_PER_BLOCK);
    u64::from(tile_count) * 24 + u64::from(blocks) * 16
}

/// Bytes of the `order` buffer. The tie query follows the first revealed instance.
fn order_bytes(tile_count: u32) -> u64 {
    first_revealed_offset(tile_count) + 12
}

impl InstCullView {
    fn new(
        device: &wgpu::Device,
        st: &InstStoragePipelines,
        color_inst_buf: &wgpu::Buffer,
        tile_bounds_buf: &wgpu::Buffer,
        [instance_count, tile_count]: [u32; 2],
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

        let order_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d inst cull order"),
            size: order_bytes(tile_count),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_tile_bg = |label, uniforms: &wgpu::Buffer| {
            buffer_bind_group(
                device,
                label,
                &st.tile_layout,
                &[
                    (0, uniforms),
                    (1, color_inst_buf),
                    (2, tile_bounds_buf),
                    (5, &order_buf),
                ],
            )
        };
        let tile_bg = make_tile_bg("iletki-3d inst tile cull bg", &uniform_buf);
        let pick_tile_bg = make_tile_bg("iletki-3d inst pick tile cull bg", &pick_uniform_buf);
        let make_slots_bg = |label, uniforms: &wgpu::Buffer| {
            buffer_bind_group(
                device,
                label,
                &st.slots_layout,
                &[
                    (0, uniforms),
                    (3, &draw_args_buf),
                    (4, &visible_indices_buf),
                    (5, &order_buf),
                ],
            )
        };
        let slots_bg = make_slots_bg("iletki-3d inst cull slots bg", &uniform_buf);
        let pick_slots_bg = make_slots_bg("iletki-3d inst pick cull slots bg", &pick_uniform_buf);

        Self {
            instance_generation,
            uniform_buf,
            pick_uniform_buf,
            draw_args_buf,
            visible_indices_buf,
            order_buf,
            tile_count,
            tile_bg,
            pick_tile_bg,
            slots_bg,
            pick_slots_bg,
            occlusion: None,
            uniforms: None,
        }
    }

    /// Writes the uniforms of the color pass.
    fn write_uniforms(&mut self, queue: &wgpu::Queue, uniforms: &InstCullUniforms) {
        let changed = self
            .uniforms
            .as_ref()
            .is_none_or(|last| bytemuck::bytes_of(last) != bytemuck::bytes_of(uniforms));
        if changed {
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
            self.uniforms = Some(*uniforms);
        }
        if let Some(occlusion) = &mut self.occlusion {
            occlusion.ask_ties = changed;
        }
    }

    fn ensure_occlusion(
        &mut self,
        device: &wgpu::Device,
        pipelines: &InstOcclusionPipelines,
        color_inst_buf: &wgpu::Buffer,
        instance_count: u32,
    ) {
        if self.occlusion.is_some() {
            return;
        }
        let vis_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-3d inst cull vis state"),
            size: u64::from(instance_count.max(1)).saturating_mul(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.occlusion = Some(InstOcclusionView {
            group0_bg: buffer_bind_group(
                device,
                "iletki-3d inst hiz cull bg",
                &pipelines.group0_layout,
                &[
                    (0, &self.uniform_buf),
                    (1, color_inst_buf),
                    (2, &vis_state_buf),
                    (3, &self.draw_args_buf),
                    (4, &self.visible_indices_buf),
                    (5, &self.order_buf),
                ],
            ),
            cached_hiz: None,
            ties: TieQuery::new(device, order_bytes(self.tile_count)),
            ask_ties: true,
        });
    }

    /// Starts a culling pass that fills the draw with the arguments in `template`.
    fn begin_cull<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        label: &str,
        template: &wgpu::Buffer,
    ) -> wgpu::ComputePass<'e> {
        encoder.copy_buffer_to_buffer(template, 0, &self.draw_args_buf, 0, DRAW_ARGS_BUF_BYTES);
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }

    fn dispatch_blocks(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        st: &InstStoragePipelines,
        pipeline: &wgpu::ComputePipeline,
    ) {
        let blocks = self.tile_count.div_ceil(TILES_PER_BLOCK);
        let (wg_x, wg_y) = workgroup_grid(blocks, st.max_wg_x);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    fn dispatch_tiles(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        st: &InstStoragePipelines,
        pipeline: &wgpu::ComputePipeline,
    ) {
        let (wg_x, wg_y) = workgroup_grid(self.tile_count, st.max_wg_x);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Writes the emitted instances in upload order. `slots_bg` is bound.
    fn dispatch_slots(&self, pass: &mut wgpu::ComputePass<'_>, st: &InstStoragePipelines) {
        let blocks = self.tile_count.div_ceil(TILES_PER_BLOCK);
        pass.set_pipeline(&st.cull_rank_blocks);
        pass.dispatch_workgroups(blocks.div_ceil(WORKGROUP_SIZE), 1, 1);
        self.dispatch_tiles(pass, st, &st.cull_scatter);
    }
}

fn buffer_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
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
    use_antialiased_section: bool,
    pick_cull_requested: bool,
    pick_cull_encoded: bool,
    pick_has_clips: bool,
    active_face_mask: u8,
    active_index_buf: Option<wgpu::Buffer>,
    active_index_count: u32,
    active_args_template: Option<wgpu::Buffer>,
}

impl ViewportBinding {
    /// Draw arguments of the color pass: those of the visible faces if some faces are left out.
    fn args_template<'a>(&'a self, all_faces: &'a wgpu::Buffer) -> &'a wgpu::Buffer {
        self.active_args_template
            .as_ref()
            .filter(|_| self.active_face_mask != 0x3F)
            .unwrap_or(all_faces)
    }

    fn occlusion(&self) -> Option<(&InstCullView, &InstOcclusionView)> {
        let cull = self.cull.as_ref()?;
        Some((cull, cull.occlusion.as_ref()?))
    }
}

/// GPU-instanced 3D mesh layer rendering up to millions of copies of a prototype [`Mesh3D`]
/// with `f64` world-origin precision, per-instance 64-bit GPU picking, opt-in mirror-safe
/// hardware backface culling, and automatic GPU compute tile/frustum/clip culling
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
    /// When `false` (default), large batches (`>= 4096` instances) run tile-level GPU compute
    /// frustum + clip-plane culling with zero MSAA store/reload overhead. Enable `true` for densely
    /// occluded interior scenes where foreground walls or slabs hide most instances behind them.
    /// Batches with translucent instances always use the default culling.
    ///
    /// Both kinds of culling keep the upload order: where surfaces coincide, the last uploaded
    /// instance shows.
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
                && (!self.occlusion_culling
                    || p.storage.as_ref().is_none_or(|st| st.occlusion.is_some()))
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
                        output: LitOutput| {
            let tie_probe = output == LitOutput::TieProbe;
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
                            blend: (output == LitOutput::Blended)
                                .then_some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: if tie_probe {
                                wgpu::ColorWrites::empty()
                            } else {
                                wgpu::ColorWrites::ALL
                            },
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: ctx.depth_format,
                        depth_write_enabled: Some(!tie_probe),
                        depth_compare: Some(if tie_probe {
                            wgpu::CompareFunction::Equal
                        } else {
                            wgpu::CompareFunction::GreaterEqual
                        }),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: ctx.msaa_samples,
                        ..wgpu::MultisampleState::default()
                    },
                    multiview_mask: None,
                    cache: ctx.pipeline_cache(),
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
                                 output: LitOutput| {
            let section_lit = section_aa.zip(sec_shader).map(|(aa, sec)| match aa {
                SectionAa::Sampled => make_lit(
                    layout,
                    buffers,
                    sec,
                    sec_sampled_vs,
                    "fs_inst_sampled",
                    None,
                    output,
                ),
                SectionAa::Raster => make_lit(
                    layout,
                    buffers,
                    sec,
                    sec_raster_vs,
                    "fs_inst_raster",
                    None,
                    output,
                ),
            });
            let use_fast = output != LitOutput::Blended && self.proto_flat;
            InstLitVariants {
                lit: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    vertex,
                    "fs_inst_lit",
                    None,
                    output,
                ),
                lit_unclipped: make_lit(
                    layout,
                    buffers,
                    base_shader,
                    vertex,
                    "fs_inst_lit_unclipped",
                    None,
                    output,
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
                    output,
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
                    output,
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
                    cache: ctx.pipeline_cache(),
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
            LitOutput::Opaque,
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
            LitOutput::Blended,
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
                LitOutput::Opaque,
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
                LitOutput::Blended,
            );
            let st_opaque_direct = make_lit_variants(
                &st_color_pipeline_layout,
                &st_direct_pick_buffers,
                &st_shader,
                st_sec_shader.as_ref(),
                "vs_inst_color_direct_storage",
                "vs_inst_color_direct_storage_front",
                "vs_inst_color_direct_storage_back",
                "vs_inst_sampled_direct_storage",
                "vs_inst_raster_direct_storage",
                LitOutput::Opaque,
            );
            let st_blended_direct = make_lit_variants(
                &st_color_pipeline_layout,
                &st_direct_pick_buffers,
                &st_shader,
                st_sec_shader.as_ref(),
                "vs_inst_color_direct_storage",
                "vs_inst_color_direct_storage_front",
                "vs_inst_color_direct_storage_back",
                "vs_inst_sampled_direct_storage",
                "vs_inst_raster_direct_storage",
                LitOutput::Blended,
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

            let make_group_layout = |label, storage: &[(u32, bool, u64)]| {
                let entries: Vec<_> = std::iter::once(uniform_cs_entry)
                    .chain(storage.iter().map(|&(binding, read_only, bytes)| {
                        storage_entry(binding, read_only, bytes)
                    }))
                    .collect();
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some(label),
                        entries: &entries,
                    })
            };
            let inst_bytes = size_of::<ColorInstGpu>() as u64;
            let tile_layout = make_group_layout(
                "iletki-3d inst tile cull layout",
                &[
                    (1, true, inst_bytes),
                    (2, true, size_of::<InstTileGpu>() as u64),
                    (5, false, 4),
                ],
            );
            let slots_layout = make_group_layout(
                "iletki-3d inst cull slots layout",
                &[
                    (3, false, DRAW_ARGS_BUF_BYTES),
                    (4, false, 4),
                    (5, false, 4),
                ],
            );

            let make_module = |label, parts: &[&str]| {
                let mut source = String::from(CULL_COMMON_WGSL);
                for part in [
                    include_str!("shaders/instanced3d_cull.wgsl"),
                    CULL_ORDER_WGSL,
                ]
                .iter()
                .chain(parts)
                {
                    source.push('\n');
                    source.push_str(part);
                }
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    })
            };
            let make_layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(label),
                        bind_group_layouts: groups,
                        immediate_size: 0,
                    })
            };
            let make_compute = |label: &str,
                                layout: &wgpu::PipelineLayout,
                                module: &wgpu::ShaderModule,
                                entry: &str| {
                ctx.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(layout),
                        module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: ctx.pipeline_cache(),
                    })
            };

            let cull_tiles = make_compute(
                "iletki-3d inst cull tiles",
                &make_layout("iletki-3d inst tile cull layout", &[Some(&tile_layout)]),
                &make_module(
                    "iletki-3d inst tile cull shader",
                    &[CULL_INSTANCE_WGSL, CULL_COUNT_WGSL, CULL_TILES_WGSL],
                ),
                "cull_inst_tiles",
            );
            let slots_pl_layout =
                make_layout("iletki-3d inst cull slots layout", &[Some(&slots_layout)]);
            let slots_mod = make_module("iletki-3d inst cull slots shader", &[CULL_SLOTS_WGSL]);
            let cull_rank_blocks = make_compute(
                "iletki-3d inst cull rank blocks",
                &slots_pl_layout,
                &slots_mod,
                "rank_blocks",
            );
            let cull_scatter = make_compute(
                "iletki-3d inst cull scatter",
                &slots_pl_layout,
                &slots_mod,
                "scatter_instances",
            );

            let occlusion = self.occlusion_culling.then(|| {
                let group0_layout = make_group_layout(
                    "iletki-3d inst hiz cull layout",
                    &[
                        (1, true, inst_bytes),
                        (2, false, 4),
                        (3, false, DRAW_ARGS_BUF_BYTES),
                        (4, false, 4),
                        (5, false, 4),
                    ],
                );
                let hiz_layout =
                    create_hiz_sample_layout(ctx.device, "iletki-3d inst cull hiz tex layout");
                let p1_layout =
                    make_layout("iletki-3d inst cull phase1 layout", &[Some(&group0_layout)]);
                let p1_mod = make_module(
                    "iletki-3d inst cull phase1 shader",
                    &[CULL_INSTANCE_WGSL, CULL_COUNT_WGSL, CULL_PHASE1_WGSL],
                );
                InstOcclusionPipelines {
                    phase1: make_compute(
                        "iletki-3d inst cull phase1",
                        &p1_layout,
                        &p1_mod,
                        "cull_inst_phase1",
                    ),
                    redraw: make_compute(
                        "iletki-3d inst cull redraw",
                        &p1_layout,
                        &p1_mod,
                        "cull_inst_redraw",
                    ),
                    phase2: make_compute(
                        "iletki-3d inst cull phase2",
                        &make_layout(
                            "iletki-3d inst cull phase2 layout",
                            &[Some(&group0_layout), Some(&hiz_layout)],
                        ),
                        &make_module(
                            "iletki-3d inst cull phase2 shader",
                            &[CULL_HIZ_WGSL, CULL_INSTANCE_WGSL, CULL_PHASE2_WGSL],
                        ),
                        "cull_inst_phase2",
                    ),
                    ties: make_lit_variants(
                        &st_color_pipeline_layout,
                        &st_buffers,
                        &st_shader,
                        st_sec_shader.as_ref(),
                        "vs_inst_color_storage",
                        "vs_inst_color_storage_front",
                        "vs_inst_color_storage_back",
                        "vs_inst_sampled_storage",
                        "vs_inst_raster_storage",
                        LitOutput::TieProbe,
                    ),
                    group0_layout,
                    hiz_layout,
                }
            });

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
                opaque_direct: st_opaque_direct,
                blended_direct: st_blended_direct,
                pick: st_pick,
                pick_unclipped: st_pick_unclipped,
                pick_direct: st_pick_direct,
                pick_direct_unclipped: st_pick_direct_unclipped,
                tile_layout,
                slots_layout,
                cull_tiles,
                cull_rank_blocks,
                cull_scatter,
                occlusion,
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

    /// Returns what the opt-in occlusion culling of `viewport_id` needs, if it runs.
    fn occlusion_view(
        &self,
        viewport_id: ViewportId,
    ) -> Option<(
        &InstStoragePipelines,
        &InstOcclusionPipelines,
        &wgpu::Buffer,
        &ViewportBinding,
    )> {
        let st = self.pipelines.as_ref()?.storage.as_ref()?;
        let binding = self
            .per_viewport
            .iter()
            .find(|b| b.id == viewport_id && b.color_cull_mode == ColorCullMode::TwoPhaseHiZ)?;
        binding.occlusion()?;
        Some((
            st,
            st.occlusion.as_ref()?,
            self.args_template_buf.as_ref()?,
            binding,
        ))
    }

    fn encode_tile_pass(
        encoder: &mut wgpu::CommandEncoder,
        st: &InstStoragePipelines,
        template: &wgpu::Buffer,
        cull: &InstCullView,
        for_pick: bool,
    ) {
        let (label, bg, slots_bg) = if for_pick {
            (
                "iletki-3d inst pick tile cull",
                &cull.pick_tile_bg,
                &cull.pick_slots_bg,
            )
        } else {
            ("iletki-3d inst tile cull", &cull.tile_bg, &cull.slots_bg)
        };
        let mut pass = cull.begin_cull(encoder, label, template);
        pass.set_bind_group(0, bg, &[]);
        cull.dispatch_blocks(&mut pass, st, &st.cull_tiles);
        pass.set_bind_group(0, slots_bg, &[]);
        cull.dispatch_slots(&mut pass, st);
    }

    fn draw_indirect_color(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        vbuf: &wgpu::Buffer,
        variants: &InstLitVariants,
        binding: &ViewportBinding,
    ) {
        let (Some((_, storage_bg)), Some(cull)) = (&binding.color_storage_bg, &binding.cull) else {
            return;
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
                .filter(|_| binding.use_antialiased_section)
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
        self.occlusion_view(viewport_id).is_some()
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
        Self::encode_tile_pass(encoder, st, binding.args_template(template), cull, false);
    }

    fn encode_gpu_cull_phase1(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        let Some((st, pipelines, template, binding)) = self.occlusion_view(ctx.viewport_id) else {
            return;
        };
        let Some((cull, occlusion)) = binding.occlusion() else {
            return;
        };
        let template = binding.args_template(template);
        let mut pass = cull.begin_cull(encoder, "iletki-3d inst cull phase1", template);
        pass.set_bind_group(0, &occlusion.group0_bg, &[]);
        cull.dispatch_blocks(&mut pass, st, &pipelines.phase1);
        pass.set_bind_group(0, &cull.slots_bg, &[]);
        cull.dispatch_slots(&mut pass, st);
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
        if let Some(pipelines) = self
            .pipelines
            .as_ref()
            .and_then(|p| p.storage.as_ref()?.occlusion.as_ref())
            && let Some(occlusion) = self
                .per_viewport
                .iter_mut()
                .find(|b| b.id == ctx.viewport_id)
                .and_then(|b| b.cull.as_mut()?.occlusion.as_mut())
            && occlusion
                .cached_hiz
                .as_ref()
                .is_none_or(|(generation, _)| *generation != hiz_generation)
        {
            let hiz_bg = create_hiz_sample_bind_group(
                ctx.device,
                &pipelines.hiz_layout,
                hiz_view,
                "iletki-3d inst cull hiz bg",
            );
            occlusion.cached_hiz = Some((hiz_generation, hiz_bg));
        }
        let Some((st, pipelines, template, binding)) = self.occlusion_view(ctx.viewport_id) else {
            return;
        };
        let Some((cull, occlusion)) = binding.occlusion() else {
            return;
        };
        let Some((_, hiz_bg)) = &occlusion.cached_hiz else {
            return;
        };
        encoder.clear_buffer(
            &cull.order_buf,
            first_revealed_offset(cull.tile_count),
            Some(4),
        );
        let template = binding.args_template(template);
        let mut pass = cull.begin_cull(encoder, "iletki-3d inst cull phase2", template);
        pass.set_bind_group(0, &occlusion.group0_bg, &[]);
        pass.set_bind_group(1, hiz_bg, &[]);
        cull.dispatch_tiles(&mut pass, st, &pipelines.phase2);
    }

    fn phase2_tie_query(&self, viewport_id: ViewportId) -> Option<&wgpu::QuerySet> {
        let (_, _, _, binding) = self.occlusion_view(viewport_id)?;
        let (_, occlusion) = binding.occlusion()?;
        occlusion.ask_ties.then_some(&occlusion.ties.query)
    }

    fn paint_phase2_ties(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        if let (Some((_, pipelines, _, binding)), Some(vbuf)) =
            (self.occlusion_view(ctx.viewport_id), &self.vertex_buf)
        {
            self.draw_indirect_color(pass, vbuf, &pipelines.ties, binding);
        }
    }

    fn encode_phase2_order(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
        tie_query: bool,
    ) {
        let Some((st, pipelines, template, binding)) = self.occlusion_view(ctx.viewport_id) else {
            return;
        };
        let Some((cull, occlusion)) = binding.occlusion() else {
            return;
        };
        occlusion
            .ties
            .copy_result(encoder, &cull.order_buf, tie_query);
        let template = binding.args_template(template);
        let mut pass = cull.begin_cull(encoder, "iletki-3d inst cull phase2 order", template);
        pass.set_bind_group(0, &occlusion.group0_bg, &[]);
        cull.dispatch_blocks(&mut pass, st, &pipelines.redraw);
        pass.set_bind_group(0, &cull.slots_bg, &[]);
        cull.dispatch_slots(&mut pass, st);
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
            Self::encode_tile_pass(encoder, st, template, cull, true);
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
        if let (Some((st, _, _, binding)), Some(vbuf)) =
            (self.occlusion_view(ctx.viewport_id), &self.vertex_buf)
        {
            self.draw_indirect_color(pass, vbuf, &st.opaque, binding);
        }
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.per_viewport
            .retain(|binding| binding.lifetime.is_alive());
        if self.prepared_origin != Some(self.origin) {
            self.prepared_origin = Some(self.origin);
            self.revision.mark_static();
        }
        let flat_support = *self.flat_support.get_or_insert_with(|| {
            provoking::detect_flat_support_with_cache(ctx.device, ctx.queue, ctx.pipeline_cache())
        });
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let use_antialiased_section = ctx.supports_section_antialiasing() && has_clip_planes;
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
            self.instance_buf = None;
            self.color_inst_buf = None;
            self.pick_inst_buf = None;
            self.tile_bounds_buf = None;
            self.tile_count = 0;

            let mut global_min = [f32::INFINITY; 3];
            let mut global_max = [f32::NEG_INFINITY; 3];
            let mut global_finite = self.proto_bounds.is_some();

            let use_storage_layout = has_storage_cull && self.instance_count > 0;
            let build_cull_tiles =
                use_storage_layout && self.instance_count >= MIN_GPU_CULL_INSTANCES;
            if use_storage_layout {
                let n = insts.len();
                let t_count = if build_cull_tiles {
                    n.div_ceil(WORKGROUP_SIZE as usize)
                } else {
                    0
                };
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
                        if build_cull_tiles && let Some((pmin, pmax)) = pb {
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
                            offset: inst.offset,
                            color: u32::from_le_bytes(inst.color),
                            scale: inst.scale,
                            _pad: 0,
                        });
                        pick_insts.push(inst.pick_id);
                    }

                    if build_cull_tiles {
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
                }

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
                if build_cull_tiles {
                    self.tile_count = u32::try_from(tiles.len()).unwrap_or(0);
                    self.tile_bounds_buf = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("iletki-3d instances tile bounds"),
                            contents: bytemuck::cast_slice(&tiles),
                            usage: wgpu::BufferUsages::STORAGE,
                        },
                    ));
                } else {
                    global_finite = false;
                }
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
                use_antialiased_section: false,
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

            if let (Some(st), Some(cbuf), Some(pbuf)) = (
                p.storage.as_ref(),
                self.color_inst_buf.as_ref(),
                self.pick_inst_buf.as_ref(),
            ) {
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
            } else {
                binding.color_storage_bg = None;
                binding.pick_storage_bg = None;
            }

            if can_gpu_cull
                && let (Some(st), Some(cbuf), Some(tbuf)) = (
                    p.storage.as_ref(),
                    self.color_inst_buf.as_ref(),
                    self.tile_bounds_buf.as_ref(),
                )
            {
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
                        [self.instance_count, self.tile_count],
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
                        // Blending needs every translucent instance once, in upload order.
                        let occlusion = st.occlusion.as_ref().filter(|_| {
                            self.occlusion_culling && self.all_opaque && ctx.supports_gpu_culling()
                        });
                        if let Some(pipelines) = occlusion {
                            cull.ensure_occlusion(ctx.device, pipelines, cbuf, self.instance_count);
                        }
                        cull.write_uniforms(ctx.queue, &cull_u);
                        if occlusion.is_some() {
                            binding.color_cull_mode = ColorCullMode::TwoPhaseHiZ;
                        } else {
                            binding.color_cull_mode = ColorCullMode::SinglePassPreScene;
                        }
                        binding.color_split_mirrored = split_mirrored;
                        binding.color_has_clips = has_clip_planes;
                        binding.use_antialiased_section = use_antialiased_section;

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
                binding.use_antialiased_section = use_antialiased_section;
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
                    let variants = if self.all_opaque {
                        &st.opaque
                    } else {
                        &st.blended
                    };
                    self.draw_indirect_color(pass, vbuf, variants, binding);
                    return;
                }
                let has_clips = binding.color_has_clips;
                if let (Some(st), Some((_, storage_bg))) =
                    (p.storage.as_ref(), &binding.color_storage_bg)
                {
                    let variants = if self.all_opaque {
                        &st.opaque_direct
                    } else {
                        &st.blended_direct
                    };
                    let lit = variants.select(
                        has_clips,
                        binding.use_antialiased_section,
                        self.closed_solid,
                        self.normal_count,
                        self.mirrored_count,
                    );
                    pass.set_pipeline(lit);
                    pass.set_bind_group(1, storage_bg, &[]);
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
                let variants = if self.all_opaque {
                    &p.opaque
                } else {
                    &p.blended
                };
                let lit = variants.select(
                    has_clips,
                    binding.use_antialiased_section,
                    self.closed_solid,
                    self.normal_count,
                    self.mirrored_count,
                );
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
