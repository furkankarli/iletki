// GPU octree-leaf culling for `PointCloud3DLayer` (prefixed with `iletki_wgpu::cull::CULL_COMMON_WGSL`).
//
// Every leaf owns a fixed indirect slot in its original draw order, so culling only zeroes
// `instance_count` and never reorders draws: output matches drawing every leaf, minus the leaves
// that cannot touch a pixel.
//
// 1. `cull_leaves`: section planes + conservative screen test of the splat-expanded leaf AABB.
// 2. `reduce_lod`:  deterministic single-workgroup sums of LOD weight, visible points and leaves.
// 3. `apply_lod`:   budgeted per-leaf point counts that never exceed the point budget.

struct LeafGpu {
    bmin: vec3<f32>,
    start: u32,
    bmax: vec3<f32>,
    count: u32,
    chunk: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ChunkView {
    offset_rel: vec3<f32>,
    flags: u32,
};

struct CullParams {
    view_proj: mat4x4<f32>,
    clip_planes: array<vec4<f32>, 6>,
    ndc_margin: vec2<f32>,
    leaf_count: u32,
    clip_count: u32,
    dispatch_x_threads: u32,
    lod_budget: u32,
    vertex_count: u32,
    _pad1: u32,
};

struct Totals {
    weight: f32,
    points: u32,
    leaves: u32,
    _pad: u32,
};

const CHUNK_DRAWN: u32 = 1u;
// f32 relative rounding bound for one add (2^-22 leaves a 4x margin over half an ulp).
const ADD_REL_ERR: f32 = 2.4e-7;
// Keeps the f32 share sum strictly below the exact budget despite rounding in the reductions.
const LOD_SAFETY: f32 = 0.99999;
const REDUCE_THREADS: u32 = 256u;

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<storage, read> leaves: array<LeafGpu>;
@group(0) @binding(2) var<storage, read> chunks: array<ChunkView>;
@group(0) @binding(3) var<storage, read_write> args: array<DrawArgs>;
// x = bitcast LOD weight * visible count, y = visible point count (0 when culled).
@group(0) @binding(4) var<storage, read_write> scratch: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> totals: Totals;

// Conservative test that splats centred inside the camera-relative AABB can cover a viewport
// sample: projects the 8 corners and grows the NDC rectangle by the maximum splat radius.
fn splats_on_screen(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    var min_xy = vec2<f32>(1e30);
    var max_xy = vec2<f32>(-1e30);
    var all_near = true;
    var all_far = true;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (c & 1u) != 0u),
            select(bmin.y, bmax.y, (c & 2u) != 0u),
            select(bmin.z, bmax.z, (c & 4u) != 0u),
        );
        let clip = params.view_proj * vec4<f32>(corner, 1.0);
        if (clip.w <= 1e-6) {
            // The box reaches the camera plane: its projection is unbounded.
            return true;
        }
        let ndc = clip.xy / clip.w;
        min_xy = min(min_xy, ndc);
        max_xy = max(max_xy, ndc);
        // Reversed-Z keeps depth in [0, w]: z > w is nearer than the near plane, z < 0 is
        // beyond a finite far plane. Only a box entirely on one side is clipped.
        all_near = all_near && clip.z > clip.w * 1.000001 + 1e-6;
        all_far = all_far && clip.z < -1e-6;
    }
    if (all_near || all_far) {
        return false;
    }
    let m = params.ndc_margin;
    return max_xy.x + m.x >= -1.0
        && min_xy.x - m.x <= 1.0
        && max_xy.y + m.y >= -1.0
        && min_xy.y - m.y <= 1.0;
}

// Matches `leaf_lod_weight` on the CPU (camera at the origin of the camera-relative frame).
fn lod_weight(rel_min: vec3<f32>, rel_max: vec3<f32>, local_min: vec3<f32>, local_max: vec3<f32>) -> f32 {
    let r = max(length(local_max - local_min) * 0.5, 1e-3);
    let dist = length((rel_min + rel_max) * 0.5);
    if (dist <= r) {
        return 100.0;
    }
    return clamp(r / dist, 1e-4, 100.0);
}

@compute @workgroup_size(64, 1, 1)
fn cull_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_x_threads + gid.x;
    if (i >= params.leaf_count) {
        return;
    }
    let leaf = leaves[i];
    var visible = false;
    var weight = 0.0;
    let chunk = chunks[leaf.chunk];
    if ((chunk.flags & CHUNK_DRAWN) != 0u && leaf.count > 0u) {
        let off = chunk.offset_rel;
        let rel_min = leaf.bmin + off;
        let rel_max = leaf.bmax + off;
        let err = (abs(off) + max(abs(leaf.bmin), abs(leaf.bmax))) * ADD_REL_ERR + vec3<f32>(1e-6);
        let bmin = rel_min - err;
        let bmax = rel_max + err;
        var no_frustum: array<vec4<f32>, 6>;
        visible = cull_bounds_finite(bmin, bmax)
            && cull_test_aabb_planes(bmin, bmax, no_frustum, 0u, params.clip_planes, params.clip_count)
            && splats_on_screen(bmin, bmax);
        if (visible) {
            weight = lod_weight(rel_min, rel_max, leaf.bmin, leaf.bmax) * f32(leaf.count);
        }
    }
    let drawn = select(0u, leaf.count, visible);
    args[i] = DrawArgs(params.vertex_count, drawn, 0u, leaf.start);
    scratch[i] = vec2<u32>(bitcast<u32>(weight), drawn);
}

var<workgroup> red_weight: array<f32, 256>;
var<workgroup> red_points: array<u32, 256>;
var<workgroup> red_leaves: array<u32, 256>;

fn sat_add(a: u32, b: u32) -> u32 {
    let s = a + b;
    return select(s, 0xffffffffu, s < a);
}

// Fixed-order strided sums followed by a fixed tree: identical results on every run.
@compute @workgroup_size(256, 1, 1)
fn reduce_lod(@builtin(local_invocation_id) lid: vec3<u32>) {
    var w = 0.0;
    var p = 0u;
    var l = 0u;
    for (var i = lid.x; i < params.leaf_count; i = i + REDUCE_THREADS) {
        let s = scratch[i];
        w = w + bitcast<f32>(s.x);
        p = sat_add(p, s.y);
        l = l + select(0u, 1u, s.y > 0u);
    }
    red_weight[lid.x] = w;
    red_points[lid.x] = p;
    red_leaves[lid.x] = l;
    workgroupBarrier();
    for (var stride = REDUCE_THREADS / 2u; stride > 0u; stride = stride / 2u) {
        if (lid.x < stride) {
            red_weight[lid.x] = red_weight[lid.x] + red_weight[lid.x + stride];
            red_points[lid.x] = sat_add(red_points[lid.x], red_points[lid.x + stride]);
            red_leaves[lid.x] = red_leaves[lid.x] + red_leaves[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        totals = Totals(red_weight[0], red_points[0], red_leaves[0], 0u);
    }
}

// Each visible leaf keeps one point (when the budget allows) and the rest of the budget is
// shared by weight with `floor`, so the drawn total never exceeds `lod_budget`.
@compute @workgroup_size(64, 1, 1)
fn apply_lod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_x_threads + gid.x;
    if (i >= params.leaf_count) {
        return;
    }
    let s = scratch[i];
    let budget = params.lod_budget;
    if (s.y == 0u || totals.points <= budget) {
        return;
    }
    let share = bitcast<f32>(s.x) / max(totals.weight, 1e-9);
    var draw = 0u;
    if (budget >= totals.leaves) {
        let rest = f32(budget - totals.leaves) * LOD_SAFETY;
        draw = 1u + u32(floor(clamp(share * rest, 0.0, rest)));
    } else {
        let all = f32(budget) * LOD_SAFETY;
        draw = u32(floor(clamp(share * all, 0.0, all)));
    }
    args[i].instance_count = min(draw, s.y);
}
