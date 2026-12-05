// GPU-driven frustum, section-plane and conservative two-phase Reversed-Z Hi-Z culling
// for `Scene3DLayer` (built on `iletki_wgpu::cull::{Q32_SUB_WGSL, CULL_COMMON_WGSL, CULL_HIZ_WGSL}`).

const FLAG_TRUSTED: u32 = 1u;
const FLAG_TRANSLUCENT: u32 = 2u;
const FLAG_FACE_INDEXED: u32 = 4u;
const FLAG_HAS_FACES: u32 = 8u;
const FLAG_HAS_EDGES: u32 = 16u;
const FLAG_EDGE_INDEXED: u32 = 32u;
const FLAG_FACE_REPEATED: u32 = 64u;
const FLAG_EDGE_REPEATED: u32 = 128u;
const FLAG_CLOSED_SOLID: u32 = 256u;

const CULL_FLAG_BACKFACE: u32 = 1u;
const CULL_FLAG_PERSPECTIVE: u32 = 2u;

struct CullViewUniforms {
    view_proj: mat4x4<f32>,
    frustum: array<vec4<f32>, 6>,
    clip_planes: array<vec4<f32>, 6>,
    cam_forward: vec4<f32>,
    depth_cuts: vec4<f32>,
    cam_whole: vec3<i32>,
    frustum_count: u32,
    cam_frac: vec3<u32>,
    clip_plane_count: u32,
    item_count: u32,
    active_w: u32,
    active_h: u32,
    bucket_count: u32,
    repeated_indexed_count: u32,
    repeated_non_indexed_count: u32,
    cull_flags: u32,
    // Vertices drawn per edge vertex: 0 or 1 for hardware lines, >1 for indexed wide-edge quads.
    edge_vertex_scale: u32,
    wide_edge_indexed_base: u32,
    wide_edge_repeated_count: u32,
    _pad_wide0: u32,
    _pad_wide1: u32,
};

struct ChunkTransformGpu {
    whole: vec3<i32>,
    object_flags: u32,
    frac: vec3<u32>,
    flags: u32,
    rotation: vec4<f32>,
};

struct ChunkCullItem {
    local_min: vec3<f32>,
    chunk_index: u32,
    local_max: vec3<f32>,
    flags: u32,
    face_bucket: u32,
    face_first: u32,
    face_count: u32,
    face_indirect_base: u32,
    edge_bucket: u32,
    edge_first: u32,
    edge_count: u32,
    edge_indirect_base: u32,
    cone_axis: vec3<f32>,
    cone_cutoff: f32,
    cone_radius_cos: f32,
    face_base_vertex: i32,
    hidden_edge_base: u32,
    hidden_edge_instance_base: u32,
};

// Camera-relative world-axis box of `item` (rotated by the chunk's quaternion when set).
fn item_bounds_rel(item: ChunkCullItem, t: ChunkTransformGpu, offset_rel: vec3<f32>) -> array<vec3<f32>, 2> {
    if ((t.object_flags & 1u) == 0u) {
        return array<vec3<f32>, 2>(item.local_min + offset_rel, item.local_max + offset_rel);
    }
    let q = t.rotation;
    let c = (item.local_min + item.local_max) * 0.5;
    let h = (item.local_max - item.local_min) * 0.5;
    let rc = cull_rotate(q, c);
    let ex = abs(cull_rotate(q, vec3<f32>(1.0, 0.0, 0.0)));
    let ey = abs(cull_rotate(q, vec3<f32>(0.0, 1.0, 0.0)));
    let ez = abs(cull_rotate(q, vec3<f32>(0.0, 0.0, 1.0)));
    // f32 rotation: pad by a relative epsilon so the box stays conservative.
    let e = ex * h.x + ey * h.y + ez * h.z;
    let pad = vec3<f32>((length(e) + length(rc)) * 1e-5 + 1e-6);
    return array<vec3<f32>, 2>(rc - e - pad + offset_rel, rc + e + pad + offset_rel);
}

fn cull_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn item_center_rel(item: ChunkCullItem, t: ChunkTransformGpu, offset_rel: vec3<f32>) -> vec3<f32> {
    let c = (item.local_min + item.local_max) * 0.5;
    if ((t.object_flags & 1u) == 0u) {
        return c + offset_rel;
    }
    return cull_rotate(t.rotation, c) + offset_rel;
}

fn item_cone_axis(item: ChunkCullItem, t: ChunkTransformGpu) -> vec3<f32> {
    if ((t.object_flags & 1u) == 0u) {
        return item.cone_axis;
    }
    return cull_rotate(t.rotation, item.cone_axis);
}

@group(0) @binding(0)
var<uniform> u: CullViewUniforms;

@group(0) @binding(1)
var<storage, read> chunk_transforms: array<ChunkTransformGpu>;

@group(0) @binding(2)
var<storage, read> items: array<ChunkCullItem>;

@group(0) @binding(3)
var<storage, read_write> vis_state: array<u32>;

@group(0) @binding(4)
var<storage, read_write> indexed_args: array<DrawIndexedArgs>;

@group(0) @binding(5)
var<storage, read_write> non_indexed_args: array<DrawArgs>;

@group(0) @binding(6)
var<storage, read_write> bucket_counts: array<atomic<u32>>;

@group(0) @binding(7)
var<storage, read_write> repeated_instances: array<u32>;

fn emit_draw(
    bucket: u32,
    indirect_base: u32,
    first: u32,
    count: u32,
    base_vertex: i32,
    indexed: bool,
) {
    let slot = atomicAdd(&bucket_counts[bucket], 1u);
    let dst = indirect_base + slot;
    if (indexed) {
        indexed_args[dst] = DrawIndexedArgs(count, 1u, first, base_vertex, 0u);
    } else {
        non_indexed_args[dst] = DrawArgs(count, 1u, first, 0u);
    }
}

fn emit_repeated(
    bucket: u32,
    inst_base: u32,
    arg_idx: u32,
    elem_count: u32,
    chunk_index: u32,
    indexed: bool,
) {
    let slot = atomicAdd(&bucket_counts[bucket], 1u);
    repeated_instances[inst_base + slot] = chunk_index;
    if (slot == 0u) {
        if (indexed) {
            indexed_args[arg_idx] = DrawIndexedArgs(elem_count, 0u, 0u, 0, bucket);
        } else {
            non_indexed_args[arg_idx] = DrawArgs(elem_count, 0u, 0u, bucket);
        }
    }
}
