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
    _pad1: u32,
};

struct ChunkTransformGpu {
    whole: vec3<i32>,
    scale: f32,
    frac: vec3<u32>,
    flags: u32,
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
    _pad1: u32,
    _pad2: u32,
};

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
