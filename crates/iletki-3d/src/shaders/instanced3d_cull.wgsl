// GPU compute culling for `InstancedMesh3DLayer`
// (built on `iletki_wgpu::cull::{CULL_COMMON_WGSL, CULL_HIZ_WGSL}`):
// - Single-dispatch 64-instance tile frustum + 6 clip-plane culling with automatic front-to-back
//   tile reversal (zero reads of per-instance data for completely-outside and completely-inside
//   uniform tiles, preserving 2D spatial cache locality).
// - Mirror-safe normal/front bucket splitting (`det >= 0` vs `det < 0`, WebGPU core `first_instance == 0`).
// - Opt-in conservative two-phase full-res Reversed-Z Hi-Z occlusion culling.

const INST_FLAG_BOUNDS_TRUSTED: u32 = 1u;
const INST_FLAG_SPLIT_MIRRORED: u32 = 2u;
const INST_FLAG_REVERSE_TILES: u32 = 4u;
const INST_FLAG_REVERSE_LANES: u32 = 8u;

const TILE_FLAG_FINITE: u32 = 1u;
const TILE_FLAG_HAS_NORMAL: u32 = 2u;
const TILE_FLAG_HAS_MIRRORED: u32 = 4u;

const TILE_OUTSIDE: u32 = 0u;
const TILE_STRADDLING: u32 = 1u;
const TILE_INSIDE_NORMAL: u32 = 2u;
const TILE_INSIDE_MIRRORED: u32 = 3u;

struct ColorInstGpu {
    offset: vec3<f32>,
    color: u32,
    scale: vec3<f32>,
    _pad: u32,
};

struct InstTileGpu {
    bmin: vec3<f32>,
    flags: u32,
    bmax: vec3<f32>,
    count: u32,
};

struct InstCullUniforms {
    view_proj: mat4x4<f32>,
    frustum: array<vec4<f32>, 6>,
    clip_planes: array<vec4<f32>, 6>,
    proto_min: vec3<f32>,
    frustum_count: u32,
    proto_max: vec3<f32>,
    clip_plane_count: u32,
    batch_offset_rel: vec3<f32>,
    instance_count: u32,
    active_w: u32,
    active_h: u32,
    normal_capacity: u32,
    flags: u32,
    dispatch_x_threads: u32,
    tile_count: u32,
    tile_wg_x: u32,
    _pad0: u32,
};

fn test_aabb_planes(
    u: InstCullUniforms,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> bool {
    if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) == 0u || !cull_bounds_finite(bmin, bmax)) {
        return true;
    }
    return cull_test_aabb_planes(
        bmin,
        bmax,
        u.frustum,
        u.frustum_count,
        u.clip_planes,
        u.clip_plane_count,
    );
}

// Returns 0 = completely outside, 1 = straddling, 2 = completely inside all planes.
fn classify_tile_planes(
    u: InstCullUniforms,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> u32 {
    if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) == 0u || !cull_bounds_finite(bmin, bmax)) {
        return 1u;
    }
    return cull_classify_aabb_planes(
        bmin,
        bmax,
        u.frustum,
        u.frustum_count,
        u.clip_planes,
        u.clip_plane_count,
    );
}
