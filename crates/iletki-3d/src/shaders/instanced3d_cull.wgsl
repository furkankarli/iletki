// GPU compute culling for `InstancedMesh3DLayer`:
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

const VIS_PREV: u32 = 1u;
const VIS_DRAWN_P1: u32 = 2u;
const VIS_PASSED_FS: u32 = 4u;

const F32_ERR_SCALE: f32 = 1.9073486e-6;
const SECTION_TOLERANCE: f32 = 1e-4;

struct ColorInstGpu {
    offset_color: vec4<f32>,
    scale_pad: vec4<f32>,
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

fn bounds_finite(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let lim = 1e30;
    return all(abs(bmin) <= vec3<f32>(lim)) && all(abs(bmax) <= vec3<f32>(lim));
}

fn test_aabb_planes(
    u: InstCullUniforms,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> bool {
    if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) == 0u || !bounds_finite(bmin, bmax)) {
        return true;
    }
    let mag_xyz = max(abs(bmin), abs(bmax));
    for (var p: u32 = 0u; p < u.frustum_count; p = p + 1u) {
        let pl = u.frustum[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = mag * F32_ERR_SCALE + 1e-6;
        if (dot(pl.xyz, far) + pl.w + err < 0.0) {
            return false;
        }
    }
    for (var p: u32 = 0u; p < u.clip_plane_count; p = p + 1u) {
        let pl = u.clip_planes[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = (mag + SECTION_TOLERANCE) * F32_ERR_SCALE;
        if (dot(pl.xyz, far) + pl.w + err < -SECTION_TOLERANCE) {
            return false;
        }
    }
    return true;
}

// Returns 0 = completely outside, 1 = straddling, 2 = completely inside all planes.
fn classify_tile_planes(
    u: InstCullUniforms,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> u32 {
    if ((u.flags & INST_FLAG_BOUNDS_TRUSTED) == 0u || !bounds_finite(bmin, bmax)) {
        return 1u;
    }
    let mag_xyz = max(abs(bmin), abs(bmax));
    var all_inside = true;
    for (var p: u32 = 0u; p < u.frustum_count; p = p + 1u) {
        let pl = u.frustum[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = mag * F32_ERR_SCALE + 1e-6;
        if (dot(pl.xyz, far) + pl.w + err < 0.0) {
            return 0u;
        }
        let near = vec3<f32>(
            select(bmax.x, bmin.x, pl.x >= 0.0),
            select(bmax.y, bmin.y, pl.y >= 0.0),
            select(bmax.z, bmin.z, pl.z >= 0.0),
        );
        if (dot(pl.xyz, near) + pl.w - err < 0.0) {
            all_inside = false;
        }
    }
    for (var p: u32 = 0u; p < u.clip_plane_count; p = p + 1u) {
        let pl = u.clip_planes[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = (mag + SECTION_TOLERANCE) * F32_ERR_SCALE;
        if (dot(pl.xyz, far) + pl.w + err < -SECTION_TOLERANCE) {
            return 0u;
        }
        let near = vec3<f32>(
            select(bmax.x, bmin.x, pl.x >= 0.0),
            select(bmax.y, bmin.y, pl.y >= 0.0),
            select(bmax.z, bmin.z, pl.z >= 0.0),
        );
        if (dot(pl.xyz, near) + pl.w - err < SECTION_TOLERANCE) {
            all_inside = false;
        }
    }
    return select(1u, 2u, all_inside);
}
