// Shared GPU compute culling primitives (frustum, 6 clip planes, conservative normal cones,
// indirect draw descriptors, and two-phase visibility flags).

// 16 * f32::EPSILON matches the conservative CPU rounding margin across iletki layers.
const CULL_F32_ERR_SCALE: f32 = 1.9073486e-6;
const CULL_SECTION_TOLERANCE: f32 = 1e-4;

const CULL_VIS_PREV: u32 = 1u;
const CULL_VIS_DRAWN_P1: u32 = 2u;
const CULL_VIS_PASSED_FS: u32 = 4u;

struct DrawIndexedArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct DrawArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

fn cull_bounds_finite(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let lim = 1e30;
    return all(abs(bmin) <= vec3<f32>(lim)) && all(abs(bmax) <= vec3<f32>(lim));
}

// Conservative frustum + up to 6 section clip-plane AABB rejection test.
// Returns true if the AABB may intersect the visible half-space intersection.
fn cull_test_aabb_planes(
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    frustum: array<vec4<f32>, 6>,
    frustum_count: u32,
    clip_planes: array<vec4<f32>, 6>,
    clip_plane_count: u32,
) -> bool {
    let mag_xyz = max(abs(bmin), abs(bmax));
    for (var p: u32 = 0u; p < frustum_count; p = p + 1u) {
        let pl = frustum[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = mag * CULL_F32_ERR_SCALE + 1e-6;
        if (dot(pl.xyz, far) + pl.w + err < 0.0) {
            return false;
        }
    }
    for (var p: u32 = 0u; p < clip_plane_count; p = p + 1u) {
        let pl = clip_planes[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = (mag + CULL_SECTION_TOLERANCE) * CULL_F32_ERR_SCALE;
        if (dot(pl.xyz, far) + pl.w + err < -CULL_SECTION_TOLERANCE) {
            return false;
        }
    }
    return true;
}

// Conservative frustum + 6 clip-plane tile classification:
// 0u = completely outside, 1u = straddling at least one plane, 2u = completely inside all planes.
fn cull_classify_aabb_planes(
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    frustum: array<vec4<f32>, 6>,
    frustum_count: u32,
    clip_planes: array<vec4<f32>, 6>,
    clip_plane_count: u32,
) -> u32 {
    let mag_xyz = max(abs(bmin), abs(bmax));
    var all_inside = true;
    for (var p: u32 = 0u; p < frustum_count; p = p + 1u) {
        let pl = frustum[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = mag * CULL_F32_ERR_SCALE + 1e-6;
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
    for (var p: u32 = 0u; p < clip_plane_count; p = p + 1u) {
        let pl = clip_planes[p];
        let far = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        let mag = abs(pl.x) * mag_xyz.x + abs(pl.y) * mag_xyz.y + abs(pl.z) * mag_xyz.z + abs(pl.w);
        let err = (mag + CULL_SECTION_TOLERANCE) * CULL_F32_ERR_SCALE;
        if (dot(pl.xyz, far) + pl.w + err < -CULL_SECTION_TOLERANCE) {
            return 0u;
        }
        let near = vec3<f32>(
            select(bmax.x, bmin.x, pl.x >= 0.0),
            select(bmax.y, bmin.y, pl.y >= 0.0),
            select(bmax.z, bmin.z, pl.z >= 0.0),
        );
        if (dot(pl.xyz, near) + pl.w - err < CULL_SECTION_TOLERANCE) {
            all_inside = false;
        }
    }
    return select(1u, 2u, all_inside);
}

// Conservative cluster normal-cone backface test matching `iletki_wgpu::cull::ClusterInfo`.
// Returns true ONLY when every triangle in the cluster is provably strictly backfacing.
fn cull_test_normal_cone_backfacing(
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    cone_axis: vec3<f32>,
    cone_cutoff: f32,
    cone_radius_cos: f32,
    abs_scale: f32,
    cam_forward: vec3<f32>,
    is_perspective: bool,
) -> bool {
    if (cone_cutoff >= 1.0) {
        return false;
    }
    if (is_perspective) {
        let center_rel = (bmin + bmax) * 0.5;
        return dot(center_rel, cone_axis)
            > length(center_rel) * cone_cutoff + cone_radius_cos * abs_scale;
    }
    return dot(cam_forward, cone_axis) > cone_cutoff;
}
