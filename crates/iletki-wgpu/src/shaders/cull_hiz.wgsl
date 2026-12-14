// Conservative full-resolution 1x1 Reversed-Z Hi-Z occlusion tests matching `hiz.rs`.

struct CullHizDual {
    face: bool,
    edge: bool,
};

// Samples the conservative minimum Reversed-Z depth over an NDC rect in the full-resolution 1x1
// power-of-two Hi-Z pyramid using up to a 4x4 fine texel footprint with early-out once `hiz_min <= stop_z`.
fn cull_sample_hiz_min(
    hiz_tex: texture_2d<f32>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    active_w: u32,
    active_h: u32,
    stop_z: f32,
) -> f32 {
    let u0 = clamp(min_x * 0.5 + 0.5, 0.0, 1.0);
    let u1 = clamp(max_x * 0.5 + 0.5, 0.0, 1.0);
    let v0 = clamp(0.5 - max_y * 0.5, 0.0, 1.0);
    let v1 = clamp(0.5 - min_y * 0.5, 0.0, 1.0);
    let px0 = u32(max(floor(u0 * f32(active_w) - 0.05), 0.0));
    let py0 = u32(max(floor(v0 * f32(active_h) - 0.05), 0.0));
    let px1 = min(u32(floor(u1 * f32(active_w) + 0.05)), active_w - 1u);
    let py1 = min(u32(floor(v1 * f32(active_h) + 0.05)), active_h - 1u);

    let max_mip = max(textureNumLevels(hiz_tex), 1u) - 1u;
    let span = max(px1 - px0, py1 - py0);
    var mip: u32 = min(select(0u, 30u - countLeadingZeros(span), span > 3u), max_mip);
    if (mip < max_mip
        && (((px1 >> mip) - (px0 >> mip)) > 3u || ((py1 >> mip) - (py0 >> mip)) > 3u))
    {
        mip = mip + 1u;
    }
    let tx0 = i32(px0 >> mip);
    let tx1 = i32(px1 >> mip);
    let ty0 = i32(py0 >> mip);
    let ty1 = i32(py1 >> mip);

    var hiz_min = 1.0;
    for (var ty: i32 = ty0; ty <= ty1; ty = ty + 1) {
        for (var tx: i32 = tx0; tx <= tx1; tx = tx + 1) {
            let d = textureLoad(hiz_tex, vec2<i32>(tx, ty), i32(mip)).r;
            hiz_min = min(hiz_min, d);
            if (hiz_min <= stop_z) {
                break;
            }
        }
        if (hiz_min <= stop_z) {
            break;
        }
    }
    return hiz_min;
}

// Conservative single-object Reversed-Z Hi-Z visibility test for a camera-relative AABB.
fn cull_test_hiz_aabb(
    hiz_tex: texture_2d<f32>,
    view_proj: mat4x4<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    active_w: u32,
    active_h: u32,
) -> bool {
    var min_x = 1e30;
    var max_x = -1e30;
    var min_y = 1e30;
    var max_y = -1e30;
    var max_z = -1e30;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (c & 1u) != 0u),
            select(bmin.y, bmax.y, (c & 2u) != 0u),
            select(bmin.z, bmax.z, (c & 4u) != 0u),
        );
        let clip = view_proj * vec4<f32>(corner, 1.0);
        if (clip.w <= 1e-6 || clip.z > clip.w) {
            return true;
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

    if (max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 || max_z < 0.0) {
        return false;
    }
    let obj_z = max(max_z, 0.0) * 1.0002 + 1e-6;
    let hiz_min = cull_sample_hiz_min(
        hiz_tex,
        min_x,
        max_x,
        min_y,
        max_y,
        active_w,
        active_h,
        obj_z,
    );
    return obj_z >= hiz_min;
}

// Conservative dual face + depth-biased edge Reversed-Z Hi-Z visibility test with explicit
// edge depth pull-in (`edge_pull_mul`, `edge_pull_add`) matching the active edge shader.
fn cull_test_hiz_aabb_dual_pull(
    hiz_tex: texture_2d<f32>,
    view_proj: mat4x4<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    active_w: u32,
    active_h: u32,
    has_edges: bool,
    edge_pull_mul: f32,
    edge_pull_add: f32,
) -> CullHizDual {
    var min_x = 1e30;
    var max_x = -1e30;
    var min_y = 1e30;
    var max_y = -1e30;
    var max_face_z = -1e30;
    var max_edge_z = -1e30;

    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(bmin.x, bmax.x, (c & 1u) != 0u),
            select(bmin.y, bmax.y, (c & 2u) != 0u),
            select(bmin.z, bmax.z, (c & 4u) != 0u),
        );
        let clip = view_proj * vec4<f32>(corner, 1.0);
        if (clip.w <= 1e-6 || clip.z > clip.w) {
            return CullHizDual(true, true);
        }
        let inv_w = 1.0 / clip.w;
        let nx = clip.x * inv_w;
        let ny = clip.y * inv_w;
        let nz = clip.z * inv_w;
        let edge_nz = min((clip.z * edge_pull_mul + edge_pull_add) * inv_w, 1.0);
        min_x = min(min_x, nx);
        max_x = max(max_x, nx);
        min_y = min(min_y, ny);
        max_y = max(max_y, ny);
        max_face_z = max(max_face_z, nz);
        max_edge_z = max(max_edge_z, edge_nz);
    }

    if (max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 || max_edge_z < 0.0) {
        return CullHizDual(false, false);
    }
    let face_z = max(max_face_z, 0.0) * 1.0002 + 1e-6;
    let edge_z = max(max_edge_z, 0.0) * 1.0002 + 1e-6;
    let stop_z = select(face_z, min(face_z, edge_z), has_edges);
    let hiz_min = cull_sample_hiz_min(
        hiz_tex,
        min_x,
        max_x,
        min_y,
        max_y,
        active_w,
        active_h,
        stop_z,
    );
    return CullHizDual(face_z >= hiz_min, edge_z >= hiz_min);
}

// Conservative dual face + depth-biased edge Reversed-Z Hi-Z visibility test in a single pass.
fn cull_test_hiz_aabb_dual(
    hiz_tex: texture_2d<f32>,
    view_proj: mat4x4<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    active_w: u32,
    active_h: u32,
    has_edges: bool,
) -> CullHizDual {
    return cull_test_hiz_aabb_dual_pull(
        hiz_tex,
        view_proj,
        bmin,
        bmax,
        active_w,
        active_h,
        has_edges,
        1.0008,
        1e-5,
    );
}
