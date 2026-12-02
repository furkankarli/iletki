// Screen-space contact shadow ray march toward the scene key light (`ContactShadowConfig`).
// Runs in `PostSceneResolved` over the resolved Reversed-Z depth buffer with multiplicative blend.

struct ContactShadowUniform {
    // Perspective: (tan_x, tan_y); Ortho3D: (half_w_world, half_h_world).
    proj_xy: vec2<f32>,
    // Perspective: (near, 0.0); Ortho3D: (far, far - near).
    depth_params: vec2<f32>,
    // Unit direction toward the key light in right-handed camera space (+X right, +Y up, -Z forward).
    light_dir_view: vec4<f32>,
    // (strength, max_distance, thickness, bias).
    params: vec4<f32>,
    // Active physical viewport dimensions [aw, ah].
    active_px: vec2<u32>,
    // Ray march step count [1..=32].
    steps: u32,
    // Bit 0: is_perspective.
    flags: u32,
};

@group(0) @binding(0)
var<uniform> cs: ContactShadowUniform;

@vertex
fn vs_contact_shadow(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

fn cs_linear_depth(z_rev: f32) -> f32 {
    if ((cs.flags & 1u) != 0u) {
        return cs.depth_params.x / max(z_rev, 1e-6);
    }
    return cs.depth_params.x - z_rev * cs.depth_params.y;
}

fn cs_view_pos(px_center: vec2<f32>, d: f32) -> vec3<f32> {
    let aw = max(f32(cs.active_px.x), 1.0);
    let ah = max(f32(cs.active_px.y), 1.0);
    let uv = px_center / vec2<f32>(aw, ah);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    if ((cs.flags & 1u) != 0u) {
        return vec3<f32>(ndc.x * cs.proj_xy.x * d, ndc.y * cs.proj_xy.y * d, -d);
    }
    return vec3<f32>(ndc.x * cs.proj_xy.x, ndc.y * cs.proj_xy.y, -d);
}

fn cs_load_clamped(p: vec2<i32>, max_coord: vec2<i32>) -> f32 {
    return cs_depth_at(clamp(p, vec2<i32>(0, 0), max_coord));
}

fn cs_estimate_normal(coord: vec2<i32>, max_coord: vec2<i32>, pos_c: vec3<f32>) -> vec3<f32> {
    let zl = cs_load_clamped(coord + vec2<i32>(-1, 0), max_coord);
    let zr = cs_load_clamped(coord + vec2<i32>(1, 0), max_coord);
    let zu = cs_load_clamped(coord + vec2<i32>(0, -1), max_coord);
    let zd = cs_load_clamped(coord + vec2<i32>(0, 1), max_coord);

    var dx = vec3<f32>(1.0, 0.0, 0.0);
    let has_l = zl > 0.0;
    let has_r = zr > 0.0;
    if (has_l && has_r) {
        let pl = cs_view_pos(vec2<f32>(coord + vec2<i32>(-1, 0)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zl));
        let pr = cs_view_pos(vec2<f32>(coord + vec2<i32>(1, 0)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zr));
        let dl = pos_c - pl;
        let dr = pr - pos_c;
        dx = select(dr, dl, abs(dl.z) < abs(dr.z));
    } else if (has_r) {
        let pr = cs_view_pos(vec2<f32>(coord + vec2<i32>(1, 0)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zr));
        dx = pr - pos_c;
    } else if (has_l) {
        let pl = cs_view_pos(vec2<f32>(coord + vec2<i32>(-1, 0)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zl));
        dx = pos_c - pl;
    }

    var dy = vec3<f32>(0.0, 1.0, 0.0);
    let has_u = zu > 0.0;
    let has_d = zd > 0.0;
    if (has_u && has_d) {
        let pu = cs_view_pos(vec2<f32>(coord + vec2<i32>(0, -1)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zu));
        let pd = cs_view_pos(vec2<f32>(coord + vec2<i32>(0, 1)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zd));
        let du = pu - pos_c;
        let dd = pos_c - pd;
        dy = select(dd, du, abs(du.z) < abs(dd.z));
    } else if (has_u) {
        let pu = cs_view_pos(vec2<f32>(coord + vec2<i32>(0, -1)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zu));
        dy = pu - pos_c;
    } else if (has_d) {
        let pd = cs_view_pos(vec2<f32>(coord + vec2<i32>(0, 1)) + vec2<f32>(0.5, 0.5), cs_linear_depth(zd));
        dy = pos_c - pd;
    }

    let n = cross(dx, dy);
    let len = length(n);
    if (len > 1e-6) {
        let unit = n / len;
        return select(-unit, unit, unit.z >= 0.0);
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

@fragment
fn fs_contact_shadow(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let aw = i32(cs.active_px.x);
    let ah = i32(cs.active_px.y);
    if (p.x < 0 || p.y < 0 || p.x >= aw || p.y >= ah) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let z0 = cs_depth_at(p);
    if (z0 <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let strength = cs.params.x;
    let max_dist = cs.params.y;
    let cfg_thickness = cs.params.z;
    let bias = cs.params.w;
    let steps = clamp(cs.steps, 1u, 32u);
    if (strength <= 0.0 || max_dist <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let d0 = cs_linear_depth(z0);
    let pos0 = cs_view_pos(vec2<f32>(p) + vec2<f32>(0.5, 0.5), d0);
    let max_coord = vec2<i32>(aw - 1, ah - 1);
    let normal_v = cs_estimate_normal(p, max_coord, pos0);
    let light_dir = cs.light_dir_view.xyz;

    let is_persp = (cs.flags & 1u) != 0u;
    let px_world = select(
        (2.0 * cs.proj_xy.y) / max(f32(ah), 1.0),
        (2.0 * cs.proj_xy.y * d0) / max(f32(ah), 1.0),
        is_persp,
    );
    let normal_bias = max(bias, px_world * 0.75);
    let depth_eps = max(bias * 0.5, px_world * 0.45);
    let thickness = max(cfg_thickness, px_world * 2.5);
    let ray_origin = pos0 + normal_v * normal_bias;

    let fw = f32(aw);
    let fh = f32(ah);
    let inv_steps = 1.0 / f32(steps);
    var occlusion = 0.0;

    for (var i = 1u; i <= steps; i = i + 1u) {
        let t = f32(i) * inv_steps;
        let dist = bias + max_dist * t;
        let q = ray_origin + light_dir * dist;
        let ray_d = -q.z;
        if (is_persp && ray_d <= cs.depth_params.x) {
            break;
        }
        var ndc: vec2<f32>;
        if (is_persp) {
            ndc = vec2<f32>(
                q.x / max(cs.proj_xy.x * ray_d, 1e-6),
                q.y / max(cs.proj_xy.y * ray_d, 1e-6),
            );
        } else {
            ndc = vec2<f32>(
                q.x / max(cs.proj_xy.x, 1e-6),
                q.y / max(cs.proj_xy.y, 1e-6),
            );
        }
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) {
            break;
        }
        let sp = vec2<i32>(i32(uv.x * fw), i32(uv.y * fh));
        if (sp.x == p.x && sp.y == p.y) {
            continue;
        }
        let sz = cs_depth_at(clamp(sp, vec2<i32>(0, 0), max_coord));
        if (sz <= 0.0) {
            continue;
        }
        let sample_d = cs_linear_depth(sz);
        let delta = ray_d - sample_d;
        if (delta > depth_eps && delta < thickness) {
            let dist_fade = 1.0 - smoothstep(0.65, 1.0, t);
            let thick_fade = 1.0 - smoothstep(thickness * 0.7, thickness, delta);
            occlusion = max(occlusion, dist_fade * thick_fade);
        }
    }

    let factor = clamp(1.0 - occlusion * strength, 0.0, 1.0);
    return vec4<f32>(factor, factor, factor, 1.0);
}
