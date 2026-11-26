// Screen-space Eye-Dome Lighting (EDL, Boucheny 2009) over Reversed-Z depth.
// Multiplies the resolved 1x scene color buffer in-place with zero intermediate VRAM allocations.

struct EdlUniforms {
    // Perspective: (near, 0.0); Ortho3D: (near, far - near).
    depth_params: vec2<f32>,
    active_px: vec2<u32>,
    strength: f32,
    radius_px: f32,
    is_perspective: u32,
    msaa_samples: u32,
};

@group(0) @binding(0)
var<uniform> edl: EdlUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(p[vid], 0.0, 1.0);
    return out;
}

fn linearize_rev_z(d: f32) -> f32 {
    if (edl.is_perspective != 0u) {
        return edl.depth_params.x / max(d, 1e-7);
    }
    return max(edl.depth_params.x + (1.0 - d) * edl.depth_params.y, 1e-5);
}

fn edl_shade_from_depths(d_center: f32, coord: vec2<i32>) -> vec4<f32> {
    // Background pixels (Reversed-Z clear = 0.0) stay bit-exact untouched.
    if (d_center <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let z_c = linearize_rev_z(d_center);
    let log_c = log2(max(z_c, 1e-6));
    let r = max(i32(round(edl.radius_px)), 1);
    let max_x = max(i32(edl.active_px.x) - 1, 0);
    let max_y = max(i32(edl.active_px.y) - 1, 0);

    var offsets = array<vec2<i32>, 8>(
        vec2<i32>(r, 0),
        vec2<i32>(-r, 0),
        vec2<i32>(0, r),
        vec2<i32>(0, -r),
        vec2<i32>(r, r),
        vec2<i32>(-r, r),
        vec2<i32>(r, -r),
        vec2<i32>(-r, -r),
    );

    var sum = 0.0;
    var count = 0.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let nc = clamp(coord + offsets[i], vec2<i32>(0, 0), vec2<i32>(max_x, max_y));
        let d_n = load_depth(nc);
        if (d_n > 0.0) {
            let z_n = linearize_rev_z(d_n);
            sum = sum + max(0.0, log_c - log2(max(z_n, 1e-6)));
            count = count + 1.0;
        }
    }
    if (count <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let response = sum / count;
    let shade = clamp(exp(-response * edl.strength * 2.5), 0.15, 1.0);
    return vec4<f32>(shade, shade, shade, 1.0);
}
