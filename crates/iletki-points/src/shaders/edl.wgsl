// Screen-space Eye-Dome Lighting (EDL, Boucheny 2009) over Reversed-Z depth.
// Multiplies the resolved 1x scene color buffer in-place, discarding background and flat pixels
// to avoid unnecessary color read-modify-write blends.

struct EdlUniforms {
    // Perspective: (near, log2(near) + EDL_LOG_BIAS); Ortho3D: (near, far - near).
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

// Shifts finite log2(depth) strictly above 0.0 (log2(1e-6) + 32.0 > 12.0), leaving 0.0 as an
// exact sentinel for untouched background pixels.
const EDL_LOG_BIAS: f32 = 32.0;
const EDL_LOG_MIN: f32 = 12.068426;  // log2(1e-6) + 32.0
const EDL_LOG_MAX: f32 = 131.65784;  // log2(1e30) + 32.0

fn encode_log_depth(d: f32) -> f32 {
    if (d <= 0.0) {
        return 0.0;
    }
    if (edl.is_perspective != 0u) {
        // log2(near / max(d, 1e-7)) + 32.0 = (log2(near) + 32.0) - log2(max(d, 1e-7)) (0 divs).
        return clamp(edl.depth_params.y - log2(max(d, 1e-7)), EDL_LOG_MIN, EDL_LOG_MAX);
    }
    let z = max(edl.depth_params.x + (1.0 - d) * edl.depth_params.y, 1e-5);
    return log2(clamp(z, 1e-6, 1e30)) + EDL_LOG_BIAS;
}
