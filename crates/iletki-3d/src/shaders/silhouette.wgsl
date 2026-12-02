// Screen-space silhouette outlines (`Scene3DLayer::set_silhouette`): a band of the configured
// width on the near side of every depth discontinuity of the resolved scene depth, where the
// neighbour is farther by more than `depth_ratio` or is background. Coverage follows the
// distance to that boundary, so the band is antialiased at any width.

struct SilhouetteUniform {
    // Outline RGBA in the colour target's space, straight alpha.
    color: vec4<f32>,
    // Band width in physical pixels, relative depth jump, search radius in pixels.
    width_px: f32,
    depth_ratio: f32,
    radius: i32,
    // Bit 0: perspective (linear depth is near / z); otherwise orthographic.
    flags: u32,
    // Perspective: (near, 0); orthographic: (far - near, view_height).
    depth_params: vec2<f32>,
    active_px: vec2<u32>,
};

@group(0) @binding(0)
__DEPTH_DECL__

@group(0) @binding(1)
var<uniform> sil: SilhouetteUniform;

@vertex
fn vs_silhouette(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

fn sil_depth(c: vec2<i32>) -> f32 {
    let max_c = vec2<i32>(sil.active_px) - vec2<i32>(1);
    let clamped = clamp(c, vec2<i32>(0), max_c);
    __DEPTH_LOAD__
}

// Eye-space distance for infinite Reversed-Z perspective depth (larger is farther).
fn sil_persp_linear(z: f32) -> f32 {
    return sil.depth_params.x / max(z, 1e-12);
}

@fragment
fn fs_silhouette(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let z = sil_depth(p);
    // Background pixels carry no outline: the band lies on the object.
    if (z <= 0.0) {
        discard;
    }
    let is_persp = (sil.flags & 1u) != 0u;
    let near_limit = select(
        sil.depth_params.y * sil.depth_ratio,
        sil_persp_linear(z) * (1.0 + sil.depth_ratio),
        is_persp,
    );
    var best = 1e9;
    let r = sil.radius;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            let d = length(vec2<f32>(f32(dx), f32(dy)));
            if (d >= best || (dx == 0 && dy == 0)) {
                continue;
            }
            let zq = sil_depth(p + vec2<i32>(dx, dy));
            let jumped = select(
                (z - zq) * sil.depth_params.x > near_limit,
                sil_persp_linear(zq) > near_limit,
                is_persp,
            );
            if (zq <= 0.0 || jumped) {
                best = d;
            }
        }
    }
    // The boundary lies half a pixel before the farther neighbour.
    let coverage = clamp(sil.width_px - (best - 0.5) + 0.5, 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }
    return vec4<f32>(sil.color.rgb, sil.color.a * coverage);
}
