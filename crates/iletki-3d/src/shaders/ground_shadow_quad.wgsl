// Alpha-blended ground shadow quad drawn on `dot(p, up) = height` after opaque geometry.

struct GroundQuadUniform {
    // xyz = (plane_center - camera_pos), w = opacity.
    center_rel: vec4<f32>,
    // xyz = right * half_extent, w = 0.0.
    right_half: vec4<f32>,
    // xyz = forward * half_extent, w = 0.0.
    forward_half: vec4<f32>,
};

@group(1) @binding(0)
var<uniform> quad: GroundQuadUniform;

@group(1) @binding(1)
var shadow_tex: texture_2d<f32>;

@group(1) @binding(2)
var shadow_sampler: sampler;

struct GroundQuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// The selection target is `Rg16Uint` (a slot ID split into two 16-bit halves). The pipeline
// masks it, so the shadow never changes a selection; the output only has to match the target.
struct GroundQuadSelectOut {
    @location(0) color: vec4<f32>,
    @location(1) select_id: vec2<u32>,
};

@vertex
fn vs_ground_shadow(@builtin(vertex_index) vid: u32) -> GroundQuadOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vid];
    let world_rel =
        quad.center_rel.xyz + quad.right_half.xyz * c.x + quad.forward_half.xyz * c.y;
    var out: GroundQuadOut;
    out.clip_pos = iletki_camera.view_proj_rel * vec4<f32>(world_rel, 1.0);
    out.uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    return out;
}

fn eval_ground_shadow(uv: vec2<f32>) -> vec4<f32> {
    let coverage = textureSample(shadow_tex, shadow_sampler, uv).r;
    let alpha = clamp(coverage * quad.center_rel.w, 0.0, 1.0);
    if (alpha <= 1e-4) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, alpha);
}

@fragment
fn fs_ground_shadow(in: GroundQuadOut) -> @location(0) vec4<f32> {
    return eval_ground_shadow(in.uv);
}

@fragment
fn fs_ground_shadow_select(in: GroundQuadOut) -> GroundQuadSelectOut {
    var out: GroundQuadSelectOut;
    out.color = eval_ground_shadow(in.uv);
    out.select_id = vec2<u32>(0u);
    return out;
}
