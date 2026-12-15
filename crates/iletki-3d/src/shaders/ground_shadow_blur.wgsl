// Separable 1D Gaussian blur over the `R8Unorm` ground shadow coverage mask.

struct GroundBlurUniform {
    // Texel step along the blur axis: (1/res, 0) or (0, 1/res).
    step_uv: vec2<f32>,
    inv_two_sigma2: f32,
    radius: i32,
};

@group(0) @binding(0)
var<uniform> blur: GroundBlurUniform;

@group(0) @binding(1)
var src_tex: texture_2d<f32>;

@group(0) @binding(2)
var src_sampler: sampler;

struct BlurOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blur(@builtin(vertex_index) vid: u32) -> BlurOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: BlurOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_blur(in: BlurOut) -> @location(0) vec4<f32> {
    let r = clamp(blur.radius, 0, 40);
    var sum = textureSampleLevel(src_tex, src_sampler, in.uv, 0.0).r;
    var wsum = 1.0;
    for (var i = 1; i <= r; i = i + 1) {
        let fi = f32(i);
        let w = exp(-(fi * fi) * blur.inv_two_sigma2);
        let off = blur.step_uv * fi;
        let s0 = textureSampleLevel(src_tex, src_sampler, in.uv + off, 0.0).r;
        let s1 = textureSampleLevel(src_tex, src_sampler, in.uv - off, 0.0).r;
        sum = sum + (s0 + s1) * w;
        wsum = wsum + 2.0 * w;
    }
    return vec4<f32>(clamp(sum / max(wsum, 1e-6), 0.0, 1.0), 0.0, 0.0, 1.0);
}
