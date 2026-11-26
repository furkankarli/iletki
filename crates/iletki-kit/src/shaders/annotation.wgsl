struct AnnotationUniform {
    viewport_logical: vec2<f32>,
    dpi_scale: f32,
    is_srgb: u32,
};

@group(0) @binding(0)
var<uniform> u: AnnotationUniform;

@group(0) @binding(1)
var sdf_tex: texture_2d<f32>;

@group(0) @binding(2)
var sdf_sampler: sampler;

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn to_target_color(c: vec3<f32>) -> vec3<f32> {
    if (u.is_srgb != 0u) {
        return vec3<f32>(
            srgb_to_linear_ch(c.r),
            srgb_to_linear_ch(c.g),
            srgb_to_linear_ch(c.b),
        );
    }
    return c;
}

fn logical_to_ndc(p: vec2<f32>) -> vec2<f32> {
    let vp = max(u.viewport_logical, vec2<f32>(1.0, 1.0));
    return vec2<f32>((p.x / vp.x) * 2.0 - 1.0, 1.0 - (p.y / vp.y) * 2.0);
}

struct ShapeIn {
    @location(0) pos_px: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct ShapeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_shape(in: ShapeIn) -> ShapeOut {
    var out: ShapeOut;
    let ndc = logical_to_ndc(in.pos_px);
    out.clip_pos = vec4<f32>(ndc, 0.995, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_shape(in: ShapeOut) -> @location(0) vec4<f32> {
    return vec4<f32>(to_target_color(in.color.rgb), in.color.a);
}

struct GlyphIn {
    @location(0) pos_px: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct GlyphOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_glyph(in: GlyphIn) -> GlyphOut {
    var out: GlyphOut;
    let ndc = logical_to_ndc(in.pos_px);
    out.clip_pos = vec4<f32>(ndc, 0.996, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_glyph(in: GlyphOut) -> @location(0) vec4<f32> {
    let sdf = textureSample(sdf_tex, sdf_sampler, in.uv).r;
    let w = max(fwidth(sdf) * 0.78, 0.035);
    let fill_a = smoothstep(0.50 - w, 0.50 + w, sdf);
    let halo_a = smoothstep(0.28 - w, 0.28 + w, sdf) * 0.55;
    let out_a = max(fill_a, halo_a) * in.color.a;
    if (out_a <= 0.01) {
        discard;
    }
    let halo_col = vec3<f32>(0.04, 0.06, 0.09);
    let rgb = mix(halo_col, to_target_color(in.color.rgb), fill_a);
    return vec4<f32>(rgb, out_a);
}
