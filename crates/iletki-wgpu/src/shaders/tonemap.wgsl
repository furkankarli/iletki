// Shared clean-room display tone-mapping curves (AgX, Narkowicz ACES Filmic, Khronos PBR Neutral,
// and clamped Linear) plus sRGB/linear conversion helpers reusable across 3D and PBR pipelines.

fn iletki_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        iletki_srgb_to_linear_channel(c.r),
        iletki_srgb_to_linear_channel(c.g),
        iletki_srgb_to_linear_channel(c.b),
    );
}

fn iletki_linear_to_srgb_channel(c: f32) -> f32 {
    let x = max(c, 0.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn iletki_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        iletki_linear_to_srgb_channel(c.r),
        iletki_linear_to_srgb_channel(c.g),
        iletki_linear_to_srgb_channel(c.b),
    );
}

fn iletki_agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn iletki_tonemap_agx(val: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088, 1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118, 1.15107367),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = max(inset * max(val, vec3<f32>(0.0)), vec3<f32>(1e-6));
    v = clamp((log2(v) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    v = iletki_agx_contrast(v);
    v = clamp(outset * v, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(v, vec3<f32>(2.2));
}

fn iletki_tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn iletki_tonemap_pbr_neutral(col_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(col_in.r, min(col_in.g, col_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = max(col_in - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

// Applies exposure and the selected `ToneMap` mode (`0=AgX`, `1=Aces`, `2=PbrNeutral`, `3=Linear`).
fn iletki_apply_tonemap(hdr: vec3<f32>, exposure: f32, mode: u32) -> vec3<f32> {
    let exposed = max(hdr * exposure, vec3<f32>(0.0));
    if (mode == 0u) {
        return iletki_tonemap_agx(exposed);
    }
    if (mode == 1u) {
        return iletki_tonemap_aces(exposed);
    }
    if (mode == 2u) {
        return iletki_tonemap_pbr_neutral(exposed);
    }
    return clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
}
