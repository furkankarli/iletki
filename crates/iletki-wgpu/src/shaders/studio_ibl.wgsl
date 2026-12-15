// Shared clean-room procedural HDR studio IBL and Fdez-Aguera (2019) multi-scattering GGX
// split-sum approximation (Karis EnvBRDF) reusable across `iletki-3d` and `iletki-pbr`.

// Karis analytic split-sum environment BRDF approximation returning `(scale, bias)`.
fn iletki_env_brdf_ab(roughness: f32, n_dot_v: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

struct IletkiIblWeights {
    spec_weight: vec3<f32>,
    diff_weight: vec3<f32>,
};

// Fdez-Aguera (2019) multi-scattering GGX energy compensation for split-sum IBL.
fn iletki_ibl_multi_scatter(
    f0: vec3<f32>,
    roughness: f32,
    n_dot_v: f32,
    metallic: f32,
) -> IletkiIblWeights {
    let ab = iletki_env_brdf_ab(roughness, n_dot_v);
    let f_ss = f0 * ab.x + vec3<f32>(ab.y);
    let e_ss = clamp(ab.x + ab.y, 0.0, 1.0);
    let e_ms = 1.0 - e_ss;
    let f_avg = f0 + (vec3<f32>(1.0) - f0) * (1.0 / 21.0);
    let f_ms = (e_ss * f_avg) / max(vec3<f32>(1.0) - e_ms * f_avg, vec3<f32>(1e-4));
    let f_ms_e_ms = f_ms * e_ms;
    let spec_weight = f_ss + f_ms_e_ms;
    let k_d = max(vec3<f32>(1.0) - spec_weight, vec3<f32>(0.0)) * (1.0 - metallic);
    return IletkiIblWeights(spec_weight, k_d);
}

// Evaluates the procedural HDR environment dome in direction `dir` filtered by `roughness`.
// `style`: `0=Studio`, `1=OutdoorSky`, `2=Warehouse`, `3=Custom`.
fn iletki_sample_procedural_env(
    dir: vec3<f32>,
    roughness: f32,
    up: vec3<f32>,
    zenith: vec3<f32>,
    horizon: vec3<f32>,
    ground: vec3<f32>,
    style: u32,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
) -> vec3<f32> {
    let h = clamp(dot(dir, up), -1.0, 1.0);
    let sky_t = pow(max(h, 0.0), mix(0.55, 0.85, roughness));
    let gnd_t = pow(max(-h, 0.0), 0.7);
    var col = select(mix(horizon, ground, gnd_t), mix(horizon, zenith, sky_t), h >= 0.0);

    let sharpness = mix(18.0, 1.5, roughness);
    if (style == 0u) {
        let key_dir = normalize(vec3<f32>(0.45, -0.55, 0.70));
        let rim_dir = normalize(vec3<f32>(-0.70, 0.45, 0.55));
        let k = pow(max(dot(dir, key_dir), 0.0), sharpness);
        let r = pow(max(dot(dir, rim_dir), 0.0), sharpness * 0.8);
        let top = smoothstep(0.45 - roughness * 0.35, 0.92, h);
        col = col
            + vec3<f32>(2.2, 2.05, 1.85) * k
            + vec3<f32>(0.9, 1.15, 1.5) * r
            + vec3<f32>(0.65) * top;
    } else if (style == 1u) {
        let s = pow(max(dot(dir, sun_dir), 0.0), mix(64.0, 4.0, roughness));
        col = col + sun_color * (s * 3.0);
    } else if (style == 2u) {
        let s1 = pow(max(dot(dir, normalize(vec3<f32>(0.35, 0.25, 0.90))), 0.0), sharpness * 1.4);
        let s2 = pow(max(dot(dir, normalize(vec3<f32>(-0.45, -0.30, 0.84))), 0.0), sharpness * 1.4);
        col = col + vec3<f32>(3.4, 3.3, 3.1) * (s1 + s2);
    }
    return col;
}
