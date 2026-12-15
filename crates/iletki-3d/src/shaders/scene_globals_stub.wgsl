// Fixed lighting and no palette, for pipelines without the `@group(3)` scene globals.

struct SceneLighting {
    key: vec4<f32>,
    fill: vec4<f32>,
    key_color: vec4<f32>,
    fill_color: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    up: vec4<f32>,
    params: vec4<u32>,
    ibl_zenith_exposure: vec4<f32>,
    ibl_horizon_intensity: vec4<f32>,
    ibl_ground_rough: vec4<f32>,
    ibl_modes: vec4<u32>,
};

fn iletki_lighting_is_custom() -> bool {
    return false;
}

fn iletki_ibl_enabled() -> bool {
    return false;
}

fn iletki_lighting() -> SceneLighting {
    return SceneLighting(
        vec4<f32>(0.45, 0.35, 0.82, 0.20),
        vec4<f32>(-0.6, -0.5, 0.3, 32.0),
        vec4<f32>(1.0, 1.0, 1.0, 0.48),
        vec4<f32>(1.0, 1.0, 1.0, 0.16),
        vec4<f32>(0.36, 0.36, 0.36, 0.07),
        vec4<f32>(0.22, 0.22, 0.22, 1.05),
        vec4<f32>(0.0, 0.0, 1.0, 0.72),
        vec4<u32>(0u, 0u, 1u, 0u),
        vec4<f32>(0.95, 0.98, 1.05, 1.0),
        vec4<f32>(0.55, 0.58, 0.62, 0.85),
        vec4<f32>(0.22, 0.21, 0.20, 0.45),
        vec4<u32>(0u, 0u, 2u, 0u),
    );
}

fn iletki_palette_color(c: vec4<f32>) -> vec4<f32> {
    return c;
}
