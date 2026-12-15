// Scene-wide lighting and palette bindings for `Scene3DLayer` (`@group(3)`).
// Pipelines that do not bind `@group(3)` use `scene_globals_stub.wgsl` instead.

struct SceneLighting {
    // xyz: unit direction toward the key light. w: headlight intensity.
    key: vec4<f32>,
    // xyz: unit direction toward the fill light. w: specular power.
    fill: vec4<f32>,
    // rgb: key light colour. w: key intensity.
    key_color: vec4<f32>,
    // rgb: fill light colour. w: fill intensity.
    fill_color: vec4<f32>,
    // rgb: sky ambient (colour times intensity). w: specular intensity.
    sky: vec4<f32>,
    // rgb: ground ambient (colour times intensity). w: maximum diffuse shade.
    ground: vec4<f32>,
    // xyz: unit hemisphere up axis. w: back-face tint.
    up: vec4<f32>,
    // x: 1 = custom lighting or studio IBL. y: palette length. z: palette texture width.
    // w: bit 0 = display-space shading (light scales stored sRGB values); bit 1 = headlight
    // and highlight along the view axis; bit 2 = view-space light directions.
    params: vec4<u32>,
    // xyz: linear IBL zenith color. w: linear exposure before tone mapping.
    ibl_zenith_exposure: vec4<f32>,
    // xyz: linear IBL horizon color. w: IBL intensity multiplier.
    ibl_horizon_intensity: vec4<f32>,
    // xyz: linear IBL ground color. w: default surface roughness for plain chunks.
    ibl_ground_rough: vec4<f32>,
    // x: 1 = studio IBL enabled. y: preset style ID. z: ToneMap mode.
    // w: bit 0 = view-space IBL frame, bits 16..31 = default metallic (unorm16).
    ibl_modes: vec4<u32>,
};

@group(3) @binding(0)
var<uniform> scene_lighting: SceneLighting;

@group(3) @binding(1)
var scene_palette: texture_2d<u32>;

fn iletki_lighting_is_custom() -> bool {
    return scene_lighting.params.x != 0u;
}

fn iletki_ibl_enabled() -> bool {
    return scene_lighting.ibl_modes.x != 0u;
}

fn iletki_lighting() -> SceneLighting {
    return scene_lighting;
}

// Decodes a little-endian palette index from `Unorm8x4` colour bytes and fetches its colour.
fn iletki_palette_color(c: vec4<f32>) -> vec4<f32> {
    let b = vec4<u32>(round(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    let index = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
    let width = max(scene_lighting.params.z, 1u);
    if (index >= scene_lighting.params.y) {
        // Out-of-range indices draw opaque mid grey.
        return vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0);
    }
    return vec4<f32>(textureLoad(scene_palette, vec2<u32>(index % width, index / width), 0))
        * (1.0 / 255.0);
}
