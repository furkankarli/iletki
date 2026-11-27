// Camera-relative Reversed-Z Metallic-Roughness Cook-Torrance GGX PBR shader with:
// - Compact 32 B GPU vertex streams (12 B position + 20 B octahedral normal/tangent + UV + RGBA8)
// - Uniform-gated material texture sampling (zero wasted TMU fetches on untextured materials)
// - Separate unclipped (full hardware Early-Z) and clipped fragment entry points
// - Procedural HDR IBL (Studio / OutdoorSky / Warehouse / Custom) + Karis EnvBRDF approximation
// - Opt-in 3-cascade camera-relative Directional CSM with 3x3 PCF filtering
// - AgX, ACES Filmic, Khronos PBR Neutral, and Linear tone mapping
// - 6 section clip planes and 64-bit GPU picking (uniform per-mesh or per-vertex)

const PI: f32 = 3.14159265359;
const OBJ_FLAG_VISIBLE: u32 = 1u;
const OBJ_FLAG_UNIFORM_PICK: u32 = 4u;

struct PbrEnvUniforms {
    light_vp_0: mat4x4<f32>,
    light_vp_1: mat4x4<f32>,
    light_vp_2: mat4x4<f32>,
    sun_to_light_and_intensity: vec4<f32>,
    sun_color_and_ibl: vec4<f32>,
    up_and_exposure: vec4<f32>,
    cam_fwd_and_bias: vec4<f32>,
    zenith_and_nbias: vec4<f32>,
    horizon_and_sres: vec4<f32>,
    ground_and_pad: vec4<f32>,
    cascade_splits: vec4<f32>,
    cascade_texels: vec4<f32>,
    modes: vec4<u32>,
};

struct PbrMaterialUniforms {
    base_color: vec4<f32>,
    emissive_and_normal_scale: vec4<f32>,
    // x = metallic, y = roughness, z = occlusion_strength
    factors: vec4<f32>,
    // x bits: 0=normal, 1=base_color, 2=metallic_roughness, 3=occlusion, 4=emissive
    flags: vec4<u32>,
};

@group(1) @binding(0)
var<uniform> env: PbrEnvUniforms;
@group(1) @binding(1)
var shadow_atlas: texture_depth_2d;
@group(1) @binding(2)
var shadow_cmp: sampler_comparison;

@group(2) @binding(0)
var<uniform> mat: PbrMaterialUniforms;
@group(2) @binding(1)
var base_color_tex: texture_2d<f32>;
@group(2) @binding(2)
var mr_tex: texture_2d<f32>;
@group(2) @binding(3)
var normal_tex: texture_2d<f32>;
@group(2) @binding(4)
var occlusion_tex: texture_2d<f32>;
@group(2) @binding(5)
var emissive_tex: texture_2d<f32>;
@group(2) @binding(6)
var mat_sampler: sampler;

struct VertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal_oct: vec2<f32>,
    @location(2) tangent_packed: u32,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
};

struct PickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) @interpolate(flat) pick_id: vec2<u32>,
};

struct MaterialSamples {
    base_color: vec4<f32>,
    mr: vec4<f32>,
    normal_raw: vec3<f32>,
    ao: f32,
    emissive: vec3<f32>,
};

fn decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    v.x = v.x + select(t, -t, v.x >= 0.0);
    v.y = v.y + select(t, -t, v.y >= 0.0);
    return normalize(v);
}

fn decode_oct_tangent(packed: u32) -> vec4<f32> {
    let sign_w = select(1.0, -1.0, (packed & 1u) != 0u);
    let qx = clamp(f32((packed & 0xffffu) >> 1u) * (1.0 / 16383.0) - 1.0, -1.0, 1.0);
    let qy = clamp(f32(packed >> 16u) * (1.0 / 32767.0) - 1.0, -1.0, 1.0);
    return vec4<f32>(decode_oct_normal(vec2<f32>(qx, qy)), sign_w);
}

fn build_vert_out(
    in: VertIn,
    offset_rel: vec3<f32>,
    scale: vec3<f32>,
    visible: bool,
) -> VertOut {
    let pos_rel = in.position * scale + offset_rel;
    let inv_s = vec3<f32>(
        select(1.0, 1.0 / scale.x, abs(scale.x) > 1e-12),
        select(1.0, 1.0 / scale.y, abs(scale.y) > 1e-12),
        select(1.0, 1.0 / scale.z, abs(scale.z) > 1e-12),
    );
    let det = scale.x * scale.y * scale.z;
    let raw_n = decode_oct_normal(in.normal_oct);
    let n_scaled = normalize(raw_n * inv_s);
    // Mirrored transforms reverse winding (`front_facing`), so negate VS normal so the FS
    // `if (!front_facing) { n_geom = -n_geom; }` restores the exact outward geometric normal.
    let out_n = select(n_scaled, -n_scaled, det < 0.0);

    let raw_t = decode_oct_tangent(in.tangent_packed);
    let t_vec = raw_t.xyz * scale;
    let t_len = length(t_vec);
    let t_dir = select(raw_t.xyz, t_vec / t_len, t_len > 1e-6);
    let t_w = select(raw_t.w, -raw_t.w, det < 0.0);

    var out: VertOut;
    out.clip_pos = select(vec4<f32>(2.0, 2.0, 2.0, 1.0), iletki_project_3d(pos_rel), visible);
    out.pos_rel = pos_rel;
    out.normal = out_n;
    out.tangent = vec4<f32>(t_dir, t_w);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

fn build_pick_out(
    position: vec3<f32>,
    offset_rel: vec3<f32>,
    scale: vec3<f32>,
    visible: bool,
    pick_id: vec2<u32>,
) -> PickOut {
    let pos_rel = position * scale + offset_rel;
    var out: PickOut;
    out.clip_pos = select(vec4<f32>(2.0, 2.0, 2.0, 1.0), iletki_project_3d(pos_rel), visible);
    out.pos_rel = pos_rel;
    out.pick_id = pick_id;
    return out;
}

@fragment
fn fs_pick_unclipped(in: PickOut) -> @location(0) vec2<u32> {
    return in.pick_id;
}

@fragment
fn fs_pick_clipped(in: PickOut) -> @location(0) vec2<u32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return in.pick_id;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        iletki_srgb_to_linear_channel(c.r),
        iletki_srgb_to_linear_channel(c.g),
        iletki_srgb_to_linear_channel(c.b),
    );
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = max(c, 0.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(c.r),
        linear_to_srgb_channel(c.g),
        linear_to_srgb_channel(c.b),
    );
}

fn d_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / (PI * max(d * d, 1e-7));
}

fn v_smith_ggx(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-6);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

fn env_brdf_approx(f0: vec3<f32>, roughness: f32, n_dot_v: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + vec3<f32>(ab.y);
}

fn sample_procedural_env(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let up = env.up_and_exposure.xyz;
    let h = clamp(dot(dir, up), -1.0, 1.0);
    let zenith = env.zenith_and_nbias.xyz;
    let horizon = env.horizon_and_sres.xyz;
    let ground = env.ground_and_pad.xyz;

    let sky_t = pow(max(h, 0.0), mix(0.55, 0.85, roughness));
    let gnd_t = pow(max(-h, 0.0), 0.7);
    var col = select(mix(horizon, ground, gnd_t), mix(horizon, zenith, sky_t), h >= 0.0);

    let style = env.modes.y;
    let sharpness = mix(18.0, 1.5, roughness);
    if (style == 0u) {
        let key_dir = normalize(vec3<f32>(0.45, -0.55, 0.70));
        let rim_dir = normalize(vec3<f32>(-0.70, 0.45, 0.55));
        let k = pow(max(dot(dir, key_dir), 0.0), sharpness);
        let r = pow(max(dot(dir, rim_dir), 0.0), sharpness * 0.8);
        let top = smoothstep(0.45 - roughness * 0.35, 0.92, h);
        col = col + vec3<f32>(2.2, 2.05, 1.85) * k + vec3<f32>(0.9, 1.15, 1.5) * r + vec3<f32>(0.65) * top;
    } else if (style == 1u) {
        let s = pow(max(dot(dir, env.sun_to_light_and_intensity.xyz), 0.0), mix(64.0, 4.0, roughness));
        col = col + env.sun_color_and_ibl.xyz * (s * 3.0);
    } else if (style == 2u) {
        let s1 = pow(max(dot(dir, normalize(vec3<f32>(0.35, 0.25, 0.90))), 0.0), sharpness * 1.4);
        let s2 = pow(max(dot(dir, normalize(vec3<f32>(-0.45, -0.30, 0.84))), 0.0), sharpness * 1.4);
        col = col + vec3<f32>(3.4, 3.3, 3.1) * (s1 + s2);
    }
    return col;
}

fn sample_shadow_cascade(pos_rel: vec3<f32>, n: vec3<f32>, cascade: u32) -> f32 {
    var vp = env.light_vp_0;
    var texel_world = env.cascade_texels.x;
    if (cascade == 1u) {
        vp = env.light_vp_1;
        texel_world = env.cascade_texels.y;
    } else if (cascade == 2u) {
        vp = env.light_vp_2;
        texel_world = env.cascade_texels.z;
    }
    let biased_pos = pos_rel + n * (env.zenith_and_nbias.w * texel_world);
    let clip = vp * vec4<f32>(biased_pos, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let tile_u = ndc.x * 0.5 + 0.5;
    let tile_v = 0.5 - ndc.y * 0.5;
    let ref_depth = ndc.z - env.cam_fwd_and_bias.w;
    if (tile_u <= 0.002 || tile_u >= 0.998 || tile_v <= 0.002 || tile_v >= 0.998 || ref_depth <= 0.0 || ref_depth >= 1.0) {
        return 1.0;
    }

    let res = max(env.horizon_and_sres.w, 256.0);
    let du = 1.0 / (res * 3.0);
    let dv = 1.0 / res;
    let base_u = (f32(cascade) + tile_u) / 3.0;
    let base_v = tile_v;

    var vis = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let uv = vec2<f32>(
                clamp(base_u + f32(dx) * du, (f32(cascade) + 0.001) / 3.0, (f32(cascade + 1u) - 0.001) / 3.0),
                clamp(base_v + f32(dy) * dv, 0.001, 0.999),
            );
            vis = vis + textureSampleCompareLevel(shadow_atlas, shadow_cmp, uv, ref_depth);
        }
    }
    return vis / 9.0;
}

fn eval_shadow(pos_rel: vec3<f32>, n: vec3<f32>) -> f32 {
    if (env.modes.z == 0u) {
        return 1.0;
    }
    let view_depth = max(dot(pos_rel, env.cam_fwd_and_bias.xyz), 0.0);
    if (view_depth > env.cascade_splits.z) {
        return 1.0;
    }
    var cascade: u32 = 2u;
    if (view_depth < env.cascade_splits.x) {
        cascade = 0u;
    } else if (view_depth < env.cascade_splits.y) {
        cascade = 1u;
    }
    return sample_shadow_cascade(pos_rel, n, cascade);
}

fn agx_default_contrast(x: vec3<f32>) -> vec3<f32> {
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

fn tonemap_agx(val: vec3<f32>) -> vec3<f32> {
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
    v = agx_default_contrast(v);
    v = clamp(outset * v, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(v, vec3<f32>(2.2));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_pbr_neutral(col_in: vec3<f32>) -> vec3<f32> {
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

fn apply_tonemap(hdr: vec3<f32>) -> vec3<f32> {
    let exposed = max(hdr * env.up_and_exposure.w, vec3<f32>(0.0));
    if (env.modes.x == 0u) {
        return tonemap_agx(exposed);
    }
    if (env.modes.x == 1u) {
        return tonemap_aces(exposed);
    }
    if (env.modes.x == 2u) {
        return tonemap_pbr_neutral(exposed);
    }
    return clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Uniform-control-flow material texture sampler (skips dummy textures when material flags == 0).
fn sample_material_textures(uv: vec2<f32>) -> MaterialSamples {
    let f = mat.flags.x;
    var s: MaterialSamples;
    s.base_color = vec4<f32>(1.0);
    s.mr = vec4<f32>(1.0);
    s.normal_raw = vec3<f32>(0.5, 0.5, 1.0);
    s.ao = 1.0;
    s.emissive = vec3<f32>(1.0);
    if ((f & 2u) != 0u) {
        s.base_color = textureSample(base_color_tex, mat_sampler, uv);
    }
    if ((f & 4u) != 0u) {
        s.mr = textureSample(mr_tex, mat_sampler, uv);
    }
    if ((f & 1u) != 0u) {
        s.normal_raw = textureSample(normal_tex, mat_sampler, uv).xyz;
    }
    if ((f & 8u) != 0u) {
        s.ao = textureSample(occlusion_tex, mat_sampler, uv).r;
    }
    if ((f & 16u) != 0u) {
        s.emissive = textureSample(emissive_tex, mat_sampler, uv).rgb;
    }
    return s;
}

fn shade_pbr(in: VertOut, front_facing: bool, samples: MaterialSamples) -> vec4<f32> {
    var n_geom = normalize(in.normal);
    if (!front_facing) {
        n_geom = -n_geom;
    }

    var n = n_geom;
    if ((mat.flags.x & 1u) != 0u) {
        let map_n = samples.normal_raw * 2.0 - vec3<f32>(1.0);
        let scaled_n = normalize(vec3<f32>(
            map_n.x * mat.emissive_and_normal_scale.w,
            map_n.y * mat.emissive_and_normal_scale.w,
            max(map_n.z, 1e-4),
        ));
        let t_raw = in.tangent.xyz - n_geom * dot(in.tangent.xyz, n_geom);
        let t_len = length(t_raw);
        if (t_len > 1e-4) {
            let t = t_raw / t_len;
            let b = cross(n_geom, t) * select(-1.0, 1.0, in.tangent.w >= 0.0);
            n = normalize(t * scaled_n.x + b * scaled_n.y + n_geom * scaled_n.z);
        }
    }

    let vert_lin = srgb_to_linear(in.color.rgb);
    let albedo = mat.base_color.rgb * samples.base_color.rgb * vert_lin;
    let alpha = mat.base_color.a * samples.base_color.a * in.color.a;
    let metallic = clamp(mat.factors.x * samples.mr.b, 0.0, 1.0);
    let roughness = clamp(mat.factors.y * samples.mr.g, 0.04, 1.0);
    let alpha_r = roughness * roughness;
    let ao = mix(1.0, samples.ao, mat.factors.z);
    let emissive = mat.emissive_and_normal_scale.xyz * samples.emissive;

    let is_persp = (iletki_camera.flags & 1u) != 0u;
    let v = select(
        normalize(-env.cam_fwd_and_bias.xyz),
        normalize(-in.pos_rel),
        is_persp,
    );
    let n_dot_v = max(dot(n, v), 1e-4);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    let l = env.sun_to_light_and_intensity.xyz;
    let n_dot_l = max(dot(n, l), 0.0);
    var lo = vec3<f32>(0.0);
    if (n_dot_l > 0.0) {
        let h = normalize(v + l);
        let n_dot_h = max(dot(n, h), 0.0);
        let v_dot_h = max(dot(v, h), 0.0);
        let d_term = d_ggx(n_dot_h, alpha_r);
        let v_term = v_smith_ggx(n_dot_v, n_dot_l, alpha_r);
        let f_term = f_schlick(v_dot_h, f0);
        let spec = (d_term * v_term) * f_term;
        let kd = (vec3<f32>(1.0) - f_term) * (1.0 - metallic);
        let diff = kd * (albedo / PI);
        let shadow = eval_shadow(in.pos_rel, n_geom);
        let radiance = env.sun_color_and_ibl.xyz * env.sun_to_light_and_intensity.w;
        lo = (diff + spec) * radiance * (n_dot_l * shadow);
    }

    let r_dir = reflect(-v, n);
    let f_ibl = f_schlick(n_dot_v, f0);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
    let irradiance = sample_procedural_env(n, 1.0);
    let prefiltered = sample_procedural_env(r_dir, roughness);
    let env_brdf = env_brdf_approx(f0, roughness, n_dot_v);
    let ibl = (kd_ibl * albedo * irradiance + prefiltered * env_brdf) * (env.sun_color_and_ibl.w * ao);

    let hdr = lo + ibl + emissive;
    let ldr_linear = apply_tonemap(hdr);
    let final_rgb = select(linear_to_srgb(ldr_linear), ldr_linear, (iletki_camera.flags & 8u) != 0u);
    return vec4<f32>(final_rgb, alpha);
}

@fragment
fn fs_main_unclipped(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let samples = sample_material_textures(in.uv);
    return shade_pbr(in, front_facing, samples);
}

@fragment
fn fs_main_clipped(in: VertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let samples = sample_material_textures(in.uv);
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return shade_pbr(in, front_facing, samples);
}
