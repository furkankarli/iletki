struct ViewCubeUniform {
    view_proj: mat4x4<f32>,
    hovered_region: u32,
    is_srgb: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0)
var<uniform> u: ViewCubeUniform;

@group(0) @binding(1)
var sdf_tex: texture_2d<f32>;

@group(0) @binding(2)
var sdf_sampler: sampler;

struct CubeVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) region_id: u32,
};

struct CubeVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) region_id: u32,
};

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

@vertex
fn vs_cube(in: CubeVertIn) -> CubeVertOut {
    var out: CubeVertOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.region_id = in.region_id;
    return out;
}

@fragment
fn fs_cube(in: CubeVertOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    // Clean studio CAD directional lighting so cube faces always read distinctly.
    let key_dir = normalize(vec3<f32>(0.45, -0.55, 0.70));
    let fill_dir = normalize(vec3<f32>(-0.60, 0.45, 0.35));
    let key = max(dot(n, key_dir), 0.0);
    let fill = max(dot(n, fill_dir), 0.0);
    let hemi = 0.5 + 0.5 * n.z;
    let light = 0.56 + 0.30 * key + 0.14 * fill + 0.10 * hemi;

    var base_srgb = in.color.rgb;
    if (in.region_id < 26u) {
        if (in.region_id == u.hovered_region) {
            base_srgb = vec3<f32>(0.24, 0.62, 0.98);
        }
        // Subtle chamfer & outer frame hairlines derived from face UV.
        let edge_dist = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
        let fw = max(fwidth(edge_dist), 0.004);
        let border = 1.0 - smoothstep(0.014, 0.014 + fw * 1.35, edge_dist);

        // Subtle inner groove delineating center face vs. chamfered edge/corner zones (0.15..0.85).
        let gx = min(abs(in.uv.x - 0.15), abs(in.uv.x - 0.85));
        let gy = min(abs(in.uv.y - 0.15), abs(in.uv.y - 0.85));
        let groove_dist = min(gx, gy);
        let gfw = max(fwidth(groove_dist), 0.004);
        let groove = (1.0 - smoothstep(0.004, 0.004 + gfw * 1.2, groove_dist)) * 0.24;

        let lit = clamp(base_srgb * light, vec3<f32>(0.0), vec3<f32>(1.0));
        let grooved = mix(lit, vec3<f32>(0.16, 0.20, 0.26), groove);
        let final_srgb = mix(grooved, vec3<f32>(0.10, 0.13, 0.18), border * 0.85);
        return vec4<f32>(to_target_color(final_srgb), 1.0);
    }

    // Axis tripod arrows (region_id >= 26u): crisp vibrant colors with gentle shading.
    let axis_lit = clamp(base_srgb * (0.72 + 0.28 * key + 0.12 * fill), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(to_target_color(axis_lit), 1.0);
}

@fragment
fn fs_label(in: CubeVertOut) -> @location(0) vec4<f32> {
    let sdf = textureSample(sdf_tex, sdf_sampler, in.uv).r;
    let w = max(fwidth(sdf) * 0.85, 0.03);
    let alpha = smoothstep(0.50 - w, 0.50 + w, sdf);
    if (alpha <= 0.01) {
        discard;
    }
    var col = in.color.rgb;
    if (in.region_id < 26u && in.region_id == u.hovered_region) {
        col = vec3<f32>(1.0, 1.0, 1.0);
    }
    return vec4<f32>(to_target_color(col), alpha * in.color.a);
}
