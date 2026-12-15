struct OverlayUniform {
    viewport_px: vec2<f32>,
    snap_px: vec2<f32>,
    snap_kind: f32,
    dpi: f32,
    line_enabled: f32,
    line_style: f32,
    line_a: vec2<f32>,
    line_b: vec2<f32>,
    sel_pt: vec2<f32>,
    sel_enabled: f32,
    is_srgb: f32,
};

@group(0) @binding(0)
var<uniform> u: OverlayUniform;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.998, 1.0);
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn to_target_color(c: vec3<f32>) -> vec3<f32> {
    if (u.is_srgb > 0.5) {
        return vec3<f32>(
            srgb_to_linear_ch(c.r),
            srgb_to_linear_ch(c.g),
            srgb_to_linear_ch(c.b),
        );
    }
    return c;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_equilateral_triangle(p_in: vec2<f32>, r: f32) -> f32 {
    let k = 1.7320508;
    var p = vec2<f32>(abs(p_in.x), -p_in.y);
    p.x -= r;
    p.y += r / k;
    if (p.x + k * p.y > 0.0) {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) * 0.5;
    }
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

fn blend_over(dst: vec4<f32>, src: vec4<f32>) -> vec4<f32> {
    let out_a = src.a + dst.a * (1.0 - src.a);
    if (out_a <= 1e-5) {
        return vec4<f32>(0.0);
    }
    let out_rgb = (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / out_a;
    return vec4<f32>(out_rgb, out_a);
}

fn stroke_with_halo(sd: f32, half_w: f32, halo_w: f32, color: vec3<f32>, alpha_scale: f32) -> vec4<f32> {
    let halo_a = (1.0 - smoothstep(half_w + halo_w - 0.75, half_w + halo_w + 0.75, sd)) * 0.85 * alpha_scale;
    let fill_a = (1.0 - smoothstep(half_w - 0.65, half_w + 0.65, sd)) * alpha_scale;
    let base = vec4<f32>(0.05, 0.07, 0.10, halo_a);
    return blend_over(base, vec4<f32>(color, fill_a));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = frag.xy;
    let s = max(u.dpi, 1.0);
    var out_col = vec4<f32>(0.0);

    // 1. Optional Edge highlight or Perpendicular guide line.
    if (u.line_enabled > 0.5) {
        let d_line = sd_segment(p, u.line_a, u.line_b);
        if (u.line_style < 0.5) {
            let c = stroke_with_halo(d_line, 1.6 * s, 1.4 * s, vec3<f32>(0.18, 0.92, 1.0), 0.95);
            out_col = blend_over(out_col, c);
        } else {
            let dir = normalize(u.line_b - u.line_a + vec2<f32>(1e-5, 0.0));
            let along = dot(p - u.line_a, dir) / s;
            let dash = step(0.45, fract(along * 0.09));
            if (dash > 0.5) {
                let c = stroke_with_halo(d_line, 1.1 * s, 1.0 * s, vec3<f32>(0.42, 1.0, 0.42), 0.85);
                out_col = blend_over(out_col, c);
            }
        }
    }

    // 2. Optional selected Vertex / reference anchor marker.
    if (u.sel_enabled > 0.5) {
        let q = p - u.sel_pt;
        let r = 6.5 * s;
        let d_diamond = abs(abs(q.x) + abs(q.y) - r) * 0.70710678;
        let d_dot = length(q) - 2.2 * s;
        let d = min(d_diamond, d_dot);
        let c = stroke_with_halo(d, 1.35 * s, 1.25 * s, vec3<f32>(1.0, 0.62, 0.12), 0.95);
        out_col = blend_over(out_col, c);
    }

    // 3. Active live CAD OSNAP glyph.
    let kind = i32(u.snap_kind + 0.5);
    if (kind > 0) {
        let q = p - u.snap_px;
        var sd = 1e6;
        var col = vec3<f32>(1.0, 0.90, 0.15);
        let stroke = 1.45 * s;
        let halo = 1.4 * s;

        if (kind == 1) {
            let r = 6.5 * s;
            let d_box = max(abs(q.x), abs(q.y)) - r;
            sd = abs(d_box);
            col = vec3<f32>(1.0, 0.90, 0.14);
        } else if (kind == 2) {
            let r = 7.0 * s;
            let d1 = sd_segment(q, vec2<f32>(-r, -r), vec2<f32>(r, r));
            let d2 = sd_segment(q, vec2<f32>(-r, r), vec2<f32>(r, -r));
            sd = min(d1, d2);
            col = vec3<f32>(1.0, 0.36, 0.16);
        } else if (kind == 3) {
            let d_tri = sd_equilateral_triangle(q - vec2<f32>(0.0, 1.2 * s), 7.5 * s);
            sd = abs(d_tri);
            col = vec3<f32>(0.14, 0.94, 1.0);
        } else if (kind == 4) {
            let r = 7.0 * s;
            let c_ring = abs(length(q) - r);
            let h_bar = sd_segment(q, vec2<f32>(-4.0 * s, 0.0), vec2<f32>(4.0 * s, 0.0));
            let v_bar = sd_segment(q, vec2<f32>(0.0, -4.0 * s), vec2<f32>(0.0, 4.0 * s));
            sd = min(c_ring, min(h_bar, v_bar));
            col = vec3<f32>(1.0, 0.32, 0.88);
        } else if (kind == 5) {
            let r = 7.0 * s;
            let base_l = sd_segment(q, vec2<f32>(-r, r * 0.75), vec2<f32>(r, r * 0.75));
            let stem = sd_segment(q, vec2<f32>(0.0, -r * 0.9), vec2<f32>(0.0, r * 0.75));
            let tick_h = sd_segment(q, vec2<f32>(0.0, 0.0), vec2<f32>(r * 0.55, 0.0));
            let tick_v = sd_segment(q, vec2<f32>(r * 0.55, 0.0), vec2<f32>(r * 0.55, r * 0.75));
            sd = min(min(base_l, stem), min(tick_h, tick_v));
            col = vec3<f32>(0.36, 1.0, 0.36);
        } else if (kind == 6) {
            let r = 7.5 * s;
            sd = abs(abs(q.x) + abs(q.y) - r) * 0.70710678;
            col = vec3<f32>(0.42, 0.78, 1.0);
        } else if (kind == 7) {
            let h_bar = sd_segment(q, vec2<f32>(-5.5 * s, 0.0), vec2<f32>(5.5 * s, 0.0));
            let v_bar = sd_segment(q, vec2<f32>(0.0, -5.5 * s), vec2<f32>(0.0, 5.5 * s));
            sd = min(h_bar, v_bar);
            col = vec3<f32>(0.95, 0.96, 1.0);
        } else {
            sd = length(q) - 3.0 * s;
            col = vec3<f32>(0.35, 0.84, 0.78);
        }

        let glyph = stroke_with_halo(sd, stroke, halo, col, 1.0);
        out_col = blend_over(out_col, glyph);
    }

    if (out_col.a <= 0.002) {
        discard;
    }
    return vec4<f32>(to_target_color(out_col.rgb), out_col.a);
}
