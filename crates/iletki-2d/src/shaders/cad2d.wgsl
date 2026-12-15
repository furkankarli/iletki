// High-precision 2D CAD/vector shaders (prepended with `iletki_wgpu::CAMERA_WGSL`).
// Positions are split into high and low f32 components so subtraction relative to the camera
// preserves ~48 bits of precision even at national-grid coordinates (10^6..10^9).
//
// Color passes bind only slot 0 (compact 24-byte PlainIn / 68-byte WideIn) for maximum bandwidth;
// picking passes additionally bind slot 1 (8-byte PickId) only when GPU picking is invoked.
//
// Wide strokes evaluate exact analytic SDF anti-aliasing, Butt/Round/Square caps, Miter/Bevel/Round
// zero-overlap corner joins, and Screen/World dash patterns directly in standard vertex/fragment
// shaders — zero compute shaders, 100% WebGL2 / OpenGL / Vulkan / DX12 / Metal / WebGPU compatible.

const CAP_BUTT: u32 = 0u;
const CAP_ROUND: u32 = 1u;
const CAP_SQUARE: u32 = 2u;
const CAP_SEAMLESS: u32 = 3u;

const FLAG_JOIN: u32 = 16u;
const FLAG_WORLD_DASH: u32 = 32u;

const JOIN_BEVEL: u32 = 0u;
const JOIN_MITER: u32 = 1u;
const JOIN_ROUND: u32 = 2u;

struct PlainIn {
    @location(0) hi: vec2<f32>,
    @location(1) lo: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) depth: f32,
};

struct WideIn {
    @location(0) a_hi: vec2<f32>,
    @location(1) a_lo: vec2<f32>,
    @location(2) b_hi: vec2<f32>,
    @location(3) b_lo: vec2<f32>,
    @location(4) corner: vec2<f32>,
    @location(5) width: f32,
    @location(6) color: vec4<f32>,
    @location(7) depth: f32,
    @location(9) dash_offset: f32,
    @location(10) dash_len_gap: vec2<f32>,
    @location(11) caps_flags: u32,
};

struct PickIn {
    @location(8) pick_id: vec2<u32>,
};

struct ColorOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

struct PickOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) pick_id: vec2<u32>,
};

struct WideOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) local_xy: vec2<f32>,
    // Segment: (seg_len_pt, half_w_pt, dash_start_pt, 0.0)
    // Join:    (cos_half,   half_w_pt, dash_start_pt, miter_limit)
    @location(2) @interpolate(flat) params: vec4<f32>,
    @location(3) @interpolate(flat) dash_lg: vec2<f32>,
    // Join only: (d0.x, d0.y, d1.x, d1.y)
    @location(4) @interpolate(flat) dirs: vec4<f32>,
    @location(5) @interpolate(flat) flags: u32,
};

struct WidePickOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) pick_id: vec2<u32>,
    @location(1) local_xy: vec2<f32>,
    @location(2) @interpolate(flat) params: vec4<f32>,
    @location(3) @interpolate(flat) dash_lg: vec2<f32>,
    @location(4) @interpolate(flat) dirs: vec4<f32>,
    @location(5) @interpolate(flat) flags: u32,
};

fn build_wide_geom(v: WideIn) -> WideOut {
    var out: WideOut;
    let pt = max(iletki_camera.point_size, vec2<f32>(1e-7, 1e-7));
    let zoom = iletki_camera.scale_2d.x / pt.x;
    let half_w = 0.5 * v.width;
    let aa_pad = 1.25;
    let dash_start_pt = v.dash_offset * zoom;
    var dash_lg = v.dash_len_gap;
    if ((v.caps_flags & FLAG_WORLD_DASH) != 0u) {
        dash_lg = dash_lg * zoom;
    }

    out.color = v.color;
    out.dash_lg = dash_lg;
    out.flags = v.caps_flags;

    if ((v.caps_flags & FLAG_JOIN) != 0u) {
        // Zero-overlap analytic-AA GPU corner join at split hi/lo vertex `a`.
        let p_clip = iletki_to_clip_2d(v.a_hi, v.a_lo);
        let d0 = normalize(v.b_hi);
        let d1 = normalize(v.b_lo);
        let cross_z = d0.x * d1.y - d0.y * d1.x;
        let outer_sign = select(-1.0, 1.0, cross_z < 0.0);
        let n0 = vec2<f32>(-d0.y, d0.x) * outer_sign;
        let n1 = vec2<f32>(-d1.y, d1.x) * outer_sign;
        let bis_raw = n0 + n1;
        let bis_len = length(bis_raw);
        let bis = select(n0, bis_raw / bis_len, bis_len > 1e-5);
        let perp = vec2<f32>(-bis.y, bis.x);
        let cos_half = clamp(dot(bis, n0), 1e-3, 1.0);
        let miter_limit = f32((v.caps_flags >> 8u) & 255u) * 0.125;
        let join_kind = (v.caps_flags >> 6u) & 3u;

        var outer_reach = half_w;
        if (join_kind == JOIN_MITER && (1.0 / cos_half) <= miter_limit) {
            outer_reach = half_w / cos_half;
        } else if (join_kind == JOIN_BEVEL) {
            outer_reach = half_w * cos_half;
        }
        let u_pt = select(0.0, outer_reach + aa_pad, v.corner.x > 0.5);
        let v_pt = v.corner.y * (half_w + aa_pad);
        let local_pt = bis * u_pt + perp * v_pt;

        out.pos = vec4<f32>(p_clip + local_pt * pt, v.depth, 1.0);
        out.local_xy = local_pt;
        out.params = vec4<f32>(cos_half, half_w, dash_start_pt, miter_limit);
        out.dirs = vec4<f32>(d0.x, d0.y, d1.x, d1.y);
        return out;
    }

    // Standard wide line segment quad with per-end caps.
    let a = iletki_to_clip_2d(v.a_hi, v.a_lo);
    let b = iletki_to_clip_2d(v.b_hi, v.b_lo);
    let along_pt = (b - a) / pt;
    let seg_len = length(along_pt);
    var dir = vec2<f32>(1.0, 0.0);
    if (seg_len > 1e-5) {
        dir = along_pt / seg_len;
    }
    let normal = vec2<f32>(-dir.y, dir.x);

    let start_cap = v.caps_flags & 3u;
    let end_cap = (v.caps_flags >> 2u) & 3u;
    let start_ext = select(
        select(aa_pad, half_w + aa_pad, start_cap == CAP_ROUND || start_cap == CAP_SQUARE),
        0.0,
        start_cap == CAP_SEAMLESS,
    );
    let end_ext = select(
        select(aa_pad, half_w + aa_pad, end_cap == CAP_ROUND || end_cap == CAP_SQUARE),
        0.0,
        end_cap == CAP_SEAMLESS,
    );

    let local_x = select(-start_ext, seg_len + end_ext, v.corner.x > 0.5);
    let local_y = v.corner.y * (half_w + aa_pad);
    let clip_pos = a + (dir * local_x + normal * local_y) * pt;

    out.pos = vec4<f32>(clip_pos, v.depth, 1.0);
    out.local_xy = vec2<f32>(local_x, local_y);
    out.params = vec4<f32>(seg_len, half_w, dash_start_pt, 0.0);
    out.dirs = vec4<f32>(0.0);
    return out;
}

// Evaluates exact signed distance (in logical screen points; <= 0 inside stroke) for segments and joins.
fn eval_wide_sd(
    local_xy: vec2<f32>,
    params: vec4<f32>,
    dash_lg: vec2<f32>,
    dirs: vec4<f32>,
    flags: u32,
) -> f32 {
    let half_w = params.y;
    var sd = 1e6;
    var dash_s = params.z;

    if ((flags & FLAG_JOIN) != 0u) {
        let d0 = dirs.xy;
        let d1 = dirs.zw;
        // Strictly outer wedge of the corner bend (zero overlap with adjacent seamless Butt segments).
        if (dot(local_xy, d0) <= 0.0 || dot(local_xy, -d1) <= 0.0) {
            return 1e6;
        }
        let cross_z = d0.x * d1.y - d0.y * d1.x;
        let outer_sign = select(-1.0, 1.0, cross_z < 0.0);
        let n0 = vec2<f32>(-d0.y, d0.x) * outer_sign;
        let n1 = vec2<f32>(-d1.y, d1.x) * outer_sign;
        let bis = normalize(n0 + n1);
        let cos_half = params.x;
        let miter_limit = params.w;
        let join_kind = (flags >> 6u) & 3u;

        if (join_kind == JOIN_ROUND) {
            sd = length(local_xy) - half_w;
        } else if (join_kind == JOIN_MITER && (1.0 / max(cos_half, 1e-4)) <= miter_limit) {
            sd = max(dot(local_xy, n0), dot(local_xy, n1)) - half_w;
        } else {
            sd = dot(local_xy, bis) - half_w * cos_half;
        }
    } else {
        let seg_len = params.x;
        let x = local_xy.x;
        let ay = abs(local_xy.y);
        let start_cap = flags & 3u;
        let end_cap = (flags >> 2u) & 3u;
        dash_s = params.z + x;

        if (start_cap == CAP_SEAMLESS && x < 0.0) {
            return 1e6;
        }
        if (end_cap == CAP_SEAMLESS && x > seg_len) {
            return 1e6;
        }

        sd = ay - half_w;
        if (x < 0.0) {
            if (start_cap == CAP_ROUND) {
                sd = length(vec2<f32>(-x, ay)) - half_w;
            } else if (start_cap == CAP_SQUARE) {
                sd = max(sd, -x - half_w);
            } else {
                sd = max(sd, -x);
            }
        } else if (x > seg_len) {
            let over = x - seg_len;
            if (end_cap == CAP_ROUND) {
                sd = length(vec2<f32>(over, ay)) - half_w;
            } else if (end_cap == CAP_SQUARE) {
                sd = max(sd, over - half_w);
            } else {
                sd = max(sd, over);
            }
        }
    }

    // Optional repeating dash/gap cadence.
    if (dash_lg.x > 0.0 && dash_lg.y > 0.0) {
        let period = dash_lg.x + dash_lg.y;
        let phase = dash_s - floor(dash_s / period) * period;
        var d_dash: f32;
        if (phase <= dash_lg.x) {
            d_dash = -min(phase, dash_lg.x - phase);
        } else {
            d_dash = min(phase - dash_lg.x, period - phase);
        }
        sd = max(sd, d_dash);
    }

    return sd;
}

@vertex
fn vs_plain(v: PlainIn) -> ColorOut {
    var out: ColorOut;
    out.pos = vec4<f32>(iletki_to_clip_2d(v.hi, v.lo), v.depth, 1.0);
    out.color = v.color;
    return out;
}

@vertex
fn vs_wide(v: WideIn) -> WideOut {
    return build_wide_geom(v);
}

@vertex
fn vs_plain_pick(v: PlainIn, p: PickIn) -> PickOut {
    var out: PickOut;
    out.pos = vec4<f32>(iletki_to_clip_2d(v.hi, v.lo), v.depth, 1.0);
    out.pick_id = p.pick_id;
    return out;
}

@vertex
fn vs_wide_pick(v: WideIn, p: PickIn) -> WidePickOut {
    let g = build_wide_geom(v);
    var out: WidePickOut;
    out.pos = g.pos;
    out.pick_id = p.pick_id;
    out.local_xy = g.local_xy;
    out.params = g.params;
    out.dash_lg = g.dash_lg;
    out.dirs = g.dirs;
    out.flags = g.flags;
    return out;
}

@fragment
fn fs_color(in: ColorOut) -> @location(0) vec4<f32> {
    return in.color;
}

@fragment
fn fs_wide(in: WideOut) -> @location(0) vec4<f32> {
    // Evaluate derivatives in uniform control flow before any conditional discard.
    let fw = max(max(fwidth(in.local_xy.x), fwidth(in.local_xy.y)), 0.25);
    let sd = eval_wide_sd(in.local_xy, in.params, in.dash_lg, in.dirs, in.flags);
    let cov = 1.0 - smoothstep(-0.5 * fw, 0.5 * fw, sd);
    let out_a = in.color.a * cov;
    if (out_a <= 0.004) {
        discard;
    }
    return vec4<f32>(in.color.rgb, out_a);
}

@fragment
fn fs_pick(in: PickOut) -> @location(0) vec2<u32> {
    return in.pick_id;
}

@fragment
fn fs_wide_pick(in: WidePickOut) -> @location(0) vec2<u32> {
    let sd = eval_wide_sd(in.local_xy, in.params, in.dash_lg, in.dirs, in.flags);
    if (sd > 0.0) {
        discard;
    }
    return in.pick_id;
}
