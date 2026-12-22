// Wide mesh edges (`Scene3DLayer::set_edge_style`): each segment of an edge line list is drawn as
// a screen-space quad of four unique vertices with a shared pattern index buffer
// (`[0, 1, 2, 0, 2, 3] + 4k`), pulled from the edge vertex buffer. Section clip planes are applied
// along the 1D segment in the vertex shader so the fragment stage needs no `pos_rel` or clip loop.

struct WideEdgeParams {
    // Edge width in logical pixels.
    width_px: f32,
    // 1.0: analytic coverage at the sides; 0.0: hard sides.
    antialiased: f32,
    _pad0: u32,
    _pad: u32,
    // Hidden edges (`HiddenEdgeStyle`): sRGB colour with straight alpha, width in logical
    // pixels, and dash and gap lengths in logical pixels (0: solid).
    hidden_color: vec4<f32>,
    hidden_width_px: f32,
    dash_px: f32,
    gap_px: f32,
    _pad2: u32,
};

// Compact 16-byte edge vertices (3 × f32 position + packed RGBA8 colour; 32 B/segment).
@group(2) @binding(0)
var<storage, read> wide_edge_verts: array<vec4<u32>>;

@group(2) @binding(1)
var<storage, read> wide_slots: array<u32>;

@group(2) @binding(2)
var<uniform> wide_params: WideEdgeParams;

struct WideEdgeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    // Carry both numerator and denominator through the same perspective interpolation.
    // This keeps pixel widths and dash lengths independent of depth even after clipping,
    // without relying on the fragment position's reciprocal W on DX12.
    @location(1) local_w: vec4<f32>,
};

struct WideHiddenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_w: vec4<f32>,
};

fn wide_unpack_position(v: vec4<u32>) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(v.x), bitcast<f32>(v.y), bitcast<f32>(v.z));
}

// 1 px edges are hardware lines whose vertices are pulled like the quads' (`line_edge_vertex`).
struct LineEdgeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

// The first line-list vertex of the segment `vertex_index` belongs to (4 unique vertices/segment).
fn wide_segment_start(vertex_index: u32) -> u32 {
    return (vertex_index >> 2u) << 1u;
}

// Corner `vertex_index & 3u` of the quad: which end (0 start, 1 end) and which side (-1, +1).
// Pattern indices `[0, 1, 2, 0, 2, 3]` preserve the exact ABC / ACD triangulation.
fn wide_corner(vertex_index: u32) -> vec2<f32> {
    switch (vertex_index & 3u) {
        case 0u: { return vec2<f32>(0.0, -1.0); }
        case 1u: { return vec2<f32>(1.0, -1.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

fn wide_offscreen() -> WideEdgeOut {
    var out: WideEdgeOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.local_w = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
}

fn wide_hidden_offscreen() -> WideHiddenOut {
    var out: WideHiddenOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local_w = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
}

struct WideQuadGeom {
    clip_pos: vec4<f32>,
    local_w: vec3<f32>,
    // Homogeneous parameter along the quad in [0, 1] for perspective-interpolated attributes.
    u: f32,
    valid: bool,
};

fn wide_is_finite(v: f32) -> bool {
    // An all-ones exponent denotes NaN or infinity, regardless of the sign bit.
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn wide_is_finite3(v: vec3<f32>) -> bool {
    return wide_is_finite(v.x) && wide_is_finite(v.y) && wide_is_finite(v.z);
}

fn wide_is_finite4(v: vec4<f32>) -> bool {
    return wide_is_finite(v.x)
        && wide_is_finite(v.y)
        && wide_is_finite(v.z)
        && wide_is_finite(v.w);
}

// Expands the segment `pa_local`..`pb_local` under `placement` into corner
// `vertex_index & 3u` of its screen-space quad, `width_px` logical pixels wide.
fn wide_quad_geom(
    vertex_index: u32,
    pa_local: vec3<f32>,
    pb_local: vec3<f32>,
    placement: ObjectUniforms,
    width_px: f32,
    apply_clip_planes: bool,
) -> WideQuadGeom {
    var g: WideQuadGeom;
    g.valid = false;
    let half_vp = iletki_camera.viewport_px * 0.5;
    if (!(half_vp.x > 0.0 && half_vp.y > 0.0 && wide_is_finite(half_vp.x) && wide_is_finite(half_vp.y))) {
        return g;
    }
    if (!wide_is_finite3(pa_local) || !wide_is_finite3(pb_local)) {
        return g;
    }
    let corner = wide_corner(vertex_index);
    var pa = object_position(placement, pa_local);
    var pb = object_position(placement, pb_local);
    var ca = iletki_project_3d(pa);
    var cb = iletki_project_3d(pb);
    if (!wide_is_finite4(ca) || !wide_is_finite4(cb)) {
        return g;
    }
    // Keep the part in front of the near plane (Reversed-Z: `z <= w`).
    let da = ca.w - ca.z;
    let db = cb.w - cb.z;
    if (!wide_is_finite(da) || !wide_is_finite(db)) {
        return g;
    }
    if (da < 0.0 && db < 0.0) {
        return g;
    }
    if (da < 0.0) {
        let denom = da - db;
        if (!(denom != 0.0 && wide_is_finite(denom))) {
            return g;
        }
        let t = da / denom;
        ca = mix(ca, cb, t);
        if (apply_clip_planes) {
            pa = mix(pa, pb, t);
        }
    } else if (db < 0.0) {
        let denom = db - da;
        if (!(denom != 0.0 && wide_is_finite(denom))) {
            return g;
        }
        let t = db / denom;
        cb = mix(cb, ca, t);
        if (apply_clip_planes) {
            pb = mix(pb, pa, t);
        }
    }
    if (!(ca.w > 0.0 && cb.w > 0.0 && wide_is_finite4(ca) && wide_is_finite4(cb))) {
        return g;
    }
    // Tiny precision-safe pull-in; faces are already pushed back by `face_bias` so buried
    // edges behind thin slabs never bleed through at long distances.
    let is_persp = (iletki_camera.flags & 1u) != 0u;
    let pull_a = select(1e-6, ca.z * 2e-5, is_persp);
    let pull_b = select(1e-6, cb.z * 2e-5, is_persp);
    ca.z = min(ca.z + pull_a, ca.w);
    cb.z = min(cb.z + pull_b, cb.w);
    let sa = ca.xy / ca.w * half_vp;
    let sb = cb.xy / cb.w * half_vp;
    let delta = sb - sa;
    let len = length(delta);
    if (!(len > 1e-6 && wide_is_finite(len))) {
        return g;
    }
    let dir = delta / len;
    let normal = vec2<f32>(-dir.y, dir.x);
    let raw_w = max(width_px * iletki_camera.dpi_scale, 0.0);
    if (!(raw_w > 0.0 && wide_is_finite(raw_w))) {
        return g;
    }
    let draw_w = max(raw_w, 1.0);
    let half_width = draw_w * 0.5;
    // Antialiased mode pads the quad for the analytic SDF ramp; hard-sided mode extrudes the
    // exact edge width so hardware MSAA resolves sub-pixel coverage cleanly.
    let reach = select(half_width, half_width + 1.0, wide_params.antialiased > 0.5);
    let at_end = corner.x > 0.5;

    var u_min = 0.0;
    var u_max = 1.0;
    if (apply_clip_planes) {
        let count = min(iletki_camera.clip_plane_count, 6u);
        if (count > 0u) {
            // World position carried past the ends by the same pixel reach as the quad corners.
            let past = select(0.0, reach / len, len > 1e-6);
            let dp = pb - pa;
            let pa_ext = pa - dp * past;
            let pb_ext = pb + dp * past;
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                let plane = iletki_camera.clip_planes[i];
                let fa = dot(plane.xyz, pa_ext) + plane.w + ILETKI_CLIP_TOLERANCE;
                let fb = dot(plane.xyz, pb_ext) + plane.w + ILETKI_CLIP_TOLERANCE;
                if (fa < 0.0 && fb < 0.0) {
                    return g;
                }
                if (fa < 0.0) {
                    let denom = fa - fb;
                    u_min = max(u_min, select(1.0, fa / denom, denom != 0.0));
                } else if (fb < 0.0) {
                    let denom = fa - fb;
                    u_max = min(u_max, select(0.0, fa / denom, denom != 0.0));
                }
            }
            if (u_min > u_max) {
                return g;
            }
        }
    }

    if (u_min > 0.0 || u_max < 1.0) {
        let u = select(u_min, u_max, at_end);
        let side = normal * (corner.y * reach);
        let off0 = dir * (-reach) + side;
        let off1 = dir * reach + side;
        let v0 = vec4<f32>(ca.xy + off0 / half_vp * ca.w, ca.zw);
        let v1 = vec4<f32>(cb.xy + off1 / half_vp * cb.w, cb.zw);
        g.clip_pos = mix(v0, v1, u);
        // Pre-multiply by `w` so dividing by the interpolated clip W recovers
        // exact screen-linear `local`: `mix(a * ca.w, b * cb.w, u) / mix(ca.w, cb.w, u) == mix(a, b, s)`.
        g.local_w = vec3<f32>(
            mix(-reach * ca.w, (len + reach) * cb.w, u),
            corner.y * reach * g.clip_pos.w,
            len * g.clip_pos.w,
        );
        g.u = u;
    } else {
        let along = select(-reach, reach, at_end);
        let offset = dir * along + normal * (corner.y * reach);
        var clip = select(ca, cb, at_end);
        clip = vec4<f32>(clip.xy + offset / half_vp * clip.w, clip.zw);
        g.clip_pos = clip;
        g.local_w = vec3<f32>(select(-reach, len + reach, at_end), corner.y * reach, len) * clip.w;
        g.u = select(0.0, 1.0, at_end);
    }
    g.valid = wide_is_finite4(g.clip_pos) && wide_is_finite3(g.local_w);
    return g;
}

fn wide_edge_vertex(
    vertex_index: u32,
    start: u32,
    placement: ObjectUniforms,
    width_px: f32,
    apply_clip_planes: bool,
) -> WideEdgeOut {
    let va = wide_edge_verts[start];
    let vb = wide_edge_verts[start + 1u];
    let g = wide_quad_geom(
        vertex_index,
        wide_unpack_position(va),
        wide_unpack_position(vb),
        placement,
        width_px,
        apply_clip_planes,
    );
    if (!g.valid) {
        return wide_offscreen();
    }
    var raw_color: vec4<f32>;
    if (va.w == vb.w || g.u <= 0.0) {
        raw_color = unpack4x8unorm(va.w);
    } else if (g.u >= 1.0) {
        raw_color = unpack4x8unorm(vb.w);
    } else {
        raw_color = mix(unpack4x8unorm(va.w), unpack4x8unorm(vb.w), g.u);
    }
    var out: WideEdgeOut;
    out.clip_pos = g.clip_pos;
    out.color = object_color(placement, raw_color);
    out.local_w = vec4<f32>(g.local_w, g.clip_pos.w);
    return out;
}

fn wide_hidden_vertex(
    vertex_index: u32,
    start: u32,
    placement: ObjectUniforms,
    width_px: f32,
    apply_clip_planes: bool,
) -> WideHiddenOut {
    let va = wide_edge_verts[start];
    let vb = wide_edge_verts[start + 1u];
    let g = wide_quad_geom(
        vertex_index,
        wide_unpack_position(va),
        wide_unpack_position(vb),
        placement,
        width_px,
        apply_clip_planes,
    );
    if (!g.valid) {
        return wide_hidden_offscreen();
    }
    var out: WideHiddenOut;
    out.clip_pos = g.clip_pos;
    out.local_w = vec4<f32>(g.local_w, g.clip_pos.w);
    return out;
}

// Coverage of the wide edge `width_px` logical pixels wide around the segment, at this fragment.
fn wide_edge_coverage(local: vec3<f32>, width_px: f32) -> f32 {
    let raw_w = max(width_px * iletki_camera.dpi_scale, 0.0);
    if (!(raw_w > 0.0 && wide_is_finite(raw_w))) {
        return 0.0;
    }
    let subpixel = min(raw_w, 1.0);
    if (wide_params.antialiased > 0.5) {
        let half_width = max(raw_w, 1.0) * 0.5;
        let beyond = max(max(-local.x, local.x - local.z), 0.0);
        let d = length(vec2<f32>(beyond, local.y));
        return clamp(half_width + 0.5 - d, 0.0, 1.0) * subpixel;
    }
    return subpixel;
}

// The edge's colour and coverage at the depth of its centre line. The layer's faces are pushed
// back by their own slope over the edge's reach while edges are wide (`face_bias`), so the faces
// an edge bounds never cover its sides.
@fragment
fn fs_wide_edge(in: WideEdgeOut) -> @location(0) vec4<f32> {
    let local = in.local_w.xyz / in.local_w.w;
    let coverage = wide_edge_coverage(local, wide_params.width_px);
    if (coverage <= 0.0) {
        discard;
    }
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a * coverage);
}

// Hard-sided MSAA wide-edge path: zero `discard` preserves full hardware Early-Z rejection.
@fragment
fn fs_wide_edge_hard(in: WideEdgeOut) -> @location(0) vec4<f32> {
    let subpixel = min(max(wide_params.width_px * iletki_camera.dpi_scale, 0.0), 1.0);
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a * subpixel);
}

// Hidden edges: the style's colour and width, dashed from each segment's start.
@fragment
fn fs_wide_hidden(in: WideHiddenOut) -> @location(0) vec4<f32> {
    let local = in.local_w.xyz / in.local_w.w;
    var coverage = wide_edge_coverage(local, wide_params.hidden_width_px);
    if (wide_params.dash_px > 0.0) {
        let dash = wide_params.dash_px * iletki_camera.dpi_scale;
        let period = dash + wide_params.gap_px * iletki_camera.dpi_scale;
        let t = local.x - floor(local.x / period) * period;
        coverage = select(0.0, coverage, t < dash);
    }
    if (coverage <= 0.0) {
        discard;
    }
    let c = wide_params.hidden_color;
    return vec4<f32>(iletki_color_to_target(c.rgb), c.a * coverage);
}

// Hidden edge coverage mask (`R8Unorm` with Max blending): writes scalar coverage so arbitrary
// overlapping occluded edges saturate at single-layer opacity instead of washing out the scene.
@fragment
fn fs_wide_hidden_mask(in: WideHiddenOut) -> @location(0) vec4<f32> {
    let local = in.local_w.xyz / in.local_w.w;
    var coverage = wide_edge_coverage(local, wide_params.hidden_width_px);
    if (wide_params.dash_px > 0.0) {
        let dash = wide_params.dash_px * iletki_camera.dpi_scale;
        let period = dash + wide_params.gap_px * iletki_camera.dpi_scale;
        let t = local.x - floor(local.x / period) * period;
        coverage = select(0.0, coverage, t < dash);
    }
    if (coverage <= 0.0) {
        discard;
    }
    return vec4<f32>(coverage, 0.0, 0.0, 1.0);
}

// Solid hard-sided hidden-edge mask path: zero `discard` preserves full hardware Early-Z.
@fragment
fn fs_wide_hidden_mask_solid(in: WideHiddenOut) -> @location(0) vec4<f32> {
    let subpixel = min(max(wide_params.hidden_width_px * iletki_camera.dpi_scale, 0.0), 1.0);
    return vec4<f32>(subpixel, 0.0, 0.0, 1.0);
}

fn line_edge_offscreen() -> LineEdgeOut {
    return LineEdgeOut(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec4<f32>(0.0));
}

// One end of a 1 px hardware line: the pattern uses quad corners 0 (start) and 1 (end).
//
// A segment seen almost end-on spans less than a pixel but a large depth range. The samples its
// line covers can lie outside the segment, and some GPUs extrapolate the depth there, far enough
// to show the edge through surfaces in front of it. Such a segment takes the depth of its nearer
// end instead, so it has no slope to extrapolate.
fn line_edge_vertex(vertex_index: u32, start: u32, placement: ObjectUniforms) -> LineEdgeOut {
    let end = vertex_index & 1u;
    let vertex = wide_edge_verts[start + end];
    let e = edge_vertex_with_object(
        EdgeVertIn(wide_unpack_position(vertex), unpack4x8unorm(vertex.w)),
        placement,
    );
    var clip = e.clip_pos;
    let other_vertex = wide_edge_verts[start + (1u - end)];
    let other = edge_vertex_with_object(
        EdgeVertIn(wide_unpack_position(other_vertex), vec4<f32>(0.0)),
        placement,
    ).clip_pos;
    if (clip.w > 0.0 && other.w > 0.0) {
        let span = (clip.xy / clip.w - other.xy / other.w) * iletki_camera.viewport_px * 0.5;
        if (dot(span, span) < 1.0) {
            // Reversed-Z: the nearer end has the larger depth.
            clip.z = min(max(clip.z, other.z / other.w * clip.w), clip.w);
        }
    }
    return LineEdgeOut(clip, e.color);
}

@fragment
fn fs_line_edge(in: LineEdgeOut) -> @location(0) vec4<f32> {
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a);
}
