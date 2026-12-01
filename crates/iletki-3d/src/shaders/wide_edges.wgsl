// Wide mesh edges (`Scene3DLayer::set_edge_style`): each segment of an edge line list is drawn as
// a screen-space quad of six vertices, pulled from the chunk's own edge vertex buffer. Appended
// to the mesh shader (and the storage-transform WGSL for packed pages).

struct WideEdgeParams {
    // Edge width in logical pixels.
    width_px: f32,
    // 1.0: analytic coverage at the sides; 0.0: hard sides.
    antialiased: f32,
    // 1: interleaved `Vertex3D` words (7 per vertex); 0: separate position and shade buffers.
    interleaved: u32,
    _pad: u32,
    // Hidden edges (`HiddenEdgeStyle`): sRGB colour with straight alpha, width in logical
    // pixels, and dash and gap lengths in logical pixels (0: solid).
    hidden_color: vec4<f32>,
    hidden_width_px: f32,
    dash_px: f32,
    gap_px: f32,
    _pad2: u32,
};

@group(2) @binding(0)
var<storage, read> wide_positions: array<f32>;

@group(2) @binding(1)
var<storage, read> wide_attrs: array<u32>;

@group(2) @binding(2)
var<storage, read> wide_slots: array<u32>;

@group(2) @binding(3)
var<uniform> wide_params: WideEdgeParams;

struct WideEdgeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) color: vec4<f32>,
    // Pixel coordinates along and across the segment, and the segment length in pixels.
    @location(2) @interpolate(linear) local: vec3<f32>,
};

fn wide_vertex_position(i: u32) -> vec3<f32> {
    let base = select(i * 3u, i * 7u, wide_params.interleaved != 0u);
    return vec3<f32>(wide_positions[base], wide_positions[base + 1u], wide_positions[base + 2u]);
}

fn wide_vertex_color(i: u32) -> vec4<f32> {
    let word = select(i * 4u + 3u, i * 7u + 6u, wide_params.interleaved != 0u);
    return unpack4x8unorm(wide_attrs[word]);
}

// The first line-list vertex of the segment `vertex_index` belongs to.
fn wide_segment_start(vertex_index: u32) -> u32 {
    return (vertex_index / 6u) * 2u;
}

// Corner `vertex_index % 6` of the quad: which end (0 start, 1 end) and which side (-1, +1).
fn wide_corner(vertex_index: u32) -> vec2<f32> {
    switch (vertex_index % 6u) {
        case 0u: { return vec2<f32>(0.0, -1.0); }
        case 1u: { return vec2<f32>(1.0, -1.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

fn wide_offscreen() -> WideEdgeOut {
    var out: WideEdgeOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.pos_rel = vec3<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.local = vec3<f32>(0.0);
    return out;
}

// Expands the segment `start`..`start + 1` (line-list vertices) under `placement` into corner
// `vertex_index % 6` of its screen-space quad, `width_px` logical pixels wide.
fn wide_edge_vertex(
    vertex_index: u32,
    start: u32,
    placement: ObjectUniforms,
    width_px: f32,
) -> WideEdgeOut {
    let corner = wide_corner(vertex_index);
    var a: VertIn;
    a.position = wide_vertex_position(start);
    a.normal = vec3<f32>(0.0);
    a.color = wide_vertex_color(start);
    var b: VertIn;
    b.position = wide_vertex_position(start + 1u);
    b.normal = vec3<f32>(0.0);
    b.color = wide_vertex_color(start + 1u);
    let va = mesh_vertex_with_object(a, placement);
    let vb = mesh_vertex_with_object(b, placement);
    var ca = va.clip_pos;
    var cb = vb.clip_pos;
    var pa = va.pos_rel;
    var pb = vb.pos_rel;
    // Keep the part in front of the near plane (Reversed-Z: `z <= w`).
    let da = ca.w - ca.z;
    let db = cb.w - cb.z;
    if (da < 0.0 && db < 0.0) {
        return wide_offscreen();
    }
    if (da < 0.0) {
        let t = da / (da - db);
        ca = mix(ca, cb, t);
        pa = mix(pa, pb, t);
    } else if (db < 0.0) {
        let t = db / (db - da);
        cb = mix(cb, ca, t);
        pb = mix(pb, pa, t);
    }
    if (ca.w <= 0.0 || cb.w <= 0.0) {
        return wide_offscreen();
    }
    // The same depth pull-in as hardware-line edges (`edge_vertex_with_object`).
    ca.z = min(ca.z * 1.0008 + 1e-5, ca.w);
    cb.z = min(cb.z * 1.0008 + 1e-5, cb.w);
    let half_vp = iletki_camera.viewport_px * 0.5;
    let sa = ca.xy / ca.w * half_vp;
    let sb = cb.xy / cb.w * half_vp;
    let delta = sb - sa;
    let len = length(delta);
    let dir = select(vec2<f32>(1.0, 0.0), delta / len, len > 1e-6);
    let normal = vec2<f32>(-dir.y, dir.x);
    let half_width = max(width_px * iletki_camera.dpi_scale, 0.0) * 0.5;
    // Room for the coverage ramp (antialiased) or for the hard side's pixel centres.
    let reach = half_width + select(0.5, 1.0, wide_params.antialiased > 0.5);
    let at_end = corner.x > 0.5;
    let along = select(-reach, reach, at_end);
    let offset = dir * along + normal * (corner.y * reach);
    var clip = select(ca, cb, at_end);
    clip = vec4<f32>(clip.xy + offset / half_vp * clip.w, clip.zw);
    // World position for section clipping, carried past the end by the same pixel distance.
    let end_pos = select(pa, pb, at_end);
    let past = select(0.0, reach / len, len > 1e-6);
    let pos_rel = end_pos + (pb - pa) * select(-past, past, at_end);
    var out: WideEdgeOut;
    out.clip_pos = clip;
    out.pos_rel = pos_rel;
    out.color = select(va.color, vb.color, at_end);
    out.local = vec3<f32>(select(-reach, len + reach, at_end), corner.y * reach, len);
    return out;
}

// Coverage of the capsule `width_px` logical pixels wide around the segment, at this fragment.
fn wide_edge_coverage(local: vec3<f32>, width_px: f32) -> f32 {
    let half_width = max(width_px * iletki_camera.dpi_scale, 0.0) * 0.5;
    let beyond = max(max(-local.x, local.x - local.z), 0.0);
    let d = length(vec2<f32>(beyond, local.y));
    if (wide_params.antialiased > 0.5) {
        return clamp(half_width + 0.5 - d, 0.0, 1.0);
    }
    return select(0.0, 1.0, d <= half_width);
}

// The edge's colour and coverage at the depth of its centre line. The layer's faces are pushed
// back by their own slope over the edge's reach while edges are wide (`face_bias`), so the faces
// an edge bounds never cover its sides.
fn wide_edge_color(in: WideEdgeOut) -> vec4<f32> {
    let coverage = wide_edge_coverage(in.local, wide_params.width_px);
    if (coverage <= 0.0) {
        discard;
    }
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a * coverage);
}

@fragment
fn fs_wide_edge(in: WideEdgeOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return wide_edge_color(in);
}

@fragment
fn fs_wide_edge_unclipped(in: WideEdgeOut) -> @location(0) vec4<f32> {
    return wide_edge_color(in);
}

// Hidden edges: the style's colour and width, dashed from each segment's start.
fn wide_hidden_color(in: WideEdgeOut) -> vec4<f32> {
    var coverage = wide_edge_coverage(in.local, wide_params.hidden_width_px);
    if (wide_params.dash_px > 0.0) {
        let dash = wide_params.dash_px * iletki_camera.dpi_scale;
        let period = dash + wide_params.gap_px * iletki_camera.dpi_scale;
        let t = in.local.x - floor(in.local.x / period) * period;
        coverage = select(0.0, coverage, t < dash);
    }
    if (coverage <= 0.0) {
        discard;
    }
    let c = wide_params.hidden_color;
    return vec4<f32>(iletki_color_to_target(c.rgb), c.a * coverage);
}

@fragment
fn fs_wide_hidden(in: WideEdgeOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return wide_hidden_color(in);
}

@fragment
fn fs_wide_hidden_unclipped(in: WideEdgeOut) -> @location(0) vec4<f32> {
    return wide_hidden_color(in);
}
