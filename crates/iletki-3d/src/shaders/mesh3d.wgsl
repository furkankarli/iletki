// Camera-relative Reversed-Z 3D mesh, depth-offset edge, outline-mask and picking shaders
// (prepended with `iletki_wgpu::CAMERA_WGSL`).
// Supports up to 6 world-space section clip planes (`iletki_is_clipped`) and 64-bit GPU picking.

struct ObjectUniforms {
    // (chunk_origin - camera_pos) computed in f64 on CPU, plus uniform scale for gizmos.
    offset_rel: vec3<f32>,
    scale: f32,
    // Unit quaternion (x, y, z, w), applied to local positions and normals when bit 0 is set.
    rotation: vec4<f32>,
    // Bit 0: rotated. Bit 1: vertex colour bytes are little-endian palette indices.
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

const OBJECT_ROTATED: u32 = 1u;
const OBJECT_PALETTE: u32 = 2u;

fn object_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn object_position(placement: ObjectUniforms, p: vec3<f32>) -> vec3<f32> {
    if ((placement.flags & OBJECT_ROTATED) != 0u) {
        return object_rotate(placement.rotation, p * placement.scale) + placement.offset_rel;
    }
    return p * placement.scale + placement.offset_rel;
}

fn object_normal(placement: ObjectUniforms, n: vec3<f32>) -> vec3<f32> {
    if ((placement.flags & OBJECT_ROTATED) != 0u) {
        return object_rotate(placement.rotation, n);
    }
    return n;
}

fn object_color(placement: ObjectUniforms, c: vec4<f32>) -> vec4<f32> {
    if ((placement.flags & OBJECT_PALETTE) != 0u) {
        return iletki_palette_color(c);
    }
    return round(c * 255.0) * (1.0 / 255.0);
}

@group(1) @binding(0)
var<uniform> object: ObjectUniforms;

struct VertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct EdgeVertIn {
    @location(0) position: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct PickIn {
    @location(3) pick_id: vec2<u32>,
};

struct ColorOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct MaskOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
};

struct PickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) @interpolate(flat) pick_id: vec2<u32>,
};

fn mesh_vertex_with_object(v: VertIn, placement: ObjectUniforms) -> ColorOut {
    let pos_rel = object_position(placement, v.position);
    var out: ColorOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.normal = object_normal(placement, v.normal);
    out.color = object_color(placement, v.color);
    return out;
}

fn mesh_vertex(v: VertIn) -> ColorOut {
    return mesh_vertex_with_object(v, object);
}

@vertex
fn vs_mesh(v: VertIn) -> ColorOut {
    return mesh_vertex(v);
}

// Reversed-Z depth-offset vertex shader for crisp 3D CAD edges over solid faces without z-fighting.
fn edge_vertex_with_object(v: EdgeVertIn, placement: ObjectUniforms) -> ColorOut {
    let pos_rel = object_position(placement, v.position);
    var clip = iletki_project_3d(pos_rel);
    // In infinite Reversed-Z (near = 1.0, far = 0.0), clip.z scales with `near` (Perspective) or
    // linear depth (Ortho). Scaling multiplicatively pulls the edge ~0.08% closer across every
    // distance without ever punching through solid geometry behind it.
    clip.z = min(clip.z * 1.0008 + 1e-5, clip.w);
    var out: ColorOut;
    out.clip_pos = clip;
    out.pos_rel = pos_rel;
    out.normal = vec3<f32>(0.0, 0.0, 1.0);
    out.color = object_color(placement, v.color);
    return out;
}

fn edge_vertex(v: EdgeVertIn) -> ColorOut {
    return edge_vertex_with_object(v, object);
}

@vertex
fn vs_edge(v: EdgeVertIn) -> ColorOut {
    return edge_vertex(v);
}

fn mask_vertex_pos(position: vec3<f32>, placement: ObjectUniforms) -> MaskOut {
    let pos_rel = object_position(placement, position);
    var out: MaskOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    return out;
}

fn mask_vertex(v: VertIn, placement: ObjectUniforms) -> MaskOut {
    return mask_vertex_pos(v.position, placement);
}

@vertex
fn vs_mask(v: VertIn) -> MaskOut {
    return mask_vertex(v, object);
}

// Depth prepass (`DepthOnly` role): read only the position stream and run the position math of
// the shaded entries through the same helpers (`mask_vertex_pos` = `mesh_vertex_with_object`'s
// `object_position` + `iletki_project_3d`), so the later `Equal` pass sees the same depth.
// Positions are not `@invariant`: that changes NVIDIA's position arithmetic against main.
@vertex
fn vs_depth(@location(0) position: vec3<f32>) -> MaskOut {
    return mask_vertex_pos(position, object);
}

// Color targets of the depth prepass are write-masked; the outputs only satisfy the pipeline.
struct DepthSelectOut {
    @location(0) color: vec4<f32>,
    @location(1) slot_id: vec2<u32>,
};

@fragment
fn fs_depth(in: MaskOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return vec4<f32>(0.0);
}

@fragment
fn fs_depth_unclipped() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}

@fragment
fn fs_depth_select(in: MaskOut) -> DepthSelectOut {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return DepthSelectOut(vec4<f32>(0.0), vec2<u32>(0u));
}

@fragment
fn fs_depth_select_unclipped() -> DepthSelectOut {
    return DepthSelectOut(vec4<f32>(0.0), vec2<u32>(0u));
}

fn pick_vertex(position: vec3<f32>, placement: ObjectUniforms, id: vec2<u32>) -> PickOut {
    let pos_rel = object_position(placement, position);
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = id;
    return out;
}

@vertex
fn vs_mesh_pick(@location(0) position: vec3<f32>, p: PickIn) -> PickOut {
    return pick_vertex(position, object, p.pick_id);
}

// A direct chunk whose vertices all carry one pick id keeps it in the object
// uniforms (`_pad0`, `_pad1`) instead of a per-vertex stream.
@vertex
fn vs_mesh_pick_object(@location(0) position: vec3<f32>) -> PickOut {
    return pick_vertex(position, object, vec2<u32>(object._pad0, object._pad1));
}

fn shade_mesh(pos_rel: vec3<f32>, normal: vec3<f32>, color: vec4<f32>, is_front: bool) -> vec4<f32> {
    if (iletki_lighting_is_custom()) {
        return shade_mesh_custom(pos_rel, normal, color, is_front);
    }
    let n_raw = normalize(normal);
    // Flip normals on interior back-faces revealed by section clip planes and shade slightly
    // darker so cutaway cavities read cleanly like professional CAD/BIM viewports.
    let n = select(-n_raw, n_raw, is_front);
    let view_dir = normalize(-pos_rel);
    // Combine key and fill lights, hemispherical ambient light, and a view-aligned light
    // to keep faces readable as the camera orbits.
    let key_dir = normalize(vec3<f32>(0.45, 0.35, 0.82));
    let fill_dir = normalize(vec3<f32>(-0.6, -0.5, 0.3));
    let hemi = mix(0.22, 0.36, n.z * 0.5 + 0.5);
    let key = max(dot(n, key_dir), 0.0) * 0.48;
    let fill = max(dot(n, fill_dir), 0.0) * 0.16;
    let head = max(dot(n, view_dir), 0.0) * 0.20;
    let half_v = normalize(key_dir + view_dir);
    let spec = pow(max(dot(n, half_v), 0.0), 32.0) * 0.07;
    let back_tint = select(0.72, 1.0, is_front);
    let shade = min(hemi + key + fill + head, 1.05) * back_tint;
    let base_rgb = iletki_color_to_target(color.rgb);
    let lit = base_rgb * shade + vec3<f32>(spec * back_tint);
    return vec4<f32>(lit, color.a);
}

// Host-configured lighting (`Scene3DLayer::set_lighting`). Reduces to `shade_mesh` above with
// the default `SceneLighting`, which never takes this path.
// Direction toward the eye for custom lighting: per fragment, or one per view along the camera
// axis (`SceneLighting::headlight_from_view_axis`), derived from the camera's inverse projection.
fn iletki_light_view_dir(pos_rel: vec3<f32>, view_axis: bool) -> vec3<f32> {
    if (!view_axis) {
        return normalize(-pos_rel);
    }
    let near = iletki_camera.inv_view_proj_rel * vec4<f32>(0.0, 0.0, 1.0, 1.0);
    let far = iletki_camera.inv_view_proj_rel * vec4<f32>(0.0, 0.0, 0.5, 1.0);
    return normalize(near.xyz / near.w - far.xyz / far.w);
}

fn iletki_light_dir(d: vec3<f32>, view_frame: bool) -> vec3<f32> {
    if (!view_frame) {
        return d;
    }
    let m = iletki_camera.view_proj_rel;
    let r = normalize(vec3<f32>(m[0].x, m[1].x, m[2].x));
    let u = normalize(vec3<f32>(m[0].y, m[1].y, m[2].y));
    let b = normalize(cross(r, u));
    return normalize(r * d.x + u * d.y + b * d.z);
}

fn shade_mesh_custom(
    pos_rel: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    is_front: bool,
) -> vec4<f32> {
    // A zero normal marks flat colour (reference planes, fills): drawn unlit.
    if (dot(normal, normal) < 0.25) {
        return vec4<f32>(iletki_color_to_target(color.rgb), color.a);
    }
    let l = iletki_lighting();
    let n_raw = normalize(normal);
    let n = select(-n_raw, n_raw, is_front);
    let back_tint = select(l.up.w, 1.0, is_front);
    if (iletki_ibl_enabled()) {
        let base_linear = iletki_srgb_to_linear(color.rgb);
        let default_rough = l.ibl_ground_rough.w;
        let default_metal = f32(l.ibl_modes.w >> 16u) / 65535.0;
        let lit = iletki_shade_studio_ibl(
            pos_rel,
            n,
            base_linear,
            default_rough,
            default_metal,
            back_tint,
            vec3<f32>(0.0),
        );
        return vec4<f32>(lit, color.a);
    }
    let view_dir = iletki_light_view_dir(pos_rel, (l.params.w & 2u) != 0u);
    let view_frame = (l.params.w & 4u) != 0u;
    let key_dir = iletki_light_dir(l.key.xyz, view_frame);
    let fill_dir = iletki_light_dir(l.fill.xyz, view_frame);
    let up_dir = iletki_light_dir(l.up.xyz, view_frame);
    let ambient = mix(l.ground.rgb, l.sky.rgb, dot(n, up_dir) * 0.5 + 0.5);
    let key = max(dot(n, key_dir), 0.0) * l.key_color.rgb * l.key_color.w;
    let fill = max(dot(n, fill_dir), 0.0) * l.fill_color.rgb * l.fill_color.w;
    let head = max(dot(n, view_dir), 0.0) * l.key.w;
    let half_v = normalize(key_dir + view_dir);
    let spec = pow(max(dot(n, half_v), 0.0), l.fill.w) * l.sky.w;
    let shade = min(ambient + key + fill + vec3<f32>(head), vec3<f32>(l.ground.w)) * back_tint;
    if ((l.params.w & 1u) != 0u) {
        // Display-space shading: light the stored sRGB values, then convert for the target.
        let shown = min(color.rgb * shade + l.key_color.rgb * (spec * back_tint), vec3<f32>(1.0));
        return vec4<f32>(iletki_color_to_target(shown), color.a);
    }
    let base_rgb = iletki_color_to_target(color.rgb);
    let lit = base_rgb * shade + l.key_color.rgb * (spec * back_tint);
    return vec4<f32>(lit, color.a);
}

fn iletki_shade_studio_ibl(
    pos_rel: vec3<f32>,
    n: vec3<f32>,
    base_linear: vec3<f32>,
    roughness: f32,
    metallic: f32,
    back_tint: f32,
    emissive: vec3<f32>,
) -> vec3<f32> {
    let l = iletki_lighting();
    let view_dir = iletki_light_view_dir(pos_rel, (l.params.w & 2u) != 0u);
    let view_frame = (l.params.w & 4u) != 0u;
    let ibl_view_frame = (l.ibl_modes.w & 1u) != 0u;
    let key_dir = iletki_light_dir(l.key.xyz, view_frame);
    let fill_dir = iletki_light_dir(l.fill.xyz, view_frame);
    let up_dir = iletki_light_dir(l.up.xyz, ibl_view_frame);

    let rough = clamp(roughness, 0.04, 1.0);
    let metal = clamp(metallic, 0.0, 1.0);
    let n_dot_v = max(dot(n, view_dir), 1e-4);
    let f0 = mix(vec3<f32>(0.04), base_linear, metal);
    let ibl_w = iletki_ibl_multi_scatter(f0, rough, n_dot_v, metal);

    let r_dir = reflect(-view_dir, n);
    let irradiance = iletki_sample_procedural_env(
        n,
        1.0,
        up_dir,
        l.ibl_zenith_exposure.xyz,
        l.ibl_horizon_intensity.xyz,
        l.ibl_ground_rough.xyz,
        l.ibl_modes.y,
        key_dir,
        l.key_color.rgb,
    );
    let prefiltered = iletki_sample_procedural_env(
        r_dir,
        rough,
        up_dir,
        l.ibl_zenith_exposure.xyz,
        l.ibl_horizon_intensity.xyz,
        l.ibl_ground_rough.xyz,
        l.ibl_modes.y,
        key_dir,
        l.key_color.rgb,
    );
    let ibl = (ibl_w.diff_weight * base_linear * irradiance + prefiltered * ibl_w.spec_weight)
        * l.ibl_horizon_intensity.w;

    let key_ndotl = max(dot(n, key_dir), 0.0);
    let fill_ndotl = max(dot(n, fill_dir), 0.0);
    let head_ndotl = max(dot(n, view_dir), 0.0);
    let direct_diff = ibl_w.diff_weight * base_linear
        * (l.key_color.rgb * (key_ndotl * l.key_color.w)
            + l.fill_color.rgb * (fill_ndotl * l.fill_color.w)
            + vec3<f32>(head_ndotl * l.key.w));
    let half_v = normalize(key_dir + view_dir);
    let n_dot_h = max(dot(n, half_v), 0.0);
    let alpha_r = rough * rough;
    let a2 = alpha_r * alpha_r;
    let d_den = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * max(d_den * d_den, 1e-6));
    let direct_spec = ibl_w.spec_weight * l.key_color.rgb
        * (d_ggx * 0.25 * key_ndotl * l.key_color.w);

    let hdr = (ibl + direct_diff + direct_spec) * back_tint + emissive;
    let ldr_linear = iletki_apply_tonemap(hdr, l.ibl_zenith_exposure.w, l.ibl_modes.z);
    return select(
        iletki_linear_to_srgb(ldr_linear),
        ldr_linear,
        (iletki_camera.flags & 8u) != 0u,
    );
}

@fragment
fn fs_lit(in: ColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return shade_mesh(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_lit_unclipped(in: ColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return shade_mesh(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_edge(in: ColorOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a);
}

@fragment
fn fs_unlit(in: ColorOut) -> @location(0) vec4<f32> {
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a);
}

@fragment
fn fs_mask(in: MaskOut) -> @location(0) f32 {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return 1.0;
}

@fragment
fn fs_pick(in: PickOut) -> @location(0) vec2<u32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return in.pick_id;
}

@fragment
fn fs_pick_unclipped(in: PickOut) -> @location(0) vec2<u32> {
    return in.pick_id;
}
