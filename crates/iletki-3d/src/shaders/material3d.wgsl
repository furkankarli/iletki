// Persistent per-chunk CAD/BIM material evaluation (48-byte aligned MaterialGpu).
struct MaterialGpu {
    base_color_factor: vec4<f32>,
    emissive_roughness: vec4<f32>,
    metallic: f32,
    opacity: f32,
    backface_tint: f32,
    flags: u32,
};

fn shade_mesh_material(
    pos_rel: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    is_front: bool,
    mat: MaterialGpu,
) -> vec4<f32> {
    let base_rgb = iletki_color_to_target(color.rgb) * mat.base_color_factor.rgb;
    let alpha = clamp(color.a * mat.base_color_factor.a * mat.opacity, 0.0, 1.0);
    // Bit 0: UNLIT.
    if ((mat.flags & 1u) != 0u) {
        return vec4<f32>(base_rgb + mat.emissive_roughness.rgb, alpha);
    }
    if (iletki_lighting_is_custom()) {
        return shade_mesh_material_custom(
            pos_rel,
            normal,
            is_front,
            mat,
            base_rgb,
            color.rgb * mat.base_color_factor.rgb,
            alpha,
        );
    }
    let n_raw = normalize(normal);
    let n = select(-n_raw, n_raw, is_front);
    let view_dir = normalize(-pos_rel);
    let key_dir = normalize(vec3<f32>(0.45, 0.35, 0.82));
    let fill_dir = normalize(vec3<f32>(-0.6, -0.5, 0.3));
    let hemi = mix(0.22, 0.36, n.z * 0.5 + 0.5);
    let key = max(dot(n, key_dir), 0.0) * 0.48;
    let fill = max(dot(n, fill_dir), 0.0) * 0.16;
    let head = max(dot(n, view_dir), 0.0) * 0.20;
    let rough = clamp(mat.emissive_roughness.w, 0.04, 1.0);
    let shininess = exp2(mix(8.0, 2.0, rough));
    let half_v = normalize(key_dir + view_dir);
    let spec_term = pow(max(dot(n, half_v), 0.0), shininess);
    let metallic = clamp(mat.metallic, 0.0, 1.0);
    let spec_strength = mix(0.07, 0.48, metallic) * mix(1.35, 0.25, rough);
    let spec_color = mix(vec3<f32>(1.0), base_rgb, metallic);
    // Bit 1: DOUBLE_SIDED_UNIFORM disables interior back-face darkening.
    let back_tint = select(mat.backface_tint, 1.0, is_front || (mat.flags & 2u) != 0u);
    let diffuse_scale = 1.0 - metallic * 0.65;
    let shade = min(hemi + key + fill + head, 1.05) * back_tint * diffuse_scale;
    let lit = base_rgb * shade + spec_color * (spec_term * spec_strength * back_tint) + mat.emissive_roughness.rgb;
    return vec4<f32>(lit, alpha);
}

// Host-configured lighting (`Scene3DLayer::set_lighting`) for persistent materials. With the
// default `SceneLighting` it equals the fixed branch of `shade_mesh_material`, which never calls it.
fn shade_mesh_material_custom(
    pos_rel: vec3<f32>,
    normal: vec3<f32>,
    is_front: bool,
    mat: MaterialGpu,
    target_rgb: vec3<f32>,
    stored_rgb: vec3<f32>,
    alpha: f32,
) -> vec4<f32> {
    // A zero normal marks flat colour (reference planes, fills): drawn unlit.
    if (dot(normal, normal) < 0.25) {
        return vec4<f32>(target_rgb, alpha);
    }
    let l = iletki_lighting();
    let n_raw = normalize(normal);
    let n = select(-n_raw, n_raw, is_front);
    let rough = clamp(mat.emissive_roughness.w, 0.04, 1.0);
    let metallic = clamp(mat.metallic, 0.0, 1.0);
    let back_tint = select(mat.backface_tint, 1.0, is_front || (mat.flags & 2u) != 0u);
    if (iletki_ibl_enabled()) {
        let base_linear = iletki_srgb_to_linear(stored_rgb);
        let lit = iletki_shade_studio_ibl(
            pos_rel,
            n,
            base_linear,
            rough,
            metallic,
            back_tint,
            mat.emissive_roughness.rgb,
        );
        return vec4<f32>(lit, alpha);
    }
    // Display-space shading lights the stored sRGB values and converts the result.
    let display = (l.params.w & 1u) != 0u;
    let base_rgb = select(target_rgb, stored_rgb, display);
    let view_dir = iletki_light_view_dir(pos_rel, (l.params.w & 2u) != 0u);
    let view_frame = (l.params.w & 4u) != 0u;
    let key_dir = iletki_light_dir(l.key.xyz, view_frame);
    let fill_dir = iletki_light_dir(l.fill.xyz, view_frame);
    let up_dir = iletki_light_dir(l.up.xyz, view_frame);
    let ambient = mix(l.ground.rgb, l.sky.rgb, dot(n, up_dir) * 0.5 + 0.5);
    let key = max(dot(n, key_dir), 0.0) * l.key_color.rgb * l.key_color.w;
    let fill = max(dot(n, fill_dir), 0.0) * l.fill_color.rgb * l.fill_color.w;
    let head = max(dot(n, view_dir), 0.0) * l.key.w;
    let shininess = exp2(mix(8.0, 2.0, rough));
    let half_v = normalize(key_dir + view_dir);
    let spec_term = pow(max(dot(n, half_v), 0.0), shininess);
    // The default specular intensity is 0.07; scale the material's specular model with it.
    let spec_scale = l.sky.w / 0.07;
    let spec_strength = mix(0.07, 0.48, metallic) * mix(1.35, 0.25, rough) * spec_scale;
    let spec_color = mix(vec3<f32>(1.0), base_rgb, metallic) * l.key_color.rgb;
    let diffuse_scale = 1.0 - metallic * 0.65;
    let shade = min(ambient + key + fill + vec3<f32>(head), vec3<f32>(l.ground.w))
        * back_tint * diffuse_scale;
    let lit = base_rgb * shade + spec_color * (spec_term * spec_strength * back_tint)
        + mat.emissive_roughness.rgb;
    if (display) {
        return vec4<f32>(iletki_color_to_target(min(lit, vec3<f32>(1.0))), alpha);
    }
    return vec4<f32>(lit, alpha);
}
