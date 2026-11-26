// Camera-relative Reversed-Z instanced billboard splat shaders for 3D point clouds.
// Uses 4-vertex TriangleStrip per point so arbitrary splat sizes and analytic anti-aliased circles
// work identically across Vulkan, Metal, DX12, WebGPU and OpenGL/WebGL2.

struct PointUniforms {
    // Chunk origin minus camera position in f32 camera-relative meters, plus chunk elevation offset
    // along the active elevation axis (`w`).
    offset_rel_and_elev: vec4<f32>,
    // World-space elevation axis (`xyz`) and scalar/elevation scale (`1.0 / (max - min)`).
    elev_axis_and_inv_span: vec4<f32>,
    // `x` = scalar min (or 0 for elevation, already baked into `offset_rel_and_elev.w`),
    // `y` = point size (logical px when size_mode==0, world meters when size_mode==1),
    // `z` = min physical pixel radius, `w` = max physical pixel radius.
    size_and_range: vec4<f32>,
    // `x` = exact vertical projection scale (`1/tan(fov_y/2)` for persp, `2/view_height` for ortho).
    proj_params: vec4<f32>,
    // `x` = color_mode (0=vertex, 1=scalar LUT, 2=elevation LUT),
    // `y` = shape (0=circle, 1=square),
    // `z` = size_mode (0=screen pixels, 1=world meters),
    // `w` = 1 if projection is perspective, 0 if ortho.
    modes: vec4<u32>,
};

@group(1) @binding(0)
var<uniform> pu: PointUniforms;

@group(1) @binding(1)
var lut_tex: texture_2d<f32>;

@group(1) @binding(2)
var lut_sampler: sampler;

struct PointVertIn {
    @location(0) local_pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) scalar: f32,
};

struct ColorVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) radius_px: f32,
};

struct PickVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) @interpolate(flat) pick_id: vec2<u32>,
};

fn corner_offset(vid: u32) -> vec2<f32> {
    let x = select(-1.0, 1.0, (vid & 1u) != 0u);
    let y = select(-1.0, 1.0, (vid & 2u) != 0u);
    return vec2<f32>(x, y);
}

fn compute_radius_px(clip_w: f32) -> f32 {
    let min_r = pu.size_and_range.z;
    let max_r = pu.size_and_range.w;
    if (pu.modes.z == 0u) {
        // Screen-space logical diameter -> physical radius.
        return clamp(pu.size_and_range.y * iletki_camera.dpi_scale * 0.5, min_r, max_r);
    }
    // World-space diameter projected into physical pixels via exact vertical projection scale.
    let proj_y = pu.proj_params.x;
    let world_r = pu.size_and_range.y * 0.5;
    let ndc_r = select(world_r * proj_y, (world_r * proj_y) / max(clip_w, 1e-4), pu.modes.w != 0u);
    let px_r = ndc_r * (iletki_camera.viewport_px.y * 0.5);
    return clamp(px_r, min_r, max_r);
}

@vertex
fn vs_color(
    @builtin(vertex_index) vid: u32,
    pt: PointVertIn,
) -> ColorVertOut {
    var out: ColorVertOut;
    let pos_rel = pt.local_pos + pu.offset_rel_and_elev.xyz;
    if (iletki_is_clipped(pos_rel)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.color = vec4<f32>(0.0);
        out.radius_px = 0.0;
        return out;
    }

    let clip_center = iletki_project_3d(pos_rel);
    if (clip_center.w <= 1e-6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.color = vec4<f32>(0.0);
        out.radius_px = 0.0;
        return out;
    }

    let r_px = compute_radius_px(clip_center.w);
    // Expand quad by 0.5 px for analytic anti-aliased edge feathering on circles.
    let pad_px = select(0.5, 0.0, pu.modes.y != 0u);
    let eff_r = r_px + pad_px;
    let corner = corner_offset(vid);
    let vp = max(iletki_camera.viewport_px, vec2<f32>(1.0, 1.0));
    let ndc_delta = corner * (eff_r * 2.0 / vp);

    out.clip_pos = vec4<f32>(
        clip_center.x + ndc_delta.x * clip_center.w,
        clip_center.y + ndc_delta.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    out.quad_uv = corner * (eff_r / max(r_px, 0.25));
    out.radius_px = r_px;

    var col = pt.color;
    if (pu.modes.x == 1u) {
        let t = clamp((pt.scalar - pu.size_and_range.x) * pu.elev_axis_and_inv_span.w, 0.0, 1.0);
        let mapped = textureSampleLevel(lut_tex, lut_sampler, vec2<f32>(t, 0.5), 0.0);
        col = vec4<f32>(mapped.rgb, pt.color.a);
    } else if (pu.modes.x == 2u) {
        let elev_rel = dot(pt.local_pos, pu.elev_axis_and_inv_span.xyz) + pu.offset_rel_and_elev.w;
        let t = clamp(elev_rel * pu.elev_axis_and_inv_span.w, 0.0, 1.0);
        let mapped = textureSampleLevel(lut_tex, lut_sampler, vec2<f32>(t, 0.5), 0.0);
        col = vec4<f32>(mapped.rgb, pt.color.a);
    }
    out.color = vec4<f32>(iletki_color_to_target(col.rgb), col.a);
    return out;
}

@fragment
fn fs_color(in: ColorVertOut) -> @location(0) vec4<f32> {
    if (pu.modes.y == 0u) {
        let d = length(in.quad_uv);
        let aa = max(1.0 / max(in.radius_px, 0.5), 0.02);
        if (d > 1.0 + aa * 0.5) {
            discard;
        }
        // Subtle radial micro-shading keeps dense LiDAR clusters legible even without EDL.
        let shade = 1.0 - 0.12 * clamp(d * d, 0.0, 1.0);
        let alpha = in.color.a * smoothstep(1.0 + aa * 0.5, 1.0 - aa * 0.5, d);
        if (alpha <= 0.01) {
            discard;
        }
        return vec4<f32>(in.color.rgb * shade, alpha);
    }
    return in.color;
}

@vertex
fn vs_pick(
    @builtin(vertex_index) vid: u32,
    @location(0) local_pos: vec3<f32>,
    @location(3) pick_id: vec2<u32>,
) -> PickVertOut {
    var out: PickVertOut;
    let pos_rel = local_pos + pu.offset_rel_and_elev.xyz;
    if (iletki_is_clipped(pos_rel) || (pick_id.x == 0u && pick_id.y == 0u)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.pick_id = vec2<u32>(0u, 0u);
        return out;
    }

    let clip_center = iletki_project_3d(pos_rel);
    if (clip_center.w <= 1e-6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.pick_id = vec2<u32>(0u, 0u);
        return out;
    }

    let r_px = max(compute_radius_px(clip_center.w), 1.0);
    let corner = corner_offset(vid);
    let vp = max(iletki_camera.viewport_px, vec2<f32>(1.0, 1.0));
    let ndc_delta = corner * (r_px * 2.0 / vp);
    out.clip_pos = vec4<f32>(
        clip_center.x + ndc_delta.x * clip_center.w,
        clip_center.y + ndc_delta.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    out.quad_uv = corner;
    out.pick_id = pick_id;
    return out;
}

@fragment
fn fs_pick(in: PickVertOut) -> @location(0) vec2<u32> {
    if (pu.modes.y == 0u && dot(in.quad_uv, in.quad_uv) > 1.0) {
        discard;
    }
    return in.pick_id;
}
