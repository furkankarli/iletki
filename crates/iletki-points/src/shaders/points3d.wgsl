// Camera-relative Reversed-Z instanced billboard splat shaders for 3D point clouds.
// Uses a 3-vertex single circumscribing triangle for circular splats (-50% triangles, -25% VS),
// a 4-vertex discard-free TriangleStrip quad for square splats, and a 4-vertex quad with an exact
// per-sample coverage mask for opaque disc splats across Vulkan, Metal, DX12, WebGPU and
// OpenGL/WebGL2.

// Color attachment sample count of the disc pipeline (1, 2, 4 or 8).
override POINT_SAMPLES: u32 = 1u;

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
    // `x` = exact vertical projection scale (`1/tan(fov_y/2)` for persp, `2/view_height` for ortho),
    // `y` = `2.0 / vp_x`, `z` = `2.0 / vp_y`, `w` = precomputed `eff_r / r_denom` for Pixels mode.
    proj_and_inv_vp: vec4<f32>,
    // Precomputed for Pixels mode (`modes.z == 0`):
    // `x` = `eff_r * 2.0 / vp_x`, `y` = `eff_r * 2.0 / vp_y`, `z` = `outer`, `w` = `inv_aa`.
    pixels_circle: vec4<f32>,
    // Precomputed for Pixels mode (`modes.z == 0`):
    // `x` = `r_px * 2.0 / vp_x`, `y` = `r_px * 2.0 / vp_y`, `z` = `outer * outer`, `w` = 0.0.
    pixels_square_and_outer_sq: vec4<f32>,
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

struct CircleVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    // `clip_pos.w` is constant across all 3 vertices of a billboard splat, so screen-space linear
    // interpolation matches perspective interpolation while avoiding per-fragment 1/w scaling.
    @location(0) @interpolate(linear) quad_uv: vec2<f32>,
    // Packed into one flat vec4<u32> (2 parameter-cache slots total instead of 3):
    // `x` = pack2x16float(color.rg), `y` = pack2x16float(color.ba),
    // `z` = bitcast<u32>(outer), `w` = bitcast<u32>(inv_aa).
    @location(1) @interpolate(flat) packed: vec4<u32>,
};

struct DiscVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    // Disc-relative position at the pixel center: the disc edge is `|quad_uv| == 1`.
    @location(0) @interpolate(linear) quad_uv: vec2<f32>,
    // `x` = pack2x16float(color.rg), `y` = pack2x16float(color.ba), `z` unused,
    // `w` = bitcast<u32>(1 / radius_px): `quad_uv` change per framebuffer pixel.
    @location(1) @interpolate(flat) packed: vec4<u32>,
};

struct DiscFragOut {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

struct SquareVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
};

struct PickVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) @interpolate(flat) pick_id: vec2<u32>,
};

fn corner_offset_quad(vid: u32) -> vec2<f32> {
    let x = select(-1.0, 1.0, (vid & 1u) != 0u);
    let y = select(-1.0, 1.0, (vid & 2u) != 0u);
    return vec2<f32>(x, y);
}

// Equilateral triangle strictly circumscribing the unit circle (`|p| <= 1`), CCW winding:
// v0 = (-sqrt(3), -1), v1 = (+sqrt(3), -1), v2 = (0, +2).
fn corner_offset_tri(vid: u32) -> vec2<f32> {
    let x = select(select(0.0, 1.7320509, vid == 1u), -1.7320509, vid == 0u);
    let y = select(-1.0, 2.0, vid == 2u);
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
    let proj_y = pu.proj_and_inv_vp.x;
    let world_r = pu.size_and_range.y * 0.5;
    let ndc_r = select(world_r * proj_y, (world_r * proj_y) / max(clip_w, 1e-4), pu.modes.w != 0u);
    let px_r = ndc_r * (iletki_camera.viewport_px.y * 0.5);
    return clamp(px_r, min_r, max_r);
}

fn resolve_point_color(pt: PointVertIn) -> vec4<f32> {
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
    return vec4<f32>(iletki_color_to_target(col.rgb), col.a);
}

@vertex
fn vs_color_circle(
    @builtin(vertex_index) vid: u32,
    pt: PointVertIn,
) -> CircleVertOut {
    var out: CircleVertOut;
    let pos_rel = pt.local_pos + pu.offset_rel_and_elev.xyz;
    if (iletki_is_clipped(pos_rel)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.packed = vec4<u32>(0u);
        return out;
    }

    let clip_center = iletki_project_3d(pos_rel);
    if (clip_center.w <= 1e-6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.packed = vec4<u32>(0u);
        return out;
    }

    let corner = corner_offset_tri(vid);
    var ndc_delta: vec2<f32>;
    var outer: f32;
    var inv_aa: f32;
    if (pu.modes.z == 0u) {
        // Pixels mode: all billboard and AA constants were precomputed on the CPU (0 VS divs).
        ndc_delta = corner * pu.pixels_circle.xy;
        out.quad_uv = corner * pu.proj_and_inv_vp.w;
        outer = pu.pixels_circle.z;
        inv_aa = pu.pixels_circle.w;
    } else {
        let r_px = compute_radius_px(clip_center.w);
        let r_denom = max(r_px, 0.25);
        let aa = max(1.0 / max(r_px, 0.5), 0.02);
        outer = 1.0 + aa * 0.5;
        inv_aa = 1.0 / aa;
        let eff_r = r_px + 0.5;
        ndc_delta = corner * (eff_r * pu.proj_and_inv_vp.yz);
        out.quad_uv = corner * (eff_r / r_denom);
    }

    out.clip_pos = vec4<f32>(
        clip_center.x + ndc_delta.x * clip_center.w,
        clip_center.y + ndc_delta.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    // On Vulkan/Metal/DX12/WebGPU `@interpolate(flat)` always reads the first vertex (`vid == 0`),
    // cutting LUT texture fetches and sRGB/packing work by 3x. OpenGL (`flat, either`) computes all
    // vertices.
    if (!ILETKI_FLAT_FIRST || vid == 0u) {
        let col = resolve_point_color(pt);
        out.packed = vec4<u32>(
            pack2x16float(col.rg),
            pack2x16float(col.ba),
            bitcast<u32>(outer),
            bitcast<u32>(inv_aa),
        );
    } else {
        out.packed = vec4<u32>(0u);
    }
    return out;
}

@fragment
fn fs_color_circle(in: CircleVertOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.quad_uv, in.quad_uv);
    var outer: f32;
    var outer_sq: f32;
    var inv_aa: f32;
    if (pu.modes.z == 0u) {
        outer = pu.pixels_circle.z;
        outer_sq = pu.pixels_square_and_outer_sq.z;
        inv_aa = pu.pixels_circle.w;
    } else {
        outer = bitcast<f32>(in.packed.z);
        outer_sq = outer * outer;
        inv_aa = bitcast<f32>(in.packed.w);
    }
    if (d2 > outer_sq) {
        discard;
    }
    let d = sqrt(d2);
    let t = clamp((outer - d) * inv_aa, 0.0, 1.0);
    let col_ba = unpack2x16float(in.packed.y);
    let alpha = col_ba.y * (t * t * (3.0 - 2.0 * t));
    if (alpha <= 0.01) {
        discard;
    }
    let col_rg = unpack2x16float(in.packed.x);
    // Subtle radial micro-shading keeps dense LiDAR clusters legible even without EDL.
    let shade = 1.0 - 0.12 * min(d2, 1.0);
    return vec4<f32>(vec3<f32>(col_rg.x, col_rg.y, col_ba.x) * shade, alpha);
}

@vertex
fn vs_color_square(
    @builtin(vertex_index) vid: u32,
    pt: PointVertIn,
) -> SquareVertOut {
    var out: SquareVertOut;
    let pos_rel = pt.local_pos + pu.offset_rel_and_elev.xyz;
    if (iletki_is_clipped(pos_rel)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let clip_center = iletki_project_3d(pos_rel);
    if (clip_center.w <= 1e-6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let corner = corner_offset_quad(vid);
    var ndc_delta: vec2<f32>;
    if (pu.modes.z == 0u) {
        ndc_delta = corner * pu.pixels_square_and_outer_sq.xy;
    } else {
        let r_px = compute_radius_px(clip_center.w);
        ndc_delta = corner * (r_px * pu.proj_and_inv_vp.yz);
    }

    out.clip_pos = vec4<f32>(
        clip_center.x + ndc_delta.x * clip_center.w,
        clip_center.y + ndc_delta.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    // TriangleStrip triangles are (0,1,2) and (1,2,3); only vertices 0 and 1 are provoking vertices.
    if (!ILETKI_FLAT_FIRST || vid < 2u) {
        out.color = resolve_point_color(pt);
    } else {
        out.color = vec4<f32>(0.0);
    }
    return out;
}

@fragment
fn fs_color_square(in: SquareVertOut) -> @location(0) vec4<f32> {
    return in.color;
}

// Standard sample positions (Vulkan, Metal, D3D and WebGPU share them) as offsets from the
// pixel center in framebuffer pixels, y down.
fn standard_sample_offset(i: u32) -> vec2<f32> {
    switch (POINT_SAMPLES) {
        case 2u: {
            return select(vec2<f32>(-0.25, -0.25), vec2<f32>(0.25, 0.25), i == 0u);
        }
        case 4u: {
            var p = array<vec2<f32>, 4>(
                vec2<f32>(-0.125, -0.375),
                vec2<f32>(0.375, -0.125),
                vec2<f32>(-0.375, 0.125),
                vec2<f32>(0.125, 0.375),
            );
            return p[i];
        }
        case 8u: {
            var p = array<vec2<f32>, 8>(
                vec2<f32>(1.0, -3.0),
                vec2<f32>(-1.0, 3.0),
                vec2<f32>(5.0, 1.0),
                vec2<f32>(-3.0, -5.0),
                vec2<f32>(-5.0, 5.0),
                vec2<f32>(-7.0, -1.0),
                vec2<f32>(3.0, 7.0),
                vec2<f32>(7.0, -7.0),
            );
            return p[i] * 0.0625;
        }
        default: {
            return vec2<f32>(0.0);
        }
    }
}

@vertex
fn vs_color_disc(
    @builtin(vertex_index) vid: u32,
    pt: PointVertIn,
) -> DiscVertOut {
    var out: DiscVertOut;
    let pos_rel = pt.local_pos + pu.offset_rel_and_elev.xyz;
    let clip_center = iletki_project_3d(pos_rel);
    if (iletki_is_clipped(pos_rel) || clip_center.w <= 1e-6) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.quad_uv = vec2<f32>(2.0, 2.0);
        out.packed = vec4<u32>(0u);
        return out;
    }

    // One triangle circumscribes the disc with a 1/64 px margin (one primitive per point, like the
    // circle), so every sample inside the disc is rasterized and the mask alone decides coverage.
    let r_px = max(compute_radius_px(clip_center.w), 0.5);
    let half_px = r_px + 0.015625;
    let corner = corner_offset_tri(vid);
    let ndc_delta = corner * (half_px * pu.proj_and_inv_vp.yz);
    out.clip_pos = vec4<f32>(
        clip_center.x + ndc_delta.x * clip_center.w,
        clip_center.y + ndc_delta.y * clip_center.w,
        clip_center.z,
        clip_center.w,
    );
    // NDC y points up and framebuffer y down: flip so `quad_uv` follows framebuffer axes.
    out.quad_uv = vec2<f32>(corner.x, -corner.y) * (half_px / r_px);
    if (!ILETKI_FLAT_FIRST || vid == 0u) {
        let col = resolve_point_color(pt);
        out.packed = vec4<u32>(
            pack2x16float(col.rg),
            pack2x16float(col.ba),
            0u,
            bitcast<u32>(1.0 / r_px),
        );
    } else {
        out.packed = vec4<u32>(0u);
    }
    return out;
}

// Opaque disc: each sample is tested against the exact circle, so edges get the same multisample
// antialiasing as real disc geometry, with depth written per covered sample and no blending.
@fragment
fn fs_color_disc(in: DiscVertOut) -> DiscFragOut {
    let px_to_uv = bitcast<f32>(in.packed.w);
    var mask = 0u;
    for (var i = 0u; i < max(POINT_SAMPLES, 1u); i = i + 1u) {
        let uv = in.quad_uv + standard_sample_offset(i) * px_to_uv;
        if (dot(uv, uv) <= 1.0) {
            mask = mask | (1u << i);
        }
    }
    if (mask == 0u) {
        discard;
    }
    let col_rg = unpack2x16float(in.packed.x);
    let col_b = unpack2x16float(in.packed.y).x;
    // Same radial micro-shading as the antialiased circle.
    let shade = 1.0 - 0.12 * min(dot(in.quad_uv, in.quad_uv), 1.0);
    var out: DiscFragOut;
    out.color = vec4<f32>(vec3<f32>(col_rg.x, col_rg.y, col_b) * shade, 1.0);
    out.mask = mask;
    return out;
}

// OpenGL / WebGL2 fallback (GLSL ES 3.0 has no `gl_SampleMask`): the disc is cut at the pixel
// center, so its rim is aliased per pixel even with MSAA.
@fragment
fn fs_color_disc_center(in: DiscVertOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.quad_uv, in.quad_uv);
    if (d2 > 1.0) {
        discard;
    }
    let col_rg = unpack2x16float(in.packed.x);
    let col_b = unpack2x16float(in.packed.y).x;
    return vec4<f32>(vec3<f32>(col_rg.x, col_rg.y, col_b) * (1.0 - 0.12 * d2), 1.0);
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
    let corner = corner_offset_quad(vid);
    let ndc_delta = corner * (r_px * pu.proj_and_inv_vp.yz);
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
    if (pu.modes.y != 1u && dot(in.quad_uv, in.quad_uv) > 1.0) {
        discard;
    }
    return in.pick_id;
}
