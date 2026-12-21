@vertex
fn vs_mesh_sampled(v: VertIn) -> SampledColorOut {
    return sampled_color(mesh_vertex(v));
}

@vertex
fn vs_depth_sampled(@location(0) position: vec3<f32>) -> SampledDepthOut {
    return sampled_depth(mask_vertex_pos(position, object));
}

@vertex
fn vs_edge_sampled(v: EdgeVertIn) -> SampledColorOut {
    return sampled_color(edge_vertex(v));
}

@fragment
fn fs_lit_sampled(in: SampledColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.sample_pos_rel)) {
        discard;
    }
    return shade_mesh(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_edge_sampled(in: SampledColorOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.sample_pos_rel)) {
        discard;
    }
    return vec4<f32>(iletki_color_to_target(in.color.rgb), in.color.a);
}

@fragment
fn fs_mask_sampled(in: SampledColorOut) -> @location(0) f32 {
    if (iletki_is_clipped(in.sample_pos_rel)) {
        discard;
    }
    return 1.0;
}

// Depth prepass output of the sampled section path: visibility at the sample position.
struct SampledDepthOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(3) @interpolate(perspective, sample) sample_pos_rel: vec3<f32>,
};

fn sampled_depth(m: MaskOut) -> SampledDepthOut {
    return SampledDepthOut(m.clip_pos, m.pos_rel);
}

@fragment
fn fs_depth_sampled(in: SampledDepthOut) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.sample_pos_rel)) {
        discard;
    }
    return vec4<f32>(0.0);
}

@fragment
fn fs_depth_select_sampled(in: SampledDepthOut) -> DepthSelectOut {
    if (iletki_is_clipped(in.sample_pos_rel)) {
        discard;
    }
    return DepthSelectOut(vec4<f32>(0.0), vec2<u32>(0u));
}
