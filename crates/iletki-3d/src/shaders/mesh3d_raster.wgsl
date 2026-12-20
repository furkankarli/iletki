@vertex
fn vs_mesh_raster(v: VertIn) -> RasterClippedColorOut {
    return raster_clipped_color(mesh_vertex(v));
}

@vertex
fn vs_depth_raster(@location(0) position: vec3<f32>) -> RasterClippedDepthOut {
    return raster_clipped_depth(mask_vertex_pos(position, object));
}

@vertex
fn vs_edge_raster(v: EdgeVertIn) -> RasterClippedColorOut {
    return raster_clipped_color(edge_vertex(v));
}

@fragment
fn fs_lit_raster(in: ColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return shade_mesh(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_mask_unclipped() -> @location(0) f32 {
    return 1.0;
}

// Depth prepass output of the hardware clip-distance section path.
struct RasterClippedDepthOut {
    @builtin(position) clip_pos: vec4<f32>,
    @builtin(clip_distances) plane_distances: array<f32, 6>,
};

fn raster_clipped_depth(m: MaskOut) -> RasterClippedDepthOut {
    return RasterClippedDepthOut(m.clip_pos, raster_clip_distances(m.pos_rel));
}
