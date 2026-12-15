@vertex
fn vs_inst_raster_storage(v: VertIn, idx_in: InstIndexIn) -> RasterClippedColorOut {
    return raster_clipped_color(instanced_vertex(v, load_instance(idx_in.inst_idx)));
}

@vertex
fn vs_inst_raster_direct_storage(
    v: VertIn,
    @builtin(instance_index) inst_idx: u32,
) -> RasterClippedColorOut {
    return raster_clipped_color(instanced_vertex(v, load_instance(inst_idx)));
}
