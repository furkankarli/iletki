@vertex
fn vs_inst_raster_storage(v: VertIn, idx_in: InstIndexIn) -> RasterClippedColorOut {
    return raster_clipped_color(instanced_vertex(v, load_instance(idx_in.inst_idx)));
}
