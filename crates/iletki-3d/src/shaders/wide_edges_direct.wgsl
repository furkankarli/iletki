// Wide edges of chunks with their own vertex buffers, placed by the `object` uniform.
@vertex
fn vs_wide_edge_direct(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.width_px,
    );
}

@vertex
fn vs_wide_hidden_direct(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.hidden_width_px,
    );
}
