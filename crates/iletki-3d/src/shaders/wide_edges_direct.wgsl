// Wide edges of a chunk with its own edge buffer and uniform `object`.
@vertex
fn vs_wide_edge_direct(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.width_px,
        true,
    );
}

@vertex
fn vs_wide_edge_direct_unclipped(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.width_px,
        false,
    );
}

@vertex
fn vs_wide_hidden_direct(@builtin(vertex_index) vertex_index: u32) -> WideHiddenOut {
    return wide_hidden_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.hidden_width_px,
        true,
    );
}

@vertex
fn vs_wide_hidden_direct_unclipped(@builtin(vertex_index) vertex_index: u32) -> WideHiddenOut {
    return wide_hidden_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        object,
        wide_params.hidden_width_px,
        false,
    );
}

@vertex
fn vs_wide_line_direct_unclipped(@builtin(vertex_index) vertex_index: u32) -> LineEdgeOut {
    return line_edge_vertex(vertex_index, wide_segment_start(vertex_index), object);
}
