// Wide edges of chunks packed into shared pages, placed by their storage transforms.
fn wide_page_vertex(vertex_index: u32, width_px: f32) -> WideEdgeOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, start, st.placement, width_px);
}

// Repeated pages: one prototype, the chunk slot per instance.
fn wide_repeated_vertex(vertex_index: u32, slot: u32, width_px: f32) -> WideEdgeOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, wide_segment_start(vertex_index), st.placement, width_px);
}

@vertex
fn vs_wide_edge_page(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_page_vertex(vertex_index, wide_params.width_px);
}

@vertex
fn vs_wide_edge_repeated(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideEdgeOut {
    return wide_repeated_vertex(vertex_index, slot, wide_params.width_px);
}

@vertex
fn vs_wide_hidden_page(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    return wide_page_vertex(vertex_index, wide_params.hidden_width_px);
}

@vertex
fn vs_wide_hidden_repeated(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideEdgeOut {
    return wide_repeated_vertex(vertex_index, slot, wide_params.hidden_width_px);
}
