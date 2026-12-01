// Wide edges of chunks packed into shared pages, placed by their storage transforms.
@vertex
fn vs_wide_edge_page(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, start, st.placement);
}

// Repeated pages: one prototype, the chunk slot per instance.
@vertex
fn vs_wide_edge_repeated(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideEdgeOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, wide_segment_start(vertex_index), st.placement);
}
