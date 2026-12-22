// Wide edges of chunks packed into shared pages, placed by their storage transforms.
@vertex
fn vs_wide_edge_page(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, start, st.placement, wide_params.width_px, true);
}

@vertex
fn vs_wide_edge_page_unclipped(@builtin(vertex_index) vertex_index: u32) -> WideEdgeOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(vertex_index, start, st.placement, wide_params.width_px, false);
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
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        st.placement,
        wide_params.width_px,
        true,
    );
}

@vertex
fn vs_wide_edge_repeated_unclipped(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideEdgeOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return wide_offscreen();
    }
    return wide_edge_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        st.placement,
        wide_params.width_px,
        false,
    );
}

@vertex
fn vs_wide_hidden_page(@builtin(vertex_index) vertex_index: u32) -> WideHiddenOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_hidden_offscreen();
    }
    return wide_hidden_vertex(vertex_index, start, st.placement, wide_params.hidden_width_px, true);
}

@vertex
fn vs_wide_hidden_page_unclipped(@builtin(vertex_index) vertex_index: u32) -> WideHiddenOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return wide_hidden_offscreen();
    }
    return wide_hidden_vertex(
        vertex_index,
        start,
        st.placement,
        wide_params.hidden_width_px,
        false,
    );
}

@vertex
fn vs_wide_hidden_repeated(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideHiddenOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return wide_hidden_offscreen();
    }
    return wide_hidden_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        st.placement,
        wide_params.hidden_width_px,
        true,
    );
}

@vertex
fn vs_wide_hidden_repeated_unclipped(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> WideHiddenOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return wide_hidden_offscreen();
    }
    return wide_hidden_vertex(
        vertex_index,
        wide_segment_start(vertex_index),
        st.placement,
        wide_params.hidden_width_px,
        false,
    );
}

@vertex
fn vs_wide_line_page_unclipped(@builtin(vertex_index) vertex_index: u32) -> LineEdgeOut {
    let start = wide_segment_start(vertex_index);
    let st = load_storage_transform(wide_slots[start]);
    if (!st.visible) {
        return line_edge_offscreen();
    }
    return line_edge_vertex(vertex_index, start, st.placement);
}

@vertex
fn vs_wide_line_repeated_unclipped(
    @builtin(vertex_index) vertex_index: u32,
    @location(3) slot: u32,
) -> LineEdgeOut {
    let st = load_storage_transform(slot);
    if (!st.visible) {
        return line_edge_offscreen();
    }
    return line_edge_vertex(vertex_index, wide_segment_start(vertex_index), st.placement);
}
