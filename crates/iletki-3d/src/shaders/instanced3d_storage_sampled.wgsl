@vertex
fn vs_inst_sampled_storage(v: VertIn, idx_in: InstIndexIn) -> SampledColorOut {
    return sampled_color(instanced_vertex(v, load_instance(idx_in.inst_idx)));
}
