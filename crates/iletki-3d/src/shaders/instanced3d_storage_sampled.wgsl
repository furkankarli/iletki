@vertex
fn vs_inst_sampled_storage(v: VertIn, idx_in: InstIndexIn) -> SampledColorOut {
    return sampled_color(instanced_vertex(v, load_instance(idx_in.inst_idx)));
}

@vertex
fn vs_inst_sampled_direct_storage(
    v: VertIn,
    @builtin(instance_index) inst_idx: u32,
) -> SampledColorOut {
    return sampled_color(instanced_vertex(v, load_instance(inst_idx)));
}
