// Direct/fallback per-draw sampled-section MRT selection material fragment entry point.
@fragment
fn fs_lit_select_mat_sampled(
    in: SampledColorSelectOut,
    @builtin(front_facing) is_front: bool,
) -> SampledLitSelectOut {
    return SampledLitSelectOut(
        shade_mesh_material(in.pos_rel, in.normal, in.color, is_front, direct_material),
        pack_slot_id(in.slot_id),
        section_sample_mask(in.sample_pos_rel),
    );
}
