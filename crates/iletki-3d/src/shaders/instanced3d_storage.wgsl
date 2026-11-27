// Storage-backed indirect instanced vertex entry points (appended to `instanced3d.wgsl`
// on backends supporting vertex-stage storage buffers).
// Uses 16-byte aligned 32-byte `ColorInstGpu` records (2x vec4 loads, zero pick_id traffic).

struct ColorInstGpu {
    offset_color: vec4<f32>,
    scale_pad: vec4<f32>,
};

@group(1) @binding(1)
var<storage, read> color_insts: array<ColorInstGpu>;

struct InstIndexIn {
    @location(2) inst_idx: u32,
};

fn load_instance(idx: u32) -> InstIn {
    let ci = color_insts[idx];
    return InstIn(
        ci.offset_color.xyz,
        ci.scale_pad.xyz,
        bitcast<u32>(ci.offset_color.w),
        vec2<u32>(0u, 0u),
    );
}

@vertex
fn vs_inst_color_storage(v: VertIn, idx_in: InstIndexIn) -> ColorOut {
    return instanced_vertex(v, load_instance(idx_in.inst_idx));
}

@vertex
fn vs_inst_color_storage_front(v: VertIn, idx_in: InstIndexIn) -> OpaqueFastOut {
    return instanced_vertex_fast(v, load_instance(idx_in.inst_idx), true);
}

@vertex
fn vs_inst_color_storage_back(v: VertIn, idx_in: InstIndexIn) -> OpaqueFastOut {
    return instanced_vertex_fast(v, load_instance(idx_in.inst_idx), false);
}
