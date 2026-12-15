// GPU-instanced camera-relative Reversed-Z 3D mesh shader (prepended with `iletki_wgpu::CAMERA_WGSL`).
// Draws 100,000+ repeated CAD/BIM/game objects in 1 draw call with 6 section clip planes and
// per-instance 64-bit GPU picking.

const INST_KEY_DIR: vec3<f32> = vec3<f32>(0.45058614, 0.35045589, 0.82106808);
const INST_FILL_DIR: vec3<f32> = vec3<f32>(-0.71713717, -0.59761431, 0.35856858);

struct BatchUniforms {
    // (batch_origin - camera_pos) computed in f64 on CPU every frame per ViewportId.
    offset_rel: vec3<f32>,
    _pad: f32,
};

@group(1) @binding(0)
var<uniform> batch: BatchUniforms;

struct VertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct InstIn {
    @location(2) inst_offset: vec3<f32>,
    @location(3) inst_scale: vec3<f32>,
    @location(4) inst_color: u32,
    @location(5) pick_id: vec2<u32>,
};

struct ColorOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

// Compact 2-vec4 output for unclipped opaque closed-solid faces (normal + precomputed hemi/key/fill
// base_shade + packed color_u32; cuts inter-stage parameter cache traffic by 33% on RDNA/Adreno).
struct OpaqueFastOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) @interpolate(flat) n_and_base: vec4<f32>,
    @location(2) @interpolate(flat) color_u32: u32,
};

struct PickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) pos_rel: vec3<f32>,
    @location(1) @interpolate(flat) pick_id: vec2<u32>,
};

fn instanced_vertex(v: VertIn, inst: InstIn) -> ColorOut {
    let inst_rel = inst.inst_offset + batch.offset_rel;
    let pos_rel = v.position * inst.inst_scale + inst_rel;
    let raw_color = unpack4x8unorm(inst.inst_color);
    var out: ColorOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.normal = v.normal;
    out.color = vec4<f32>(iletki_color_to_target(raw_color.rgb), raw_color.a);
    return out;
}

fn instanced_vertex_fast(v: VertIn, inst: InstIn, is_front: bool) -> OpaqueFastOut {
    let inst_rel = inst.inst_offset + batch.offset_rel;
    let pos_rel = v.position * inst.inst_scale + inst_rel;
    let n_raw = normalize(v.normal);
    let n = select(-n_raw, n_raw, is_front);
    let hemi = mix(0.22, 0.36, n.z * 0.5 + 0.5);
    let key = max(dot(n, INST_KEY_DIR), 0.0) * 0.48;
    let fill = max(dot(n, INST_FILL_DIR), 0.0) * 0.16;
    var out: OpaqueFastOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.n_and_base = vec4<f32>(n, (hemi + key) + fill);
    out.color_u32 = inst.inst_color;
    return out;
}

@vertex
fn vs_inst_color(v: VertIn, inst: InstIn) -> ColorOut {
    return instanced_vertex(v, inst);
}

@vertex
fn vs_inst_color_front(v: VertIn, inst: InstIn) -> OpaqueFastOut {
    return instanced_vertex_fast(v, inst, true);
}

@vertex
fn vs_inst_color_back(v: VertIn, inst: InstIn) -> OpaqueFastOut {
    return instanced_vertex_fast(v, inst, false);
}

@vertex
fn vs_inst_pick(v: VertIn, inst: InstIn) -> PickOut {
    let inst_rel = inst.inst_offset + batch.offset_rel;
    let pos_rel = v.position * inst.inst_scale + inst_rel;
    var out: PickOut;
    out.clip_pos = iletki_project_3d(pos_rel);
    out.pos_rel = pos_rel;
    out.pick_id = inst.pick_id;
    return out;
}

fn shade_instanced(pos_rel: vec3<f32>, normal: vec3<f32>, color: vec4<f32>, is_front: bool) -> vec4<f32> {
    let n_raw = normalize(normal);
    let n = select(-n_raw, n_raw, is_front);
    let view_dir = normalize(-pos_rel);
    let hemi = mix(0.22, 0.36, n.z * 0.5 + 0.5);
    let key = max(dot(n, INST_KEY_DIR), 0.0) * 0.48;
    let fill = max(dot(n, INST_FILL_DIR), 0.0) * 0.16;
    let head = max(dot(n, view_dir), 0.0) * 0.20;
    let back_tint = select(0.72, 1.0, is_front);
    let shade = min(((hemi + key) + fill) + head, 1.05) * back_tint;
    return vec4<f32>(color.rgb * shade, color.a);
}

@fragment
fn fs_inst_lit(in: ColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return shade_instanced(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_inst_lit_unclipped(in: ColorOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return shade_instanced(in.pos_rel, in.normal, in.color, is_front);
}

@fragment
fn fs_inst_lit_fast_front(in: OpaqueFastOut) -> @location(0) vec4<f32> {
    let view_dir = normalize(-in.pos_rel);
    let head = max(dot(in.n_and_base.xyz, view_dir), 0.0) * 0.20;
    let shade = min(in.n_and_base.w + head, 1.05);
    let rgb = iletki_color_to_target(unpack4x8unorm(in.color_u32).rgb);
    return vec4<f32>(rgb * shade, 1.0);
}

@fragment
fn fs_inst_lit_fast_back(in: OpaqueFastOut) -> @location(0) vec4<f32> {
    let view_dir = normalize(-in.pos_rel);
    let head = max(dot(in.n_and_base.xyz, view_dir), 0.0) * 0.20;
    let shade = min(in.n_and_base.w + head, 1.05) * 0.72;
    let rgb = iletki_color_to_target(unpack4x8unorm(in.color_u32).rgb);
    return vec4<f32>(rgb * shade, 1.0);
}

@fragment
fn fs_inst_pick(in: PickOut) -> @location(0) vec2<u32> {
    if (iletki_is_clipped(in.pos_rel)) {
        discard;
    }
    return in.pick_id;
}

@fragment
fn fs_inst_pick_unclipped(in: PickOut) -> @location(0) vec2<u32> {
    return in.pick_id;
}
