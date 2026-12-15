// Top-down orthographic coverage mask for cached ground shadows (`GroundShadowConfig`).

struct GroundMaskFrame {
    // Basis vectors scaled by 1 / half_extent (x, y) and 1 / z_span (z).
    right_inv: vec4<f32>,
    forward_inv: vec4<f32>,
    // xyz = up / z_span, w = z_bias so height maps slightly above 0 and underground geometry clips.
    up_inv: vec4<f32>,
};

struct GroundObjectUniform {
    offset_rel: vec3<f32>,
    scale: f32,
    rotation: vec4<f32>,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0)
var<uniform> mask_frame: GroundMaskFrame;

fn gs_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn gs_project(world_rel: vec3<f32>) -> vec4<f32> {
    let nx = dot(world_rel, mask_frame.right_inv.xyz);
    let ny = dot(world_rel, mask_frame.forward_inv.xyz);
    let nz = dot(world_rel, mask_frame.up_inv.xyz) + mask_frame.up_inv.w;
    return vec4<f32>(nx, ny, nz, 1.0);
}

@fragment
fn fs_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
