struct ViewCameraOrigin {
    cam_whole: vec3<i32>,
    _pad0: u32,
    cam_frac: vec3<u32>,
    _pad1: u32,
};

struct ChunkTransformGpu {
    whole: vec3<i32>,
    object_flags: u32,
    frac: vec3<u32>,
    flags: u32,
    rotation: vec4<f32>,
};

@group(1) @binding(1)
var<uniform> view_origin: ViewCameraOrigin;

@group(1) @binding(2)
var<storage, read> chunk_transforms: array<ChunkTransformGpu>;

@vertex
fn vs_mask_storage(
    @location(0) position: vec3<f32>,
    @location(3) slot: u32,
) -> @builtin(position) vec4<f32> {
    let t = chunk_transforms[slot];
    if ((t.flags & 1u) == 0u) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let offset_rel = sub_q32_32(t.whole, t.frac, view_origin.cam_whole, view_origin.cam_frac);
    var local = position;
    if ((t.object_flags & 1u) != 0u) {
        local = gs_rotate(t.rotation, local);
    }
    return gs_project(local + offset_rel);
}
