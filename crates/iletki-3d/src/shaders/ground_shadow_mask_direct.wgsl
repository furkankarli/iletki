@group(1) @binding(0)
var<uniform> gs_object: GroundObjectUniform;

@vertex
fn vs_mask_direct(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    var local = position * gs_object.scale;
    if ((gs_object.flags & 1u) != 0u) {
        local = gs_rotate(gs_object.rotation, local);
    }
    return gs_project(local + gs_object.offset_rel);
}
