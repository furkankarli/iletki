// Persistent scene-wide storage-buffer transforms using exact Q32.32 fixed-point subtraction.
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

// Storage chunks are never scaled; `object_flags` carries the `ObjectUniforms::flags` bits.
fn storage_object_uniforms(t: ChunkTransformGpu, offset_rel: vec3<f32>) -> ObjectUniforms {
    return ObjectUniforms(offset_rel, 1.0, t.rotation, t.object_flags, 0u, 0u, 0u);
}

struct StorageTransform {
    placement: ObjectUniforms,
    visible: bool,
    pickable: bool,
};

@group(1) @binding(1)
var<uniform> view_origin: ViewCameraOrigin;

@group(1) @binding(2)
var<storage, read> chunk_transforms: array<ChunkTransformGpu>;

fn load_storage_transform(slot: u32) -> StorageTransform {
    let t = chunk_transforms[slot];
    let offset_rel = sub_q32_32(t.whole, t.frac, view_origin.cam_whole, view_origin.cam_frac);
    return StorageTransform(
        storage_object_uniforms(t, offset_rel),
        (t.flags & 1u) != 0u,
        (t.flags & 2u) != 0u,
    );
}

@vertex
fn vs_mesh_storage(v: VertIn, @location(3) slot: u32) -> ColorOut {
    let st = load_storage_transform(slot);
    var out = mesh_vertex_with_object(v, st.placement);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@vertex
fn vs_edge_storage(v: EdgeVertIn, @location(3) slot: u32) -> ColorOut {
    let st = load_storage_transform(slot);
    var out = edge_vertex_with_object(v, st.placement);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@vertex
fn vs_pick_storage(
    @location(0) position: vec3<f32>,
    @location(3) slot: u32,
    @location(4) id: vec2<u32>,
) -> PickOut {
    let st = load_storage_transform(slot);
    var out = pick_vertex(position, st.placement, id);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@vertex
fn vs_pick_storage_composed(
    @location(0) position: vec3<f32>,
    @location(3) slot: u32,
    @location(4) inst_id: vec2<u32>,
    @location(5) vert_id: vec2<u32>,
) -> PickOut {
    let st = load_storage_transform(slot);
    let composed = vec2<u32>(
        inst_id.x,
        (inst_id.y & 0xFFFF0000u) | ((inst_id.y + vert_id.y) & 0xFFFFu),
    );
    var out = pick_vertex(position, st.placement, composed);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@vertex
fn vs_depth_storage(@location(0) position: vec3<f32>, @location(3) slot: u32) -> MaskOut {
    let st = load_storage_transform(slot);
    var out = mask_vertex_pos(position, st.placement);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@vertex
fn vs_mask_storage(@location(0) position: vec3<f32>, @location(3) slot: u32) -> MaskOut {
    let st = load_storage_transform(slot);
    var out = mask_vertex_pos(position, st.placement);
    if (!st.visible) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}
