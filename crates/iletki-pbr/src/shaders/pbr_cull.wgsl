// GPU-driven frustum, section-plane, normal-cone, two-phase Reversed-Z Hi-Z culling, and
// 3-cascade orthographic CSM culling for `PbrScene3DLayer`
// (built on `iletki_wgpu::cull::{Q32_SUB_WGSL, CULL_COMMON_WGSL, CULL_HIZ_WGSL}`).

const ITEM_FLAG_TRUSTED: u32 = 1u;
const ITEM_FLAG_CLOSED_SOLID: u32 = 2u;
const ITEM_FLAG_MIRRORED: u32 = 4u;

const CULL_FLAG_BACKFACE: u32 = 1u;
const CULL_FLAG_PERSPECTIVE: u32 = 2u;

struct PbrObjectGpu {
    whole: vec3<i32>,
    flags: u32,
    frac: vec3<u32>,
    pick_lo: u32,
    scale: vec3<f32>,
    pick_hi: u32,
};

struct PbrCullItem {
    local_min: vec3<f32>,
    object_index: u32,
    local_max: vec3<f32>,
    flags: u32,
    bucket: u32,
    first_index: u32,
    index_count: u32,
    indirect_base: u32,
    cone_axis: vec3<f32>,
    cone_cutoff: f32,
    cone_radius_cos: f32,
    base_vertex: i32,
    shadow_bucket: u32,
    shadow_indirect_base: u32,
};

fn item_world_rel_bounds(
    item: PbrCullItem,
    obj: PbrObjectGpu,
    cam_whole: vec3<i32>,
    cam_frac: vec3<u32>,
) -> array<vec3<f32>, 2> {
    let offset_rel = sub_q32_32(obj.whole, obj.frac, cam_whole, cam_frac);
    let a = item.local_min * obj.scale;
    let b = item.local_max * obj.scale;
    return array<vec3<f32>, 2>(min(a, b) + offset_rel, max(a, b) + offset_rel);
}
