//! Camera-relative Reversed-Z PBR scene layer (`PbrScene3DLayer`) and `PbrPlugin`.
//!
//! Features:
//! - Compact 32-byte GPU vertex streams (`12 B` position + `20 B` octahedral normal/tangent + UV + RGBA8)
//! - Per-block bit-exact flat provoking-vertex position deduplication and 64 MB `u16` mega-pages
//! - Persistent Q32.32 `PbrObjectGpu` SSBO (zero per-mesh uniform buffer storm) + single dynamic
//!   uniform buffer fallback for OpenGL / WebGL2
//! - 128-triangle Morton spatial clustering with two-phase Reversed-Z Hi-Z occlusion culling and
//!   normal-cone backface culling (reusing [`iletki_wgpu::cull`])
//! - Per-cascade orthographic AABB CSM shadow culling (GPU compute + CPU fallback) reading only the
//!   12-byte position stream
//! - Static `wgpu::RenderBundle` playback, mirror-safe `closed_solid` culling, and 64-bit GPU picking

use crate::csm::{CascadeMatrices, ShadowAtlas, aabb_intersects_cascade, compute_cascades};
use crate::environment::PbrEnvironment;
use crate::gpu_cull::{
    PbrCsmCullUniforms, PbrCullFace, PbrCullMeshInput, PbrCullPipelines, PbrCullScene,
    PbrCullUniforms, PbrCullView,
};
use crate::material::{PbrMaterial, PbrMaterialId, PbrMaterialUniform, PbrTexture, PbrTextureId};
use crate::mesh::{PbrMesh, sanitize_scale};
use crate::object_table::{
    DynamicObjectUniforms, PbrObjectTable, PbrObjectUniform, PbrStorageViewBinding,
    dynamic_uniform_bind_layout, storage_bind_layout,
};
use crate::packing::{PbrPackScratch, PbrShadeAttrsGpu, pack_pbr_mesh};
use crate::page::{PbrBlockRef, PbrGeometryPage, PbrPageBatcher};
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, DrawPhase, DrawPhaseMask, Frustum, Vec3, ViewportId};
use iletki_wgpu::cull::{DRAW_INDEXED_INDIRECT_STRIDE, Q32_SUB_WGSL, supports_vertex_storage};
use iletki_wgpu::provoking::{FlatSupport, adapt_flat_sampling, detect_flat_support_with_cache};
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, GpuCullCtx, LayerRevision, PICK_ID_FORMAT, PaintCtx, PassHookCtx,
    PassHookMask, PassHookStage, PrepareCtx, SELECTION_ID_FORMAT, ViewportLayer, ViewportLifetime,
    ViewportPlugin, wgpu,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MESH_ID: AtomicU64 = AtomicU64::new(1);

/// GPU timestamp span labels for the shadow cascades in profiling captures.
const CSM_CASCADE_SPANS: [&str; 3] = [
    "iletki-pbr csm cascade 0",
    "iletki-pbr csm cascade 1",
    "iletki-pbr csm cascade 2",
];

const UNIFORM_VS_SUFFIX: &str = r#"
struct PbrObjectUniform {
    offset_rel: vec3<f32>,
    flags: u32,
    scale: vec3<f32>,
    pick_lo: u32,
    pick_hi: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(3) @binding(0)
var<uniform> obj: PbrObjectUniform;

@vertex
fn vs_main(in: VertIn) -> VertOut {
    return build_vert_out(in, obj.offset_rel, obj.scale, (obj.flags & OBJ_FLAG_VISIBLE) != 0u);
}

@vertex
fn vs_pick_uniform(@location(0) position: vec3<f32>) -> PickOut {
    return build_pick_out(
        position,
        obj.offset_rel,
        obj.scale,
        (obj.flags & OBJ_FLAG_VISIBLE) != 0u,
        vec2<u32>(obj.pick_lo, obj.pick_hi),
    );
}

@vertex
fn vs_pick_varying(
    @location(0) position: vec3<f32>,
    @location(6) pick_id: vec2<u32>,
) -> PickOut {
    return build_pick_out(
        position,
        obj.offset_rel,
        obj.scale,
        (obj.flags & OBJ_FLAG_VISIBLE) != 0u,
        pick_id,
    );
}
"#;

const STORAGE_VS_SUFFIX: &str = r#"
struct ViewCameraOrigin {
    cam_whole: vec3<i32>,
    _pad0: u32,
    cam_frac: vec3<u32>,
    _pad1: u32,
};

struct PbrObjectGpu {
    whole: vec3<i32>,
    flags: u32,
    frac: vec3<u32>,
    pick_lo: u32,
    scale: vec3<f32>,
    pick_hi: u32,
};

@group(3) @binding(0)
var<uniform> view_origin: ViewCameraOrigin;

@group(3) @binding(1)
var<storage, read> objects: array<PbrObjectGpu>;

@vertex
fn vs_main(in: VertIn, @location(5) slot: u32) -> VertOut {
    let obj = objects[slot];
    let offset_rel = sub_q32_32(obj.whole, obj.frac, view_origin.cam_whole, view_origin.cam_frac);
    return build_vert_out(in, offset_rel, obj.scale, (obj.flags & OBJ_FLAG_VISIBLE) != 0u);
}

@vertex
fn vs_pick_uniform(@location(0) position: vec3<f32>, @location(5) slot: u32) -> PickOut {
    let obj = objects[slot];
    let offset_rel = sub_q32_32(obj.whole, obj.frac, view_origin.cam_whole, view_origin.cam_frac);
    return build_pick_out(
        position,
        offset_rel,
        obj.scale,
        (obj.flags & OBJ_FLAG_VISIBLE) != 0u,
        vec2<u32>(obj.pick_lo, obj.pick_hi),
    );
}

@vertex
fn vs_pick_varying(
    @location(0) position: vec3<f32>,
    @location(5) slot: u32,
    @location(6) pick_id: vec2<u32>,
) -> PickOut {
    let obj = objects[slot];
    let offset_rel = sub_q32_32(obj.whole, obj.frac, view_origin.cam_whole, view_origin.cam_frac);
    return build_pick_out(
        position,
        offset_rel,
        obj.scale,
        (obj.flags & OBJ_FLAG_VISIBLE) != 0u,
        pick_id,
    );
}
"#;

const SHADOW_UNIFORM_WGSL: &str = r#"
struct ShadowCascadeUniform {
    light_vp: mat4x4<f32>,
};
struct PbrObjectUniform {
    offset_rel: vec3<f32>,
    flags: u32,
    scale: vec3<f32>,
    pick_lo: u32,
    pick_hi: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0)
var<uniform> cascade: ShadowCascadeUniform;
@group(1) @binding(0)
var<uniform> obj: PbrObjectUniform;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    if ((obj.flags & 1u) == 0u) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let pos_rel = position * obj.scale + obj.offset_rel;
    return cascade.light_vp * vec4<f32>(pos_rel, 1.0);
}
"#;

const SHADOW_STORAGE_WGSL: &str = r#"
struct ShadowCascadeUniform {
    light_vp: mat4x4<f32>,
};
struct ViewCameraOrigin {
    cam_whole: vec3<i32>,
    _pad0: u32,
    cam_frac: vec3<u32>,
    _pad1: u32,
};
struct PbrObjectGpu {
    whole: vec3<i32>,
    flags: u32,
    frac: vec3<u32>,
    pick_lo: u32,
    scale: vec3<f32>,
    pick_hi: u32,
};

@group(0) @binding(0)
var<uniform> cascade: ShadowCascadeUniform;
@group(1) @binding(0)
var<uniform> view_origin: ViewCameraOrigin;
@group(1) @binding(1)
var<storage, read> objects: array<PbrObjectGpu>;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>, @location(5) slot: u32) -> @builtin(position) vec4<f32> {
    let obj = objects[slot];
    if ((obj.flags & 1u) == 0u) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let offset_rel = sub_q32_32(obj.whole, obj.frac, view_origin.cam_whole, view_origin.cam_frac);
    let pos_rel = position * obj.scale + offset_rel;
    return cascade.light_vp * vec4<f32>(pos_rel, 1.0);
}

@vertex
fn vs_shadow_instanced(
    @location(0) position: vec3<f32>,
    @builtin(instance_index) slot: u32,
) -> @builtin(position) vec4<f32> {
    let obj = objects[slot];
    if ((obj.flags & 1u) == 0u) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let offset_rel = sub_q32_32(obj.whole, obj.frac, view_origin.cam_whole, view_origin.cam_frac);
    let pos_rel = position * obj.scale + offset_rel;
    return cascade.light_vp * vec4<f32>(pos_rel, 1.0);
}
"#;

const SHADOW_CLEAR_WGSL: &str = r#"
@vertex
fn vs_shadow_clear(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    return vec4<f32>(x, y, 1.0, 1.0);
}
"#;

fn make_flat_pbr_wgsl(wgsl: &str, use_either: bool) -> String {
    let interp = if use_either {
        "@interpolate(flat, either)"
    } else {
        "@interpolate(flat)"
    };
    let adapted = adapt_flat_sampling(wgsl, use_either).replace("\r\n", "\n");
    adapted.replace(
        "@location(0) pos_rel: vec3<f32>,\n    @location(1) normal: vec3<f32>,\n    @location(2) tangent: vec4<f32>,\n    @location(3) uv: vec2<f32>,\n    @location(4) color: vec4<f32>,",
        &format!(
            "@location(0) pos_rel: vec3<f32>,\n    @location(1) {interp} normal: vec3<f32>,\n    @location(2) {interp} tangent: vec4<f32>,\n    @location(3) {interp} uv: vec2<f32>,\n    @location(4) {interp} color: vec4<f32>,"
        ),
    )
}

/// Identifier of a PBR mesh stored inside [`PbrScene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PbrMeshId {
    index: usize,
    generation: u64,
}

/// Geometry packing statistics for [`PbrScene3DLayer::geometry_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PbrGeometryStats {
    /// Total uploaded triangles across live PBR meshes.
    pub total_triangles: usize,
    /// Triangles packed via the flat provoking-vertex position-deduplication path.
    pub flat_provoking_triangles: usize,
    /// Unique GPU vertices uploaded across live mega-pages.
    pub gpu_vertices: usize,
    /// Uncompressed triangle corner count (`3 * total_triangles`).
    pub source_corners: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PbrEnvUniforms {
    light_vp_0: [[f32; 4]; 4],
    light_vp_1: [[f32; 4]; 4],
    light_vp_2: [[f32; 4]; 4],
    sun_to_light_and_intensity: [f32; 4],
    sun_color_and_ibl: [f32; 4],
    up_and_exposure: [f32; 4],
    cam_fwd_and_bias: [f32; 4],
    zenith_and_nbias: [f32; 4],
    horizon_and_sres: [f32; 4],
    ground_and_pad: [f32; 4],
    cascade_splits: [f32; 4],
    cascade_texels: [f32; 4],
    modes: [u32; 4],
}

struct TextureEntry {
    pending: Option<PbrTexture>,
    view: Option<wgpu::TextureView>,
}

struct MaterialEntry {
    material: PbrMaterial,
    uniform_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    dirty: bool,
}

struct MeshEntry {
    generation: u64,
    origin: Vec3,
    scale: [f32; 3],
    local_bounds: Bounds3,
    visible: bool,
    closed_solid: bool,
    material: PbrMaterialId,
    pending: Option<Box<PbrMesh>>,
    blocks: Vec<PbrBlockRef>,
    uniform_pick_id: Option<[u32; 2]>,
    has_picks: bool,
    has_varying_picks: bool,
    total_triangles: usize,
    flat_triangles: usize,
    gpu_vertices: usize,
}

impl MeshEntry {
    fn world_bounds(&self) -> Bounds3 {
        if self.local_bounds.is_empty() || !self.origin.is_finite() {
            return Bounds3::EMPTY;
        }
        let a = Vec3::new(
            self.local_bounds.min.x * f64::from(self.scale[0]),
            self.local_bounds.min.y * f64::from(self.scale[1]),
            self.local_bounds.min.z * f64::from(self.scale[2]),
        );
        let b = Vec3::new(
            self.local_bounds.max.x * f64::from(self.scale[0]),
            self.local_bounds.max.y * f64::from(self.scale[1]),
            self.local_bounds.max.z * f64::from(self.scale[2]),
        );
        Bounds3::from_corners(self.origin + a, self.origin + b)
    }

    fn cull_face(&self) -> PbrCullFace {
        if !self.closed_solid {
            return PbrCullFace::None;
        }
        let det = self.scale[0] * self.scale[1] * self.scale[2];
        if det < 0.0 {
            PbrCullFace::Front
        } else {
            PbrCullFace::Back
        }
    }
}

#[derive(Default)]
struct ColorVariantGroup {
    unclipped: Option<wgpu::RenderPipeline>,
    clipped: Option<wgpu::RenderPipeline>,
    cull_back: Option<wgpu::RenderPipeline>,
    cull_front: Option<wgpu::RenderPipeline>,
}

impl ColorVariantGroup {
    fn pick(
        &self,
        has_clips: bool,
        backface_culling: bool,
        cull_face: PbrCullFace,
    ) -> Option<&wgpu::RenderPipeline> {
        if has_clips {
            self.clipped.as_ref()
        } else if backface_culling {
            match cull_face {
                PbrCullFace::Back => self.cull_back.as_ref(),
                PbrCullFace::Front => self.cull_front.as_ref(),
                PbrCullFace::None => self.unclipped.as_ref(),
            }
        } else {
            self.unclipped.as_ref()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        role: DepthRole,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
        with_select_mrt: bool,
        is_storage: bool,
        has_clips: bool,
        backface_culling: bool,
        cull_face: PbrCullFace,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        let (slot, fs_entry, cull_mode) = if has_clips {
            (&mut self.clipped, "fs_main_clipped", None)
        } else if backface_culling {
            match cull_face {
                PbrCullFace::Back => (
                    &mut self.cull_back,
                    "fs_main_unclipped",
                    Some(wgpu::Face::Back),
                ),
                PbrCullFace::Front => (
                    &mut self.cull_front,
                    "fs_main_unclipped",
                    Some(wgpu::Face::Front),
                ),
                PbrCullFace::None => (&mut self.unclipped, "fs_main_unclipped", None),
            }
        } else {
            (&mut self.unclipped, "fs_main_unclipped", None)
        };
        if slot.is_none() {
            *slot = Some(create_color_pipeline(
                role,
                device,
                layout,
                module,
                fs_entry,
                cull_mode,
                color_format,
                depth_format,
                msaa_samples,
                with_select_mrt,
                is_storage,
                cache,
            ));
        }
    }
}

/// What an opaque draw does with depth.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthRole {
    /// Draws color where the depth is at least as near.
    Color,
    /// Writes nothing and passes where the depth is equal.
    TieProbe,
}

#[derive(Default)]
struct ColorVariants {
    color: ColorVariantGroup,
    tie_probe: ColorVariantGroup,
}

impl ColorVariants {
    fn get(&self, role: DepthRole) -> &ColorVariantGroup {
        match role {
            DepthRole::Color => &self.color,
            DepthRole::TieProbe => &self.tie_probe,
        }
    }

    fn get_mut(&mut self, role: DepthRole) -> &mut ColorVariantGroup {
        match role {
            DepthRole::Color => &mut self.color,
            DepthRole::TieProbe => &mut self.tie_probe,
        }
    }
}

struct ModePipelines {
    layout: wgpu::PipelineLayout,
    shadow_pl_layout: wgpu::PipelineLayout,
    flat_support: Option<FlatSupport>,
    use_either: bool,
    supports_shadow_instanced: bool,
    base_src: Option<String>,
    smooth_shader: Option<wgpu::ShaderModule>,
    flat_shader: Option<wgpu::ShaderModule>,
    shadow_shader: Option<wgpu::ShaderModule>,
    smooth: ColorVariants,
    flat: ColorVariants,
    select_smooth: ColorVariants,
    select_flat: ColorVariants,
    pick_uniform_unclipped: Option<wgpu::RenderPipeline>,
    pick_uniform_clipped: Option<wgpu::RenderPipeline>,
    pick_varying_unclipped: Option<wgpu::RenderPipeline>,
    pick_varying_clipped: Option<wgpu::RenderPipeline>,
    shadow: Option<wgpu::RenderPipeline>,
    shadow_instanced: Option<wgpu::RenderPipeline>,
    is_storage: bool,
}

impl ModePipelines {
    #[allow(clippy::too_many_arguments)]
    fn new_lazy(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        env_layout: &wgpu::BindGroupLayout,
        mat_layout: &wgpu::BindGroupLayout,
        obj_layout: &wgpu::BindGroupLayout,
        shadow_cascade_layout: &wgpu::BindGroupLayout,
        flat_support: Option<FlatSupport>,
        is_storage: bool,
    ) -> Self {
        let use_either = flat_support
            .map_or(device.adapter_info().backend == wgpu::Backend::Gl, |fs| {
                fs.use_either
            });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(if is_storage {
                "iletki-pbr storage pipeline layout"
            } else {
                "iletki-pbr uniform pipeline layout"
            }),
            bind_group_layouts: &[
                Some(camera_layout),
                Some(env_layout),
                Some(mat_layout),
                Some(obj_layout),
            ],
            immediate_size: 0,
        });
        let shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iletki-pbr shadow pipeline layout"),
            bind_group_layouts: &[Some(shadow_cascade_layout), Some(obj_layout)],
            immediate_size: 0,
        });
        // wgpu-hal 30's DX12 count-based indirect draws leave the shader's first-instance
        // constant at zero. Use the page's vertex slots for indirect shadows there, too.
        let supports_shadow_instanced = is_storage
            && device.adapter_info().backend != wgpu::Backend::Dx12
            && device
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);

        Self {
            layout,
            shadow_pl_layout,
            flat_support,
            use_either,
            supports_shadow_instanced,
            base_src: None,
            smooth_shader: None,
            flat_shader: None,
            shadow_shader: None,
            smooth: ColorVariants::default(),
            flat: ColorVariants::default(),
            select_smooth: ColorVariants::default(),
            select_flat: ColorVariants::default(),
            pick_uniform_unclipped: None,
            pick_uniform_clipped: None,
            pick_varying_unclipped: None,
            pick_varying_clipped: None,
            shadow: None,
            shadow_instanced: None,
            is_storage,
        }
    }

    fn ensure_base_src(&mut self) {
        if self.base_src.is_none() {
            let raw_pbr = include_str!("shaders/pbr3d.wgsl");
            let tonemap = iletki_wgpu::TONEMAP_WGSL;
            let studio_ibl = iletki_wgpu::STUDIO_IBL_WGSL;
            self.base_src = Some(if self.is_storage {
                format!(
                    "{CAMERA_WGSL}\n{Q32_SUB_WGSL}\n{tonemap}\n{studio_ibl}\n{raw_pbr}\n{STORAGE_VS_SUFFIX}"
                )
            } else {
                format!("{CAMERA_WGSL}\n{tonemap}\n{studio_ibl}\n{raw_pbr}\n{UNIFORM_VS_SUFFIX}")
            });
        }
    }

    fn ensure_smooth_shader(&mut self, device: &wgpu::Device) {
        if self.smooth_shader.is_none() {
            self.ensure_base_src();
            if let Some(base_src) = self.base_src.as_deref() {
                let smooth_src = adapt_flat_sampling(base_src, self.use_either);
                self.smooth_shader =
                    Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(if self.is_storage {
                            "iletki-pbr storage smooth shader"
                        } else {
                            "iletki-pbr uniform smooth shader"
                        }),
                        source: wgpu::ShaderSource::Wgsl(smooth_src.into()),
                    }));
            }
        }
    }

    fn ensure_flat_shader(&mut self, device: &wgpu::Device) {
        if self.flat_shader.is_some() {
            return;
        }
        let Some(fs) = self.flat_support else {
            return;
        };
        self.ensure_base_src();
        if let Some(base_src) = self.base_src.as_deref() {
            let flat_src = make_flat_pbr_wgsl(base_src, fs.use_either);
            self.flat_shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if self.is_storage {
                    "iletki-pbr storage flat shader"
                } else {
                    "iletki-pbr uniform flat shader"
                }),
                source: wgpu::ShaderSource::Wgsl(flat_src.into()),
            }));
        }
    }

    fn ensure_shadow_shader(&mut self, device: &wgpu::Device) {
        if self.shadow_shader.is_none() {
            let shadow_src = if self.is_storage {
                format!("{Q32_SUB_WGSL}\n{SHADOW_STORAGE_WGSL}")
            } else {
                SHADOW_UNIFORM_WGSL.to_owned()
            };
            self.shadow_shader = Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if self.is_storage {
                    "iletki-pbr storage shadow shader"
                } else {
                    "iletki-pbr uniform shadow shader"
                }),
                source: wgpu::ShaderSource::Wgsl(shadow_src.into()),
            }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_color(
        &mut self,
        role: DepthRole,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        msaa_samples: u32,
        flat: bool,
        has_clips: bool,
        select_mrt: bool,
        backface_culling: bool,
        cull_face: PbrCullFace,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        let use_flat = flat && self.flat_support.is_some();
        if use_flat {
            self.ensure_flat_shader(device);
            let group = if select_mrt {
                &mut self.select_flat
            } else {
                &mut self.flat
            };
            if let Some(sh) = self.flat_shader.as_ref() {
                group.get_mut(role).ensure(
                    role,
                    device,
                    &self.layout,
                    sh,
                    color_format,
                    depth_format,
                    msaa_samples,
                    select_mrt,
                    self.is_storage,
                    has_clips,
                    backface_culling,
                    cull_face,
                    cache,
                );
            }
        } else {
            self.ensure_smooth_shader(device);
            let group = if select_mrt {
                &mut self.select_smooth
            } else {
                &mut self.smooth
            };
            if let Some(sh) = self.smooth_shader.as_ref() {
                group.get_mut(role).ensure(
                    role,
                    device,
                    &self.layout,
                    sh,
                    color_format,
                    depth_format,
                    msaa_samples,
                    select_mrt,
                    self.is_storage,
                    has_clips,
                    backface_culling,
                    cull_face,
                    cache,
                );
            }
        }
    }

    fn ensure_pick(
        &mut self,
        device: &wgpu::Device,
        varying_picks: bool,
        has_clips: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        let already = match (varying_picks, has_clips) {
            (false, false) => self.pick_uniform_unclipped.is_some(),
            (false, true) => self.pick_uniform_clipped.is_some(),
            (true, false) => self.pick_varying_unclipped.is_some(),
            (true, true) => self.pick_varying_clipped.is_some(),
        };
        if already {
            return;
        }
        self.ensure_smooth_shader(device);
        let Some(sh) = self.smooth_shader.as_ref() else {
            return;
        };
        let pl = build_pick_pipeline(
            device,
            &self.layout,
            sh,
            varying_picks,
            has_clips,
            self.is_storage,
            cache,
        );
        match (varying_picks, has_clips) {
            (false, false) => self.pick_uniform_unclipped = Some(pl),
            (false, true) => self.pick_uniform_clipped = Some(pl),
            (true, false) => self.pick_varying_unclipped = Some(pl),
            (true, true) => self.pick_varying_clipped = Some(pl),
        }
    }

    fn ensure_shadow(
        &mut self,
        device: &wgpu::Device,
        want_instanced: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) {
        let instanced = want_instanced && self.supports_shadow_instanced;
        let already = if instanced {
            self.shadow_instanced.is_some()
        } else {
            self.shadow.is_some()
        };
        if already {
            return;
        }
        self.ensure_shadow_shader(device);
        let Some(sh) = self.shadow_shader.as_ref() else {
            return;
        };
        let pl = build_shadow_pipeline(
            device,
            &self.shadow_pl_layout,
            sh,
            self.is_storage,
            instanced,
            cache,
        );
        if instanced {
            self.shadow_instanced = Some(pl);
        } else {
            self.shadow = Some(pl);
        }
    }

    fn color_pipeline(
        &self,
        role: DepthRole,
        flat: bool,
        has_clips: bool,
        select_mrt: bool,
        backface_culling: bool,
        cull_face: PbrCullFace,
    ) -> Option<&wgpu::RenderPipeline> {
        let use_flat = flat && self.flat_support.is_some();
        let group = if select_mrt {
            if use_flat {
                &self.select_flat
            } else {
                &self.select_smooth
            }
        } else if use_flat {
            &self.flat
        } else {
            &self.smooth
        };
        group.get(role).pick(has_clips, backface_culling, cull_face)
    }

    fn pick_pipeline(&self, varying_picks: bool, has_clips: bool) -> Option<&wgpu::RenderPipeline> {
        match (varying_picks, has_clips) {
            (false, false) => self.pick_uniform_unclipped.as_ref(),
            (false, true) => self.pick_uniform_clipped.as_ref(),
            (true, false) => self.pick_varying_unclipped.as_ref(),
            (true, true) => self.pick_varying_clipped.as_ref(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_color_pipeline(
    role: DepthRole,
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    cull_mode: Option<wgpu::Face>,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    with_select_mrt: bool,
    is_storage: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    const SHADE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        1 => Snorm16x2,
        2 => Uint32,
        3 => Float32x2,
        4 => Unorm8x4,
    ];
    const SLOT_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Uint32];

    let pos_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<[f32; 3]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &POS_ATTR,
    };
    let shade_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<PbrShadeAttrsGpu>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SHADE_ATTRS,
    };
    let slot_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<u32>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SLOT_ATTR,
    };
    let uniform_bufs = [Some(pos_layout.clone()), Some(shade_layout.clone())];
    let storage_bufs = [Some(pos_layout), Some(shade_layout), Some(slot_layout)];
    let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if is_storage {
        &storage_bufs
    } else {
        &uniform_bufs
    };

    let color_writes = match role {
        DepthRole::Color => wgpu::ColorWrites::ALL,
        DepthRole::TieProbe => wgpu::ColorWrites::empty(),
    };
    let single = [Some(wgpu::ColorTargetState {
        format: color_format,
        blend: None,
        write_mask: color_writes,
    })];
    let mrt = [
        Some(wgpu::ColorTargetState {
            format: color_format,
            blend: None,
            write_mask: color_writes,
        }),
        Some(wgpu::ColorTargetState {
            format: SELECTION_ID_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        }),
    ];
    let targets: &[Option<wgpu::ColorTargetState>] = if with_select_mrt { &mrt } else { &single };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iletki-pbr color pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets,
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(role == DepthRole::Color),
            depth_compare: Some(match role {
                DepthRole::Color => wgpu::CompareFunction::GreaterEqual,
                DepthRole::TieProbe => wgpu::CompareFunction::Equal,
            }),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: msaa_samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache,
    })
}

fn build_pick_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    varying_picks: bool,
    has_clips: bool,
    is_storage: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    const SLOT_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Uint32];
    const PICK_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![6 => Uint32x2];

    let pos_buf = wgpu::VertexBufferLayout {
        array_stride: size_of::<[f32; 3]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &POS_ATTR,
    };
    let slot_buf = wgpu::VertexBufferLayout {
        array_stride: size_of::<u32>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SLOT_ATTR,
    };
    let pick_buf = wgpu::VertexBufferLayout {
        array_stride: size_of::<[u32; 2]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &PICK_ATTR,
    };
    let mut bufs: Vec<Option<wgpu::VertexBufferLayout<'_>>> = vec![Some(pos_buf)];
    if is_storage {
        bufs.push(Some(slot_buf));
    }
    if varying_picks {
        bufs.push(Some(pick_buf));
    }
    let vs_entry = if varying_picks {
        "vs_pick_varying"
    } else {
        "vs_pick_uniform"
    };
    let fs_entry = if has_clips {
        "fs_pick_clipped"
    } else {
        "fs_pick_unclipped"
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iletki-pbr pick pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &bufs,
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: PICK_ID_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    })
}

fn build_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    is_storage: bool,
    instanced_slot: bool,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    const POS_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
    const SLOT_ATTR: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![5 => Uint32];
    let pos_buf = wgpu::VertexBufferLayout {
        array_stride: size_of::<[f32; 3]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &POS_ATTR,
    };
    let slot_buf = wgpu::VertexBufferLayout {
        array_stride: size_of::<u32>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SLOT_ATTR,
    };
    let uniform_bufs = [Some(pos_buf.clone())];
    let storage_bufs = [Some(pos_buf), Some(slot_buf)];
    let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if is_storage && !instanced_slot {
        &storage_bufs
    } else {
        &uniform_bufs
    };
    let entry = if instanced_slot {
        "vs_shadow_instanced"
    } else {
        "vs_shadow"
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iletki-pbr shadow pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.5,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    })
}

fn build_shadow_clear_pipeline(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iletki-pbr shadow clear shader"),
        source: wgpu::ShaderSource::Wgsl(SHADOW_CLEAR_WGSL.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iletki-pbr shadow clear layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iletki-pbr shadow clear pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_shadow_clear"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    })
}

struct Pipelines {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa_samples: u32,
    flat_support: Option<FlatSupport>,
    use_storage: bool,
    gpu_cull_supported: bool,
    env_layout: wgpu::BindGroupLayout,
    mat_layout: wgpu::BindGroupLayout,
    uniform_obj_layout: wgpu::BindGroupLayout,
    storage_obj_layout: Option<wgpu::BindGroupLayout>,
    shadow_cascade_layout: wgpu::BindGroupLayout,
    uniform_mode: Option<ModePipelines>,
    storage_mode: Option<ModePipelines>,
    shadow_clear: Option<wgpu::RenderPipeline>,
    gpu_cull: Option<PbrCullPipelines>,
    white_srgb_view: wgpu::TextureView,
    white_lin_view: wgpu::TextureView,
    flat_normal_view: wgpu::TextureView,
    dummy_shadow_view: wgpu::TextureView,
    mat_sampler: wgpu::Sampler,
    shadow_cmp_sampler: wgpu::Sampler,
}

fn create_solid_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &'static str,
    rgba: [u8; 4],
    srgb: bool,
) -> wgpu::TextureView {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Pipelines {
    fn matches<W>(&self, ctx: &PrepareCtx<'_, W>) -> bool {
        self.color_format == ctx.color_format
            && self.depth_format == ctx.depth_format
            && self.msaa_samples == ctx.msaa_samples
    }

    fn build<W>(ctx: &PrepareCtx<'_, W>) -> Self {
        let device = ctx.device;
        let queue = ctx.queue;
        let flat_support = detect_flat_support_with_cache(device, queue, ctx.pipeline_cache());
        let use_storage = supports_vertex_storage(device);

        let env_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr env layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<PbrEnvUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iletki-pbr material layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<PbrMaterialUniform>() as u64),
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_obj_layout = dynamic_uniform_bind_layout(device);
        let storage_obj_layout = use_storage.then(|| storage_bind_layout(device));
        let shadow_cascade_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("iletki-pbr shadow cascade layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<[[f32; 4]; 4]>() as u64),
                    },
                    count: None,
                }],
            });

        let storage_mode = storage_obj_layout.as_ref().map(|sl| {
            ModePipelines::new_lazy(
                device,
                ctx.camera_bind_group_layout,
                &env_layout,
                &mat_layout,
                sl,
                &shadow_cascade_layout,
                flat_support,
                true,
            )
        });
        let gpu_cull_supported = use_storage && crate::gpu_cull::supports(device);

        let white_srgb_view =
            create_solid_texture_view(device, queue, "iletki-pbr white srgb", [255; 4], true);
        let white_lin_view =
            create_solid_texture_view(device, queue, "iletki-pbr white linear", [255; 4], false);
        let flat_normal_view = create_solid_texture_view(
            device,
            queue,
            "iletki-pbr flat normal",
            [128, 128, 255, 255],
            false,
        );
        let dummy_shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-pbr dummy shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_shadow_view = dummy_shadow.create_view(&wgpu::TextureViewDescriptor::default());

        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-pbr material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iletki-pbr shadow cmp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        Self {
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
            flat_support,
            use_storage,
            gpu_cull_supported,
            env_layout,
            mat_layout,
            uniform_obj_layout,
            storage_obj_layout,
            shadow_cascade_layout,
            uniform_mode: None,
            storage_mode,
            shadow_clear: None,
            gpu_cull: None,
            white_srgb_view,
            white_lin_view,
            flat_normal_view,
            dummy_shadow_view,
            mat_sampler,
            shadow_cmp_sampler,
        }
    }

    fn ensure_gpu_cull(&mut self, device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) {
        if self.gpu_cull_supported && self.gpu_cull.is_none() {
            self.gpu_cull = Some(PbrCullPipelines::new(device, cache));
        }
    }

    fn ensure_shadow_clear(&mut self, device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) {
        if self.shadow_clear.is_none() {
            self.shadow_clear = Some(build_shadow_clear_pipeline(device, cache));
        }
    }

    fn ensure_uniform_mode(
        &mut self,
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
    ) -> &mut ModePipelines {
        self.uniform_mode.get_or_insert_with(|| {
            ModePipelines::new_lazy(
                device,
                camera_layout,
                &self.env_layout,
                &self.mat_layout,
                &self.uniform_obj_layout,
                &self.shadow_cascade_layout,
                self.flat_support,
                false,
            )
        })
    }
}

#[derive(Clone)]
struct PreparedDraw {
    page: Arc<PbrGeometryPage>,
    page_ptr: u64,
    material_index: usize,
    flat: bool,
    cull_face: PbrCullFace,
    varying_picks: bool,
    base_vertex: i32,
    first_index: u32,
    index_count: u32,
    dyn_slot: u32,
}

#[derive(Clone)]
struct PreparedShadowDraw {
    page: Arc<PbrGeometryPage>,
    page_ptr: u64,
    base_vertex: i32,
    first_index: u32,
    index_count: u32,
    dyn_slot: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BundleKey {
    static_rev: LayerRevision,
    has_clips: bool,
    select_mrt: bool,
    backface_culling: bool,
    shadow_gen: u64,
    obj_table_gen: u64,
    draws_hash: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CascadeCacheKey {
    caster_rev: u64,
    atlas_gen: u64,
    resolution: u32,
    use_storage: bool,
    gpu_csm_active: bool,
    cam_pos_bits: [u64; 3],
    light_vp_bits: [[u32; 4]; 4],
    cull_xy_bits: [u32; 4],
    cull_zmax_bits: u32,
}

impl CascadeCacheKey {
    #[allow(clippy::too_many_arguments)]
    fn new(
        caster_rev: u64,
        atlas_gen: u64,
        resolution: u32,
        use_storage: bool,
        gpu_csm_active: bool,
        cam_pos: Vec3,
        light_vp: &[[f32; 4]; 4],
        cull_xy: [f32; 4],
        cull_zmax: f32,
    ) -> Self {
        let vp_col = |c: [f32; 4]| {
            [
                c[0].to_bits(),
                c[1].to_bits(),
                c[2].to_bits(),
                c[3].to_bits(),
            ]
        };
        Self {
            caster_rev,
            atlas_gen,
            resolution,
            use_storage,
            gpu_csm_active,
            cam_pos_bits: [
                cam_pos.x.to_bits(),
                cam_pos.y.to_bits(),
                cam_pos.z.to_bits(),
            ],
            light_vp_bits: [
                vp_col(light_vp[0]),
                vp_col(light_vp[1]),
                vp_col(light_vp[2]),
                vp_col(light_vp[3]),
            ],
            cull_xy_bits: vp_col(cull_xy),
            cull_zmax_bits: cull_zmax.to_bits(),
        }
    }
}

struct ViewState {
    id: ViewportId,
    picking: bool,
    lifetime: ViewportLifetime,
    env_buf: wgpu::Buffer,
    env_bg: Option<(u64, wgpu::BindGroup)>,
    storage_binding: PbrStorageViewBinding,
    dyn_uniforms: DynamicObjectUniforms,
    shadow_atlas: Option<ShadowAtlas>,
    shadow_cascade_bufs: Option<[wgpu::Buffer; 3]>,
    shadow_cascade_bgs: Option<[wgpu::BindGroup; 3]>,
    use_storage: bool,
    has_clips: bool,
    gpu_cull_active: bool,
    gpu_csm_active: bool,
    csm_active_mask: u8,
    csm_dirty_mask: u8,
    csm_preserve_cached: bool,
    cached_cascades: [Option<CascadeCacheKey>; 3],
    csm_pending_keys: [Option<CascadeCacheKey>; 3],
    gpu_cull_view: Option<PbrCullView>,
    draws: Vec<PreparedDraw>,
    shadow_draws: [Vec<PreparedShadowDraw>; 3],
    static_bundle: Option<(BundleKey, wgpu::RenderBundle)>,
}

impl ViewState {
    fn new<W>(ctx: &PrepareCtx<'_, W>, picking: bool) -> Self {
        let env_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iletki-pbr env uniform"),
            size: size_of::<PbrEnvUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            id: ctx.viewport_id,
            picking,
            lifetime: ctx.viewport_lifetime(),
            env_buf,
            env_bg: None,
            storage_binding: PbrStorageViewBinding::new(ctx.device),
            dyn_uniforms: DynamicObjectUniforms::new(ctx.device),
            shadow_atlas: None,
            shadow_cascade_bufs: None,
            shadow_cascade_bgs: None,
            use_storage: false,
            has_clips: false,
            gpu_cull_active: false,
            gpu_csm_active: false,
            csm_active_mask: 0,
            csm_dirty_mask: 0,
            csm_preserve_cached: false,
            cached_cascades: [None; 3],
            csm_pending_keys: [None; 3],
            gpu_cull_view: None,
            draws: Vec::new(),
            shadow_draws: [Vec::new(), Vec::new(), Vec::new()],
            static_bundle: None,
        }
    }
}

/// Camera-relative Reversed-Z PBR 3D scene layer implementing [`ViewportLayer`].
///
/// Features Metallic-Roughness Cook-Torrance GGX shading, compact 32-byte GPU vertex streams,
/// provoking-vertex flat mega-pages, persistent Q32.32 object SSBO, 128-triangle spatial
/// clustering with two-phase GPU Hi-Z occlusion culling, per-cascade orthographic CSM shadow
/// culling, procedural HDR IBL presets, AgX/ACES/Khronos Neutral tone mapping, 6 section clip
/// planes, and 64-bit GPU picking.
pub struct PbrScene3DLayer {
    layer_id: u16,
    revision: LayerRevision,
    environment: PbrEnvironment,
    backface_culling: bool,
    gpu_culling_enabled: bool,
    shadow_gen_counter: u64,
    shadow_caster_rev: u64,
    cull_scene_gen: u64,
    cull_scene_dirty: bool,
    world_bounds_cache: Bounds3,
    world_bounds_unbounded: bool,
    world_bounds_dirty: bool,
    pipelines: Option<Pipelines>,
    textures: Vec<TextureEntry>,
    materials: Vec<MaterialEntry>,
    meshes: Vec<Option<MeshEntry>>,
    free_meshes: BinaryHeap<Reverse<usize>>,
    pending_meshes: usize,
    object_table: PbrObjectTable,
    gpu_cull_scene: Option<PbrCullScene>,
    pack_scratch: PbrPackScratch,
    views: Vec<ViewState>,
}

impl std::fmt::Debug for PbrScene3DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PbrScene3DLayer")
            .field("layer_id", &self.layer_id)
            .field("meshes", &self.meshes.len())
            .field("materials", &self.materials.len())
            .field("shadows", &self.environment.shadows.enabled)
            .field("backface_culling", &self.backface_culling)
            .finish()
    }
}

impl PbrScene3DLayer {
    /// Creates an empty PBR scene layer with identifier `layer_id` and default studio environment.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        let default_mat = MaterialEntry {
            material: PbrMaterial::default(),
            uniform_buf: None,
            bind_group: None,
            dirty: true,
        };
        Self {
            layer_id,
            revision: LayerRevision::new(),
            environment: PbrEnvironment::default(),
            backface_culling: false,
            gpu_culling_enabled: true,
            shadow_gen_counter: 1,
            shadow_caster_rev: 1,
            cull_scene_gen: 0,
            cull_scene_dirty: true,
            world_bounds_cache: Bounds3::EMPTY,
            world_bounds_unbounded: false,
            world_bounds_dirty: false,
            pipelines: None,
            textures: Vec::new(),
            materials: vec![default_mat],
            meshes: Vec::new(),
            free_meshes: BinaryHeap::new(),
            pending_meshes: 0,
            object_table: PbrObjectTable::default(),
            gpu_cull_scene: None,
            pack_scratch: PbrPackScratch::default(),
            views: Vec::new(),
        }
    }

    /// Enables or disables opt-in mirror-safe hardware backface and normal-cone culling for meshes
    /// marked with [`PbrMesh::with_closed_solid`]. Automatically suspended whenever section clip
    /// planes are active.
    pub fn set_backface_culling(&mut self, enabled: bool) {
        if self.backface_culling != enabled {
            self.backface_culling = enabled;
            self.revision.mark_static();
        }
    }

    /// Returns whether opt-in closed-solid backface culling is enabled.
    #[must_use]
    pub const fn backface_culling(&self) -> bool {
        self.backface_culling
    }

    /// Enables or disables GPU compute culling (two-phase Hi-Z + GPU CSM cascade culling) when the
    /// adapter supports it. Defaults to `true`.
    pub fn set_gpu_culling_enabled(&mut self, enabled: bool) {
        if self.gpu_culling_enabled != enabled {
            self.gpu_culling_enabled = enabled;
            self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
            self.revision.mark_static();
        }
    }

    /// Returns summary statistics for uploaded PBR geometry (provoking-vertex flat ratio and vertex
    /// deduplication).
    #[must_use]
    pub fn geometry_stats(&self) -> PbrGeometryStats {
        let mut stats = PbrGeometryStats::default();
        for m in self.meshes.iter().flatten() {
            stats.total_triangles = stats.total_triangles.saturating_add(m.total_triangles);
            stats.flat_provoking_triangles = stats
                .flat_provoking_triangles
                .saturating_add(m.flat_triangles);
            stats.gpu_vertices = stats.gpu_vertices.saturating_add(m.gpu_vertices);
        }
        stats.source_corners = stats.total_triangles.saturating_mul(3);
        stats
    }

    /// Registers a 2D RGBA8 [`PbrTexture`] and returns its [`PbrTextureId`].
    pub fn insert_texture(&mut self, texture: PbrTexture) -> PbrTextureId {
        let id = u32::try_from(self.textures.len()).unwrap_or(u32::MAX);
        self.textures.push(TextureEntry {
            pending: Some(texture),
            view: None,
        });
        self.revision.mark_static();
        PbrTextureId(id)
    }

    /// Registers a [`PbrMaterial`] and returns its [`PbrMaterialId`].
    pub fn insert_material(&mut self, material: PbrMaterial) -> PbrMaterialId {
        let id = u32::try_from(self.materials.len()).unwrap_or(u32::MAX);
        self.materials.push(MaterialEntry {
            material: material.sanitized(),
            uniform_buf: None,
            bind_group: None,
            dirty: true,
        });
        self.revision.mark_static();
        PbrMaterialId(id)
    }

    /// Updates an existing [`PbrMaterial`] in place without re-uploading mesh geometry.
    pub fn update_material(&mut self, id: PbrMaterialId, material: PbrMaterial) -> bool {
        if let Some(entry) = self.materials.get_mut(id.0 as usize) {
            entry.material = material.sanitized();
            entry.dirty = true;
            entry.bind_group = None;
            self.revision.mark_static();
            return true;
        }
        false
    }

    /// Inserts an `f64`-anchored [`PbrMesh`] and returns its [`PbrMeshId`].
    pub fn insert_mesh(&mut self, mesh: PbrMesh) -> PbrMeshId {
        self.revision.mark_static();
        self.pending_meshes = self.pending_meshes.saturating_add(1);
        self.cull_scene_dirty = true;
        self.world_bounds_dirty = true;
        self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
        let generation = NEXT_MESH_ID.fetch_add(1, Ordering::Relaxed);
        let origin = if mesh.origin.is_finite() {
            mesh.origin
        } else {
            Vec3::ZERO
        };
        let scale = sanitize_scale(mesh.scale);
        let local_bounds = mesh.local_bounds;
        let material = mesh.material;
        let closed_solid = mesh.closed_solid;
        let has_picks = !mesh.pick_ids.is_empty();
        let entry = MeshEntry {
            generation,
            origin,
            scale,
            local_bounds,
            visible: true,
            closed_solid,
            material,
            pending: Some(Box::new(mesh)),
            blocks: Vec::new(),
            uniform_pick_id: None,
            has_picks,
            has_varying_picks: false,
            total_triangles: 0,
            flat_triangles: 0,
            gpu_vertices: 0,
        };
        let index = if let Some(Reverse(idx)) = self.free_meshes.pop()
            && let Some(slot @ None) = self.meshes.get_mut(idx)
        {
            *slot = Some(entry);
            idx
        } else {
            let idx = self.meshes.len();
            self.meshes.push(Some(entry));
            idx
        };
        self.object_table
            .mark_object(index, origin, scale, true, has_picks, None);
        PbrMeshId { index, generation }
    }

    /// Removes a PBR mesh and releases its GPU references.
    pub fn remove_mesh(&mut self, id: PbrMeshId) -> bool {
        if let Some(slot) = self.meshes.get_mut(id.index)
            && slot.as_ref().is_some_and(|m| m.generation == id.generation)
        {
            if let Some(removed) = slot.take()
                && removed.pending.is_some()
            {
                self.pending_meshes = self.pending_meshes.saturating_sub(1);
            }
            self.object_table.clear_object(id.index);
            self.free_meshes.push(Reverse(id.index));
            self.cull_scene_dirty = true;
            self.world_bounds_dirty = true;
            self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
            self.revision.mark_static();
            return true;
        }
        false
    }

    /// Toggles visibility of a PBR mesh.
    pub fn set_visible(&mut self, id: PbrMeshId, visible: bool) {
        let Some(m) = self.mesh_mut(id) else {
            return;
        };
        if m.visible != visible {
            m.visible = visible;
            let (origin, scale, has_picks, uniform_pick_id) =
                (m.origin, m.scale, m.has_picks, m.uniform_pick_id);
            self.object_table.mark_object(
                id.index,
                origin,
                scale,
                visible,
                has_picks,
                uniform_pick_id,
            );
            self.world_bounds_dirty = true;
            self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
            self.revision.mark_static();
        }
    }

    /// Updates a PBR mesh's `f64` world origin without re-uploading vertices.
    pub fn set_origin(&mut self, id: PbrMeshId, origin: Vec3) {
        if !origin.is_finite() {
            return;
        }
        let Some(m) = self.mesh_mut(id) else {
            return;
        };
        m.origin = origin;
        let (scale, visible, has_picks, uniform_pick_id) =
            (m.scale, m.visible, m.has_picks, m.uniform_pick_id);
        self.object_table
            .mark_object(id.index, origin, scale, visible, has_picks, uniform_pick_id);
        self.world_bounds_dirty = true;
        self.cull_scene_dirty = true;
        self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
        self.revision.mark_static();
    }

    /// Updates a live PBR mesh's assigned [`PbrMaterialId`].
    pub fn set_mesh_material(&mut self, id: PbrMeshId, material: PbrMaterialId) {
        if let Some(m) = self.mesh_mut(id)
            && m.material != material
        {
            m.material = material;
            self.cull_scene_dirty = true;
            self.revision.mark_static();
        }
    }

    /// Sets the active [`PbrEnvironment`] (sun light, IBL preset, exposure, tone map, CSM shadows).
    pub fn set_environment(&mut self, env: PbrEnvironment) {
        let clean = env.sanitized();
        if self.environment == clean {
            return;
        }
        if self.environment.sun.direction != clean.sun.direction
            || self.environment.shadows.enabled != clean.shadows.enabled
            || self.environment.shadows.resolution != clean.shadows.resolution
        {
            self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
        }
        if !clean.shadows.enabled {
            for v in &mut self.views {
                if v.shadow_atlas.is_some() {
                    v.shadow_atlas = None;
                    v.shadow_cascade_bufs = None;
                    v.shadow_cascade_bgs = None;
                    v.cached_cascades = [None; 3];
                    v.csm_pending_keys = [None; 3];
                    v.csm_active_mask = 0;
                    v.csm_dirty_mask = 0;
                    v.csm_preserve_cached = false;
                    v.env_bg = None;
                    v.static_bundle = None;
                    if let Some(gcv) = &mut v.gpu_cull_view {
                        gcv.clear_csm_buffers();
                    }
                }
            }
        }
        let shadows_toggled = self.environment.shadows.enabled != clean.shadows.enabled;
        self.environment = clean;
        if shadows_toggled {
            self.revision.mark_static();
        } else {
            self.revision.mark_shading();
        }
    }

    /// Returns the active [`PbrEnvironment`].
    #[must_use]
    pub const fn environment(&self) -> PbrEnvironment {
        self.environment
    }

    /// Conservative `f64` world-space bounding box of all currently visible PBR meshes.
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        if !self.world_bounds_dirty {
            return self.world_bounds_cache;
        }
        self.compute_world_bounds().0
    }

    fn compute_world_bounds(&self) -> (Bounds3, bool) {
        let mut bounds = Bounds3::EMPTY;
        let mut unbounded = false;
        for m in self.meshes.iter().flatten() {
            if m.visible {
                let wb = m.world_bounds();
                if wb.is_empty() {
                    if !m.blocks.is_empty() || m.pending.is_some() {
                        unbounded = true;
                    }
                } else {
                    if m.blocks.iter().any(|b| b.bounds.is_empty()) {
                        unbounded = true;
                    }
                    bounds.include(wb.min);
                    bounds.include(wb.max);
                }
            }
        }
        (bounds, unbounded)
    }

    fn cached_world_bounds(&mut self) -> (Bounds3, bool) {
        if self.world_bounds_dirty {
            let (bounds, unbounded) = self.compute_world_bounds();
            self.world_bounds_cache = bounds;
            self.world_bounds_unbounded = unbounded;
            self.world_bounds_dirty = false;
        }
        (self.world_bounds_cache, self.world_bounds_unbounded)
    }

    fn mesh_mut(&mut self, id: PbrMeshId) -> Option<&mut MeshEntry> {
        self.meshes
            .get_mut(id.index)?
            .as_mut()
            .filter(|m| m.generation == id.generation)
    }

    fn prune_closed_viewports(&mut self) {
        self.views.retain(|v| v.lifetime.is_alive());
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.pipelines.as_ref().is_some_and(|p| p.matches(ctx)) {
            return;
        }
        let _profile = crate::trace::scope("pbr.pipelines");
        self.views.clear();
        for mat in &mut self.materials {
            mat.bind_group = None;
            mat.dirty = true;
        }
        self.pipelines = Some(Pipelines::build(ctx));
    }

    fn upload_textures_and_materials(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for entry in &mut self.textures {
            if let Some(tex) = entry.pending.take() {
                let format = if tex.srgb {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                };
                let gpu_tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("iletki-pbr material texture"),
                    size: wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &gpu_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &tex.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(tex.width.saturating_mul(4)),
                        rows_per_image: Some(tex.height),
                    },
                    wgpu::Extent3d {
                        width: tex.width,
                        height: tex.height,
                        depth_or_array_layers: 1,
                    },
                );
                entry.view = Some(gpu_tex.create_view(&wgpu::TextureViewDescriptor::default()));
            }
        }

        let Some(p) = &self.pipelines else {
            return;
        };
        let textures = &self.textures;
        fn resolve_tex<'a>(
            textures: &'a [TextureEntry],
            opt: Option<PbrTextureId>,
            fallback: &'a wgpu::TextureView,
        ) -> &'a wgpu::TextureView {
            opt.and_then(|id| textures.get(id.0 as usize))
                .and_then(|t| t.view.as_ref())
                .unwrap_or(fallback)
        }
        for entry in &mut self.materials {
            if entry.uniform_buf.is_none() {
                entry.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iletki-pbr material uniform"),
                    size: size_of::<PbrMaterialUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                entry.dirty = true;
            }
            if entry.dirty
                && let Some(buf) = &entry.uniform_buf
            {
                let u = entry.material.to_gpu_uniform();
                queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
                entry.dirty = false;
            }
            if entry.bind_group.is_none()
                && let Some(buf) = &entry.uniform_buf
            {
                let base_v =
                    resolve_tex(textures, entry.material.base_color_tex, &p.white_srgb_view);
                let mr_v = resolve_tex(
                    textures,
                    entry.material.metallic_roughness_tex,
                    &p.white_lin_view,
                );
                let norm_v = resolve_tex(textures, entry.material.normal_tex, &p.flat_normal_view);
                let occ_v = resolve_tex(textures, entry.material.occlusion_tex, &p.white_lin_view);
                let emis_v = resolve_tex(textures, entry.material.emissive_tex, &p.white_srgb_view);
                entry.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iletki-pbr material bg"),
                    layout: &p.mat_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(base_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(mr_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(norm_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(occ_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(emis_v),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(&p.mat_sampler),
                        },
                    ],
                }));
            }
        }
    }

    fn upload_pending_meshes<W>(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        if self.pending_meshes == 0 {
            return false;
        }
        let _profile = crate::trace::scope("pbr.upload");
        let Some(p) = self.pipelines.as_ref() else {
            return true;
        };
        let flat_support = p.flat_support;
        let use_storage = p.use_storage;
        let mut batcher = PbrPageBatcher::new(ctx.device, use_storage);
        let mut pending = false;
        let mut uploaded_any = false;

        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        let mut jobs: Vec<(usize, Box<PbrMesh>, usize)> = Vec::new();
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        let mut total_tris = 0usize;

        for (mesh_index, slot) in self.meshes.iter_mut().enumerate() {
            let Some(mesh_entry) = slot.as_mut() else {
                continue;
            };
            let Some(mesh) = &mesh_entry.pending else {
                continue;
            };
            let est_tris = if !mesh.indices.is_empty() {
                mesh.indices.len() / 3
            } else {
                mesh.vertices.len() / 3
            };
            let est_bytes = est_tris.saturating_mul(24);
            if !ctx.uploads.reserve(est_bytes) {
                pending = true;
                continue;
            }
            let Some(mesh) = mesh_entry.pending.take() else {
                continue;
            };
            self.pending_meshes = self.pending_meshes.saturating_sub(1);
            uploaded_any = true;
            self.revision.mark_static();
            self.cull_scene_dirty = true;

            #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
            {
                total_tris = total_tris.saturating_add(est_tris);
                jobs.push((mesh_index, mesh, est_tris));
            }
            #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
            {
                let packed = pack_pbr_mesh(&mesh, flat_support, &mut self.pack_scratch);
                mesh_entry.uniform_pick_id = packed.uniform_pick_id;
                mesh_entry.has_picks = packed.has_picks;
                mesh_entry.has_varying_picks = packed.has_varying_picks;
                mesh_entry.total_triangles = packed.total_triangles;
                mesh_entry.flat_triangles = packed.flat_triangles;
                mesh_entry.gpu_vertices = packed.gpu_vertices;
                mesh_entry.blocks.clear();

                self.object_table.mark_object(
                    mesh_index,
                    mesh_entry.origin,
                    mesh_entry.scale,
                    mesh_entry.visible,
                    mesh_entry.has_picks,
                    mesh_entry.uniform_pick_id,
                );

                for (block_slot, block) in packed.blocks.into_iter().enumerate() {
                    batcher.push_block(ctx.device, mesh_index, block_slot, block);
                }
                ctx.uploads.finish_upload();
            }
        }

        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        if !jobs.is_empty() {
            let workers = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(jobs.len());
            let results: Vec<(usize, crate::packing::PbrPackedMesh)> =
                if jobs.len() >= 2 && total_tris >= 2048 && workers > 1 {
                    let mut order: Vec<usize> = (0..jobs.len()).collect();
                    if order.len() >= 8 {
                        order.sort_unstable_by(|&a, &b| {
                            let wa = jobs.get(a).map_or(0, |j| j.2);
                            let wb = jobs.get(b).map_or(0, |j| j.2);
                            wb.cmp(&wa).then_with(|| a.cmp(&b))
                        });
                    }
                    type PendingMeshSlot = std::sync::Mutex<Option<(usize, Box<PbrMesh>)>>;
                    type PackedMeshSlot =
                        std::sync::Mutex<Option<(usize, crate::packing::PbrPackedMesh)>>;
                    let job_slots: Vec<PendingMeshSlot> = jobs
                        .into_iter()
                        .map(|(idx, m, _)| std::sync::Mutex::new(Some((idx, m))))
                        .collect();
                    let out_slots: Vec<PackedMeshSlot> = (0..job_slots.len())
                        .map(|_| std::sync::Mutex::new(None))
                        .collect();
                    let cursor = std::sync::atomic::AtomicUsize::new(0);
                    let run_worker = || {
                        let mut scratch = PbrPackScratch::default();
                        loop {
                            let pos = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&job_idx) = order.get(pos) else {
                                break;
                            };
                            let taken = job_slots
                                .get(job_idx)
                                .and_then(|m| m.lock().ok())
                                .and_then(|mut g| g.take());
                            if let Some((mesh_index, mesh)) = taken {
                                let packed = crate::packing::pack_pbr_mesh_serial(
                                    &mesh,
                                    flat_support,
                                    &mut scratch,
                                );
                                drop(mesh);
                                if let Some(out) = out_slots.get(job_idx)
                                    && let Ok(mut g) = out.lock()
                                {
                                    *g = Some((mesh_index, packed));
                                }
                            }
                        }
                    };
                    std::thread::scope(|scope| {
                        for _ in 1..workers {
                            let _ = std::thread::Builder::new().spawn_scoped(scope, run_worker);
                        }
                        run_worker();
                    });
                    out_slots
                        .into_iter()
                        .filter_map(|m| m.into_inner().ok().flatten())
                        .collect()
                } else {
                    jobs.into_iter()
                        .map(|(mesh_index, mesh, _)| {
                            let packed = pack_pbr_mesh(&mesh, flat_support, &mut self.pack_scratch);
                            (mesh_index, packed)
                        })
                        .collect()
                };

            for (mesh_index, packed) in results {
                let Some(Some(mesh_entry)) = self.meshes.get_mut(mesh_index) else {
                    continue;
                };
                mesh_entry.uniform_pick_id = packed.uniform_pick_id;
                mesh_entry.has_picks = packed.has_picks;
                mesh_entry.has_varying_picks = packed.has_varying_picks;
                mesh_entry.total_triangles = packed.total_triangles;
                mesh_entry.flat_triangles = packed.flat_triangles;
                mesh_entry.gpu_vertices = packed.gpu_vertices;
                mesh_entry.blocks.clear();

                self.object_table.mark_object(
                    mesh_index,
                    mesh_entry.origin,
                    mesh_entry.scale,
                    mesh_entry.visible,
                    mesh_entry.has_picks,
                    mesh_entry.uniform_pick_id,
                );

                for (block_slot, block) in packed.blocks.into_iter().enumerate() {
                    batcher.push_block(ctx.device, mesh_index, block_slot, block);
                }
                ctx.uploads.finish_upload();
            }
        }

        if uploaded_any {
            let placements = batcher.finish(ctx.device);
            for (mesh_index, _block_slot, block_ref) in placements {
                if let Some(Some(entry)) = self.meshes.get_mut(mesh_index) {
                    if !block_ref.bounds.is_empty() {
                        entry.local_bounds.include(block_ref.bounds.min);
                        entry.local_bounds.include(block_ref.bounds.max);
                    }
                    entry.blocks.push(block_ref);
                }
            }
            self.world_bounds_dirty = true;
            self.shadow_caster_rev = self.shadow_caster_rev.wrapping_add(1);
        }
        pending
    }

    fn ensure_gpu_cull_scene(&mut self, device: &wgpu::Device) {
        let can_cull = self.gpu_culling_enabled
            && self
                .pipelines
                .as_ref()
                .is_some_and(|p| p.gpu_cull.is_some());
        if !can_cull {
            self.gpu_cull_scene = None;
            return;
        }
        if !self.cull_scene_dirty {
            return;
        }
        self.cull_scene_dirty = false;
        self.cull_scene_gen = self.cull_scene_gen.wrapping_add(1);
        let mat_cap = self.materials.len().saturating_sub(1);
        let inputs = self.meshes.iter().enumerate().filter_map(|(idx, slot)| {
            let m = slot.as_ref()?;
            if m.blocks.is_empty() {
                return None;
            }
            Some(PbrCullMeshInput {
                mesh_index: idx,
                origin: m.origin,
                scale: m.scale,
                material_index: (m.material.0 as usize).min(mat_cap),
                closed_solid: m.closed_solid,
                blocks: &m.blocks,
            })
        });
        self.gpu_cull_scene = PbrCullScene::build(device, self.cull_scene_gen, inputs);
    }

    fn record_static_bundle<W>(
        &self,
        ctx: &PrepareCtx<'_, W>,
        p: &Pipelines,
        view: &ViewState,
        env_bg: &wgpu::BindGroup,
        storage_bg: &wgpu::BindGroup,
        select_mrt: bool,
    ) -> Option<wgpu::RenderBundle> {
        let mode = p.storage_mode.as_ref()?;
        let single_fmt = [Some(ctx.color_format)];
        let mrt_fmt = [Some(ctx.color_format), Some(SELECTION_ID_FORMAT)];
        let color_formats: &[Option<wgpu::TextureFormat>] =
            if select_mrt { &mrt_fmt } else { &single_fmt };
        let mut enc =
            ctx.device
                .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("iletki-pbr static opaque bundle"),
                    color_formats,
                    depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                        format: ctx.depth_format,
                        depth_read_only: false,
                        stencil_read_only: !ctx.depth_format.has_stencil_aspect(),
                    }),
                    sample_count: ctx.msaa_samples,
                    multiview: None,
                });
        enc.set_bind_group(0, ctx.camera_bind_group, &[]);
        enc.set_bind_group(1, env_bg, &[]);
        enc.set_bind_group(3, storage_bg, &[]);

        let mut active_pl: Option<(bool, PbrCullFace)> = None;
        let mut active_mat: Option<usize> = None;
        let mut active_page: Option<u64> = None;

        for d in &view.draws {
            let key = (d.flat, d.cull_face);
            if active_pl != Some(key) {
                let pl = mode.color_pipeline(
                    DepthRole::Color,
                    d.flat,
                    view.has_clips,
                    select_mrt,
                    self.backface_culling,
                    d.cull_face,
                )?;
                enc.set_pipeline(pl);
                active_pl = Some(key);
            }
            if active_mat != Some(d.material_index) {
                let mat_bg = self
                    .materials
                    .get(d.material_index)
                    .and_then(|m| m.bind_group.as_ref())?;
                enc.set_bind_group(2, mat_bg, &[]);
                active_mat = Some(d.material_index);
            }
            if active_page != Some(d.page_ptr) {
                let slots = d.page.slots()?;
                enc.set_vertex_buffer(0, d.page.positions().slice(..));
                enc.set_vertex_buffer(1, d.page.shade().slice(..));
                enc.set_vertex_buffer(2, slots.slice(..));
                enc.set_index_buffer(d.page.indices().slice(..), wgpu::IndexFormat::Uint16);
                active_page = Some(d.page_ptr);
            }
            enc.draw_indexed(
                d.first_index..d.first_index.saturating_add(d.index_count),
                d.base_vertex,
                0..1,
            );
        }
        Some(enc.finish(&wgpu::RenderBundleDescriptor {
            label: Some("iletki-pbr static opaque bundle"),
        }))
    }

    fn paint_culled_phase2<W>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
        role: DepthRole,
    ) {
        if let Some(p) = &self.pipelines
            && let Some(view) = self
                .views
                .iter()
                .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
        {
            self.paint_gpu_culled(pass, p, view, ctx.selection_id_attachment(), role);
        }
    }

    fn paint_gpu_culled(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        p: &Pipelines,
        view: &ViewState,
        select_mrt: bool,
        role: DepthRole,
    ) {
        let (Some(mode), Some(scene), Some(gcv), Some((_, env_bg)), Some(storage_bg)) = (
            p.storage_mode.as_ref(),
            self.gpu_cull_scene.as_ref(),
            view.gpu_cull_view.as_ref(),
            view.env_bg.as_ref(),
            view.storage_binding.bind_group(),
        ) else {
            return;
        };
        pass.set_bind_group(1, env_bg, &[]);
        pass.set_bind_group(3, storage_bg, &[]);

        let mut active_pl: Option<(bool, PbrCullFace)> = None;
        let mut active_mat: Option<usize> = None;
        let mut active_page: Option<u64> = None;

        for (bucket_idx, bk) in scene.buckets.iter().enumerate() {
            if bk.max_draws == 0 {
                continue;
            }
            let pl_key = (bk.flat, bk.cull_face);
            if active_pl != Some(pl_key) {
                let Some(pl) = mode.color_pipeline(
                    role,
                    bk.flat,
                    view.has_clips,
                    select_mrt,
                    self.backface_culling,
                    bk.cull_face,
                ) else {
                    continue;
                };
                pass.set_pipeline(pl);
                active_pl = Some(pl_key);
            }
            if active_mat != Some(bk.material_index) {
                let Some(mat_bg) = self
                    .materials
                    .get(bk.material_index)
                    .and_then(|m| m.bind_group.as_ref())
                else {
                    continue;
                };
                pass.set_bind_group(2, mat_bg, &[]);
                active_mat = Some(bk.material_index);
            }
            let page_ptr = bk.page.id();
            if active_page != Some(page_ptr) {
                let Some(slots) = bk.page.slots() else {
                    continue;
                };
                pass.set_vertex_buffer(0, bk.page.positions().slice(..));
                pass.set_vertex_buffer(1, bk.page.shade().slice(..));
                pass.set_vertex_buffer(2, slots.slice(..));
                pass.set_index_buffer(bk.page.indices().slice(..), wgpu::IndexFormat::Uint16);
                active_page = Some(page_ptr);
            }
            let indirect_offset = u64::from(gcv.out_indexed_off)
                .saturating_mul(4)
                .saturating_add(
                    u64::from(bk.indirect_base).saturating_mul(DRAW_INDEXED_INDIRECT_STRIDE),
                );
            let count_offset = (bucket_idx as u64).saturating_mul(4);
            pass.multi_draw_indexed_indirect_count(
                &gcv.out_buf,
                indirect_offset,
                &gcv.bucket_counts_buf,
                count_offset,
                bk.max_draws,
            );
        }
    }
}

impl<W> ViewportLayer<W> for PbrScene3DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::OPAQUE.union(DrawPhaseMask::PICKING)
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn uses_gpu_culling(&self, viewport_id: ViewportId) -> bool {
        self.views
            .iter()
            .any(|v| v.id == viewport_id && !v.picking && v.gpu_cull_active)
    }

    fn pass_hooks(&self, viewport_id: ViewportId) -> PassHookMask {
        if self.environment.shadows.enabled
            && self.views.iter().any(|v| {
                v.id == viewport_id
                    && !v.picking
                    && v.shadow_atlas.is_some()
                    && v.csm_active_mask != 0
            })
        {
            PassHookMask::PRE_SCENE
        } else {
            PassHookMask::NONE
        }
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.prune_closed_viewports();
        self.ensure_pipelines(ctx);
        self.upload_textures_and_materials(ctx.device, ctx.queue);
        let pending = self.upload_pending_meshes(ctx);
        if self.pipelines.as_ref().is_some_and(|p| p.use_storage) {
            self.object_table.sync(ctx.device, ctx.queue);
        }
        let picking = ctx.picking_rect_px().is_some();
        let env_cfg = self.environment;
        let shadows_active = !picking && env_cfg.shadows.enabled;
        if self.gpu_culling_enabled
            && (!picking || shadows_active)
            && let Some(p) = self.pipelines.as_mut()
        {
            let _profile = crate::trace::scope("pbr.pipelines");
            p.ensure_gpu_cull(ctx.device, ctx.pipeline_cache());
        }
        self.ensure_gpu_cull_scene(ctx.device);

        let (scene_bounds, scene_unbounded) = self.cached_world_bounds();
        let cam_pos = ctx.camera.position_3d();
        let cam_fwd = ctx.camera.forward_3d().normalized().unwrap_or(-Vec3::Z);
        let has_clips = !ctx.camera.clip_planes().is_empty();
        let select_mrt = !picking && ctx.selection_id_attachment();

        let (use_storage_base, has_gpu_cull_pl) = match self.pipelines.as_ref() {
            Some(p) => (p.use_storage, p.gpu_cull.is_some()),
            None => return pending,
        };
        let use_storage = use_storage_base && self.object_table.in_range_for_camera(cam_pos);
        let gpu_cull_ready = use_storage
            && has_gpu_cull_pl
            && self.gpu_culling_enabled
            && self.gpu_cull_scene.is_some();
        let gpu_cull_active = !picking && gpu_cull_ready && ctx.supports_gpu_culling();
        let gpu_csm_active = shadows_active && gpu_cull_ready;

        let view_idx = self
            .views
            .iter()
            .position(|v| v.id == ctx.viewport_id && v.picking == picking)
            .unwrap_or_else(|| {
                let idx = self.views.len();
                self.views.push(ViewState::new(ctx, picking));
                idx
            });

        let cascades = if shadows_active {
            compute_cascades(
                ctx.camera,
                ctx.logical_size,
                env_cfg.sun.direction,
                scene_bounds,
                scene_unbounded,
                env_cfg.shadows,
            )
        } else {
            CascadeMatrices {
                active_mask: 0,
                ..CascadeMatrices::default()
            }
        };
        let csm_active_mask = if shadows_active {
            cascades.active_mask
        } else {
            0
        };

        // Ensure shadow atlas before shadow culling so per-cascade cache keys know the live atlas
        // generation and static/cached cascades can skip both CPU and GPU shadow work completely.
        let mut csm_pending_keys: [Option<CascadeCacheKey>; 3] = [None; 3];
        let mut csm_dirty_mask = 0u8;
        let mut csm_preserve_cached = false;
        if let Some(view) = self.views.get_mut(view_idx) {
            if shadows_active {
                let need_atlas = view
                    .shadow_atlas
                    .as_ref()
                    .is_none_or(|a| a.resolution != env_cfg.shadows.resolution);
                if need_atlas {
                    self.shadow_gen_counter = self.shadow_gen_counter.wrapping_add(1);
                    view.shadow_atlas = Some(ShadowAtlas::new(
                        ctx.device,
                        env_cfg.shadows.resolution,
                        self.shadow_gen_counter,
                    ));
                    view.cached_cascades = [None; 3];
                    view.env_bg = None;
                }
                let atlas_gen = view.shadow_atlas.as_ref().map_or(0, |a| a.generation);
                for (ci, (((vp, &cxy), &cz), (dst_key, cached_key))) in cascades
                    .light_vp
                    .iter()
                    .zip(cascades.cull_xy.iter())
                    .zip(cascades.cull_zmax.iter())
                    .zip(csm_pending_keys.iter_mut().zip(view.cached_cascades.iter()))
                    .enumerate()
                {
                    let bit = 1u8 << ci;
                    if (csm_active_mask & bit) != 0 {
                        let key = CascadeCacheKey::new(
                            self.shadow_caster_rev,
                            atlas_gen,
                            env_cfg.shadows.resolution,
                            use_storage,
                            gpu_csm_active,
                            cam_pos,
                            vp,
                            cxy,
                            cz,
                        );
                        *dst_key = Some(key);
                        if *cached_key != Some(key) {
                            csm_dirty_mask |= bit;
                        }
                    }
                }
                csm_preserve_cached =
                    csm_dirty_mask != 0 && (csm_active_mask & !csm_dirty_mask) != 0;
            } else if view.shadow_atlas.is_some() {
                view.shadow_atlas = None;
                view.shadow_cascade_bufs = None;
                view.shadow_cascade_bgs = None;
                view.cached_cascades = [None; 3];
                view.env_bg = None;
                if let Some(gcv) = &mut view.gpu_cull_view {
                    gcv.clear_csm_buffers();
                }
            }
        }

        let to_sun = (-env_cfg.sun.direction)
            .normalized()
            .unwrap_or(Vec3::Z)
            .to_f32();
        let (zenith, horizon, ground) = env_cfg.preset.colors();
        let env_uniform = PbrEnvUniforms {
            light_vp_0: cascades.light_vp[0],
            light_vp_1: cascades.light_vp[1],
            light_vp_2: cascades.light_vp[2],
            sun_to_light_and_intensity: [to_sun[0], to_sun[1], to_sun[2], env_cfg.sun.intensity],
            sun_color_and_ibl: [
                env_cfg.sun.color[0],
                env_cfg.sun.color[1],
                env_cfg.sun.color[2],
                env_cfg.ibl_intensity,
            ],
            up_and_exposure: [
                env_cfg.up_axis.x as f32,
                env_cfg.up_axis.y as f32,
                env_cfg.up_axis.z as f32,
                env_cfg.exposure,
            ],
            cam_fwd_and_bias: [
                cam_fwd.x as f32,
                cam_fwd.y as f32,
                cam_fwd.z as f32,
                env_cfg.shadows.depth_bias,
            ],
            zenith_and_nbias: [zenith[0], zenith[1], zenith[2], env_cfg.shadows.normal_bias],
            horizon_and_sres: [
                horizon[0],
                horizon[1],
                horizon[2],
                env_cfg.shadows.resolution as f32,
            ],
            ground_and_pad: [ground[0], ground[1], ground[2], 0.0],
            cascade_splits: [
                cascades.splits[0],
                cascades.splits[1],
                cascades.splits[2],
                0.0,
            ],
            cascade_texels: [
                cascades.texel_world_sizes[0],
                cascades.texel_world_sizes[1],
                cascades.texel_world_sizes[2],
                0.0,
            ],
            modes: [
                env_cfg.tone_map.as_u32(),
                env_cfg.preset.style_id(),
                u32::from(shadows_active),
                0,
            ],
        };

        // Fast O(1) GPU-culled prepare path: ZERO per-mesh / per-cluster CPU loops!
        let mut dyn_uniforms_cpu: Vec<PbrObjectUniform> = Vec::new();
        let mut draws: Vec<PreparedDraw> = Vec::new();
        let mut shadow_draws: [Vec<PreparedShadowDraw>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        let need_cpu_main = !gpu_cull_active;
        let need_cpu_shadow = shadows_active && csm_dirty_mask != 0 && !gpu_csm_active;
        if need_cpu_main || need_cpu_shadow {
            let vp = ctx.camera.view_proj_relative(ctx.logical_size);
            let frustum = Frustum::from_view_proj_reverse_z(vp);
            let mat_cap = self.materials.len().saturating_sub(1);

            for entry in &self.meshes {
                let Some(m) = entry else { continue };
                if !m.visible || m.blocks.is_empty() {
                    continue;
                }
                if picking && !m.has_picks {
                    continue;
                }
                let wb = m.world_bounds();
                let in_frustum =
                    !need_cpu_main || wb.is_empty() || frustum.intersects_bounds_world(wb, cam_pos);
                let mut shadow_mask = 0u8;
                if need_cpu_shadow {
                    if wb.is_empty() {
                        shadow_mask = csm_dirty_mask;
                    } else {
                        let rmin = (wb.min - cam_pos).to_f32();
                        let rmax = (wb.max - cam_pos).to_f32();
                        for (ci, ((lvp, &cxy), &cz)) in cascades
                            .light_vp
                            .iter()
                            .zip(cascades.cull_xy.iter())
                            .zip(cascades.cull_zmax.iter())
                            .enumerate()
                        {
                            if (csm_dirty_mask & (1u8 << ci)) != 0
                                && aabb_intersects_cascade(lvp, cxy, cz, rmin, rmax)
                            {
                                shadow_mask |= 1u8 << ci;
                            }
                        }
                    }
                }
                if !(need_cpu_main && in_frustum) && shadow_mask == 0 {
                    continue;
                }

                let dyn_slot = if !use_storage {
                    let s = u32::try_from(dyn_uniforms_cpu.len()).unwrap_or(0);
                    dyn_uniforms_cpu.push(PbrObjectUniform::new(
                        (m.origin - cam_pos).to_f32(),
                        m.scale,
                        m.visible,
                        m.has_picks,
                        m.uniform_pick_id,
                    ));
                    s
                } else {
                    0
                };

                let mat_idx = (m.material.0 as usize).min(mat_cap);
                let cull_face = m.cull_face();
                let origin_rel = (m.origin - cam_pos).to_f32();

                for block in &m.blocks {
                    let page_ptr = block.page.id();
                    if need_cpu_main && in_frustum {
                        draws.push(PreparedDraw {
                            page: Arc::clone(&block.page),
                            page_ptr,
                            material_index: mat_idx,
                            flat: block.page.is_flat(),
                            cull_face,
                            varying_picks: m.has_varying_picks,
                            base_vertex: block.base_vertex,
                            first_index: block.first_index,
                            index_count: block.index_count,
                            dyn_slot,
                        });
                    }
                    if shadow_mask != 0 {
                        // Cluster-level orthographic cascade culling on large meshes even in CPU fallback.
                        if block.clusters.len() > 1 {
                            for c in block.clusters.iter() {
                                if c.count == 0 {
                                    continue;
                                }
                                let (cmin, cmax) = if c.bounds.is_empty() {
                                    ([f32::NAN; 3], [f32::NAN; 3])
                                } else {
                                    let a = [
                                        c.bounds.min.x as f32 * m.scale[0] + origin_rel[0],
                                        c.bounds.min.y as f32 * m.scale[1] + origin_rel[1],
                                        c.bounds.min.z as f32 * m.scale[2] + origin_rel[2],
                                    ];
                                    let b = [
                                        c.bounds.max.x as f32 * m.scale[0] + origin_rel[0],
                                        c.bounds.max.y as f32 * m.scale[1] + origin_rel[1],
                                        c.bounds.max.z as f32 * m.scale[2] + origin_rel[2],
                                    ];
                                    (
                                        [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
                                        [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
                                    )
                                };
                                for (ci, ((lvp, &cxy), &cz)) in cascades
                                    .light_vp
                                    .iter()
                                    .zip(cascades.cull_xy.iter())
                                    .zip(cascades.cull_zmax.iter())
                                    .enumerate()
                                {
                                    if (shadow_mask & (1u8 << ci)) != 0
                                        && aabb_intersects_cascade(lvp, cxy, cz, cmin, cmax)
                                        && let Some(dst) = shadow_draws.get_mut(ci)
                                    {
                                        dst.push(PreparedShadowDraw {
                                            page: Arc::clone(&block.page),
                                            page_ptr,
                                            base_vertex: block.base_vertex,
                                            first_index: block.first_index.saturating_add(c.start),
                                            index_count: c.count,
                                            dyn_slot,
                                        });
                                    }
                                }
                            }
                        } else {
                            for (ci, dst) in shadow_draws.iter_mut().enumerate() {
                                if (shadow_mask & (1u8 << ci)) != 0 {
                                    dst.push(PreparedShadowDraw {
                                        page: Arc::clone(&block.page),
                                        page_ptr,
                                        base_vertex: block.base_vertex,
                                        first_index: block.first_index,
                                        index_count: block.index_count,
                                        dyn_slot,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Sort by (page_ptr, material_index, flat, cull_face, first_index) to minimize binds.
            draws.sort_unstable_by_key(|d| {
                (
                    d.page_ptr,
                    d.material_index,
                    d.flat,
                    d.cull_face as u8,
                    d.base_vertex,
                    d.first_index,
                )
            });
            for list in &mut shadow_draws {
                list.sort_unstable_by_key(|d| (d.page_ptr, d.base_vertex, d.first_index));
            }
        }

        let Some(p) = self.pipelines.as_ref() else {
            return pending;
        };

        let mut rebuild_bundle_params: Option<(BundleKey, bool)> = None;

        if let Some(view) = self.views.get_mut(view_idx) {
            view.use_storage = use_storage;
            view.has_clips = has_clips;
            view.gpu_cull_active = gpu_cull_active;
            view.gpu_csm_active = gpu_csm_active;
            view.csm_active_mask = csm_active_mask;
            view.csm_dirty_mask = csm_dirty_mask;
            view.csm_preserve_cached = csm_preserve_cached;
            view.csm_pending_keys = csm_pending_keys;

            ctx.queue
                .write_buffer(&view.env_buf, 0, bytemuck::bytes_of(&env_uniform));

            if use_storage && let Some(sl) = p.storage_obj_layout.as_ref() {
                view.storage_binding
                    .update(ctx.device, ctx.queue, sl, &self.object_table, cam_pos);
            } else if !dyn_uniforms_cpu.is_empty() {
                view.dyn_uniforms.upload(
                    ctx.device,
                    ctx.queue,
                    &p.uniform_obj_layout,
                    &dyn_uniforms_cpu,
                );
            }

            if shadows_active {
                if view.shadow_cascade_bufs.is_none() {
                    let make_buf = || {
                        ctx.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("iletki-pbr shadow cascade uniform"),
                            size: size_of::<[[f32; 4]; 4]>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    };
                    let bufs = [make_buf(), make_buf(), make_buf()];
                    let make_bg = |buf: &wgpu::Buffer| {
                        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("iletki-pbr shadow cascade bg"),
                            layout: &p.shadow_cascade_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buf.as_entire_binding(),
                            }],
                        })
                    };
                    let bgs = [make_bg(&bufs[0]), make_bg(&bufs[1]), make_bg(&bufs[2])];
                    view.shadow_cascade_bufs = Some(bufs);
                    view.shadow_cascade_bgs = Some(bgs);
                }
                if let Some(bufs) = &view.shadow_cascade_bufs {
                    for (ci, (buf, mat)) in bufs.iter().zip(&cascades.light_vp).enumerate() {
                        if (csm_dirty_mask & (1u8 << ci)) != 0 {
                            ctx.queue.write_buffer(buf, 0, bytemuck::bytes_of(mat));
                        }
                    }
                }
            }

            let target_shadow_gen = view.shadow_atlas.as_ref().map_or(0, |a| a.generation);
            let need_env_bg = view
                .env_bg
                .as_ref()
                .is_none_or(|(g, _)| *g != target_shadow_gen);
            if need_env_bg {
                let shadow_view = view
                    .shadow_atlas
                    .as_ref()
                    .map_or(&p.dummy_shadow_view, |a| &a.view);
                let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iletki-pbr env bg"),
                    layout: &p.env_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: view.env_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&p.shadow_cmp_sampler),
                        },
                    ],
                });
                view.env_bg = Some((target_shadow_gen, bg));
            }

            if (gpu_cull_active || gpu_csm_active)
                && let (Some(cull_pl), Some(scene)) =
                    (p.gpu_cull.as_ref(), self.gpu_cull_scene.as_ref())
            {
                let cull_uniforms = PbrCullUniforms::build(
                    ctx.camera,
                    ctx.logical_size,
                    ctx.dpi_scale,
                    ctx.active_px,
                    self.object_table.anchor(),
                    self.backface_culling,
                    scene,
                    cull_pl.max_wg_x,
                );
                if let Some(gcv) = PbrCullView::ensure_and_update(
                    &mut view.gpu_cull_view,
                    ctx.device,
                    ctx.queue,
                    cull_pl,
                    scene,
                    &self.object_table,
                    &cull_uniforms,
                ) && gpu_csm_active
                    && csm_dirty_mask != 0
                {
                    let use_first_instance = p
                        .storage_mode
                        .as_ref()
                        .is_some_and(|m| m.supports_shadow_instanced);
                    let csm_u = PbrCsmCullUniforms::build(
                        &cascades.light_vp,
                        &cascades.cull_xy,
                        &cascades.cull_zmax,
                        csm_dirty_mask,
                        use_first_instance,
                        cam_pos,
                        self.object_table.anchor(),
                        scene,
                        cull_pl.max_wg_x,
                    );
                    gcv.update_csm(
                        ctx.device,
                        ctx.queue,
                        cull_pl,
                        scene,
                        &self.object_table,
                        &csm_u,
                    );
                }
            }

            view.draws = draws;
            view.shadow_draws = shadow_draws;

            if use_storage && !gpu_cull_active && !picking && !view.draws.is_empty() {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                for d in &view.draws {
                    d.page_ptr.hash(&mut hasher);
                    d.material_index.hash(&mut hasher);
                    d.first_index.hash(&mut hasher);
                    d.index_count.hash(&mut hasher);
                    d.base_vertex.hash(&mut hasher);
                }
                let key = BundleKey {
                    static_rev: self.revision.geometry_only(),
                    has_clips,
                    select_mrt,
                    backface_culling: self.backface_culling,
                    shadow_gen: target_shadow_gen,
                    obj_table_gen: self.object_table.generation(),
                    draws_hash: hasher.finish(),
                };
                let valid = view
                    .static_bundle
                    .as_ref()
                    .is_some_and(|(prev, _)| *prev == key);
                if !valid {
                    rebuild_bundle_params = Some((key, select_mrt));
                }
            } else {
                view.static_bundle = None;
            }
        }

        // Lazily compile only the exact PBR pipelines demanded by this frame.
        if let (Some(p), Some(view)) = (self.pipelines.as_mut(), self.views.get(view_idx)) {
            let _profile = crate::trace::scope("pbr.pipelines");
            let cache = ctx.pipeline_cache();
            if shadows_active && csm_dirty_mask != 0 && csm_preserve_cached {
                p.ensure_shadow_clear(ctx.device, cache);
            }
            let mode = if use_storage {
                p.storage_mode.as_mut()
            } else {
                Some(p.ensure_uniform_mode(ctx.device, ctx.camera_bind_group_layout))
            };
            if let Some(mode) = mode {
                if picking {
                    let mut need_uniform = false;
                    let mut need_varying = false;
                    for d in &view.draws {
                        if d.varying_picks {
                            need_varying = true;
                        } else {
                            need_uniform = true;
                        }
                        if need_uniform && need_varying {
                            break;
                        }
                    }
                    if need_uniform {
                        mode.ensure_pick(ctx.device, false, has_clips, cache);
                    }
                    if need_varying {
                        mode.ensure_pick(ctx.device, true, has_clips, cache);
                    }
                } else if gpu_cull_active {
                    if let Some(scene) = self.gpu_cull_scene.as_ref() {
                        for bk in &scene.buckets {
                            if bk.max_draws == 0 {
                                continue;
                            }
                            for role in [DepthRole::Color, DepthRole::TieProbe] {
                                mode.ensure_color(
                                    role,
                                    ctx.device,
                                    ctx.color_format,
                                    ctx.depth_format,
                                    ctx.msaa_samples,
                                    bk.flat,
                                    has_clips,
                                    select_mrt,
                                    self.backface_culling,
                                    bk.cull_face,
                                    cache,
                                );
                            }
                        }
                    }
                } else {
                    for d in &view.draws {
                        mode.ensure_color(
                            DepthRole::Color,
                            ctx.device,
                            ctx.color_format,
                            ctx.depth_format,
                            ctx.msaa_samples,
                            d.flat,
                            has_clips,
                            select_mrt,
                            self.backface_culling,
                            d.cull_face,
                            cache,
                        );
                    }
                }
                if shadows_active && csm_dirty_mask != 0 {
                    if gpu_csm_active {
                        mode.ensure_shadow(ctx.device, mode.supports_shadow_instanced, cache);
                    } else if view.shadow_draws.iter().any(|l| !l.is_empty()) {
                        mode.ensure_shadow(ctx.device, false, cache);
                    }
                }
            }
        }

        if let Some((key, smrt)) = rebuild_bundle_params
            && let Some(p) = self.pipelines.as_ref()
            && let Some(view) = self.views.get(view_idx)
            && let (Some((_, env_bg)), Some(storage_bg)) =
                (view.env_bg.as_ref(), view.storage_binding.bind_group())
            && let Some(bundle) = self.record_static_bundle(ctx, p, view, env_bg, storage_bg, smrt)
            && let Some(view_mut) = self.views.get_mut(view_idx)
        {
            view_mut.static_bundle = Some((key, bundle));
        }

        pending
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage != PassHookStage::PreScene || !self.environment.shadows.enabled {
            return;
        }
        let Some(p) = &self.pipelines else {
            return;
        };
        let Some(view_idx) = self
            .views
            .iter()
            .position(|v| v.id == ctx.viewport_id && !v.picking)
        else {
            return;
        };
        let Some(view) = self.views.get(view_idx) else {
            return;
        };
        let dirty_mask = view.csm_dirty_mask;
        if dirty_mask == 0 {
            return;
        }
        let preserve_cached = view.csm_preserve_cached;
        let (Some(atlas), Some(cascade_bgs)) = (&view.shadow_atlas, &view.shadow_cascade_bgs)
        else {
            return;
        };

        // 1. GPU-driven 3-cascade CSM compute culling when enabled.
        let use_gpu_csm = view.gpu_csm_active
            && p.gpu_cull.is_some()
            && self.gpu_cull_scene.is_some()
            && view.gpu_cull_view.as_ref().is_some_and(|gcv| {
                let (Some(cull_pl), Some(scene)) =
                    (p.gpu_cull.as_ref(), self.gpu_cull_scene.as_ref())
                else {
                    return false;
                };
                gcv.encode_csm_cull(encoder, cull_pl, scene)
            });

        let res = atlas.resolution;
        let load = if preserve_cached {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(1.0)
        };
        let rendered = {
            let gpu_timer = crate::trace::PassTimer::new("iletki-pbr csm shadow pass");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-pbr csm shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &atlas.view,
                    depth_ops: Some(wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: gpu_timer.render_writes(),
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if preserve_cached && let Some(clear_pl) = p.shadow_clear.as_ref() {
                pass.set_pipeline(clear_pl);
                for ci in 0..3u32 {
                    if (dirty_mask & (1u8 << ci)) == 0 {
                        continue;
                    }
                    let x0 = ci.saturating_mul(res);
                    pass.set_viewport(x0 as f32, 0.0, res as f32, res as f32, 0.0, 1.0);
                    pass.set_scissor_rect(x0, 0, res, res);
                    pass.draw(0..3, 0..1);
                }
            }

            gpu_timer.in_stats(&mut pass, |pass| -> bool {
                if use_gpu_csm {
                    let (Some(mode), Some(scene), Some(gcv), Some(storage_bg)) = (
                        p.storage_mode.as_ref(),
                        self.gpu_cull_scene.as_ref(),
                        view.gpu_cull_view.as_ref(),
                        view.storage_binding.bind_group(),
                    ) else {
                        return false;
                    };
                    let (Some(shadow_args), Some(shadow_counts)) =
                        (&gcv.shadow_args_buf, &gcv.shadow_counts_buf)
                    else {
                        return false;
                    };
                    crate::trace::count("csm.items", scene.item_count as usize);
                    crate::trace::count("csm.shadow_buckets", scene.shadow_buckets.len());
                    crate::trace::count("csm.active_mask", view.csm_active_mask as usize);
                    crate::trace::count("csm.dirty_mask", dirty_mask as usize);
                    let use_instanced = mode.shadow_instanced.is_some();
                    let Some(shadow_pl) = mode.shadow_instanced.as_ref().or(mode.shadow.as_ref())
                    else {
                        return false;
                    };
                    pass.set_pipeline(shadow_pl);
                    pass.set_bind_group(1, storage_bg, &[]);

                    for (ci, cascade_bg) in cascade_bgs.iter().enumerate() {
                        if (dirty_mask & (1u8 << ci)) == 0 {
                            continue;
                        }
                        let x0 = (ci as u32).saturating_mul(res);
                        pass.set_viewport(x0 as f32, 0.0, res as f32, res as f32, 0.0, 1.0);
                        pass.set_scissor_rect(x0, 0, res, res);
                        pass.set_bind_group(0, cascade_bg, &[]);

                        let cascade_arg_base =
                            (ci as u64).saturating_mul(u64::from(scene.total_shadow_draws));
                        let cascade_cnt_base =
                            (ci as u64).saturating_mul(u64::from(scene.shadow_bucket_count));
                        let label = CSM_CASCADE_SPANS
                            .get(ci)
                            .copied()
                            .unwrap_or("iletki-pbr csm cascade");
                        crate::trace::in_pass(pass, label, |pass| {
                            for (sb_idx, sb) in scene.shadow_buckets.iter().enumerate() {
                                if sb.max_draws == 0 {
                                    continue;
                                }
                                pass.set_vertex_buffer(0, sb.page.positions().slice(..));
                                if !use_instanced {
                                    let Some(slots) = sb.page.slots() else {
                                        continue;
                                    };
                                    pass.set_vertex_buffer(1, slots.slice(..));
                                }
                                pass.set_index_buffer(
                                    sb.page.indices().slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                                let indirect_off = cascade_arg_base
                                    .saturating_add(u64::from(sb.indirect_base))
                                    .saturating_mul(DRAW_INDEXED_INDIRECT_STRIDE);
                                let count_off = cascade_cnt_base
                                    .saturating_add(sb_idx as u64)
                                    .saturating_mul(4);
                                pass.multi_draw_indexed_indirect_count(
                                    shadow_args,
                                    indirect_off,
                                    shadow_counts,
                                    count_off,
                                    sb.max_draws,
                                );
                            }
                        });
                    }
                    return true;
                }

                // 2. CPU per-cascade culled fallback (small scenes or OpenGL / WebGL2).
                if view.use_storage {
                    let (Some(mode), Some(storage_bg)) =
                        (p.storage_mode.as_ref(), view.storage_binding.bind_group())
                    else {
                        return false;
                    };
                    let Some(shadow_pl) = mode.shadow.as_ref() else {
                        return view.shadow_draws.iter().all(Vec::is_empty);
                    };
                    pass.set_pipeline(shadow_pl);
                    pass.set_bind_group(1, storage_bg, &[]);
                    for (ci, (cascade_bg, list)) in
                        cascade_bgs.iter().zip(view.shadow_draws.iter()).enumerate()
                    {
                        if (dirty_mask & (1u8 << ci)) == 0 || list.is_empty() {
                            continue;
                        }
                        let x0 = (ci as u32).saturating_mul(res);
                        pass.set_viewport(x0 as f32, 0.0, res as f32, res as f32, 0.0, 1.0);
                        pass.set_scissor_rect(x0, 0, res, res);
                        pass.set_bind_group(0, cascade_bg, &[]);
                        let mut active_page: Option<u64> = None;
                        for d in list {
                            if active_page != Some(d.page_ptr) {
                                let Some(slots) = d.page.slots() else {
                                    continue;
                                };
                                pass.set_vertex_buffer(0, d.page.positions().slice(..));
                                pass.set_vertex_buffer(1, slots.slice(..));
                                pass.set_index_buffer(
                                    d.page.indices().slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                                active_page = Some(d.page_ptr);
                            }
                            pass.draw_indexed(
                                d.first_index..d.first_index.saturating_add(d.index_count),
                                d.base_vertex,
                                0..1,
                            );
                        }
                    }
                    true
                } else {
                    let Some(dyn_bg) = view.dyn_uniforms.bind_group() else {
                        return view.shadow_draws.iter().all(Vec::is_empty);
                    };
                    let Some(shadow_pl) = p.uniform_mode.as_ref().and_then(|m| m.shadow.as_ref())
                    else {
                        return view.shadow_draws.iter().all(Vec::is_empty);
                    };
                    let stride = view.dyn_uniforms.stride();
                    pass.set_pipeline(shadow_pl);
                    for (ci, (cascade_bg, list)) in
                        cascade_bgs.iter().zip(view.shadow_draws.iter()).enumerate()
                    {
                        if (dirty_mask & (1u8 << ci)) == 0 || list.is_empty() {
                            continue;
                        }
                        let x0 = (ci as u32).saturating_mul(res);
                        pass.set_viewport(x0 as f32, 0.0, res as f32, res as f32, 0.0, 1.0);
                        pass.set_scissor_rect(x0, 0, res, res);
                        pass.set_bind_group(0, cascade_bg, &[]);
                        let mut active_page: Option<u64> = None;
                        let mut active_slot: Option<u32> = None;
                        for d in list {
                            if active_slot != Some(d.dyn_slot) {
                                pass.set_bind_group(
                                    1,
                                    dyn_bg,
                                    &[d.dyn_slot.saturating_mul(stride)],
                                );
                                active_slot = Some(d.dyn_slot);
                            }
                            if active_page != Some(d.page_ptr) {
                                pass.set_vertex_buffer(0, d.page.positions().slice(..));
                                pass.set_index_buffer(
                                    d.page.indices().slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                                active_page = Some(d.page_ptr);
                            }
                            pass.draw_indexed(
                                d.first_index..d.first_index.saturating_add(d.index_count),
                                d.base_vertex,
                                0..1,
                            );
                        }
                    }
                    true
                }
            })
        };

        if rendered && let Some(view_mut) = self.views.get_mut(view_idx) {
            if !preserve_cached {
                view_mut.cached_cascades = [None; 3];
            }
            for (ci, (dst, &pending)) in view_mut
                .cached_cascades
                .iter_mut()
                .zip(view_mut.csm_pending_keys.iter())
                .enumerate()
            {
                if (dirty_mask & (1u8 << ci)) != 0 {
                    *dst = pending;
                }
            }
            view_mut.csm_dirty_mask = 0;
            view_mut.csm_preserve_cached = false;
        }
    }

    fn encode_gpu_cull_phase1(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        let (Some(p), Some(scene)) = (self.pipelines.as_ref(), self.gpu_cull_scene.as_ref()) else {
            return;
        };
        let Some(cull_pl) = p.gpu_cull.as_ref() else {
            return;
        };
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
        else {
            return;
        };
        if let Some(gcv) = view.gpu_cull_view.as_ref() {
            gcv.encode_phase1(encoder, cull_pl, scene);
        }
    }

    fn encode_gpu_cull_phase2(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        hiz_view: &wgpu::TextureView,
        _hiz_size: [u32; 2],
        _hiz_mip_count: u32,
        hiz_generation: u64,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        let (Some(p), Some(scene)) = (self.pipelines.as_ref(), self.gpu_cull_scene.as_ref()) else {
            return;
        };
        let Some(cull_pl) = p.gpu_cull.as_ref() else {
            return;
        };
        let Some(view) = self
            .views
            .iter_mut()
            .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
        else {
            return;
        };
        if let Some(gcv) = view.gpu_cull_view.as_mut() {
            gcv.encode_phase2(
                ctx.device,
                encoder,
                cull_pl,
                scene,
                hiz_view,
                hiz_generation,
            );
        }
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        let Some(p) = &self.pipelines else {
            return;
        };
        let picking = phase == DrawPhase::Picking;
        if phase != DrawPhase::Opaque && !picking {
            return;
        }
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && v.picking == picking)
        else {
            return;
        };

        if !picking && view.gpu_cull_active {
            self.paint_gpu_culled(
                pass,
                p,
                view,
                ctx.selection_id_attachment(),
                DepthRole::Color,
            );
            return;
        }

        if view.draws.is_empty() {
            return;
        }
        let Some((_, env_bg)) = &view.env_bg else {
            return;
        };

        // Cached RenderBundle fast path for static non-GPU-culled storage scenes.
        if !picking
            && view.use_storage
            && let Some((_, bundle)) = &view.static_bundle
        {
            pass.execute_bundles([bundle]);
            pass.set_bind_group(0, ctx.camera_bind_group, &[]);
            return;
        }

        let select_mrt = !picking && ctx.selection_id_attachment();
        pass.set_bind_group(1, env_bg, &[]);
        if picking && let Some(mat_bg) = self.materials.first().and_then(|m| m.bind_group.as_ref())
        {
            pass.set_bind_group(2, mat_bg, &[]);
        }

        if view.use_storage {
            let (Some(mode), Some(storage_bg)) =
                (p.storage_mode.as_ref(), view.storage_binding.bind_group())
            else {
                return;
            };
            pass.set_bind_group(3, storage_bg, &[]);
            if picking {
                let mut active_varying: Option<bool> = None;
                let mut active_page: Option<u64> = None;
                for d in &view.draws {
                    if active_varying != Some(d.varying_picks) {
                        let Some(pl) = mode.pick_pipeline(d.varying_picks, view.has_clips) else {
                            continue;
                        };
                        pass.set_pipeline(pl);
                        active_varying = Some(d.varying_picks);
                        active_page = None;
                    }
                    if active_page != Some(d.page_ptr) {
                        let Some(slots) = d.page.slots() else {
                            continue;
                        };
                        pass.set_vertex_buffer(0, d.page.positions().slice(..));
                        pass.set_vertex_buffer(1, slots.slice(..));
                        if d.varying_picks {
                            let Some(picks) = d.page.picks() else {
                                continue;
                            };
                            pass.set_vertex_buffer(2, picks.slice(..));
                        }
                        pass.set_index_buffer(
                            d.page.indices().slice(..),
                            wgpu::IndexFormat::Uint16,
                        );
                        active_page = Some(d.page_ptr);
                    }
                    pass.draw_indexed(
                        d.first_index..d.first_index.saturating_add(d.index_count),
                        d.base_vertex,
                        0..1,
                    );
                }
            } else {
                let mut active_pl: Option<(bool, PbrCullFace)> = None;
                let mut active_mat: Option<usize> = None;
                let mut active_page: Option<u64> = None;
                for d in &view.draws {
                    let key = (d.flat, d.cull_face);
                    if active_pl != Some(key) {
                        let Some(pl) = mode.color_pipeline(
                            DepthRole::Color,
                            d.flat,
                            view.has_clips,
                            select_mrt,
                            self.backface_culling,
                            d.cull_face,
                        ) else {
                            continue;
                        };
                        pass.set_pipeline(pl);
                        active_pl = Some(key);
                    }
                    if active_mat != Some(d.material_index) {
                        let Some(mat_bg) = self
                            .materials
                            .get(d.material_index)
                            .and_then(|m| m.bind_group.as_ref())
                        else {
                            continue;
                        };
                        pass.set_bind_group(2, mat_bg, &[]);
                        active_mat = Some(d.material_index);
                    }
                    if active_page != Some(d.page_ptr) {
                        let Some(slots) = d.page.slots() else {
                            continue;
                        };
                        pass.set_vertex_buffer(0, d.page.positions().slice(..));
                        pass.set_vertex_buffer(1, d.page.shade().slice(..));
                        pass.set_vertex_buffer(2, slots.slice(..));
                        pass.set_index_buffer(
                            d.page.indices().slice(..),
                            wgpu::IndexFormat::Uint16,
                        );
                        active_page = Some(d.page_ptr);
                    }
                    pass.draw_indexed(
                        d.first_index..d.first_index.saturating_add(d.index_count),
                        d.base_vertex,
                        0..1,
                    );
                }
            }
            return;
        }

        // OpenGL / WebGL2 single dynamic-uniform fallback.
        let (Some(dyn_bg), Some(mode)) = (view.dyn_uniforms.bind_group(), p.uniform_mode.as_ref())
        else {
            return;
        };
        let stride = view.dyn_uniforms.stride();
        if picking {
            let mut active_varying: Option<bool> = None;
            let mut active_page: Option<u64> = None;
            let mut active_slot: Option<u32> = None;
            for d in &view.draws {
                if active_varying != Some(d.varying_picks) {
                    let Some(pl) = mode.pick_pipeline(d.varying_picks, view.has_clips) else {
                        continue;
                    };
                    pass.set_pipeline(pl);
                    active_varying = Some(d.varying_picks);
                    active_page = None;
                }
                if active_slot != Some(d.dyn_slot) {
                    pass.set_bind_group(3, dyn_bg, &[d.dyn_slot.saturating_mul(stride)]);
                    active_slot = Some(d.dyn_slot);
                }
                if active_page != Some(d.page_ptr) {
                    pass.set_vertex_buffer(0, d.page.positions().slice(..));
                    if d.varying_picks {
                        let Some(picks) = d.page.picks() else {
                            continue;
                        };
                        pass.set_vertex_buffer(1, picks.slice(..));
                    }
                    pass.set_index_buffer(d.page.indices().slice(..), wgpu::IndexFormat::Uint16);
                    active_page = Some(d.page_ptr);
                }
                pass.draw_indexed(
                    d.first_index..d.first_index.saturating_add(d.index_count),
                    d.base_vertex,
                    0..1,
                );
            }
        } else {
            let mut active_pl: Option<(bool, PbrCullFace)> = None;
            let mut active_mat: Option<usize> = None;
            let mut active_page: Option<u64> = None;
            let mut active_slot: Option<u32> = None;
            for d in &view.draws {
                let key = (d.flat, d.cull_face);
                if active_pl != Some(key) {
                    let Some(pl) = mode.color_pipeline(
                        DepthRole::Color,
                        d.flat,
                        view.has_clips,
                        select_mrt,
                        self.backface_culling,
                        d.cull_face,
                    ) else {
                        continue;
                    };
                    pass.set_pipeline(pl);
                    active_pl = Some(key);
                }
                if active_mat != Some(d.material_index) {
                    let Some(mat_bg) = self
                        .materials
                        .get(d.material_index)
                        .and_then(|m| m.bind_group.as_ref())
                    else {
                        continue;
                    };
                    pass.set_bind_group(2, mat_bg, &[]);
                    active_mat = Some(d.material_index);
                }
                if active_slot != Some(d.dyn_slot) {
                    pass.set_bind_group(3, dyn_bg, &[d.dyn_slot.saturating_mul(stride)]);
                    active_slot = Some(d.dyn_slot);
                }
                if active_page != Some(d.page_ptr) {
                    pass.set_vertex_buffer(0, d.page.positions().slice(..));
                    pass.set_vertex_buffer(1, d.page.shade().slice(..));
                    pass.set_index_buffer(d.page.indices().slice(..), wgpu::IndexFormat::Uint16);
                    active_page = Some(d.page_ptr);
                }
                pass.draw_indexed(
                    d.first_index..d.first_index.saturating_add(d.index_count),
                    d.base_vertex,
                    0..1,
                );
            }
        }
    }

    fn phase2_tie_query(&self, viewport_id: ViewportId) -> Option<&wgpu::QuerySet> {
        let view = self
            .views
            .iter()
            .find(|v| v.id == viewport_id && !v.picking && v.gpu_cull_active)?;
        view.gpu_cull_view.as_ref()?.tie_query()
    }

    fn paint_phase2_ties(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        self.paint_culled_phase2(pass, ctx, DepthRole::TieProbe);
    }

    fn encode_phase2_order(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
        tie_query: bool,
    ) {
        if let Some(scene) = &self.gpu_cull_scene
            && let Some(pipelines) = self.pipelines.as_ref().and_then(|p| p.gpu_cull.as_ref())
            && let Some(gcv) = self
                .views
                .iter()
                .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
                .and_then(|v| v.gpu_cull_view.as_ref())
        {
            gcv.encode_phase2_order(encoder, pipelines, scene, tie_query);
        }
    }

    fn paint_phase2(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        if phase == DrawPhase::Opaque {
            self.paint_culled_phase2(pass, ctx, DepthRole::Color);
        }
    }
}

/// First-party [`ViewportPlugin`] wrapper for [`PbrScene3DLayer`].
#[derive(Debug)]
pub struct PbrPlugin {
    layer: PbrScene3DLayer,
}

impl PbrPlugin {
    /// Wraps `layer` as a [`ViewportPlugin`] for [`iletki_wgpu::ViewportBuilder::with_plugin`].
    #[must_use]
    pub const fn new(layer: PbrScene3DLayer) -> Self {
        Self { layer }
    }

    /// Returns a shared reference to the inner [`PbrScene3DLayer`].
    #[must_use]
    pub const fn layer(&self) -> &PbrScene3DLayer {
        &self.layer
    }

    /// Returns a mutable reference to the inner [`PbrScene3DLayer`].
    #[must_use]
    pub fn layer_mut(&mut self) -> &mut PbrScene3DLayer {
        &mut self.layer
    }
}

impl<W> ViewportPlugin<W> for PbrPlugin {
    fn id(&self) -> &'static str {
        "iletki-pbr.scene"
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
