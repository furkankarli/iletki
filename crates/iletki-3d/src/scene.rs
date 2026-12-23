//! Camera-relative Reversed-Z 3D scene layer with automatic 3D frustum culling, 6 section clip
//! planes, *Shaded with Edges* depth-offset wireframe overlays, Jump-Flood selection outline masks,
//! 64-bit sub-object GPU picking and simultaneous multi-viewport sharing.

use crate::bvh::{SceneRayHit, triangle_bvh_from_mesh3d};
use crate::cluster;
use crate::contact_shadow::{ContactShadowConfig, ContactShadows};
use crate::face_batch::{
    self, GeometryPage, PageBuilder, PageKind, PaintPipelines, VertexBuffers, VertexRange,
};
use crate::globals::{SceneGlobalsGpu, ScenePalette, ViewGlobalsGpu};
use crate::gpu_cull::{
    self, CullChunkInput, CullViewUniforms, GpuCullPipelines, GpuCullScene, GpuCullView,
};
use crate::ground_shadow::{GroundCaster, GroundShadowConfig, GroundShadows};
use crate::gtao::{self, GtaoConfig, GtaoPipelines, GtaoUniform, ViewGtaoState, ViewGtaoTargets};
use crate::lighting::{SceneLighting, StudioIblConfig};
use crate::material::{Material3D, MaterialId, MaterialTable};
use crate::objects::{
    FaceRanges, OpaqueBundleKey, PickRelation, PickVolume, PreparedObject, SectionGroup,
    SectionRelation, SectionVolume, ViewObjects, bounds_cover_vertices,
};
use crate::oit::{
    self, OitDirectUniform, OitGlobalUniform, OitPipelines, ViewOitState, ViewOitTargets,
};
use crate::outline_bounds::OutlineUpdate;
use crate::overdraw::{self, Overdraw};
use crate::pick_bvh::{
    PICK_FLAG_INSIDE_BOTH, PICK_FLAG_INSIDE_PICK, PackedPickSpan, PickBvh, PickBvhEntry,
    PickCandidateSet,
};
use crate::provoking::{self, DedupScratch};
use crate::section::SectionAa;
use crate::section_cap::{
    SectionCapCacheKey, SectionCapColors, SectionCapConfig, SectionCapPipelines, ViewSectionCaps,
    compute_visible_cap_planes, plane_crosses_bounds,
};
use crate::shading::ScenePipelines;
use crate::shading::depth_prepass::Role as DepthRole;
use crate::silhouette::{SilhouetteConfig, Silhouettes};
use crate::storage_batch::{
    self, ChunkGpuExtra, ChunkTransformTable, RepeatedPickPipelines, StorageDraws,
    StorageViewBinding,
};
use crate::style::{
    DiagnosticView, EdgeStyle, StylePipelines, StyleUniform, TechEdgeUniform, ViewStyleUniform,
    VisualStyle,
};
use crate::vertex::{Mesh3D, Vertex3D};
use crate::wide_edges::WideEdges;
use bytemuck::{Pod, Zeroable};
use iletki_core::{
    Bounds3, Camera, DrawPhase, DrawPhaseMask, PickId, Plane, Projection, Quat, Ray, RayHit,
    RigidTransform3, SceneBvh, SpatialQuery, TriangleBvh, Vec2, Vec3, ViewportId,
};
use iletki_wgpu::wgpu;
use iletki_wgpu::wgpu::util::DeviceExt;
use iletki_wgpu::{
    DrawOrder, GpuCullCtx, LayerRevision, PaintCtx, PassHookCtx, PassHookMask, PassHookStage,
    PrepareCtx, SELECTION_ID_FORMAT, ViewportLayer,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

static NEXT_CHUNK_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_PROTOTYPE_ID: AtomicU64 = AtomicU64::new(1);

/// Most chunks the depth prepass sorts near to far in a frame; more draw in submission order.
const MAX_SORTED_DEPTH_CHUNKS: usize = 4096;

fn set_face_areas(all: &mut Vec<[f32; 3]>, index: usize, areas: [f32; 3]) {
    if index < overdraw::MAX_CHUNKS {
        if all.len() <= index {
            all.resize(index + 1, [0.0; 3]);
        }
        if let Some(slot) = all.get_mut(index) {
            *slot = areas;
        }
    }
}

fn compose_pick_id(inst: PickId, vert: PickId) -> PickId {
    let inst_rg = inst.to_rg32u();
    let vert_rg = vert.to_rg32u();
    PickId::from_rg32u([
        inst_rg[0],
        (inst_rg[1] & 0xFFFF_0000) | (inst_rg[1].wrapping_add(vert_rg[1]) & 0xFFFF),
    ])
}
const SECTION_GROUP_SIZE: usize = 32;
// Keep tiny packed objects together in groups that need raster clipping anyway.
const MAX_DEFERRED_SECTION_VERTICES: usize = 64;
/// Upper input-vertex bound for Morton clustering: `FaceRanges` is only retained on packed
/// pages (`<= face_batch::MAX_VERTICES` output vertices), so larger direct chunks would discard
/// the cluster list after sorting.
const MAX_CLUSTER_VERTICES: usize = face_batch::MAX_VERTICES * 6;
/// Upper input-vertex bound for CPU hash-table deduplication: keeps every packable chunk
/// eligible for provoking/exact indexing while preventing multi-gigabyte hash-table spikes on
/// monolithic multi-million-triangle direct chunks. Larger chunks use the bounded-memory local
/// exact indexer instead ([`provoking::build_large_exact_indexed`]).
const MAX_DEDUP_VERTICES: usize = 524_288;
// Above this chunk count, project one shared conservative world envelope instead of per-chunk AABBs.
const LARGE_SELECTION_ENVELOPE_THRESHOLD: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ObjectUniforms {
    pub(crate) offset_rel: [f32; 3],
    pub(crate) scale: f32,
    /// Unit quaternion `(x, y, z, w)`; used only when [`OBJECT_FLAG_ROTATED`] is set.
    pub(crate) rotation: [f32; 4],
    pub(crate) flags: u32,
    pub(crate) _pad: [u32; 3],
}

/// [`ObjectUniforms::flags`] bit: rotate local positions and normals by `rotation`.
pub(crate) const OBJECT_FLAG_ROTATED: u32 = 1 << 0;
/// [`ObjectUniforms::flags`] bit: vertex colour bytes are palette indices.
pub(crate) const OBJECT_FLAG_PALETTE: u32 = 1 << 1;

impl ObjectUniforms {
    /// Unrotated placement with `offset_rel` and uniform `scale`.
    pub(crate) const fn translated(offset_rel: [f32; 3], scale: f32) -> Self {
        Self {
            offset_rel,
            scale,
            rotation: [0.0, 0.0, 0.0, 1.0],
            flags: 0,
            _pad: [0; 3],
        }
    }
}

/// Per-chunk options given at insertion ([`Scene3DLayer::insert_with_options`]).
///
/// They are fixed for the chunk's lifetime: remove and insert the mesh again to change them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChunkOptions {
    /// Vertex colour bytes are palette indices ([`Scene3DLayer::insert_palette_indexed`]).
    pub palette_indexed: bool,
    /// Section clip planes cut the chunk (`true`, the default).
    ///
    /// `false` exempts it from every section path: drawing, culling, caps, GPU picking and CPU BVH
    /// queries. Use it for reference geometry that a section must never cut, such as gizmos,
    /// datum planes and a section's own handle. Such chunks are drawn directly, outside packed
    /// pages and GPU-culled storage, so keep them few and small.
    pub clipped: bool,
    /// Optional per-chunk or per-instance [`PickId`] identity.
    ///
    /// When set on a mesh or prototype without per-vertex `pick_ids`, every vertex picks as this
    /// ID. When the mesh or prototype also carries per-vertex `pick_ids`, the output keeps this
    /// ID's `object` and `layer` while adding each vertex's 16-bit `sub` offset
    /// (`(pick_id.sub + vert.sub) & 0xFFFF`).
    pub pick_id: Option<PickId>,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkOptions {
    /// The options of [`Scene3DLayer::insert`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            palette_indexed: false,
            clipped: true,
            pick_id: None,
        }
    }

    /// Sets [`Self::palette_indexed`].
    #[must_use]
    pub const fn palette_indexed(mut self, palette_indexed: bool) -> Self {
        self.palette_indexed = palette_indexed;
        self
    }

    /// Sets [`Self::clipped`].
    #[must_use]
    pub const fn clipped(mut self, clipped: bool) -> Self {
        self.clipped = clipped;
        self
    }

    /// Sets [`Self::pick_id`].
    #[must_use]
    pub const fn pick_id(mut self, pick_id: PickId) -> Self {
        self.pick_id = Some(pick_id);
        self
    }
}

/// Blending strategy used for translucent meshes in [`Scene3DLayer`].
///
/// Select with [`Scene3DLayer::set_transparency_mode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TransparencyMode {
    /// Depth-sorted back-to-front alpha blending with depth writes disabled (`depth_write = false`).
    ///
    /// Translucent chunks draw in `DrawPhase::Transparent` after opaque geometry (keeping opaque
    /// depth clean for GTAO and section caps), sorted farthest-to-nearest per viewport with zero
    /// extra offscreen accumulation targets.
    #[default]
    SortedAlpha,
    /// Weighted Blended Order-Independent Transparency (McGuire & Bavoil) in offscreen
    /// `Rgba16Float` / `R8Unorm` accumulation targets.
    ///
    /// Handles arbitrarily intersecting and overlapping translucent CAD assemblies and X-ray
    /// mode without per-triangle sorting.
    Wboit,
}

/// Identifier of a reusable 3D mesh prototype registered inside [`Scene3DLayer`].
///
/// Registering a mesh once with [`Scene3DLayer::register_prototype`] and spawning instances via
/// [`Scene3DLayer::insert_instance`] uploads face and edge geometry to GPU memory a single time
/// and draws visible instances through hardware instancing and unified GPU culling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrototypeId {
    index: usize,
    generation: u64,
}

/// Identifier of a 3D mesh chunk stored inside [`Scene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Chunk3DId {
    index: usize,
    generation: u64,
}

/// Compact L1-cache-resident bitset of selected chunk slot indices (O(1) toggle, sequential scan).
#[derive(Default)]
struct SelectionSet {
    words: Vec<u64>,
    len: usize,
}

impl SelectionSet {
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn len(&self) -> usize {
        self.len
    }

    fn contains(&self, index: usize) -> bool {
        self.words
            .get(index >> 6)
            .is_some_and(|&word| (word & (1u64 << (index & 63))) != 0)
    }

    fn insert(&mut self, index: usize) -> bool {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        if let Some(slot) = self.words.get_mut(word)
            && (*slot & bit) == 0
        {
            *slot |= bit;
            self.len = self.len.saturating_add(1);
            return true;
        }
        false
    }

    fn remove(&mut self, index: usize) -> bool {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        if let Some(slot) = self.words.get_mut(word)
            && (*slot & bit) != 0
        {
            *slot &= !bit;
            self.len = self.len.saturating_sub(1);
            return true;
        }
        false
    }

    fn clear(&mut self) {
        self.words.fill(0);
        self.len = 0;
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(w_idx, &word)| {
            let base = w_idx << 6;
            let mut rem = word;
            std::iter::from_fn(move || {
                if rem == 0 {
                    return None;
                }
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                Some(base + tz)
            })
        })
    }
}

const SELECT_META_VISIBLE: u32 = 1 << 0;
const SELECT_META_HAS_VERTS: u32 = 1 << 1;
const SELECT_META_BOUNDS_F32: u32 = 1 << 2;
const MAX_SELECT_BOUNDS_REL: f64 = 16_777_216.0;

/// Compact 32-byte L3-cache-resident per-chunk selection metadata (avoids striding `ChunkEntry`).
#[derive(Clone, Copy)]
struct ChunkSelectMeta {
    /// Dense index into `Scene3DLayer::repeated_face_pages`, or `u32::MAX` for non-repeated/direct.
    repeated_face_page: u32,
    flags: u32,
    /// Conservative anchor-relative world AABB `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    bounds_rel: [f32; 6],
}

impl ChunkSelectMeta {
    const EMPTY: Self = Self {
        repeated_face_page: u32::MAX,
        flags: 0,
        bounds_rel: [0.0; 6],
    };
}

fn pack_select_bounds(origin: Vec3, local_bounds: Bounds3, anchor: Vec3) -> Option<[f32; 6]> {
    if !origin.is_finite() || local_bounds.is_empty() || !anchor.is_finite() {
        return None;
    }
    let rel = origin - anchor;
    let min = rel + local_bounds.min;
    let max = rel + local_bounds.max;
    let coords = [min.x, min.y, min.z, max.x, max.y, max.z];
    if !coords
        .iter()
        .all(|&v| v.is_finite() && v.abs() < MAX_SELECT_BOUNDS_REL)
    {
        return None;
    }
    let floor_f32 = |v: f64| -> f32 {
        let f = v as f32;
        if f64::from(f) > v {
            f - (f.abs() * 1e-6).max(1e-6)
        } else {
            f
        }
    };
    let ceil_f32 = |v: f64| -> f32 {
        let f = v as f32;
        if f64::from(f) < v {
            f + (f.abs() * 1e-6).max(1e-6)
        } else {
            f
        }
    };
    Some([
        floor_f32(min.x),
        floor_f32(min.y),
        floor_f32(min.z),
        ceil_f32(max.x),
        ceil_f32(max.y),
        ceil_f32(max.z),
    ])
}

/// Palette indices encoded in face vertex colours.
fn mesh_palette_indices(vertices: &[Vertex3D]) -> impl Iterator<Item = u32> + '_ {
    vertices.iter().map(|v| u32::from_le_bytes(v.color))
}

/// Upper bound of [`Scene3DLayer::set_palette`] entries kept on the CPU; the GPU keeps as many as
/// its texture limits allow (`max_texture_dimension_2d * 1024` entries).
const MAX_PALETTE_LEN: usize = 1 << 24;

fn mesh_lazy_local_bounds(mesh: &Mesh3D) -> Bounds3 {
    if !mesh.local_bounds.is_empty()
        && mesh.local_bounds.min.is_finite()
        && mesh.local_bounds.max.is_finite()
    {
        return mesh.local_bounds;
    }
    let mut bounds = Bounds3::EMPTY;
    for v in &mesh.vertices {
        let p = Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        );
        if p.is_finite() {
            bounds.include(p);
        }
    }
    for v in &mesh.edges {
        let p = Vec3::new(
            f64::from(v.position[0]),
            f64::from(v.position[1]),
            f64::from(v.position[2]),
        );
        if p.is_finite() {
            bounds.include(p);
        }
    }
    bounds
}

struct ChunkExtras {
    /// Origin-relative world-axis box containing `local_bounds` after `rotation`.
    placed_bounds: Bounds3,
    rotation: Quat,
    /// `f32` quaternion for the GPU, `Some` only when `rotation` is not the identity.
    gpu_rotation: Option<[f32; 4]>,
    /// Sorted unique palette indices used by face vertices (filled at upload).
    palette_used: Box<[u32]>,
    /// Prototype backing this instance, if inserted via [`Scene3DLayer::insert_instance`].
    prototype: Option<PrototypeId>,
    /// Per-instance pick identity override or base ([`ChunkOptions::pick_id`]).
    instance_pick: Option<PickId>,
    /// True until the first `prepare` attaches the prototype's uploaded GPU pages.
    pending_prototype: bool,
}

/// Whether the depth prepass pays off in one viewport, and the view that answer is for.
struct AutoPrepass {
    viewport: ViewportId,
    geometry_revision: u64,
    view_proj: iletki_core::Mat4,
    camera: Vec3,
    active_px: [u32; 2],
    on: bool,
}

struct PrototypeEntry {
    /// [`overdraw::projected_areas`] of the mesh.
    face_areas: [f32; 3],
    generation: u64,
    removed: bool,
    local_bounds: Bounds3,
    closed_solid: bool,
    vertex_count: u32,
    edge_count: u32,
    has_vert_picks: bool,
    has_translucent: bool,
    face_bounds_trusted: bool,
    edge_bounds_trusted: bool,
    palette_used: Box<[u32]>,
    pending_mesh: Option<Arc<Mesh3D>>,
    triangle_bvh: Option<Arc<TriangleBvh>>,
    face_page: Option<Arc<GeometryPage>>,
    edge_page: Option<Arc<GeometryPage>>,
    stored_vert_count: usize,
    vert_picks: Option<Box<[[u32; 2]]>>,
    uploaded: bool,
}

struct ChunkEntry {
    generation: u64,
    origin: Vec3,
    /// Mesh-local bounds (unrotated), as authored in [`Mesh3D::local_bounds`].
    local_bounds: Bounds3,
    /// Cold rotation and palette metadata (`None` for unrotated chunks without palette indices).
    extras: Option<Box<ChunkExtras>>,
    /// Vertex colour bytes are palette indices (set by [`Scene3DLayer::insert_palette_indexed`]).
    palette_colors: bool,
    /// Section clip planes do not apply ([`ChunkOptions::clipped`]). Such chunks are drawn
    /// directly (never packed), never section-culled and never capped.
    clip_exempt: bool,
    visible: bool,
    pending_mesh: Option<Arc<Mesh3D>>,
    vertex_buf: Option<VertexRange>,
    vertex_count: u32,
    face_ranges: Option<Box<FaceRanges>>,
    edge_buf: Option<VertexRange>,
    edge_count: u32,
    pick_buf: Option<Box<wgpu::Buffer>>,
    /// The one pick id of a direct chunk whose per-vertex pick ids are all equal
    /// (then `pick_buf` is `None` and the pick pass reads the id from the object uniforms).
    uniform_pick: Option<[u32; 2]>,
    has_picks: bool,
    pick_bounds_trusted: bool,
    section_bounds_trusted: bool,
    small_packed: bool,
    has_translucent: bool,
    closed_solid: bool,
    ghost: bool,
    opacity: f32,
    material_id: MaterialId,
}

impl ChunkEntry {
    #[inline]
    fn placed_bounds(&self) -> Bounds3 {
        self.extras
            .as_deref()
            .map_or(self.local_bounds, |e| e.placed_bounds)
    }

    #[inline]
    fn rotation(&self) -> Quat {
        self.extras
            .as_deref()
            .map_or(Quat::IDENTITY, |e| e.rotation)
    }

    #[inline]
    fn gpu_rotation(&self) -> Option<[f32; 4]> {
        self.extras.as_deref().and_then(|e| e.gpu_rotation)
    }

    #[inline]
    fn palette_used(&self) -> &[u32] {
        self.extras.as_deref().map_or(&[], |e| &e.palette_used)
    }

    #[inline]
    fn prototype(&self) -> Option<PrototypeId> {
        self.extras.as_deref().and_then(|e| e.prototype)
    }

    #[inline]
    fn instance_pick(&self) -> Option<PickId> {
        self.extras.as_deref().and_then(|e| e.instance_pick)
    }

    #[inline]
    fn is_pending_prototype(&self) -> bool {
        self.extras.as_deref().is_some_and(|e| e.pending_prototype)
    }

    fn object_flags(&self) -> u32 {
        (if self.gpu_rotation().is_some() {
            OBJECT_FLAG_ROTATED
        } else {
            0
        }) | (if self.palette_colors {
            OBJECT_FLAG_PALETTE
        } else {
            0
        })
    }

    /// Direct/packed per-draw uniforms for this chunk at camera-relative `offset_rel`.
    fn object_uniforms(&self, offset_rel: [f32; 3]) -> ObjectUniforms {
        ObjectUniforms {
            offset_rel,
            scale: 1.0,
            rotation: self.gpu_rotation().unwrap_or([0.0, 0.0, 0.0, 1.0]),
            flags: self.object_flags(),
            _pad: match self.uniform_pick {
                Some([lo, hi]) => [lo, hi, 0],
                None => [0; 3],
            },
        }
    }

    fn gpu_extra(&self) -> ChunkGpuExtra {
        ChunkGpuExtra {
            rotation: self.gpu_rotation(),
            palette: self.palette_colors,
        }
    }

    fn transform(&self) -> RigidTransform3 {
        RigidTransform3 {
            rotation: self.rotation(),
            translation: self.origin,
        }
    }

    /// Origin-relative world-axis box of a chunk-local box (identity without rotation).
    fn place_local_bounds(&self, local: Bounds3) -> Bounds3 {
        if self.gpu_rotation().is_some() {
            self.transform().rotate_bounds(local)
        } else {
            local
        }
    }

    /// Expresses camera-relative `offset_rel` and `cam_forward` in the chunk's local frame for
    /// local-space cluster normal-cone tests.
    fn local_cone_frame(
        &self,
        offset_rel: [f32; 3],
        cam_forward: [f32; 3],
    ) -> ([f32; 3], [f32; 3]) {
        let Some(extras) = self.extras.as_deref() else {
            return (offset_rel, cam_forward);
        };
        if extras.gpu_rotation.is_none() {
            return (offset_rel, cam_forward);
        }
        let to_local = |v: [f32; 3]| {
            extras
                .rotation
                .conjugate()
                .rotate(Vec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
                .to_f32()
        };
        (to_local(offset_rel), to_local(cam_forward))
    }
}

fn gpu_quat(rotation: Quat) -> Option<[f32; 4]> {
    (rotation != Quat::IDENTITY).then_some([
        rotation.x as f32,
        rotation.y as f32,
        rotation.z as f32,
        rotation.w as f32,
    ])
}

/// Maximum number of alternate per-viewport pipeline bundles kept warm alongside the active set
/// (covers heterogeneous multi-viewport hosts mixing DPI scales, MSAA counts, or surface formats
/// without recompiling shaders or dropping view caches every frame).
const MAX_STASHED_PIPELINES: usize = 4;

struct StashedPipelines {
    id: u64,
    pipelines: ScenePipelines,
    section_caps: Option<SectionCapPipelines>,
    style: Option<StylePipelines>,
    style_unclipped: Option<StylePipelines>,
    oit: Option<OitPipelines>,
    sorted_alpha: Option<ScenePipelines>,
}

struct SceneEnvelope {
    bounds: SectionGroup,
    all_trusted: bool,
    all_small_packed: bool,
    has_packed: bool,
}

/// What a scan of all chunks found about single-colour streams, kept so still scenes skip it.
#[derive(Clone, Copy)]
struct UniformColorScan {
    geometry_revision: u64,
    /// Whether a single-colour chunk has its own material or is translucent.
    shaded_chunks: bool,
    /// Whether the expanded streams were kept at the last sync, and the bytes saved; `None` before
    /// the first sync.
    synced: Option<(bool, u64)>,
}

/// Camera-relative Reversed-Z 3D scene layer implementing [`ViewportLayer`].
///
/// Each chunk keeps its own `f64` world origin. Preparation computes
/// `(chunk.origin - camera_pos).to_f32()` for visible chunks and uploads their uniforms in
/// per-[`iletki_core::ViewportId`] pages so 3D geometry
/// stays jitter-free even hundreds of kilometres from `(0, 0, 0)` and can be shared safely across
/// simultaneous multi-viewport quad views in a single `CommandEncoder`.
pub struct Scene3DLayer {
    layer_id: u16,
    revision: LayerRevision,
    geometry_revision: u64,
    pipelines_generation: u64,
    active_pipelines_id: u64,
    pipelines: Option<ScenePipelines>,
    stashed_pipelines: Vec<StashedPipelines>,
    backface_culling: bool,
    materials: MaterialTable,
    visual_style: VisualStyle,
    diagnostic_view: DiagnosticView,
    transparency_mode: TransparencyMode,
    xray_opacity: f32,
    style_pipelines: Option<StylePipelines>,
    oit_pipelines: Option<OitPipelines>,
    sorted_alpha_pipelines: Option<ScenePipelines>,
    /// Depth-only and depth-`Equal` siblings of the active pipelines for a depth prepass.
    depth_prepass_pipelines: Option<DepthPrepassPipelines>,
    /// Pipelines of the phase-2 depth tie query, with the `active_pipelines_id` they mirror.
    tie_probe_pipelines: Option<(u64, ScenePipelines)>,
    /// Views whose tie query can run this frame.
    tie_probe_views: Vec<ViewportId>,
    /// Viewports whose last frame preparation supports a depth prepass.
    depth_prepass_views: Vec<ViewportId>,
    /// Per-viewport answers of [`Self::depth_prepass_pays_off`].
    auto_prepass: Vec<AutoPrepass>,
    /// [`overdraw::projected_areas`] of the first [`overdraw::MAX_CHUNKS`] chunk slots.
    face_areas: Vec<[f32; 3]>,
    overdraw: Overdraw,
    /// The geometry revision `overdraw` lists.
    overdraw_revision: Option<u64>,
    shared_oit_draws: StorageDraws,
    /// Large translucent chunks by slot, drawn in slot order with `shared_oit_direct` and before
    /// `shared_oit_draws`: the accumulation target rounds every addition, so another order
    /// changes the image.
    shared_oit_paged: Vec<(usize, StorageDraws)>,
    shared_oit_direct: Vec<usize>,
    shared_oit_rev: u64,
    shared_oit_mode: u8,
    translucent_scan_cache: (u64, bool, bool),
    /// `(geometry_revision, any chunk has faces without authored edges)`.
    edgeless_scan_cache: (u64, bool),
    section_caps: SectionCapConfig,
    section_cap_pipelines: Option<SectionCapPipelines>,
    /// Where cap fill colours come from ([`Self::set_section_cap_colors`]).
    section_cap_colors: SectionCapColors,
    /// Direct style pipelines without clip tests, for chunks sections never cut.
    style_pipelines_unclipped: Option<StylePipelines>,
    gtao: GtaoConfig,
    gtao_pipelines: Option<GtaoPipelines>,
    cap_bounds_cache: (Option<LayerRevision>, Option<Bounds3>, bool),
    gpu_cull_bounds_dirty: bool,
    chunks: Vec<Option<ChunkEntry>>,
    /// Compact per-slot generation (`0` = vacant) for cache-hot `chunk_id_at_slot` / `set_selected`.
    chunk_generations: Vec<u64>,
    /// Compact 32-byte per-slot visibility, repeated-page index, and anchor-relative bounds.
    chunk_select_meta: Vec<ChunkSelectMeta>,
    repeated_face_pages: Vec<Arc<GeometryPage>>,
    repeated_face_page_map: HashMap<usize, u32>,
    repeated_mask_scratch: Vec<(u32, u32)>,
    free_chunks: BinaryHeap<Reverse<usize>>,
    selected_slots: SelectionSet,
    selected_revision: u64,
    selected_bounds_revision: u64,
    shared_mask_rev: u64,
    shared_mask_bounds_rev: u64,
    shared_selected_envelope: Option<(Bounds3, Vec3)>,
    shared_storage_mask: StorageDraws,
    pending_meshes: usize,
    pending_upload_slots: Vec<usize>,
    prototypes: Vec<PrototypeEntry>,
    pending_prototype_instances: Vec<(usize, usize)>,
    hidden_chunks: usize,
    visible_pick_chunks: usize,
    visible_face_chunks: usize,
    open_solid_chunks: usize,
    closed_solid_chunks: usize,
    /// Live chunks inserted with [`ChunkOptions::clipped`] `false`.
    clip_exempt_chunks: usize,
    /// Where the layer draws relative to other layers ([`Self::set_draw_order`]).
    draw_order: DrawOrder,
    /// How edges are drawn ([`Self::set_edge_style`]).
    edge_style: EdgeStyle,
    /// Wide-edge pipelines and bind groups, made the first time edges draw wide.
    wide_edges: Option<WideEdges>,
    /// Geometry revision the wide-edge bind groups were made for.
    wide_edges_rev: Option<u64>,
    wide_edges_full_rescan: bool,
    wide_edges_new_chunks: Vec<usize>,
    /// Outlines at depth jumps ([`Self::set_silhouette`]).
    silhouette: Option<SilhouetteConfig>,
    silhouettes: Silhouettes,
    /// Cached top-down soft ground shadow ([`Self::set_ground_shadow`]).
    ground_shadow: Option<GroundShadowConfig>,
    ground_shadows: GroundShadows,
    /// Screen-space contact shadows marched toward the key light ([`Self::set_contact_shadows`]).
    contact_shadows: Option<ContactShadowConfig>,
    contact_shadow_pass: ContactShadows,
    /// Incremented on chunk transform or visibility mutations that do not bump `geometry_revision`.
    caster_transform_rev: u64,
    has_repeated_pages: bool,
    has_direct_faces: bool,
    /// Some direct chunk keeps a single pick id; sticky like `has_direct_faces`.
    has_uniform_picks: bool,
    /// Some direct chunk keeps a single colour; sticky like `has_direct_faces`.
    has_uniform_colors: bool,
    /// Compute pipeline that rebuilds the standard attribute stream of single-colour chunks.
    uniform_color_expander: Option<face_batch::UniformColorExpander>,
    /// What the last scan for single-colour chunks found; `None` after a chunk's material changed.
    uniform_color_scan: Option<UniformColorScan>,
    /// Expanded standard attribute streams for immutable single-chunk uniform-colour pages.
    paged_expanded_bufs: HashMap<usize, wgpu::Buffer>,
    has_direct_edges: bool,
    has_packed_faces: bool,
    has_packed_edges: bool,
    has_repeated_faces: bool,
    has_repeated_edges: bool,
    has_smooth_faces: bool,
    has_flat_faces: bool,
    has_translucent_faces: bool,
    section_groups: Vec<Option<SectionGroup>>,
    section_relations: Vec<(SectionRelation, bool, bool)>,
    pick_bvh: Option<CachedPickBvh>,
    pick_scratch: PickCandidateSet,
    scene_envelope: Option<SceneEnvelope>,
    transform_table: ChunkTransformTable,
    gpu_cull_pipelines: Option<GpuCullPipelines>,
    gpu_cull_scene: Option<GpuCullScene>,
    gpu_cull_built_key: (u64, bool, bool, bool),
    views: Vec<ViewObjects>,
    dedup_scratch: DedupScratch,
    page_builders: [PageBuilder; 4],
    cpu_bvh_enabled: bool,
    cpu_bvh: Option<SceneBvh>,
    lighting: SceneLighting,
    studio_ibl: Option<StudioIblConfig>,
    palette: ScenePalette,
    globals: Option<SceneGlobalsGpu>,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_batch_uniforms: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_batch_geometry: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_indexed_geometry: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_storage_transforms: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_gpu_culling: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_min_culled_page_elements: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_batch_picking: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_repeated_pages: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_section_culling: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_section_groups: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    profile_section_bridging: bool,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_chunks: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_flat_chunks: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_smooth_indexed_chunks: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_input_vertices: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_stored_vertices: usize,
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    uploaded_preprocess_us: usize,
}

/// `demand` without edges and selection masks, for passes that draw only the depth of faces.
fn faces_only(demand: crate::shading::PipelineDemand) -> crate::shading::PipelineDemand {
    crate::shading::PipelineDemand {
        has_selection: false,
        need_color_edges: false,
        need_direct_edges: false,
        need_packed_edges: false,
        need_storage_edges: false,
        need_repeated_edges: false,
        ..demand
    }
}

/// Depth prepass siblings of the active [`ScenePipelines`] ([`iletki_wgpu::DepthPrepass`]).
struct DepthPrepassPipelines {
    /// `active_pipelines_id` of the pipelines these siblings mirror.
    source_id: u64,
    depth_only: ScenePipelines,
    equal: ScenePipelines,
}

impl std::fmt::Debug for Scene3DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene3DLayer")
            .field("layer_id", &self.layer_id)
            .field("chunks", &self.chunks.len())
            .finish()
    }
}

impl Scene3DLayer {
    /// Creates an empty 3D scene layer with identifier `layer_id`.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            geometry_revision: 1,
            pipelines_generation: 0,
            active_pipelines_id: 0,
            pipelines: None,
            stashed_pipelines: Vec::new(),
            backface_culling: false,
            materials: MaterialTable::new(),
            visual_style: VisualStyle::default(),
            diagnostic_view: DiagnosticView::default(),
            transparency_mode: TransparencyMode::default(),
            xray_opacity: oit::DEFAULT_XRAY_OPACITY,
            style_pipelines: None,
            oit_pipelines: None,
            sorted_alpha_pipelines: None,
            depth_prepass_pipelines: None,
            tie_probe_pipelines: None,
            tie_probe_views: Vec::new(),
            depth_prepass_views: Vec::new(),
            auto_prepass: Vec::new(),
            face_areas: Vec::new(),
            overdraw: Overdraw::default(),
            overdraw_revision: None,
            shared_oit_draws: StorageDraws::default(),
            shared_oit_paged: Vec::new(),
            shared_oit_direct: Vec::new(),
            shared_oit_rev: 0,
            shared_oit_mode: 0,
            translucent_scan_cache: (0, false, false),
            edgeless_scan_cache: (0, true),
            section_caps: SectionCapConfig::default(),
            section_cap_pipelines: None,
            section_cap_colors: SectionCapColors::Uniform,
            style_pipelines_unclipped: None,
            gtao: GtaoConfig::default(),
            gtao_pipelines: None,
            cap_bounds_cache: (None, None, false),
            gpu_cull_bounds_dirty: false,
            chunks: Vec::new(),
            chunk_generations: Vec::new(),
            chunk_select_meta: Vec::new(),
            repeated_face_pages: Vec::new(),
            repeated_face_page_map: HashMap::new(),
            repeated_mask_scratch: Vec::new(),
            free_chunks: BinaryHeap::new(),
            selected_slots: SelectionSet::default(),
            selected_revision: 1,
            selected_bounds_revision: 1,
            shared_mask_rev: 0,
            shared_mask_bounds_rev: 0,
            shared_selected_envelope: None,
            shared_storage_mask: StorageDraws::default(),
            pending_meshes: 0,
            pending_upload_slots: Vec::new(),
            prototypes: Vec::new(),
            pending_prototype_instances: Vec::new(),
            hidden_chunks: 0,
            visible_pick_chunks: 0,
            visible_face_chunks: 0,
            open_solid_chunks: 0,
            closed_solid_chunks: 0,
            clip_exempt_chunks: 0,
            draw_order: DrawOrder::Normal,
            edge_style: EdgeStyle::default(),
            wide_edges: None,
            wide_edges_rev: None,
            wide_edges_full_rescan: true,
            wide_edges_new_chunks: Vec::new(),
            silhouette: None,
            silhouettes: Silhouettes::default(),
            ground_shadow: None,
            ground_shadows: GroundShadows::default(),
            contact_shadows: None,
            contact_shadow_pass: ContactShadows::default(),
            caster_transform_rev: 1,
            has_repeated_pages: false,
            has_direct_faces: false,
            has_uniform_picks: false,
            has_uniform_colors: false,
            uniform_color_expander: None,
            uniform_color_scan: None,
            paged_expanded_bufs: HashMap::new(),
            has_direct_edges: false,
            has_packed_faces: false,
            has_packed_edges: false,
            has_repeated_faces: false,
            has_repeated_edges: false,
            has_smooth_faces: false,
            has_flat_faces: false,
            has_translucent_faces: false,
            section_groups: Vec::new(),
            section_relations: Vec::new(),
            pick_bvh: None,
            pick_scratch: PickCandidateSet::default(),
            scene_envelope: None,
            transform_table: ChunkTransformTable::default(),
            gpu_cull_pipelines: None,
            gpu_cull_scene: None,
            gpu_cull_built_key: (0, false, false, false),
            views: Vec::new(),
            dedup_scratch: DedupScratch::default(),
            page_builders: [
                PageBuilder::default(),
                PageBuilder::default(),
                PageBuilder::default(),
                PageBuilder::default(),
            ],
            cpu_bvh_enabled: false,
            cpu_bvh: None,
            lighting: SceneLighting::DEFAULT,
            studio_ibl: None,
            palette: ScenePalette::default(),
            globals: None,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_batch_uniforms: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_batch_geometry: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_indexed_geometry: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_storage_transforms: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_gpu_culling: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_min_culled_page_elements: gpu_cull::MIN_CULLED_PAGE_ELEMENTS,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_batch_picking: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_repeated_pages: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_section_culling: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_section_groups: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            profile_section_bridging: true,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_chunks: 0,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_flat_chunks: 0,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_smooth_indexed_chunks: 0,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_input_vertices: 0,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_stored_vertices: 0,
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            uploaded_preprocess_us: 0,
        }
    }

    /// Sets uniform upload batching for A/B profiling. Visibility filtering still applies.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_batch_uniforms(&mut self, enabled: bool) {
        if self.profile_batch_uniforms != enabled {
            self.profile_batch_uniforms = enabled;
            self.views.clear();
            self.revision.mark_static();
        }
    }

    /// Controls shared geometry pages for A/B profiling. Set before uploading the scene.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_batch_geometry(&mut self, enabled: bool) {
        if self.profile_batch_geometry != enabled {
            self.profile_batch_geometry = enabled;
            self.revision.mark_static();
        }
    }

    /// Controls provoking-vertex flat indexing and smooth exact-record indexing for A/B profiling.
    /// Set before uploading the scene.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_indexed_geometry(&mut self, enabled: bool) {
        if self.profile_indexed_geometry != enabled {
            self.profile_indexed_geometry = enabled;
            self.revision.mark_static();
        }
    }

    /// Controls persistent storage-buffer transforms and retained draw lists for A/B profiling.
    /// Set before uploading the scene.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_storage_transforms(&mut self, enabled: bool) {
        if self.profile_storage_transforms != enabled {
            self.profile_storage_transforms = enabled;
            self.views.clear();
            self.revision.mark_static();
        }
    }

    /// Controls GPU-driven frustum, section and two-phase Hi-Z occlusion culling for A/B profiling.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_gpu_culling(&mut self, enabled: bool) {
        if self.profile_gpu_culling != enabled {
            self.profile_gpu_culling = enabled;
            self.views.clear();
            self.revision.mark_static();
        }
    }

    /// Sets how many vertices or indices the pages of large chunks need in total to go through GPU
    /// culling, for A/B profiling; `0` always culls them.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_min_culled_page_elements(&mut self, elements: usize) {
        if self.profile_min_culled_page_elements != elements {
            self.profile_min_culled_page_elements = elements;
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.views.clear();
            self.revision.mark_static();
        }
    }

    /// Switches the picking pass between grouped and per-chunk draws for A/B profiling.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_batch_picking(&mut self, enabled: bool) {
        self.profile_batch_picking = enabled;
    }

    /// Sets whether newly uploaded identical meshes can use instanced color draws.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_repeated_pages(&mut self, enabled: bool) {
        self.profile_repeated_pages = enabled;
    }

    /// Enables conservative CPU rejection in color and picking sections for A/B profiling.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_section_culling(&mut self, enabled: bool) {
        if self.profile_section_culling != enabled {
            self.profile_section_culling = enabled;
            self.revision.mark_static();
        }
    }

    /// Enables grouped section and frustum tests for A/B profiling.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_section_groups(&mut self, enabled: bool) {
        if self.profile_section_groups != enabled {
            self.profile_section_groups = enabled;
            self.revision.mark_static();
        }
    }

    /// Enables short clipped gaps between packed raster draws for A/B profiling.
    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
    pub fn set_profile_section_bridging(&mut self, enabled: bool) {
        if self.profile_section_bridging != enabled {
            self.profile_section_bridging = enabled;
            self.revision.mark_static();
        }
    }

    /// Inserts a 3D mesh chunk anchored at `mesh.origin` and returns its [`Chunk3DId`].
    pub fn insert(&mut self, mesh: Mesh3D) -> Chunk3DId {
        self.insert_with_options(mesh, ChunkOptions::new())
    }

    /// Inserts a mesh whose vertex colours are palette indices instead of RGBA bytes.
    ///
    /// Each face and edge vertex's `color` bytes hold a little-endian `u32` index into this
    /// layer's palette (see [`crate::vertex::palette_index_color`] and [`Self::set_palette`]).
    /// Recolouring is then a palette update: no vertex is converted or uploaded again. Indices
    /// at or past [`Self::palette_len`] draw opaque mid grey. Palette alpha below `255` makes a
    /// chunk translucent exactly as vertex alpha does, so it is routed to the translucent path.
    ///
    /// Picking, BVH queries, culling and sections do not depend on colours and behave as for
    /// [`Self::insert`].
    pub fn insert_palette_indexed(&mut self, mesh: Mesh3D) -> Chunk3DId {
        self.insert_with_options(mesh, ChunkOptions::new().palette_indexed(true))
    }

    /// Inserts a mesh with per-chunk [`ChunkOptions`] fixed for the chunk's lifetime.
    ///
    /// [`Self::insert`] and [`Self::insert_palette_indexed`] are this call with the default
    /// options and with [`ChunkOptions::palette_indexed`].
    pub fn insert_with_options(&mut self, mut mesh: Mesh3D, options: ChunkOptions) -> Chunk3DId {
        if let Some(inst_pick) = options.pick_id
            && !mesh.vertices.is_empty()
        {
            if mesh.pick_ids.len() == mesh.vertices.len() {
                for id in &mut mesh.pick_ids {
                    *id = compose_pick_id(inst_pick, PickId::from_rg32u(*id)).to_rg32u();
                }
            } else {
                mesh.pick_ids = vec![inst_pick.to_rg32u(); mesh.vertices.len()];
            }
        }
        let palette_colors = options.palette_indexed;
        let clip_exempt = !options.clipped;
        self.revision.mark_static();
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        self.scene_envelope = None;
        self.pending_meshes += 1;
        let generation = NEXT_CHUNK_ID.fetch_add(1, Ordering::Relaxed);
        let origin = mesh.origin;
        let local_bounds = mesh.local_bounds;
        let has_picks = !mesh.pick_ids.is_empty();
        let closed_solid = mesh.closed_solid;
        let pending_mesh = Arc::new(mesh);
        let lazy_bvh_mesh = if self.cpu_bvh_enabled {
            let bounds = mesh_lazy_local_bounds(&pending_mesh);
            (!bounds.is_empty()).then(|| (bounds, Arc::clone(&pending_mesh)))
        } else {
            None
        };
        let palette_used: Box<[u32]> = if palette_colors {
            let mut used: Vec<u32> = Vec::new();
            let mut prev: Option<u32> = None;
            for idx in mesh_palette_indices(&pending_mesh.vertices) {
                if prev != Some(idx) {
                    prev = Some(idx);
                    used.push(idx);
                }
            }
            used.sort_unstable();
            used.dedup();
            used.into_boxed_slice()
        } else {
            Box::default()
        };
        let has_translucent_palette = palette_colors && self.palette.any_translucent(&palette_used);
        let extras = (!palette_used.is_empty()).then(|| {
            Box::new(ChunkExtras {
                placed_bounds: local_bounds,
                rotation: Quat::IDENTITY,
                gpu_rotation: None,
                palette_used,
                prototype: None,
                instance_pick: None,
                pending_prototype: false,
            })
        });
        let entry = ChunkEntry {
            generation,
            origin,
            local_bounds,
            extras,
            palette_colors,
            clip_exempt,
            visible: true,
            pending_mesh: Some(pending_mesh),
            vertex_buf: None,
            vertex_count: 0,
            face_ranges: None,
            edge_buf: None,
            edge_count: 0,
            pick_buf: None,
            uniform_pick: None,
            has_picks,
            pick_bounds_trusted: false,
            section_bounds_trusted: false,
            small_packed: false,
            has_translucent: has_translucent_palette,
            closed_solid,
            ghost: false,
            opacity: 1.0,
            material_id: MaterialId::DEFAULT,
        };
        // Reuse the lowest vacant slot to preserve draw order, including equal-depth picks.
        let index = if let Some(Reverse(index)) = self.free_chunks.pop()
            && let Some(slot @ None) = self.chunks.get_mut(index)
        {
            *slot = Some(entry);
            index
        } else {
            let index = self.chunks.len();
            self.chunks.push(Some(entry));
            index
        };
        self.pending_upload_slots.push(index);
        if has_picks {
            self.visible_pick_chunks = self.visible_pick_chunks.saturating_add(1);
        }
        if !closed_solid {
            self.open_solid_chunks = self.open_solid_chunks.saturating_add(1);
        } else {
            self.closed_solid_chunks = self.closed_solid_chunks.saturating_add(1);
        }
        if clip_exempt {
            self.clip_exempt_chunks = self.clip_exempt_chunks.saturating_add(1);
        }
        self.transform_table.set_extra(
            index,
            ChunkGpuExtra {
                rotation: None,
                palette: palette_colors,
            },
        );
        self.transform_table.mark_chunk(
            index,
            origin,
            true,
            has_picks,
            false,
            1.0,
            MaterialId::DEFAULT,
        );
        if index >= self.chunk_generations.len() {
            self.chunk_generations.resize(index.saturating_add(1), 0);
            self.chunk_select_meta
                .resize(index.saturating_add(1), ChunkSelectMeta::EMPTY);
        }
        if let Some(gen_slot) = self.chunk_generations.get_mut(index) {
            *gen_slot = generation;
        }
        if let Some(meta) = self.chunk_select_meta.get_mut(index) {
            let (bounds_flag, bounds_rel) =
                match pack_select_bounds(origin, local_bounds, self.transform_table.anchor()) {
                    Some(bounds) => (SELECT_META_BOUNDS_F32, bounds),
                    None => (0, [0.0; 6]),
                };
            *meta = ChunkSelectMeta {
                repeated_face_page: u32::MAX,
                flags: SELECT_META_VISIBLE | bounds_flag,
                bounds_rel,
            };
        }
        if let Some((bounds, mesh_arc)) = lazy_bvh_mesh {
            let bvh = self.cpu_bvh.get_or_insert_with(SceneBvh::new);
            bvh.set_lazy_instance(index, origin, true, bounds, move || {
                triangle_bvh_from_mesh3d(&mesh_arc)
            });
            if clip_exempt {
                bvh.set_clipped(index, false);
            }
        }
        Chunk3DId { index, generation }
    }

    /// Registers a reusable [`Mesh3D`] prototype whose face and edge buffers are uploaded to GPU
    /// memory once and shared by every instance created via [`Self::insert_instance`].
    ///
    /// Returns a [`PrototypeId`] handle valid until removed with [`Self::remove_prototype`].
    /// Registering a prototype does not allocate GPU memory until at least one instance is
    /// inserted.
    pub fn register_prototype(&mut self, mesh: Mesh3D) -> PrototypeId {
        let generation = NEXT_PROTOTYPE_ID.fetch_add(1, Ordering::Relaxed);
        let local_bounds = mesh.local_bounds;
        let closed_solid = mesh.closed_solid;
        let vertex_count = u32::try_from(mesh.vertices.len()).unwrap_or(0);
        let edge_count = u32::try_from(mesh.edges.len()).unwrap_or(0);
        let has_vert_picks =
            !mesh.pick_ids.is_empty() && mesh.pick_ids.len() == mesh.vertices.len();
        let picks_slice = has_vert_picks.then_some(mesh.pick_ids.as_slice());
        let (face_bounds_trusted, has_translucent, _) = provoking::analyze_vertices_single_pass(
            local_bounds,
            &mesh.vertices,
            picks_slice,
            None,
            false,
        );
        let edge_bounds_trusted = bounds_cover_vertices(local_bounds, &mesh.edges);
        let mut used: Vec<u32> = Vec::new();
        let mut prev: Option<u32> = None;
        for idx in mesh_palette_indices(&mesh.vertices) {
            if prev != Some(idx) {
                prev = Some(idx);
                used.push(idx);
            }
        }
        used.sort_unstable();
        used.dedup();
        let index = self.prototypes.len();
        self.prototypes.push(PrototypeEntry {
            face_areas: overdraw::projected_areas(&mesh.vertices),
            generation,
            removed: false,
            local_bounds,
            closed_solid,
            vertex_count,
            edge_count,
            has_vert_picks,
            has_translucent,
            face_bounds_trusted,
            edge_bounds_trusted,
            palette_used: used.into_boxed_slice(),
            pending_mesh: Some(Arc::new(mesh)),
            triangle_bvh: None,
            face_page: None,
            edge_page: None,
            stored_vert_count: 0,
            vert_picks: None,
            uploaded: false,
        });
        PrototypeId { index, generation }
    }

    /// Inserts an instanced chunk referencing a previously registered [`PrototypeId`].
    ///
    /// All instances sharing a prototype draw from a single GPU copy of its face and edge
    /// buffers, participating in hardware instancing, unified GPU culling, wide and hidden
    /// edges, section clipping and caps, WBOIT, selection outlines, color-frame marquee preview,
    /// 64-bit GPU picking, and optional CPU-BVH raycasting.
    ///
    /// Returns `None` if `prototype` is stale or removed, or if `transform` is non-finite.
    pub fn insert_instance(
        &mut self,
        prototype: PrototypeId,
        transform: RigidTransform3,
        options: ChunkOptions,
    ) -> Option<Chunk3DId> {
        if !transform.is_finite() {
            return None;
        }
        let t = RigidTransform3::new(transform.rotation, transform.translation);
        let proto = self.prototypes.get_mut(prototype.index)?;
        if proto.generation != prototype.generation || proto.removed {
            return None;
        }
        let local_bounds = proto.local_bounds;
        let closed_solid = proto.closed_solid;
        let face_bounds_trusted = proto.face_bounds_trusted;
        let edge_bounds_trusted = proto.edge_bounds_trusted;
        let has_vert_picks = proto.has_vert_picks;
        let proto_translucent = proto.has_translucent;
        let face_areas = proto.face_areas;
        let palette_colors = options.palette_indexed;
        let clip_exempt = !options.clipped;
        let palette_used: Box<[u32]> = if palette_colors {
            proto.palette_used.clone()
        } else {
            Box::default()
        };
        let shared_tri_bvh = if self.cpu_bvh_enabled {
            if proto.triangle_bvh.is_none()
                && let Some(mesh) = proto.pending_mesh.as_ref()
            {
                let bounds = mesh_lazy_local_bounds(mesh);
                if !bounds.is_empty() {
                    proto.triangle_bvh = Some(Arc::new(triangle_bvh_from_mesh3d(mesh)));
                }
            }
            proto.triangle_bvh.clone()
        } else {
            None
        };
        let gpu_rot = gpu_quat(t.rotation);
        let placed_bounds = if gpu_rot.is_some() {
            t.rotate_bounds(local_bounds)
        } else {
            local_bounds
        };
        let has_picks = has_vert_picks || options.pick_id.is_some();
        let has_translucent = if palette_colors {
            self.palette.any_translucent(&palette_used)
        } else {
            proto_translucent
        };
        self.has_translucent_faces |= has_translucent;
        self.revision.mark_static();
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        self.scene_envelope = None;
        self.pick_bvh = None;
        self.pending_meshes += 1;
        let generation = NEXT_CHUNK_ID.fetch_add(1, Ordering::Relaxed);
        let entry = ChunkEntry {
            generation,
            origin: t.translation,
            local_bounds,
            extras: Some(Box::new(ChunkExtras {
                placed_bounds,
                rotation: t.rotation,
                gpu_rotation: gpu_rot,
                palette_used,
                prototype: Some(prototype),
                instance_pick: options.pick_id,
                pending_prototype: true,
            })),
            palette_colors,
            clip_exempt,
            visible: true,
            pending_mesh: None,
            vertex_buf: None,
            vertex_count: 0,
            face_ranges: None,
            edge_buf: None,
            edge_count: 0,
            pick_buf: None,
            uniform_pick: None,
            has_picks,
            pick_bounds_trusted: face_bounds_trusted,
            section_bounds_trusted: face_bounds_trusted && edge_bounds_trusted && !clip_exempt,
            small_packed: false,
            has_translucent,
            closed_solid,
            ghost: false,
            opacity: 1.0,
            material_id: MaterialId::DEFAULT,
        };
        let index = if let Some(Reverse(index)) = self.free_chunks.pop()
            && let Some(slot @ None) = self.chunks.get_mut(index)
        {
            *slot = Some(entry);
            index
        } else {
            let index = self.chunks.len();
            self.chunks.push(Some(entry));
            index
        };
        set_face_areas(&mut self.face_areas, index, face_areas);
        self.pending_prototype_instances
            .push((index, prototype.index));
        if has_picks {
            self.visible_pick_chunks = self.visible_pick_chunks.saturating_add(1);
        }
        if !closed_solid {
            self.open_solid_chunks = self.open_solid_chunks.saturating_add(1);
        } else {
            self.closed_solid_chunks = self.closed_solid_chunks.saturating_add(1);
        }
        if clip_exempt {
            self.clip_exempt_chunks = self.clip_exempt_chunks.saturating_add(1);
        }
        self.transform_table.set_extra(
            index,
            ChunkGpuExtra {
                rotation: gpu_rot,
                palette: palette_colors,
            },
        );
        self.transform_table.mark_chunk(
            index,
            t.translation,
            true,
            has_picks,
            false,
            1.0,
            MaterialId::DEFAULT,
        );
        if index >= self.chunk_generations.len() {
            self.chunk_generations.resize(index.saturating_add(1), 0);
            self.chunk_select_meta
                .resize(index.saturating_add(1), ChunkSelectMeta::EMPTY);
        }
        if let Some(gen_slot) = self.chunk_generations.get_mut(index) {
            *gen_slot = generation;
        }
        if let Some(meta) = self.chunk_select_meta.get_mut(index) {
            let (bounds_flag, bounds_rel) = match pack_select_bounds(
                t.translation,
                placed_bounds,
                self.transform_table.anchor(),
            ) {
                Some(bounds) => (SELECT_META_BOUNDS_F32, bounds),
                None => (0, [0.0; 6]),
            };
            *meta = ChunkSelectMeta {
                repeated_face_page: u32::MAX,
                flags: SELECT_META_VISIBLE | bounds_flag,
                bounds_rel,
            };
        }
        if let Some(tri_bvh) = shared_tri_bvh {
            let bvh = self.cpu_bvh.get_or_insert_with(SceneBvh::new);
            bvh.set_instance(index, t.translation, true, tri_bvh);
            if gpu_rot.is_some() {
                bvh.set_transform(index, t);
            }
            if clip_exempt {
                bvh.set_clipped(index, false);
            }
        }
        Some(Chunk3DId { index, generation })
    }

    /// Removes a previously registered [`PrototypeId`], preventing future instances from being
    /// spawned from it.
    ///
    /// Existing live instances keep rendering normally until removed via [`Self::remove`].
    /// Returns `true` if `id` was live and removed, or `false` if already removed or stale.
    pub fn remove_prototype(&mut self, id: PrototypeId) -> bool {
        let Some(proto) = self.prototypes.get_mut(id.index) else {
            return false;
        };
        if proto.generation != id.generation || proto.removed {
            return false;
        }
        proto.removed = true;
        if proto.uploaded {
            proto.pending_mesh = None;
            proto.triangle_bvh = None;
            proto.face_page = None;
            proto.edge_page = None;
            proto.vert_picks = None;
        }
        true
    }

    /// Returns the number of currently registered (not removed) prototypes.
    #[must_use]
    pub fn prototype_count(&self) -> usize {
        self.prototypes.iter().filter(|p| !p.removed).count()
    }

    /// Returns the live [`Chunk3DId`] stored at internal chunk slot `slot`, if any.
    ///
    /// Pair with [`iletki_wgpu::ViewportHost::take_color_frame_selection_preview`] to resolve
    /// compact 0-based slot indices from color-frame selection previews in O(1).
    #[must_use]
    pub fn chunk_id_at_slot(&self, slot: usize) -> Option<Chunk3DId> {
        let &generation = self.chunk_generations.get(slot)?;
        (generation != 0).then_some(Chunk3DId {
            index: slot,
            generation,
        })
    }

    /// Updates a chunk's world origin (for moving 3D objects without re-uploading vertices).
    ///
    /// Keeps the chunk's rotation (see [`Self::set_transform`]).
    pub fn set_origin(&mut self, id: Chunk3DId, origin: Vec3) {
        if origin.is_finite()
            && let Some(entry) = self.chunk_mut(id)
        {
            let rotation = entry.rotation();
            self.place_chunk(id, origin, rotation);
        }
    }

    /// Sets a chunk's rigid placement: its mesh-local vertices are rotated by
    /// `transform.rotation`, then translated to the `f64` world position `transform.translation`
    /// (which replaces [`Mesh3D::origin`]).
    ///
    /// No vertex is converted or uploaded: the GPU applies the rotation to positions and normals
    /// in the vertex stage, and translation stays camera-relative in `f64`. Frustum, section,
    /// cluster and GPU culling, section caps, outline bounds, GPU picking and the CPU BVH
    /// (raycasts and [`iletki_core::SpatialQuery`] snapping and selection) all use the new
    /// placement. Rotations are proper (no scale or mirror); non-finite transforms are ignored.
    pub fn set_transform(&mut self, id: Chunk3DId, transform: RigidTransform3) {
        if !transform.is_finite() || self.chunk_mut(id).is_none() {
            return;
        }
        let t = RigidTransform3::new(transform.rotation, transform.translation);
        self.place_chunk(id, t.translation, t.rotation);
    }

    /// Returns the rigid placement of a live chunk (identity rotation unless set with
    /// [`Self::set_transform`]).
    #[must_use]
    pub fn transform(&self, id: Chunk3DId) -> Option<RigidTransform3> {
        self.chunks
            .get(id.index)?
            .as_ref()
            .filter(|entry| entry.generation == id.generation)
            .map(ChunkEntry::transform)
    }

    fn place_chunk(&mut self, id: Chunk3DId, origin: Vec3, rotation: Quat) {
        if let Some(entry) = self.chunk_mut(id) {
            let old_origin = entry.origin;
            let old_placed = entry.placed_bounds();
            let rotation_changed = entry.rotation() != rotation;
            if rotation_changed {
                if rotation == Quat::IDENTITY
                    && entry.palette_used().is_empty()
                    && entry.prototype().is_none()
                    && entry.instance_pick().is_none()
                    && !entry.is_pending_prototype()
                {
                    entry.extras = None;
                } else {
                    let local_bounds = entry.local_bounds;
                    let gpu_rot = gpu_quat(rotation);
                    let placed = if gpu_rot.is_some() {
                        RigidTransform3 {
                            rotation,
                            translation: origin,
                        }
                        .rotate_bounds(local_bounds)
                    } else {
                        local_bounds
                    };
                    let extras = entry.extras.get_or_insert_with(|| {
                        Box::new(ChunkExtras {
                            placed_bounds: local_bounds,
                            rotation: Quat::IDENTITY,
                            gpu_rotation: None,
                            palette_used: Box::default(),
                            prototype: None,
                            instance_pick: None,
                            pending_prototype: false,
                        })
                    });
                    extras.rotation = rotation;
                    extras.gpu_rotation = gpu_rot;
                    extras.placed_bounds = placed;
                }
            }
            let extra = entry.gpu_extra();
            let transform = RigidTransform3 {
                rotation,
                translation: origin,
            };
            let visible = entry.visible;
            let has_picks = entry.has_picks;
            let ghost = entry.ghost;
            let opacity = entry.opacity;
            let material_id = entry.material_id;
            let local_bounds = entry.placed_bounds();
            let trusted = entry.section_bounds_trusted;
            entry.origin = origin;
            self.caster_transform_rev = self.caster_transform_rev.wrapping_add(1);
            if self.selected_slots.contains(id.index) {
                self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
            }
            self.transform_table.set_extra(id.index, extra);
            self.transform_table.mark_chunk(
                id.index,
                origin,
                visible,
                has_picks,
                ghost,
                opacity,
                material_id,
            );
            if let Some(meta) = self.chunk_select_meta.get_mut(id.index) {
                match pack_select_bounds(origin, local_bounds, self.transform_table.anchor()) {
                    Some(bounds) => {
                        meta.bounds_rel = bounds;
                        meta.flags |= SELECT_META_BOUNDS_F32;
                    }
                    None => {
                        meta.flags &= !SELECT_META_BOUNDS_F32;
                    }
                }
            }
            // Invalidate only this chunk's 32-chunk section group in O(1) so moving an outlier
            // away and back always tightens the group AABB instead of inflating monotonically.
            if let Some(group) = self.section_groups.get_mut(id.index / SECTION_GROUP_SIZE) {
                *group = None;
            }
            if trusted {
                let mut envelope_shrunk = false;
                if let Some(env) = self.scene_envelope.as_mut() {
                    if env.bounds.touches_boundary(old_origin, old_placed)
                        && env.bounds.contains_chunk(origin, local_bounds)
                    {
                        envelope_shrunk = true;
                    } else if !env.bounds.contains_chunk(origin, local_bounds) {
                        env.bounds.include(origin, local_bounds);
                    }
                }
                if envelope_shrunk {
                    self.scene_envelope = None;
                    self.gpu_cull_bounds_dirty = true;
                }
                if let Some(gpu_scene) = self.gpu_cull_scene.as_mut()
                    && !local_bounds.is_empty()
                {
                    let old_min = old_origin + old_placed.min;
                    let old_max = old_origin + old_placed.max;
                    let new_min = origin + local_bounds.min;
                    let new_max = origin + local_bounds.max;
                    let wb = gpu_scene.world_bounds;
                    let touched_edge = !wb.is_empty()
                        && (old_min.x <= wb.min.x
                            || old_min.y <= wb.min.y
                            || old_min.z <= wb.min.z
                            || old_max.x >= wb.max.x
                            || old_max.y >= wb.max.y
                            || old_max.z >= wb.max.z);
                    let strictly_inside = !wb.is_empty()
                        && new_min.x > wb.min.x
                        && new_min.y > wb.min.y
                        && new_min.z > wb.min.z
                        && new_max.x < wb.max.x
                        && new_max.y < wb.max.y
                        && new_max.z < wb.max.z;
                    if touched_edge && strictly_inside {
                        self.gpu_cull_bounds_dirty = true;
                    } else {
                        gpu_scene.include_world_bounds(new_min, new_max);
                    }
                }
            }
            if let Some(bvh) = self.cpu_bvh.as_mut() {
                bvh.set_transform(id.index, transform);
            }
            self.revision.mark_static();
        }
    }

    /// Replaces this layer's lighting. [`SceneLighting::default`] restores the fixed default
    /// lighting bit for bit. Invalid fields fall back to their defaults
    /// ([`SceneLighting::sanitized`]).
    ///
    /// Changing between two custom lightings uploads only a small per-viewport uniform without
    /// invalidating static scene visibility, outline bounds, or section caps. Changing between
    /// the default and a custom lighting switches this layer's colour pipelines once, because
    /// the default lighting is compiled as fixed shader code.
    pub fn set_lighting(&mut self, lighting: SceneLighting) {
        let lighting = lighting.sanitized();
        if self.lighting != lighting {
            self.lighting = lighting;
            self.revision.mark_shading();
        }
    }

    /// Returns this layer's lighting.
    #[must_use]
    pub fn lighting(&self) -> SceneLighting {
        self.lighting
    }

    /// Enables or disables opt-in procedural HDR studio IBL and display tone mapping.
    ///
    /// Pass `None` (or a config with `enabled: false`) to return to the zero-tax fixed CAD
    /// lighting path. Changing parameters while enabled updates only a small uniform buffer and
    /// preserves static visibility caches (`LayerRevision::mark_shading`).
    pub fn set_studio_ibl(&mut self, config: Option<StudioIblConfig>) {
        let clean = config.map(StudioIblConfig::sanitized).filter(|c| c.enabled);
        if self.studio_ibl != clean {
            self.studio_ibl = clean;
            self.revision.mark_shading();
        }
    }

    /// Returns the active opt-in procedural studio IBL configuration, if enabled.
    #[must_use]
    pub fn studio_ibl(&self) -> Option<StudioIblConfig> {
        self.studio_ibl
    }

    #[inline]
    fn uses_custom_lighting(&self) -> bool {
        self.lighting != SceneLighting::DEFAULT || self.studio_ibl.is_some_and(|c| c.enabled)
    }

    /// Replaces the palette used by chunks inserted with [`Self::insert_palette_indexed`].
    ///
    /// Colours are RGBA bytes with the same meaning as [`crate::Vertex3D::color`]. Only the
    /// palette texture is uploaded; chunks whose used entries change between opaque and
    /// translucent are re-routed without touching their vertices. At most `2^24` entries are
    /// kept, and the GPU holds as many as its texture limits allow.
    pub fn set_palette(&mut self, colors: &[[u8; 4]]) {
        self.palette.set_all(colors, MAX_PALETTE_LEN);
        self.refresh_palette_translucency(None);
    }

    /// Sets one existing palette entry. Returns `false` if `index` is out of range.
    pub fn set_palette_color(&mut self, index: u32, color: [u8; 4]) -> bool {
        let before = self.palette.revision();
        if !self.palette.set_one(index, color) {
            return false;
        }
        if self.palette.revision() != before {
            self.refresh_palette_translucency(Some(index));
        }
        true
    }

    /// Number of palette entries.
    #[must_use]
    pub fn palette_len(&self) -> usize {
        self.palette.len()
    }

    /// Returns palette entry `index`, if present.
    #[must_use]
    pub fn palette_color(&self, index: u32) -> Option<[u8; 4]> {
        self.palette.get(index)
    }

    fn refresh_palette_translucency(&mut self, changed: Option<u32>) {
        let mut rerouted = false;
        for chunk in self.chunks.iter_mut().flatten() {
            if !chunk.palette_colors
                || changed.is_some_and(|i| chunk.palette_used().binary_search(&i).is_err())
            {
                continue;
            }
            let translucent = self.palette.any_translucent(chunk.palette_used());
            if translucent != chunk.has_translucent {
                chunk.has_translucent = translucent;
                self.has_translucent_faces |= translucent;
                rerouted = true;
            }
        }
        if rerouted {
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.revision.mark_static();
        } else {
            self.revision.mark_shading();
        }
    }

    /// Toggles visibility of a chunk.
    pub fn set_visible(&mut self, id: Chunk3DId, visible: bool) {
        if let Some(entry) = self.chunk_mut(id) {
            let changed = entry.visible != visible;
            let origin = entry.origin;
            let has_picks = entry.has_picks;
            let ghost = entry.ghost;
            let opacity = entry.opacity;
            let material_id = entry.material_id;
            let is_direct = entry
                .vertex_buf
                .as_ref()
                .is_some_and(VertexRange::is_direct)
                || entry.edge_buf.as_ref().is_some_and(VertexRange::is_direct);
            let has_verts = entry.vertex_count != 0;
            entry.visible = visible;
            if changed {
                if visible {
                    self.hidden_chunks = self.hidden_chunks.saturating_sub(1);
                    if has_picks {
                        self.visible_pick_chunks = self.visible_pick_chunks.saturating_add(1);
                    }
                    if has_verts {
                        self.visible_face_chunks = self.visible_face_chunks.saturating_add(1);
                    }
                } else {
                    self.hidden_chunks = self.hidden_chunks.saturating_add(1);
                    if has_picks {
                        self.visible_pick_chunks = self.visible_pick_chunks.saturating_sub(1);
                    }
                    if has_verts {
                        self.visible_face_chunks = self.visible_face_chunks.saturating_sub(1);
                    }
                }
                if let Some(meta) = self.chunk_select_meta.get_mut(id.index) {
                    if visible {
                        meta.flags |= SELECT_META_VISIBLE;
                    } else {
                        meta.flags &= !SELECT_META_VISIBLE;
                    }
                }
                if self.selected_slots.contains(id.index) {
                    self.selected_revision = self.selected_revision.wrapping_add(1);
                    self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
                }
                self.transform_table.mark_chunk(
                    id.index,
                    origin,
                    visible,
                    has_picks,
                    ghost,
                    opacity,
                    material_id,
                );
                if is_direct {
                    self.geometry_revision = self.geometry_revision.wrapping_add(1);
                }
                self.caster_transform_rev = self.caster_transform_rev.wrapping_add(1);
                if let Some(bvh) = self.cpu_bvh.as_mut() {
                    bvh.set_visible(id.index, visible);
                }
            }
            self.revision.mark_static();
        }
    }

    /// Toggles Jump-Flood selection outline highlighting for a chunk.
    ///
    /// When any visible chunk is selected, this layer automatically participates in
    /// [`DrawPhase::OutlineMask`] so [`iletki_wgpu::ViewportHost`] renders a crisp screen-space
    /// Jump-Flood silhouette outline around it.
    pub fn set_selected(&mut self, id: Chunk3DId, selected: bool) {
        if id.generation != 0
            && self
                .chunk_generations
                .get(id.index)
                .is_some_and(|&g| g == id.generation)
        {
            let changed = if selected {
                self.selected_slots.insert(id.index)
            } else {
                self.selected_slots.remove(id.index)
            };
            if changed {
                self.selected_revision = self.selected_revision.wrapping_add(1);
                self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
            }
            self.revision.mark_dynamic();
        }
    }

    /// Returns whether `id` is currently marked as selected.
    #[must_use]
    pub fn is_selected(&self, id: Chunk3DId) -> bool {
        id.generation != 0
            && self
                .chunk_generations
                .get(id.index)
                .is_some_and(|&g| g == id.generation)
            && self.selected_slots.contains(id.index)
    }

    /// Clears selection on all chunks.
    pub fn clear_selection(&mut self) {
        self.revision.mark_dynamic();
        if !self.selected_slots.is_empty() {
            self.selected_revision = self.selected_revision.wrapping_add(1);
            self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
            self.selected_slots.clear();
        }
    }

    /// Removes a chunk and releases its GPU resources. Other chunks can retain a shared page.
    pub fn remove(&mut self, id: Chunk3DId) {
        if let Some(slot) = self.chunks.get_mut(id.index)
            && slot
                .as_ref()
                .is_some_and(|entry| entry.generation == id.generation)
        {
            if let Some(removed) = slot.take() {
                if removed.pending_mesh.is_some() || removed.is_pending_prototype() {
                    self.pending_meshes = self.pending_meshes.saturating_sub(1);
                }
                if !removed.visible {
                    self.hidden_chunks = self.hidden_chunks.saturating_sub(1);
                } else {
                    if removed.has_picks {
                        self.visible_pick_chunks = self.visible_pick_chunks.saturating_sub(1);
                    }
                    if removed.vertex_count != 0 {
                        self.visible_face_chunks = self.visible_face_chunks.saturating_sub(1);
                    }
                }
                if !removed.closed_solid {
                    self.open_solid_chunks = self.open_solid_chunks.saturating_sub(1);
                } else {
                    self.closed_solid_chunks = self.closed_solid_chunks.saturating_sub(1);
                }
                if removed.clip_exempt {
                    self.clip_exempt_chunks = self.clip_exempt_chunks.saturating_sub(1);
                }
                if let Some(VertexRange::Paged(paged)) = &removed.vertex_buf {
                    for page in &paged.pages {
                        self.paged_expanded_bufs
                            .remove(&(Arc::as_ptr(page) as usize));
                    }
                }
            }
            if let Some(gen_slot) = self.chunk_generations.get_mut(id.index) {
                *gen_slot = 0;
            }
            if let Some(meta) = self.chunk_select_meta.get_mut(id.index) {
                *meta = ChunkSelectMeta::EMPTY;
            }
            self.transform_table.clear_chunk(id.index);
            if let Some(bvh) = self.cpu_bvh.as_mut() {
                bvh.remove_instance(id.index);
            }
            self.selected_slots.remove(id.index);
            self.free_chunks.push(Reverse(id.index));
            if let Some(group) = self.section_groups.get_mut(id.index / SECTION_GROUP_SIZE) {
                *group = None;
            }
            self.scene_envelope = None;
            self.pick_bvh = None;
            self.wide_edges_full_rescan = true;
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.selected_revision = self.selected_revision.wrapping_add(1);
            self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
            self.shared_storage_mask.clear();
            self.shared_mask_rev = 0;
            self.shared_mask_bounds_rev = 0;
            self.shared_selected_envelope = None;
            self.shared_oit_draws.clear();
            self.shared_oit_paged.clear();
            self.shared_oit_direct.clear();
            self.shared_oit_rev = 0;
            for view in &mut self.views {
                view.faces.clear();
                view.edges.clear();
                view.mask.clear();
                view.storage_faces.clear();
                view.storage_edges.clear();
                view.gpu_cull_active = false;
                view.retained_full_scene = false;
                view.opaque_bundle = None;
                if let Some(caps) = view.section_caps.as_mut() {
                    caps.clear_active();
                }
                if let Some(oit) = view.oit.as_mut() {
                    oit.active = false;
                    oit.clear_draws();
                }
                if let Some(sa) = view.sorted_alpha.as_mut() {
                    sa.clear();
                }
            }
            self.revision.mark_static();
        }
    }

    fn chunk_mut(&mut self, id: Chunk3DId) -> Option<&mut ChunkEntry> {
        self.chunks
            .get_mut(id.index)?
            .as_mut()
            .filter(|entry| entry.generation == id.generation)
    }

    /// Enables or disables opt-in normal-cone cluster backface culling for chunks marked with
    /// [`Mesh3D::closed_solid`] (`false` by default for two-sided CAD rendering).
    ///
    /// Automatically suspends whenever any section clip plane is active on the viewport camera so
    /// cut solid interiors are never culled.
    pub fn set_backface_culling(&mut self, enabled: bool) {
        if self.backface_culling != enabled {
            self.backface_culling = enabled;
            self.revision.mark_static();
        }
    }

    /// Returns whether opt-in normal-cone cluster backface culling is enabled.
    #[must_use]
    pub const fn backface_culling(&self) -> bool {
        self.backface_culling
    }

    /// Marks or unmarks a live chunk as a watertight outward-wound (CCW) closed solid eligible for
    /// opt-in normal-cone cluster backface culling when [`Self::set_backface_culling`] is enabled.
    pub fn set_chunk_closed_solid(&mut self, id: Chunk3DId, closed: bool) {
        if let Some(entry) = self.chunk_mut(id)
            && entry.closed_solid != closed
        {
            entry.closed_solid = closed;
            if closed {
                self.open_solid_chunks = self.open_solid_chunks.saturating_sub(1);
                self.closed_solid_chunks = self.closed_solid_chunks.saturating_add(1);
            } else {
                self.open_solid_chunks = self.open_solid_chunks.saturating_add(1);
                self.closed_solid_chunks = self.closed_solid_chunks.saturating_sub(1);
            }
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.revision.mark_static();
        }
    }

    /// Returns whether `id` is live and marked as a watertight closed solid.
    #[must_use]
    pub fn is_chunk_closed_solid(&self, id: Chunk3DId) -> bool {
        self.chunks
            .get(id.index)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == id.generation)
            .is_some_and(|entry| entry.closed_solid)
    }

    /// Enables or disables the opt-in `f64` CPU-BVH used for analytical raycasting, precision CAD
    /// snapping, and hierarchical topological selection.
    ///
    /// Disabled by default (`0 B` heap memory and `0 ns` overhead on chunk mutations).
    ///
    /// - Enabling registers all not-yet-uploaded pending meshes lazily using their known local
    ///   bounds (O(chunks), typically `< 5 ms` even for tens of thousands of parts) and registers
    ///   future [`Self::insert`] calls lazily as well. Each chunk's triangle/edge BLAS is built on
    ///   demand on the first query touching its world AABB, or incrementally via
    ///   [`SceneBvh::warmup_blas_budget`] / [`SceneBvh::build_all_blas`]. Call this **before**
    ///   rendering uploads and frees CPU `Mesh3D` buffers, or attach retained [`TriangleBvh`]
    ///   instances explicitly via [`Self::set_chunk_bvh`].
    /// - Disabling immediately drops all CPU-BVH memory.
    pub fn set_cpu_bvh_enabled(&mut self, enabled: bool) {
        if self.cpu_bvh_enabled == enabled {
            return;
        }
        self.cpu_bvh_enabled = enabled;
        if !enabled {
            self.cpu_bvh = None;
            return;
        }
        let mut bvh = SceneBvh::new();
        for (slot, entry) in self.chunks.iter().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            if let Some(mesh) = entry.pending_mesh.as_ref() {
                let bounds = mesh_lazy_local_bounds(mesh);
                if bounds.is_empty() {
                    continue;
                }
                let mesh_arc = Arc::clone(mesh);
                bvh.set_lazy_instance(slot, entry.origin, entry.visible, bounds, move || {
                    triangle_bvh_from_mesh3d(&mesh_arc)
                });
                if entry.gpu_rotation().is_some() {
                    bvh.set_transform(slot, entry.transform());
                }
                if entry.clip_exempt {
                    bvh.set_clipped(slot, false);
                }
            } else if let Some(proto_id) = entry.prototype()
                && let Some(proto) = self.prototypes.get_mut(proto_id.index)
                && proto.generation == proto_id.generation
            {
                if proto.triangle_bvh.is_none()
                    && let Some(mesh) = proto.pending_mesh.as_ref()
                {
                    let bounds = mesh_lazy_local_bounds(mesh);
                    if !bounds.is_empty() {
                        proto.triangle_bvh = Some(Arc::new(triangle_bvh_from_mesh3d(mesh)));
                    }
                }
                if let Some(tri_bvh) = proto.triangle_bvh.as_ref() {
                    bvh.set_instance(slot, entry.origin, entry.visible, Arc::clone(tri_bvh));
                    if entry.gpu_rotation().is_some() {
                        bvh.set_transform(slot, entry.transform());
                    }
                    if entry.clip_exempt {
                        bvh.set_clipped(slot, false);
                    }
                }
            }
        }
        self.cpu_bvh = Some(bvh);
    }

    /// Returns whether the opt-in `f64` CPU-BVH is currently enabled.
    #[must_use]
    pub fn cpu_bvh_enabled(&self) -> bool {
        self.cpu_bvh_enabled
    }

    /// Returns a read-only reference to the internal [`SceneBvh`] when enabled.
    #[must_use]
    pub fn cpu_bvh(&self) -> Option<&SceneBvh> {
        self.cpu_bvh.as_ref()
    }

    /// Returns a mutable reference to the internal [`SceneBvh`] when enabled, allowing
    /// scene-agnostic plugins (such as `iletki-kit` CAD snapping and topological selection) to
    /// query triangles and feature edges directly.
    #[must_use]
    pub fn cpu_bvh_mut(&mut self) -> Option<&mut SceneBvh> {
        self.cpu_bvh.as_mut()
    }

    /// Computes the conservative `f64` world-space bounding box covering all currently visible
    /// chunks (`Bounds3::EMPTY` if no visible chunks exist).
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        let mut bounds = Bounds3::EMPTY;
        for entry in self.chunks.iter().flatten() {
            let placed = entry.placed_bounds();
            if entry.visible && entry.origin.is_finite() && !placed.is_empty() {
                bounds.include(entry.origin + placed.min);
                bounds.include(entry.origin + placed.max);
            }
        }
        bounds
    }

    /// Attaches or replaces a shared [`TriangleBvh`] BLAS for a live chunk `id`.
    ///
    /// Enables the CPU-BVH automatically if it was disabled and allows repeated CAD parts to share
    /// a single immutable `Arc<TriangleBvh>` across many chunk placements. Returns `false` if `id`
    /// is stale or removed.
    pub fn set_chunk_bvh(&mut self, id: Chunk3DId, blas: Arc<TriangleBvh>) -> bool {
        let Some((transform, visible, clip_exempt)) = self
            .chunks
            .get(id.index)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == id.generation)
            .map(|entry| (entry.transform(), entry.visible, entry.clip_exempt))
        else {
            return false;
        };
        self.cpu_bvh_enabled = true;
        let bvh = self.cpu_bvh.get_or_insert_with(SceneBvh::new);
        bvh.set_instance(id.index, transform.translation, visible, blas);
        if transform.has_rotation() {
            bvh.set_transform(id.index, transform);
        }
        if clip_exempt {
            bvh.set_clipped(id.index, false);
        }
        true
    }

    /// Performs an analytical `f64` raycast against the opt-in CPU-BVH, respecting `clip_planes`.
    ///
    /// Returns `None` if the CPU-BVH is disabled or no unclipped triangle is intersected within
    /// `[0, max_t]`.
    #[must_use]
    pub fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<SceneRayHit> {
        let mut hit = self.cpu_bvh.as_mut()?.raycast(ray, clip_planes, max_t)?;
        let slot = hit.instance_id as usize;
        let chunk_id = self.chunk_id_at_slot(slot)?;
        if let Some(Some(entry)) = self.chunks.get(slot)
            && let Some(inst_pick) = entry.instance_pick()
        {
            hit.pick_id = compose_pick_id(inst_pick, hit.pick_id);
        }
        Some(SceneRayHit { chunk_id, hit })
    }

    /// Returns every unclipped analytical `f64` intersection along `ray` within `[0, max_t]`,
    /// sorted front-to-back.
    #[must_use]
    pub fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<SceneRayHit> {
        let Some(bvh) = self.cpu_bvh.as_mut() else {
            return Vec::new();
        };
        let hits = bvh.raycast_all(ray, clip_planes, max_t);
        hits.into_iter()
            .filter_map(|mut hit| {
                let slot = hit.instance_id as usize;
                let chunk_id = self.chunk_id_at_slot(slot)?;
                if let Some(Some(entry)) = self.chunks.get(slot)
                    && let Some(inst_pick) = entry.instance_pick()
                {
                    hit.pick_id = compose_pick_id(inst_pick, hit.pick_id);
                }
                Some(SceneRayHit { chunk_id, hit })
            })
            .collect()
    }

    /// Casts an analytical `f64` ray through screen pixel `screen_pos` using `camera` (honoring
    /// `camera.clip_planes()`).
    #[must_use]
    pub fn raycast_screen(
        &mut self,
        camera: &Camera,
        screen_pos: Vec2,
        viewport_size: Vec2,
    ) -> Option<SceneRayHit> {
        let ray = camera.screen_ray(screen_pos, viewport_size)?;
        self.raycast(ray, camera.clip_planes(), f64::MAX)
    }

    /// Inserts a persistent [`Material3D`] into the scene's GPU material table and returns its
    /// [`MaterialId`].
    ///
    /// Material parameters live in a persistent GPU storage buffer (with a uniform mirror on
    /// direct/OpenGL paths) and are referenced by chunks via [`Self::set_chunk_material`] with
    /// zero extra vertex bytes.
    pub fn insert_material(&mut self, material: Material3D) -> MaterialId {
        let id = self.materials.insert(material);
        self.revision.mark_static();
        id
    }

    /// Updates an existing non-default material in place without rebuilding scene geometry.
    ///
    /// Returns `false` if `id` is [`MaterialId::DEFAULT`] or no longer exists.
    pub fn update_material(&mut self, id: MaterialId, material: Material3D) -> bool {
        let Some(translucency_changed) = self.materials.update(id, material) else {
            return false;
        };
        if translucency_changed {
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.revision.mark_static();
        } else {
            self.revision.mark_shading();
        }
        true
    }

    /// Returns the [`Material3D`] descriptor stored at `id`, if valid.
    #[must_use]
    pub fn material(&self, id: MaterialId) -> Option<Material3D> {
        self.materials.get(id)
    }

    /// Removes a non-default material and resets any chunks referencing it back to
    /// [`MaterialId::DEFAULT`].
    pub fn remove_material(&mut self, id: MaterialId) -> bool {
        let Some(was_translucent) = self.materials.remove(id) else {
            return false;
        };
        let mut any_reset = false;
        for (index, entry) in self.chunks.iter_mut().enumerate() {
            if let Some(chunk) = entry.as_mut()
                && chunk.material_id == id
            {
                chunk.material_id = MaterialId::DEFAULT;
                self.transform_table.mark_chunk(
                    index,
                    chunk.origin,
                    chunk.visible,
                    chunk.has_picks,
                    chunk.ghost,
                    chunk.opacity,
                    MaterialId::DEFAULT,
                );
                any_reset = true;
            }
        }
        if any_reset {
            self.uniform_color_scan = None;
        }
        if any_reset && was_translucent {
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
        }
        self.revision.mark_static();
        true
    }

    /// Assigns a [`MaterialId`] from this scene to chunk `id` in O(1) without touching vertex
    /// buffers. Invalid chunk or material handles are ignored.
    pub fn set_chunk_material(&mut self, id: Chunk3DId, material: MaterialId) {
        if !self.materials.contains(material) {
            return;
        }
        let next_translucent = self.materials.is_translucent(material);
        let prev_translucent = self
            .chunks
            .get(id.index)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == id.generation)
            .map(|entry| {
                (
                    entry.material_id,
                    entry.has_translucent || self.materials.is_translucent(entry.material_id),
                    entry.has_translucent || next_translucent,
                )
            });
        let Some((prev_mat, was_translucent, now_translucent)) = prev_translucent else {
            return;
        };
        if prev_mat == material {
            return;
        }
        if let Some(entry) = self.chunk_mut(id) {
            entry.material_id = material;
            let origin = entry.origin;
            let visible = entry.visible;
            let has_picks = entry.has_picks;
            let ghost = entry.ghost;
            let opacity = entry.opacity;
            self.transform_table.mark_chunk(
                id.index, origin, visible, has_picks, ghost, opacity, material,
            );
            self.uniform_color_scan = None;
            if was_translucent != now_translucent {
                self.geometry_revision = self.geometry_revision.wrapping_add(1);
            }
            self.revision.mark_static();
        }
    }

    /// Returns whether section clip planes cut chunk `id` ([`ChunkOptions::clipped`]), if `id` is
    /// live.
    #[must_use]
    pub fn chunk_clipped(&self, id: Chunk3DId) -> Option<bool> {
        self.chunks
            .get(id.index)?
            .as_ref()
            .filter(|entry| entry.generation == id.generation)
            .map(|entry| !entry.clip_exempt)
    }

    /// Sets where this layer draws relative to other layers' depth ([`DrawOrder`]).
    ///
    /// - [`DrawOrder::Under`]: drawn first without writing depth, so other layers always cover
    ///   it (a ground grid). Its own geometry draws in insertion order, not by depth.
    /// - [`DrawOrder::Over`]: drawn after the scene and its post-processing (ambient occlusion,
    ///   outlines), over every other layer and depth-tested only against itself. Translucent
    ///   chunks blend directly instead of through order-independent transparency, and section
    ///   caps and ambient occlusion do not apply to it.
    ///
    /// Changing the order rebuilds this layer's pipelines once; geometry is not uploaded again.
    pub fn set_draw_order(&mut self, order: DrawOrder) {
        if self.draw_order != order {
            self.draw_order = order;
            self.revision.mark_static();
        }
    }

    /// Returns the layer's [`DrawOrder`].
    #[must_use]
    pub fn draw_order(&self) -> DrawOrder {
        self.draw_order
    }

    /// Sets how mesh edges are drawn ([`EdgeStyle`]): their width in logical pixels and whether
    /// wide edges are antialiased. Edges are not uploaded again; the first wide style builds the
    /// wide-edge pipelines once, and 1 px edges draw exactly as before.
    pub fn set_edge_style(&mut self, style: EdgeStyle) {
        if self.edge_style != style {
            self.edge_style = style;
            self.revision.mark_static();
        }
    }

    /// Returns the layer's [`EdgeStyle`].
    #[must_use]
    pub fn edge_style(&self) -> EdgeStyle {
        self.edge_style
    }

    /// Draws outlines where the scene's depth jumps ([`SilhouetteConfig`]), or none with
    /// `None` (the default). The pass is built on first use; changing the colour or width only
    /// updates a uniform. Automatically degrades to a no-op on backends without sampleable depth
    /// (such as OpenGL and WebGL2).
    pub fn set_silhouette(&mut self, silhouette: Option<SilhouetteConfig>) {
        if self.silhouette != silhouette {
            self.silhouette = silhouette;
            self.revision.mark_shading();
        }
    }

    /// Returns the layer's [`SilhouetteConfig`], if any.
    #[must_use]
    pub fn silhouette(&self) -> Option<SilhouetteConfig> {
        self.silhouette
    }

    /// Projects a cached, camera-independent soft shadow of visible opaque chunks onto a world
    /// plane ([`GroundShadowConfig`]), or disables it with `None` (the default).
    ///
    /// When `None`, zero textures, pipelines or render passes are allocated. Reuses the cached
    /// blurred mask across camera orbits and refreshes automatically when casters change.
    pub fn set_ground_shadow(&mut self, ground_shadow: Option<GroundShadowConfig>) {
        let clean = ground_shadow.map(GroundShadowConfig::sanitized);
        if self.ground_shadow != clean {
            self.ground_shadow = clean;
            if clean.is_none() {
                self.ground_shadows.clear();
            }
            self.revision.mark_static();
        }
    }

    /// Returns the layer's [`GroundShadowConfig`], if any.
    #[must_use]
    pub fn ground_shadow(&self) -> Option<GroundShadowConfig> {
        self.ground_shadow
    }

    /// Configures screen-space contact shadows marched toward [`SceneLighting::key_direction`]
    /// ([`ContactShadowConfig`]), or disables them with `None` (the default).
    ///
    /// Runs in `PostSceneResolved` after GTAO with multiplicative blending. Automatically degrades
    /// to a no-op on backends without sampleable depth (such as OpenGL and WebGL2) and while
    /// diagnostic, wireframe or X-Ray views are active.
    pub fn set_contact_shadows(&mut self, contact_shadows: Option<ContactShadowConfig>) {
        let clean = contact_shadows.map(ContactShadowConfig::sanitized);
        if self.contact_shadows != clean {
            self.contact_shadows = clean;
            if clean.is_none() {
                self.contact_shadow_pass.clear();
            }
            self.revision.mark_shading();
        }
    }

    /// Returns the layer's [`ContactShadowConfig`], if any.
    #[must_use]
    pub fn contact_shadows(&self) -> Option<ContactShadowConfig> {
        self.contact_shadows
    }

    #[inline]
    fn ground_shadow_active(&self) -> bool {
        self.ground_shadow.is_some()
            && self.draw_order == DrawOrder::Normal
            && !self.gtao_suppressed()
    }

    /// Returns the [`MaterialId`] assigned to chunk `id`, if `id` is live.
    #[must_use]
    pub fn chunk_material(&self, id: Chunk3DId) -> Option<MaterialId> {
        self.chunks
            .get(id.index)?
            .as_ref()
            .filter(|entry| entry.generation == id.generation)
            .map(|entry| entry.material_id)
    }

    /// Toggles per-chunk CAD ghost translucency in O(1) without touching vertex buffers.
    ///
    /// Ghosted chunks render automatically through MSAA-compatible Weighted Blended OIT with
    /// subdued cool contrast and Fresnel silhouette emphasis.
    pub fn set_chunk_ghost(&mut self, id: Chunk3DId, ghosted: bool) {
        if let Some(entry) = self.chunk_mut(id) {
            if entry.ghost == ghosted {
                return;
            }
            entry.ghost = ghosted;
            let origin = entry.origin;
            let visible = entry.visible;
            let has_picks = entry.has_picks;
            let opacity = entry.opacity;
            let material_id = entry.material_id;
            self.transform_table.mark_chunk(
                id.index,
                origin,
                visible,
                has_picks,
                ghosted,
                opacity,
                material_id,
            );
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.revision.mark_static();
        }
    }

    /// Returns whether chunk `id` currently has per-chunk ghost translucency enabled.
    #[must_use]
    pub fn is_chunk_ghost(&self, id: Chunk3DId) -> bool {
        self.chunks
            .get(id.index)
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == id.generation)
            .is_some_and(|entry| entry.ghost)
    }

    /// Sets per-chunk opacity in `[0.0, 1.0]` in O(1) without touching vertex buffers.
    ///
    /// Non-finite inputs default to `1.0`. Setting opacity below `1.0` routes the chunk through
    /// MSAA-compatible Weighted Blended OIT; restoring `1.0` returns it to the opaque path.
    pub fn set_chunk_opacity(&mut self, id: Chunk3DId, opacity: f32) {
        let clean = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        if let Some(entry) = self.chunk_mut(id) {
            if (entry.opacity - clean).abs() <= 1e-6 {
                return;
            }
            let was_tr = entry.opacity < 0.999;
            let now_tr = clean < 0.999;
            entry.opacity = clean;
            let origin = entry.origin;
            let visible = entry.visible;
            let has_picks = entry.has_picks;
            let ghost = entry.ghost;
            let material_id = entry.material_id;
            self.transform_table.mark_chunk(
                id.index,
                origin,
                visible,
                has_picks,
                ghost,
                clean,
                material_id,
            );
            if was_tr != now_tr {
                self.geometry_revision = self.geometry_revision.wrapping_add(1);
            }
            self.revision.mark_static();
        }
    }

    /// Returns the per-chunk opacity of `id` in `[0.0, 1.0]`, if `id` is live.
    #[must_use]
    pub fn chunk_opacity(&self, id: Chunk3DId) -> Option<f32> {
        self.chunks
            .get(id.index)?
            .as_ref()
            .filter(|entry| entry.generation == id.generation)
            .map(|entry| entry.opacity)
    }

    /// Sets the active CAD/BIM [`VisualStyle`] (`ShadedWithEdges` by default).
    pub fn set_visual_style(&mut self, style: VisualStyle) {
        if self.visual_style == style {
            return;
        }
        self.visual_style = style;
        if !self.uses_style_pipelines() {
            self.style_pipelines = None;
            self.style_pipelines_unclipped = None;
            for stashed in &mut self.stashed_pipelines {
                stashed.style = None;
                stashed.style_unclipped = None;
            }
            for view in &mut self.views {
                view.style_uniform = None;
            }
        }
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        self.revision.mark_static();
    }

    /// Returns the active [`VisualStyle`].
    #[must_use]
    pub fn visual_style(&self) -> VisualStyle {
        self.visual_style
    }

    /// Sets the active engineering [`DiagnosticView`] (`DiagnosticView::None` by default).
    pub fn set_diagnostic_view(&mut self, view: DiagnosticView) {
        if self.diagnostic_view == view {
            return;
        }
        self.diagnostic_view = view;
        if !self.uses_style_pipelines() {
            self.style_pipelines = None;
            self.style_pipelines_unclipped = None;
            for stashed in &mut self.stashed_pipelines {
                stashed.style = None;
                stashed.style_unclipped = None;
            }
            for v in &mut self.views {
                v.style_uniform = None;
            }
        }
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        self.revision.mark_static();
    }

    /// Returns the active [`DiagnosticView`].
    #[must_use]
    pub fn diagnostic_view(&self) -> DiagnosticView {
        self.diagnostic_view
    }

    /// Selects the blending strategy used for translucent meshes ([`TransparencyMode::SortedAlpha`]
    /// by default).
    ///
    /// - [`TransparencyMode::SortedAlpha`]: sorts translucent chunks back-to-front per viewport and
    ///   renders them in `DrawPhase::Transparent` with `depth_write = false` and double-sided
    ///   alpha blending (zero offscreen OIT targets).
    /// - [`TransparencyMode::Wboit`]: renders all translucent meshes through MSAA-compatible
    ///   Weighted Blended OIT (`Rgba16Float` / `R8Unorm` accumulation).
    ///
    /// Per-chunk ghosting (`set_chunk_ghost`), per-chunk opacity (`< 1.0`), and
    /// [`VisualStyle::XRay`] always engage WBOIT automatically while active.
    pub fn set_transparency_mode(&mut self, mode: TransparencyMode) {
        if self.transparency_mode == mode {
            return;
        }
        self.transparency_mode = mode;
        self.geometry_revision = self.geometry_revision.wrapping_add(1);
        self.revision.mark_static();
    }

    /// Returns the active [`TransparencyMode`].
    #[must_use]
    pub fn transparency_mode(&self) -> TransparencyMode {
        self.transparency_mode
    }

    /// Enables or disables MSAA-compatible Weighted Blended OIT for translucent geometry.
    ///
    /// Convenience wrapper around [`Self::set_transparency_mode`]: `true` selects
    /// [`TransparencyMode::Wboit`]; `false` selects [`TransparencyMode::SortedAlpha`].
    pub fn set_oit_enabled(&mut self, enabled: bool) {
        self.set_transparency_mode(if enabled {
            TransparencyMode::Wboit
        } else {
            TransparencyMode::SortedAlpha
        });
    }

    /// Returns whether [`TransparencyMode::Wboit`] is currently selected.
    #[must_use]
    pub fn oit_enabled(&self) -> bool {
        self.transparency_mode == TransparencyMode::Wboit
    }

    /// Sets the base opacity used in [`VisualStyle::XRay`] mode (clamped to `[0.04, 0.95]`).
    pub fn set_xray_opacity(&mut self, opacity: f32) {
        let clean = if opacity.is_finite() {
            opacity.clamp(0.04, 0.95)
        } else {
            oit::DEFAULT_XRAY_OPACITY
        };
        if (self.xray_opacity - clean).abs() > 1e-6 {
            self.xray_opacity = clean;
            if self.is_xray_active() {
                self.revision.mark_shading();
            }
        }
    }

    /// Returns the base opacity used in [`VisualStyle::XRay`] mode.
    #[must_use]
    pub fn xray_opacity(&self) -> f32 {
        self.xray_opacity
    }

    #[inline]
    fn chunk_is_translucent(chunk: &ChunkEntry, materials: &MaterialTable) -> bool {
        chunk.has_translucent
            || chunk.ghost
            || chunk.opacity < 0.999
            || materials.is_translucent(chunk.material_id)
    }

    #[inline]
    fn chunk_has_explicit_translucency(chunk: &ChunkEntry) -> bool {
        chunk.ghost || chunk.opacity < 0.999
    }

    fn refresh_translucency_flags(&mut self) -> (bool, bool) {
        if self.translucent_scan_cache.0 == self.geometry_revision && self.geometry_revision != 0 {
            return (self.translucent_scan_cache.1, self.translucent_scan_cache.2);
        }
        let mut any_tr = false;
        let mut explicit_tr = false;
        for chunk in self.chunks.iter().flatten() {
            if chunk.vertex_count == 0 {
                continue;
            }
            if Self::chunk_is_translucent(chunk, &self.materials) {
                any_tr = true;
            }
            if Self::chunk_has_explicit_translucency(chunk) {
                explicit_tr = true;
            }
            if any_tr && explicit_tr {
                break;
            }
        }
        self.translucent_scan_cache = (self.geometry_revision, any_tr, explicit_tr);
        (any_tr, explicit_tr)
    }

    /// Returns whether any chunk has faces but no authored edges. Such chunks need screen-space
    /// crease detection in `VisualStyle::Technical`; authored edges own every other crease.
    /// Hidden chunks count too, so visibility toggles never leave the cache stale.
    fn has_edgeless_faces(&mut self) -> bool {
        if self.edgeless_scan_cache.0 == self.geometry_revision && self.geometry_revision != 0 {
            return self.edgeless_scan_cache.1;
        }
        let edgeless = self
            .chunks
            .iter()
            .flatten()
            .any(|chunk| chunk.vertex_count > 0 && chunk.edge_count == 0);
        self.edgeless_scan_cache = (self.geometry_revision, edgeless);
        edgeless
    }

    #[inline]
    fn is_xray_active(&self) -> bool {
        !self.diagnostic_view.is_active() && self.visual_style == VisualStyle::XRay
    }

    #[inline]
    fn is_wireframe_active(&self) -> bool {
        !self.diagnostic_view.is_active() && self.visual_style == VisualStyle::Wireframe
    }

    #[inline]
    fn uses_style_pipelines(&self) -> bool {
        self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Technical | VisualStyle::Wireframe
            )
    }

    /// Whether a view with these settings draws its edges as pulled 1 px lines
    /// ([`crate::wide_edges::WideEdgePipelines::lines`]) where [`Self::wide_edges_active`]. Only
    /// multisampled lines need it: without MSAA a line covers no sample outside its segment.
    fn wants_line_edges(&self, has_clip_planes: bool, msaa_samples: u32) -> bool {
        !self.edge_style.is_wide()
            && self.edge_style.hidden.is_none()
            && !has_clip_planes
            && msaa_samples > 1
    }

    /// Whether edges can pull their vertices from storage buffers this frame, on this device and
    /// path: as quads (wide or hidden edges) or as 1 px lines ([`Self::wants_line_edges`]).
    fn wide_edges_active(&self) -> bool {
        self.draws_edges()
            && !self.uses_style_pipelines()
            && self
                .pipelines
                .as_ref()
                .is_some_and(|p| p.storage.is_some() && p.wide_edges_supported)
    }

    /// Whether hidden edges ([`crate::HiddenEdgeStyle`]) are drawn this frame.
    fn hidden_edges_active(&self) -> bool {
        self.edge_style.hidden.is_some() && self.wide_edges_active()
    }

    /// Whether hidden and visible edges defer into [`PassHookStage::PostOpaque`] so hidden edges
    /// accumulate through an `R8Unorm` Max-coverage mask and composite before visible edges.
    fn defer_edges_to_post_opaque(&self) -> bool {
        self.draws_edges() && self.hidden_edges_active() && self.draw_order != DrawOrder::Over
    }

    /// Whether visible edges draw wide this frame, prepared for the current geometry.
    fn wide_visible_ready(&self) -> bool {
        self.edge_style.is_wide() && self.wide_edges_ready()
    }

    /// The pipelines of pulled 1 px lines, when the view being prepared draws its edges so.
    fn prepared_line_edges<W>(
        &self,
        ctx: &PrepareCtx<'_, W>,
    ) -> Option<crate::wide_edges::PipelineKey> {
        let wanted = self.wants_line_edges(!ctx.camera.clip_planes().is_empty(), ctx.msaa_samples);
        (wanted && self.wide_edges_ready())
            .then(|| self.wide_edges.as_ref()?.pipeline_key())
            .flatten()
    }

    /// How `view` draws its visible edges when they pull their vertices (wide quads or 1 px
    /// lines); `None` when it draws them from vertex buffers.
    fn pulled_visible_edges(
        &self,
        view: &ViewObjects,
        use_select: bool,
    ) -> Option<(
        &WideEdges,
        &crate::wide_edges::WideEdgeTargets,
        crate::wide_edges::EdgePattern<'_>,
    )> {
        let wide = self.wide_edges.as_ref()?;
        if let Some(key) = view.line_edges {
            if self.wide_edges_rev != Some(self.geometry_revision) {
                return None;
            }
            let (plain, select) = &wide.pipelines_for(key)?.lines;
            let targets = if use_select { select } else { plain };
            return Some((wide, targets, wide.line_pattern()?));
        }
        if !self.wide_visible_ready() {
            return None;
        }
        let pipelines = wide.pipelines()?;
        let targets = if use_select {
            &pipelines.select
        } else {
            &pipelines.plain
        };
        Some((wide, targets, wide.quad_pattern()))
    }

    /// Whether this frame's pulled edges are prepared for the current geometry.
    fn wide_edges_ready(&self) -> bool {
        self.wide_edges_active()
            && self.wide_edges_rev == Some(self.geometry_revision)
            && self
                .wide_edges
                .as_ref()
                .is_some_and(|w| w.pipelines().is_some())
    }

    /// Makes the wide-edge pipelines, parameters and bind groups for this frame's edges.
    fn prepare_wide_edges<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if !self.hidden_edges_active() {
            for view in &mut self.views {
                view.hidden_edges = None;
            }
        }
        let has_clips = !ctx.camera.clip_planes().is_empty();
        let has_edges = self.has_direct_edges || self.has_packed_edges || self.has_repeated_edges;
        let need_lines = has_edges && self.wants_line_edges(has_clips, ctx.msaa_samples);
        let need_quads = self.edge_style.is_wide() || self.edge_style.hidden.is_some();
        if !self.wide_edges_active() || !(need_lines || need_quads) {
            return;
        }
        let Some(p) = self.pipelines.as_ref() else {
            return;
        };
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let _wide_profile = iletki_wgpu::profiling::scope("scene.wide_edge_prepare");
        let defer_edges = self.defer_edges_to_post_opaque();
        let fresh_wide = self.wide_edges.is_none();
        let wide = self
            .wide_edges
            .get_or_insert_with(|| WideEdges::new(ctx.device));
        if fresh_wide {
            self.wide_edges_full_rescan = true;
        }
        if self.wide_edges_rev != Some(self.geometry_revision) {
            let mut max_segments: u32 = 0;
            let register_chunk =
                |wide: &mut WideEdges, max_segments: &mut u32, index: usize, chunk: &ChunkEntry| {
                    match chunk.edge_buf.as_ref() {
                        Some(VertexRange::Direct(buffers)) => {
                            wide.ensure_direct(ctx.device, index, buffers);
                            *max_segments = (*max_segments).max(chunk.edge_count / 2);
                        }
                        Some(VertexRange::DirectPage(page)) => {
                            wide.ensure_direct(ctx.device, index, page.vertex_buffers());
                            *max_segments = (*max_segments).max(chunk.edge_count / 2);
                        }
                        Some(VertexRange::Packed { page, elements, .. }) => {
                            wide.ensure_page(ctx.device, page);
                            // Non-repeated edge pages stay within MAX_EDGE_PAGE_VERTICES (65,536
                            // segments) so GPU-culled wide/hidden draws can index via `first_index`
                            // with `base_vertex = 0` across every backend including DX12.
                            let page_segs = elements.end / 2;
                            *max_segments = (*max_segments).max(page_segs);
                        }
                        _ => {}
                    }
                };
            if self.wide_edges_full_rescan {
                wide.clear_groups();
                for (index, entry) in self.chunks.iter().enumerate() {
                    if let Some(chunk) = entry.as_ref() {
                        register_chunk(wide, &mut max_segments, index, chunk);
                    }
                }
                self.wide_edges_full_rescan = false;
                self.wide_edges_new_chunks.clear();
            } else {
                for index in self.wide_edges_new_chunks.drain(..) {
                    if let Some(Some(chunk)) = self.chunks.get(index) {
                        register_chunk(wide, &mut max_segments, index, chunk);
                    }
                }
            }
            wide.ensure_pattern_segments(ctx.device, max_segments);
            self.wide_edges_rev = Some(self.geometry_revision);
        }
        if need_lines {
            wide.ensure_line_pattern(ctx.device);
        }
        wide.write_params(ctx.queue, &self.edge_style);
        let hidden_dashed = self
            .edge_style
            .hidden
            .and_then(|h| h.dash)
            .and_then(|d| d.lengths())
            .is_some();
        let demand = crate::wide_edges::WideEdgeDemand {
            select: ctx.selection_id_attachment() && !defer_edges,
            has_clips,
            need_visible: self.edge_style.is_wide(),
            need_lines,
            need_hidden: self.edge_style.hidden.is_some(),
            hidden_mask: self.draw_order != DrawOrder::Over,
            hard_visible: !self.edge_style.antialiased,
            solid_hidden: !self.edge_style.antialiased && !hidden_dashed,
            has_direct: wide.has_direct_groups(),
            has_clip_exempt_direct: self.clip_exempt_chunks > 0,
            has_pages: self.has_packed_edges,
            has_repeated: self.has_repeated_edges,
        };
        wide.ensure_pipelines(
            ctx,
            &p.object_layout,
            &p.globals_layout,
            p.custom_lighting,
            true,
            demand,
        );
    }

    /// Draws `view`'s edges as quads in the opaque pass: the visible edges wide, or with
    /// `hidden` selects hidden-edge targets (`false`: visible, `true`: hidden inline or mask).
    /// Returns `false`, drawing nothing, when they cannot (no pipelines yet, or packed pages
    /// without storage transforms).
    #[allow(clippy::too_many_arguments)]
    fn paint_wide_edges_mode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &ViewObjects,
        p: &ScenePipelines,
        use_select: bool,
        has_clip_planes: bool,
        hidden: bool,
        hidden_mask: bool,
    ) -> bool {
        let edges = if hidden {
            self.wide_edges
                .as_ref()
                .filter(|_| self.wide_edges_ready())
                .and_then(|wide| {
                    let pipelines = wide.pipelines()?;
                    let targets = if hidden_mask {
                        &pipelines.hidden_mask
                    } else if use_select {
                        &pipelines.hidden.1
                    } else {
                        &pipelines.hidden.0
                    };
                    Some((wide, targets, wide.quad_pattern()))
                })
        } else {
            self.pulled_visible_edges(view, use_select)
        };
        let Some((wide, targets, pattern)) = edges else {
            return false;
        };
        let storage_bg = view
            .storage_binding
            .as_ref()
            .and_then(StorageViewBinding::bind_group);
        let use_storage = storage_bg.is_some() && view.storage_edges.has_packed();
        if !use_storage && view.edges.has_packed() {
            return false;
        }
        let direct = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
            let Some(object) = view.draws.get(index) else {
                return;
            };
            if object.section_culled {
                return;
            }
            let Some(Some(chunk)) = self.chunks.get(object.chunk) else {
                return;
            };
            if !chunk.visible || !chunk.edge_buf.as_ref().is_some_and(VertexRange::is_direct) {
                return;
            }
            let Some(group) = wide.direct_group(object.chunk) else {
                return;
            };
            let Some(pl) = (if !has_clip_planes || chunk.clip_exempt {
                targets
                    .direct_unclipped
                    .as_ref()
                    .or(targets.direct.as_ref())
            } else {
                targets.direct.as_ref()
            }) else {
                return;
            };
            if !view.bind(pass, index, p.dynamic_uniforms) {
                return;
            }
            pass.set_pipeline(pl);
            pass.set_bind_group(2, group, &[]);
            let segs = chunk.edge_count / 2;
            if segs > 0 {
                pass.set_index_buffer(pattern.indices.slice(..), wgpu::IndexFormat::Uint32);
                crate::wide_edges::draw_edge_pattern(pass, 0, segs, pattern, 0..1);
            }
        };
        let label = if hidden {
            "iletki-3d hidden edges"
        } else {
            "iletki-3d wide edges"
        };
        crate::trace::in_pass(pass, label, |pass| {
            let page_pl = if has_clip_planes {
                targets.page.as_ref()
            } else {
                targets.page_unclipped.as_ref().or(targets.page.as_ref())
            };
            let rep_pl = if has_clip_planes {
                targets.repeated.as_ref()
            } else {
                targets
                    .repeated_unclipped
                    .as_ref()
                    .or(targets.repeated.as_ref())
            };
            if use_storage
                && let Some(storage_bg) = storage_bg
                && (page_pl.is_some() || rep_pl.is_some())
            {
                view.storage_edges.paint_wide_edges(
                    pass,
                    storage_bg,
                    pattern,
                    page_pl,
                    rep_pl,
                    |page| wide.page_group(page),
                    direct,
                );
            } else {
                for index in 0..view.draws.len() {
                    direct(pass, index);
                }
            }
        });
        true
    }

    fn paint_wide_edges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &ViewObjects,
        p: &ScenePipelines,
        use_select: bool,
        has_clip_planes: bool,
        hidden: bool,
    ) -> bool {
        self.paint_wide_edges_mode(pass, view, p, use_select, has_clip_planes, hidden, false)
    }

    /// Hidden edges of a GPU-culled view: the culled list, then those of extra (hybrid) chunks.
    #[allow(clippy::too_many_arguments)]
    fn paint_gpu_cull_hidden_edges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &ViewObjects,
        gpu_scene: &GpuCullScene,
        gpu_view: &GpuCullView,
        use_select: bool,
        has_clip_planes: bool,
        hidden_mask: bool,
    ) {
        if !self.draws_edges() || !view.has_edges || !self.hidden_edges_active() {
            return;
        }
        let Some(p) = self.pipelines_for_view(view) else {
            return;
        };
        let hidden = self
            .wide_edges
            .as_ref()
            .filter(|_| self.wide_edges_ready())
            .and_then(|w| {
                let pl = w.pipelines()?;
                let targets = if hidden_mask {
                    &pl.hidden_mask
                } else if use_select {
                    &pl.hidden.1
                } else {
                    &pl.hidden.0
                };
                let plain_bg = view
                    .storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::bind_group)?;
                let page_pl = if has_clip_planes {
                    targets.page.as_ref()
                } else {
                    targets.page_unclipped.as_ref().or(targets.page.as_ref())
                };
                let rep_pl = if has_clip_planes {
                    targets.repeated.as_ref()
                } else {
                    targets
                        .repeated_unclipped
                        .as_ref()
                        .or(targets.repeated.as_ref())
                };
                (page_pl.is_some() || rep_pl.is_some()).then_some((w, (page_pl, rep_pl), plain_bg))
            });
        if let Some((w, (page, repeated), plain_bg)) = hidden {
            crate::trace::in_pass(pass, "iletki-3d hidden edges gpu cull", |pass| {
                gpu_scene.paint_hidden_edges(
                    pass,
                    gpu_view,
                    plain_bg,
                    w.quad_pattern().indices,
                    (page, repeated),
                    |pg| w.page_group(pg),
                );
            });
        }
        if view.storage_edges.has_packed() || !view.draws.is_empty() {
            self.paint_wide_edges_mode(
                pass,
                view,
                p,
                use_select,
                has_clip_planes,
                true,
                hidden_mask,
            );
        }
    }

    /// Draws all visible edges (wide quads or 1 px hardware lines, GPU-culled or CPU-culled) into
    /// the active single-colour-attachment render pass inside `PostOpaque`, right after the
    /// hidden-edge coverage composite.
    fn paint_deferred_visible_edges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &ViewObjects,
        p: &ScenePipelines,
        has_clip_planes: bool,
    ) {
        if !self.draws_edges() || !view.has_edges {
            return;
        }
        let aa = view.use_antialiased_section;
        // 1. GPU-culled path.
        if view.gpu_cull_active
            && let (Some(gpu_scene), Some(gpu_view), Some(plain_bg)) = (
                self.gpu_cull_scene.as_ref(),
                view.gpu_cull.as_ref(),
                view.storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::bind_group),
            )
        {
            if let Some((w, targets, pattern)) = self.pulled_visible_edges(view, false) {
                let page_pl = if has_clip_planes {
                    targets.page.as_ref()
                } else {
                    targets.page_unclipped.as_ref().or(targets.page.as_ref())
                };
                let rep_pl = if has_clip_planes {
                    targets.repeated.as_ref()
                } else {
                    targets
                        .repeated_unclipped
                        .as_ref()
                        .or(targets.repeated.as_ref())
                };
                if page_pl.is_some() || rep_pl.is_some() {
                    crate::trace::in_pass(pass, "iletki-3d wide edges gpu cull", |pass| {
                        gpu_scene.paint_wide_edges(
                            pass,
                            gpu_view,
                            plain_bg,
                            pattern.indices,
                            (page_pl, rep_pl),
                            |pg| w.page_group(pg),
                        );
                    });
                }
                if view.storage_edges.has_packed() || !view.draws.is_empty() {
                    self.paint_wide_edges(pass, view, p, false, has_clip_planes, false);
                }
                return;
            }
            // GPU-culled 1 px hardware visible edges.
            if let Some(st) = p.storage.as_ref() {
                let (color, _) = st.select_color(has_clip_planes, aa);
                let rep = st.select_repeated(has_clip_planes, aa);
                let edge_pipelines = PaintPipelines {
                    smooth: color.and_then(|c| c.edges.as_ref()),
                    flat: None,
                    repeated_smooth: rep.and_then(|(c, _, _)| c.and_then(|c| c.edges.as_ref())),
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                gpu_scene.paint_phase2_edges(pass, gpu_view, plain_bg, &edge_pipelines);
                if view.storage_edges.has_packed() || !view.draws.is_empty() {
                    self.paint_thin_visible_edges(pass, view, p, has_clip_planes, aa);
                }
            }
            return;
        }
        // 2. CPU-culled / retained path.
        if self.paint_wide_edges(pass, view, p, false, has_clip_planes, false) {
            return;
        }
        self.paint_thin_visible_edges(pass, view, p, has_clip_planes, aa);
    }

    fn paint_thin_visible_edges(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        view: &ViewObjects,
        p: &ScenePipelines,
        has_clip_planes: bool,
        aa: bool,
    ) {
        let edge_direct = if !has_clip_planes {
            p.edge_unclipped.as_ref()
        } else {
            p.section
                .as_ref()
                .filter(|_| aa)
                .and_then(|s| s.edge.as_ref())
                .or(p.edge.as_ref())
        };
        let edge_unclipped = p.edge_unclipped.as_ref();
        let gpu_cull_only_direct = view.gpu_cull_active;
        let draw_direct = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
            let Some(direct_pl) = edge_direct else {
                return;
            };
            if let Some(object) = view.draws.get(index)
                && !object.section_culled
                && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                && chunk.visible
                && let Some(buffer) = &chunk.edge_buf
                && (!gpu_cull_only_direct || buffer.is_direct())
                && view.bind(pass, index, p.dynamic_uniforms)
            {
                let pl = if has_clip_planes && chunk.clip_exempt {
                    edge_unclipped.unwrap_or(direct_pl)
                } else {
                    direct_pl
                };
                pass.set_pipeline(pl);
                buffer.draw_direct(pass, chunk.edge_count);
            }
        };
        if let Some(st) = p.storage.as_ref()
            && let Some(storage_bg) = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group)
            && view.storage_edges.has_packed()
        {
            let (color, _) = st.select_color(has_clip_planes, aa);
            let rep = st.select_repeated(has_clip_planes, aa);
            let edge_pipes = PaintPipelines {
                smooth: color.and_then(|c| c.edges.as_ref()),
                flat: None,
                repeated_smooth: rep.and_then(|(c, _, _)| c.and_then(|c| c.edges.as_ref())),
                repeated_flat: None,
                repeated_slots: None,
                cull: None,
            };
            view.storage_edges
                .paint(pass, storage_bg, &edge_pipes, false, draw_direct);
        } else if view.edges.has_packed()
            && let Some(pk) = p.packed.as_ref()
        {
            let packed = pk.select_color(has_clip_planes, aa);
            let repeated = pk.select_repeated(has_clip_planes, aa);
            let edge_pipes = PaintPipelines {
                smooth: packed.0.and_then(|c| c.edges.as_ref()),
                flat: None,
                repeated_smooth: repeated.and_then(|(c, _, _)| c.and_then(|c| c.edges.as_ref())),
                repeated_flat: None,
                repeated_slots: repeated.map(|(_, _, slots)| slots),
                cull: None,
            };
            view.edges.paint(pass, &edge_pipes, false, draw_direct);
        } else {
            for index in 0..view.draws.len() {
                draw_direct(pass, index);
            }
        }
    }

    #[inline]
    fn draws_edges(&self) -> bool {
        !self.diagnostic_view.is_active() && self.visual_style != VisualStyle::Shaded
    }

    #[inline]
    fn defer_oit_composite_for_view(&self, view: &ViewObjects) -> bool {
        let gtao_active = view.gtao.as_ref().is_some_and(|g| g.active);
        let contact_active = self.contact_shadows.is_some()
            && self.draw_order == DrawOrder::Normal
            && !self.gtao_suppressed()
            && view.contact_shadow_active;
        gtao_active || contact_active
    }

    /// Writes `SELECTION_ID_FORMAT` slot IDs for translucent/X-Ray chunks into `sel_view` so
    /// color-frame marquee previews include translucent geometry.
    #[allow(clippy::too_many_arguments)]
    fn paint_oit_select<W>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
        sel_view: &wgpu::TextureView,
        view: &ViewObjects,
        view_oit: &ViewOitState,
        oit_pl: &OitPipelines,
        p: &ScenePipelines,
    ) {
        let Some(sel_pl) = oit_pl.select.as_ref() else {
            return;
        };
        let [aw, ah] = ctx.active_px;
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let storage_bg = view
            .storage_binding
            .as_ref()
            .and_then(StorageViewBinding::bind_group);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-3d oit selection ids"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: sel_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.depth_stencil_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: ctx
                    .depth_format
                    .has_stencil_aspect()
                    .then_some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, aw, ah);
        pass.set_bind_group(0, ctx.camera_bind_group, &[]);
        pass.set_bind_group(2, view_oit.global_bind_group(), &[]);
        if let Some(globals_bg) = self.view_globals_bg(view) {
            pass.set_bind_group(3, globals_bg, &[]);
        }
        let storage_pipes = view_oit
            .use_storage
            .then(|| sel_pl.storage.as_ref().zip(storage_bg))
            .flatten()
            .map(|(st_pl, st_bg)| {
                let pipes = PaintPipelines {
                    smooth: Some(st_pl),
                    flat: None,
                    repeated_smooth: sel_pl.repeated.as_ref(),
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                (pipes, st_bg)
            });
        let paint_storage = |pass: &mut wgpu::RenderPass<'_>, draws: &StorageDraws| {
            let Some((pipes, st_bg)) = &storage_pipes else {
                return;
            };
            draws.paint_with_paged(
                pass,
                st_bg,
                pipes,
                gpu_cull::PagedRenderContext {
                    root: None,
                    expanded: Some(&self.paged_expanded_bufs),
                },
                |_, _| {},
            );
        };
        let mut paged = self.shared_oit_paged.iter().peekable();
        let mut active_unclipped: Option<bool> = None;
        for (direct_idx, &chunk_idx) in view_oit.direct_chunks.iter().enumerate() {
            while let Some((_, draws)) = paged.next_if(|(slot, _)| *slot < chunk_idx) {
                paint_storage(&mut pass, draws);
                active_unclipped = None;
            }
            if let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                && chunk.visible
                && chunk.vertex_count != 0
                && chunk.has_picks
                && let Some(geometry) = chunk.vertex_buf.as_ref()
                && view_oit.bind_direct_object(&mut pass, direct_idx, p.dynamic_uniforms)
            {
                let unclipped = !has_clip_planes || chunk.clip_exempt;
                if active_unclipped != Some(unclipped) {
                    pass.set_pipeline(if unclipped {
                        &sel_pl.direct_unclipped
                    } else {
                        &sel_pl.direct
                    });
                    active_unclipped = Some(unclipped);
                }
                let slot_id = u32::try_from(chunk_idx)
                    .unwrap_or(u32::MAX - 1)
                    .saturating_add(1);
                geometry.draw_direct_instance(&mut pass, chunk.vertex_count, slot_id);
            }
        }
        for (_, draws) in paged {
            paint_storage(&mut pass, draws);
        }
        if self.shared_oit_draws.has_packed() {
            paint_storage(&mut pass, &self.shared_oit_draws);
        }
    }

    /// Whether a draw without a uniform-colour sibling pipeline may draw a
    /// uniform-colour direct chunk this frame, so it needs the expanded standard stream. Only
    /// opaque direct chunks drawn by the lit, select and section families (with or without
    /// the depth prepass) are covered; anything else keeps the standard stream.
    fn uniform_colors_need_expansion(&self, shaded_chunks: bool) -> bool {
        // The outline mask draws only selected chunks.
        let uniform_selected = self.selected_slots.iter().any(|index| {
            self.chunks
                .get(index)
                .and_then(Option::as_ref)
                .and_then(|chunk| chunk.vertex_buf.as_ref())
                .is_some_and(VertexRange::is_uniform_color)
        });
        uniform_selected
            || self.section_caps.enabled
            || self.diagnostic_view.is_active()
            || self.visual_style != VisualStyle::default()
            || self.uses_style_pipelines()
            || self.is_xray_active()
            || self.oit_active_cached()
            || self.sorted_alpha_active_cached()
            || self.draw_order == DrawOrder::Over
            || shaded_chunks
    }

    /// Scans the chunks for single-colour streams again when they changed since the last scan.
    /// Changing a material does not always change `geometry_revision`, so it clears the scan.
    fn refresh_uniform_color_scan(&mut self) -> UniformColorScan {
        if let Some(scan) = self.uniform_color_scan
            && scan.geometry_revision == self.geometry_revision
        {
            return scan;
        }
        let shaded_chunks = self.chunks.iter().flatten().any(|chunk| {
            chunk
                .vertex_buf
                .as_ref()
                .is_some_and(VertexRange::is_uniform_color)
                && (chunk.material_id != MaterialId::DEFAULT
                    || Self::chunk_is_translucent(chunk, &self.materials))
        });
        let scan = UniformColorScan {
            geometry_revision: self.geometry_revision,
            shaded_chunks,
            synced: None,
        };
        self.uniform_color_scan = Some(scan);
        scan
    }

    /// Builds the expanded standard streams of uniform-colour direct chunks and immutable
    /// single-chunk pages when `keep` ([`Self::uniform_colors_need_expansion`]) and drops them
    /// otherwise.
    fn sync_uniform_colors<W>(
        chunks: &mut [Option<ChunkEntry>],
        expander: &mut Option<face_batch::UniformColorExpander>,
        paged_expanded: &mut HashMap<usize, wgpu::Buffer>,
        keep: bool,
        ctx: &PrepareCtx<'_, W>,
    ) -> u64 {
        let expander = match expander {
            Some(expander) => Some(&*expander),
            None if keep => {
                Some(&*expander.insert(face_batch::UniformColorExpander::new(ctx.device)))
            }
            None => None,
        };
        let mut encoder = None;
        let mut expanded = 0usize;
        let mut saved = 0u64;
        let mut live_paged = if keep && !paged_expanded.is_empty() {
            std::collections::HashSet::with_capacity(paged_expanded.len())
        } else {
            std::collections::HashSet::new()
        };
        for range in chunks
            .iter_mut()
            .flatten()
            .filter_map(|c| c.vertex_buf.as_mut())
        {
            if let VertexRange::Paged(paged) = range {
                for page in &paged.pages {
                    let Some(ub) = page.uniform_color_buffers() else {
                        continue;
                    };
                    let key = Arc::as_ptr(page) as usize;
                    match expander {
                        Some(expander) if keep => {
                            live_paged.insert(key);
                            if let std::collections::hash_map::Entry::Vacant(slot) =
                                paged_expanded.entry(key)
                            {
                                let encoder = encoder.get_or_insert_with(|| {
                                    ctx.device.create_command_encoder(
                                        &wgpu::CommandEncoderDescriptor {
                                            label: Some("iletki-3d uniform colour expand"),
                                        },
                                    )
                                });
                                slot.insert(expander.expand(ctx.device, encoder, ub));
                                expanded += 1;
                            }
                        }
                        _ => {
                            saved = saved.saturating_add(u64::from(ub.vertices) * 4);
                        }
                    }
                }
                continue;
            }
            match expander {
                Some(expander) if keep => {
                    let encoder = encoder.get_or_insert_with(|| {
                        ctx.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("iletki-3d uniform colour expand"),
                            })
                    });
                    expanded += usize::from(range.ensure_expanded(ctx.device, encoder, expander));
                }
                _ => range.drop_expanded(),
            }
            saved += range.uniform_color_saved_bytes();
        }
        if keep {
            if !paged_expanded.is_empty() {
                paged_expanded.retain(|k, _| live_paged.contains(k));
            }
        } else {
            paged_expanded.clear();
        }
        if expanded > 0
            && let Some(encoder) = encoder
        {
            ctx.queue.submit([encoder.finish()]);
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        iletki_wgpu::profiling::count("scene.uniform_color_expanded_chunks", expanded);
        saved
    }

    #[inline]
    fn caps_suppressed(&self) -> bool {
        self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Wireframe | VisualStyle::XRay
            )
    }

    #[inline]
    fn gtao_suppressed(&self) -> bool {
        self.caps_suppressed()
    }

    /// Configures opt-in half-resolution depth-only Ground-Truth Ambient Occlusion (GTAO).
    ///
    /// Disabled by default ([`GtaoConfig::default`]) with zero GPU allocations or render passes.
    /// Automatically degrades to a no-op on backends without sampleable depth (such as OpenGL)
    /// and while engineering diagnostic, wireframe, or X-Ray views are active.
    pub fn set_gtao(&mut self, config: GtaoConfig) {
        let clean = config.sanitized();
        if self.gtao == clean {
            return;
        }
        self.gtao = clean;
        if !self.gtao.enabled || self.gtao.intensity <= 0.0 {
            self.gtao_pipelines = None;
            for view in &mut self.views {
                view.gtao = None;
            }
        }
        self.revision.mark_shading();
    }

    /// Returns the active [`GtaoConfig`].
    #[must_use]
    pub fn gtao(&self) -> GtaoConfig {
        self.gtao
    }

    fn oit_active(&mut self) -> bool {
        // An overlay layer blends its translucent chunks directly, after the scene.
        if self.draw_order == DrawOrder::Over
            || self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Technical | VisualStyle::Wireframe
            )
        {
            return false;
        }
        if self.visual_style == VisualStyle::XRay {
            return self.visible_face_chunks > 0;
        }
        let (any_tr, exp_tr) = self.refresh_translucency_flags();
        (self.transparency_mode == TransparencyMode::Wboit && any_tr) || exp_tr
    }

    #[inline]
    fn oit_active_cached(&self) -> bool {
        if self.draw_order == DrawOrder::Over
            || self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Technical | VisualStyle::Wireframe
            )
        {
            return false;
        }
        if self.visual_style == VisualStyle::XRay {
            return true;
        }
        let (_, any_tr, exp_tr) = self.translucent_scan_cache;
        (self.transparency_mode == TransparencyMode::Wboit && any_tr) || exp_tr
    }

    fn sorted_alpha_active(&mut self) -> bool {
        if self.draw_order == DrawOrder::Over
            || self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Technical | VisualStyle::Wireframe | VisualStyle::XRay
            )
            || self.transparency_mode != TransparencyMode::SortedAlpha
        {
            return false;
        }
        let (any_tr, exp_tr) = self.refresh_translucency_flags();
        any_tr && !exp_tr
    }

    #[inline]
    fn sorted_alpha_active_cached(&self) -> bool {
        if self.draw_order == DrawOrder::Over
            || self.diagnostic_view.is_active()
            || matches!(
                self.visual_style,
                VisualStyle::Technical | VisualStyle::Wireframe | VisualStyle::XRay
            )
            || self.transparency_mode != TransparencyMode::SortedAlpha
        {
            return false;
        }
        let (_, any_tr, exp_tr) = self.translucent_scan_cache;
        any_tr && !exp_tr
    }

    /// Configures GPU stencil section caps for solid cross-sections sliced by active camera clip
    /// planes.
    ///
    /// Disabled by default (`SectionCapConfig::default().enabled == false`), incurring zero stencil
    /// VRAM, zero extra pipelines and zero extra passes until enabled.
    pub fn set_section_caps(&mut self, config: SectionCapConfig) {
        if self.section_caps == config {
            return;
        }
        self.section_caps = config;
        if !config.enabled {
            self.section_cap_pipelines = None;
            for stashed in &mut self.stashed_pipelines {
                stashed.section_caps = None;
            }
            for view in &mut self.views {
                view.section_caps = None;
            }
        }
        self.revision.mark_static();
    }

    /// Sets where section cap fill colours come from ([`SectionCapColors`]).
    ///
    /// [`SectionCapColors::FromChunk`] colours each cap by the cut chunk's faces, as CAD tools
    /// colour sections by part; it applies while [`SectionCapConfig::enabled`] is set.
    pub fn set_section_cap_colors(&mut self, colors: SectionCapColors) {
        let colors = colors.sanitized();
        if self.section_cap_colors != colors {
            self.section_cap_colors = colors;
            self.revision.mark_static();
        }
    }

    /// Returns the [`SectionCapColors`] of this scene.
    #[must_use]
    pub fn section_cap_colors(&self) -> SectionCapColors {
        self.section_cap_colors
    }

    /// Returns the active [`SectionCapConfig`] for this scene.
    #[must_use]
    pub fn section_caps(&self) -> SectionCapConfig {
        self.section_caps
    }

    /// Releases per-viewport binding sets for closed viewports and returns the number released.
    ///
    /// The layer also prunes closed bindings before preparing a viewport.
    pub fn prune_closed_viewports(&mut self) -> usize {
        let previous = self.views.len();
        self.views.retain(|view| view.lifetime.is_alive());
        let views = &self.views;
        self.silhouettes
            .retain(|id| views.iter().any(|view| view.id == id));
        self.ground_shadows
            .prune_views(|id| views.iter().any(|view| view.id == id));
        self.contact_shadow_pass
            .retain(|id| views.iter().any(|view| view.id == id));
        self.auto_prepass
            .retain(|auto| views.iter().any(|view| view.id == auto.viewport));
        previous - self.views.len()
    }

    #[inline]
    fn view_globals_bg<'a>(&'a self, view: &'a ViewObjects) -> Option<&'a wgpu::BindGroup> {
        view.globals
            .as_ref()
            .map(ViewGlobalsGpu::bind_group)
            .or_else(|| self.globals.as_ref().map(SceneGlobalsGpu::bind_group))
    }

    #[inline]
    fn pipelines_for_view(&self, view: &ViewObjects) -> Option<&ScenePipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.pipelines.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .map(|entry| &entry.pipelines)
                .or(self.pipelines.as_ref())
        }
    }

    /// Returns the pipelines `view` draws with in `role`: the depth prepass siblings exist only
    /// for the active pipelines, prepared by a frame that supports the prepass.
    fn depth_pipelines_for_view(
        &self,
        view: &ViewObjects,
        role: DepthRole,
    ) -> Option<&ScenePipelines> {
        if role == DepthRole::Shaded {
            return self.pipelines_for_view(view);
        }
        if role == DepthRole::TieProbe {
            return self
                .tie_probe_pipelines
                .as_ref()
                .filter(|(source_id, _)| *source_id == view.pipelines_id)
                .map(|(_, pipelines)| pipelines);
        }
        let set = self
            .depth_prepass_pipelines
            .as_ref()
            .filter(|set| set.source_id == view.pipelines_id)?;
        Some(if role == DepthRole::DepthOnly {
            &set.depth_only
        } else {
            &set.equal
        })
    }

    #[inline]
    fn section_cap_pipelines_for_view(&self, view: &ViewObjects) -> Option<&SectionCapPipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.section_cap_pipelines.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .and_then(|entry| entry.section_caps.as_ref())
        }
    }

    #[inline]
    fn style_pipelines_for_view(&self, view: &ViewObjects) -> Option<&StylePipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.style_pipelines.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .and_then(|entry| entry.style.as_ref())
        }
    }

    #[inline]
    fn style_pipelines_unclipped_for_view(&self, view: &ViewObjects) -> Option<&StylePipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.style_pipelines_unclipped.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .and_then(|entry| entry.style_unclipped.as_ref())
        }
    }

    #[inline]
    fn oit_pipelines_for_view(&self, view: &ViewObjects) -> Option<&OitPipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.oit_pipelines.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .and_then(|entry| entry.oit.as_ref())
        }
    }

    #[inline]
    fn sorted_alpha_pipelines_for_view(&self, view: &ViewObjects) -> Option<&ScenePipelines> {
        if view.pipelines_id == self.active_pipelines_id {
            self.sorted_alpha_pipelines.as_ref()
        } else {
            self.stashed_pipelines
                .iter()
                .find(|entry| entry.id == view.pipelines_id)
                .and_then(|entry| entry.sorted_alpha.as_ref())
        }
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        let want_storage =
            storage_batch::supports(ctx.device) && self.transform_table.fits_binding(ctx.device);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let want_storage = want_storage && self.profile_storage_transforms;
        let custom_lighting = self.uses_custom_lighting();
        let depth_write = self.draw_order != DrawOrder::Under;
        // Wide edges reach this many pixels from their centre line: faces sloping beside them
        // are pushed back that far by their slope ([`crate::shading::face_bias`]).
        // Hidden edges reach as far: a visible edge's hidden quad must not show beside it.
        let reach = self
            .edge_style
            .is_wide()
            .then(|| self.edge_style.effective_width())
            .into_iter()
            .chain(self.edge_style.hidden.map(|h| h.effective_width()))
            .fold(0.0_f32, f32::max);
        let dpi = if ctx.dpi_scale.is_finite() && ctx.dpi_scale > 0.0 {
            ctx.dpi_scale.clamp(1.0, 16.0)
        } else {
            1.0
        };
        let want_wide = want_storage && crate::wide_edges::supports(ctx.device);
        let aa_margin = if self.edge_style.antialiased {
            0.65
        } else {
            0.15
        };
        let face_bias =
            if want_wide && reach > 0.0 && self.draws_edges() && !self.uses_style_pipelines() {
                let half = (reach * dpi).max(1.0) * 0.5;
                (((half + aa_margin) * 4.0).ceil() as u32).clamp(3, 1024)
            } else {
                0
            };
        let matches = |p: &ScenePipelines| {
            p.matches(ctx, want_storage, custom_lighting)
                && p.depth_write == depth_write
                && p.face_bias == face_bias
        };
        if self.pipelines.as_ref().is_some_and(matches) {
            return;
        }
        // Swap from the warm stash when alternating heterogeneous viewports (e.g., 1x vs 2x DPI
        // or 1x vs 4x MSAA) — zero shader recompiles and zero view-cache invalidations.
        if let Some(stash_idx) = self
            .stashed_pipelines
            .iter()
            .position(|entry| matches(&entry.pipelines))
        {
            let matched = self.stashed_pipelines.swap_remove(stash_idx);
            if let Some(current) = self.pipelines.replace(matched.pipelines) {
                self.stashed_pipelines.push(StashedPipelines {
                    id: self.active_pipelines_id,
                    pipelines: current,
                    section_caps: self.section_cap_pipelines.take(),
                    style: self.style_pipelines.take(),
                    style_unclipped: self.style_pipelines_unclipped.take(),
                    oit: self.oit_pipelines.take(),
                    sorted_alpha: self.sorted_alpha_pipelines.take(),
                });
            }
            self.active_pipelines_id = matched.id;
            self.section_cap_pipelines = matched.section_caps;
            self.style_pipelines = matched.style;
            self.style_pipelines_unclipped = matched.style_unclipped;
            self.oit_pipelines = matched.oit;
            self.sorted_alpha_pipelines = matched.sorted_alpha;
            return;
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let _profile = iletki_wgpu::profiling::scope("scene.pipelines");
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        iletki_wgpu::profiling::count("scene.pipelines_built", 1);
        if let Some(current) = self.pipelines.take() {
            if self.stashed_pipelines.len() >= MAX_STASHED_PIPELINES {
                self.stashed_pipelines.remove(0);
            }
            self.stashed_pipelines.push(StashedPipelines {
                id: self.active_pipelines_id,
                pipelines: current,
                section_caps: self.section_cap_pipelines.take(),
                style: self.style_pipelines.take(),
                style_unclipped: self.style_pipelines_unclipped.take(),
                oit: self.oit_pipelines.take(),
                sorted_alpha: self.sorted_alpha_pipelines.take(),
            });
        } else {
            self.section_cap_pipelines = None;
            self.style_pipelines = None;
            self.style_pipelines_unclipped = None;
            self.oit_pipelines = None;
            self.sorted_alpha_pipelines = None;
        }
        self.pipelines_generation = self.pipelines_generation.wrapping_add(1);
        self.active_pipelines_id = self.pipelines_generation;
        let globals = self
            .globals
            .get_or_insert_with(|| SceneGlobalsGpu::new(ctx.device));
        self.pipelines = Some(ScenePipelines::build(
            ctx,
            want_storage,
            &globals.layout,
            custom_lighting,
            depth_write,
            face_bias,
        ));
    }

    fn cap_scene_bounds(&mut self) -> (Option<Bounds3>, bool) {
        let rev = self.revision.geometry_only();
        if self.cap_bounds_cache.0 == Some(rev) {
            return (self.cap_bounds_cache.1, self.cap_bounds_cache.2);
        }
        let mut bounds = Bounds3::EMPTY;
        let mut untrusted = false;
        for chunk in self.chunks.iter().flatten() {
            if !chunk.visible
                || chunk.vertex_count == 0
                || Self::chunk_is_translucent(chunk, &self.materials)
            {
                continue;
            }
            let placed = chunk.placed_bounds();
            if chunk.section_bounds_trusted && !placed.is_empty() && chunk.origin.is_finite() {
                let wmin = chunk.origin + placed.min;
                let wmax = chunk.origin + placed.max;
                if wmin.is_finite() && wmax.is_finite() {
                    bounds.include(wmin);
                    bounds.include(wmax);
                } else {
                    untrusted = true;
                }
            } else {
                untrusted = true;
            }
        }
        let result = (!bounds.is_empty()).then_some(bounds);
        self.cap_bounds_cache = (Some(rev), result, untrusted);
        (result, untrusted)
    }

    fn prepare_section_caps<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        view_index: usize,
        use_storage: bool,
    ) {
        if !self.section_caps.enabled
            || self.caps_suppressed()
            || !ctx.depth_format.has_stencil_aspect()
        {
            if let Some(caps) = self
                .views
                .get_mut(view_index)
                .and_then(|v| v.section_caps.as_mut())
            {
                caps.clear_active();
            }
            return;
        }
        if ctx.camera.clip_planes().is_empty() {
            if let Some(caps) = self
                .views
                .get_mut(view_index)
                .and_then(|v| v.section_caps.as_mut())
            {
                caps.clear_active();
            }
            return;
        }

        let Some(p) = self.pipelines.as_ref() else {
            return;
        };
        let has_storage = p.storage.is_some();
        let has_packed = p.packed.is_some();
        let active_id = self.active_pipelines_id;
        if !self
            .section_cap_pipelines
            .as_ref()
            .is_some_and(|cap_pl| cap_pl.matches(ctx, has_storage, has_packed))
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.section_cap_pipelines");
            let use_either = p.flat_support.is_some_and(|s| s.use_either)
                || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            self.section_cap_pipelines = Some(SectionCapPipelines::build(
                ctx,
                p.vertex_layout,
                has_packed,
                has_storage,
                use_either,
            ));
            for v in &mut self.views {
                if v.pipelines_id == active_id {
                    v.section_caps = None;
                }
            }
        }
        if let Some(cap_pl) = self.section_cap_pipelines.as_mut() {
            let need_direct = if use_storage {
                self.has_direct_faces
            } else {
                self.has_direct_faces || self.has_packed_faces || self.has_repeated_faces
            };
            let need_packed =
                !use_storage && has_packed && (self.has_packed_faces || self.has_repeated_faces);
            let need_storage = use_storage && self.has_packed_faces;
            let need_storage_rep = use_storage && self.has_repeated_faces;
            cap_pl.ensure_stencils(
                ctx,
                &p.object_layout,
                p.packed.as_ref().map(|pk| &pk.layout),
                p.storage.as_ref().map(|st| &st.layout),
                need_direct,
                need_packed,
                need_storage,
                need_storage_rep,
            );
        }
        if let SectionCapColors::FromChunk { .. } = self.section_cap_colors
            && let Some(cap_pl) = self.section_cap_pipelines.as_mut()
            && cap_pl.colors.is_none()
            && let Some(globals) = self.globals.as_ref()
        {
            let use_either = p.flat_support.is_some_and(|s| s.use_either)
                || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            cap_pl.colors = crate::section_cap_colors::CapColorPipelines::build(
                ctx,
                &crate::section_cap_colors::CapColorLayouts {
                    vertex_layout: p.vertex_layout,
                    object_layout: &p.object_layout,
                    packed_layout: p.packed.as_ref().map(|pk| &pk.layout),
                    storage_layout: p.storage.as_ref().map(|st| &st.layout),
                    plane_layout: &cap_pl.plane_layout,
                    quad_layout: &cap_pl.quad_layout,
                    globals_layout: &globals.layout,
                    use_either_flat: use_either,
                },
            );
        }
        let cache_key = SectionCapCacheKey {
            camera: ctx.camera.clone(),
            logical_size: ctx.logical_size,
            dpi_scale_bits: ctx.dpi_scale.to_bits(),
            geometry_rev: self.revision.geometry_only(),
            use_storage,
            config: self.section_caps,
            colors: self.section_cap_colors,
        };
        if self
            .views
            .get(view_index)
            .and_then(|v| v.section_caps.as_ref())
            .is_some_and(|vc| vc.cache_key.as_ref() == Some(&cache_key))
        {
            return;
        }

        let (bounds, untrusted) = self.cap_scene_bounds();
        let mut visible_planes = compute_visible_cap_planes(
            ctx.camera,
            bounds,
            untrusted,
            ctx.dpi_scale,
            self.section_caps,
        );
        if visible_planes.is_empty() {
            if let Some(caps) = self
                .views
                .get_mut(view_index)
                .and_then(|v| v.section_caps.as_mut())
            {
                caps.clear_active();
            }
            return;
        }
        let Some(p) = self.pipelines.as_ref() else {
            return;
        };
        let Some(cap_pl) = self.section_cap_pipelines.as_ref() else {
            return;
        };
        let dynamic_uniforms = p.dynamic_uniforms;
        let packed_layout = p.packed.as_ref().map(|pk| &pk.layout);

        // Ensure 32-chunk hierarchical AABB groups are populated so plane-crossing + frustum
        // culling skips 90%+ of un-cut chunks in microseconds on large BIM scenes.
        let group_count = self.chunks.len().div_ceil(SECTION_GROUP_SIZE);
        if self.section_groups.len() != group_count {
            self.section_groups.resize_with(group_count, || None);
        }
        for (group_idx, chunks) in self.chunks.chunks(SECTION_GROUP_SIZE).enumerate() {
            if let Some(slot) = self.section_groups.get_mut(group_idx)
                && slot.is_none()
            {
                let mut bounds = SectionGroup::default();
                for chunk in chunks.iter().flatten() {
                    if chunk.section_bounds_trusted {
                        bounds.include(chunk.origin, chunk.placed_bounds());
                    } else if chunk.vertex_count != 0 || chunk.edge_count != 0 {
                        bounds.mark_untrusted();
                    }
                }
                *slot = Some(bounds);
            }
        }

        let cam_pos = ctx.camera.position_3d();
        let projection = ctx.camera.view_proj_relative(ctx.logical_size);
        let frustum = iletki_core::Frustum::from_view_proj_reverse_z(projection);
        let Some(view) = self.views.get_mut(view_index) else {
            return;
        };
        let view_caps = view
            .section_caps
            .get_or_insert_with(|| ViewSectionCaps::new(ctx.device, cap_pl, dynamic_uniforms));
        view_caps.use_storage = use_storage;
        // The chunk-coloured fill reads its face-colour weight from the quad's spare lane.
        let face_weight = match self.section_cap_colors {
            SectionCapColors::FromChunk { weight } if cap_pl.colors.is_some() => weight,
            _ => 0.0,
        };
        for (_, _, quad) in &mut visible_planes {
            quad.hatch_phase[2] = face_weight;
        }
        view_caps.upload_planes(ctx.queue, &visible_planes);
        view_caps.clear_draws();

        let chunks = &self.chunks;
        let materials = &self.materials;
        let groups = &self.section_groups;

        for (slot, (plane, _, _)) in visible_planes.iter().enumerate() {
            let direct_start = view_caps.direct_chunks.len();
            if use_storage {
                let mut storage_entries = Vec::new();
                for (group_idx, group_chunks) in chunks.chunks(SECTION_GROUP_SIZE).enumerate() {
                    if let Some(Some(group)) = groups.get(group_idx) {
                        if group.outside_frustum(&frustum, cam_pos) {
                            continue;
                        }
                        if let Some(gb) = group.world_bounds()
                            && !plane_crosses_bounds(*plane, gb)
                        {
                            continue;
                        }
                    }
                    let base = group_idx * SECTION_GROUP_SIZE;
                    for (local_idx, entry) in group_chunks.iter().enumerate() {
                        let Some(chunk) = entry else { continue };
                        // Unclipped chunks are not cut, so they have no cap.
                        if !chunk.visible
                            || chunk.vertex_count == 0
                            || chunk.clip_exempt
                            || Self::chunk_is_translucent(chunk, materials)
                        {
                            continue;
                        }
                        let placed = chunk.placed_bounds();
                        if chunk.section_bounds_trusted && !placed.is_empty() {
                            let world = Bounds3::from_corners(
                                chunk.origin + placed.min,
                                chunk.origin + placed.max,
                            );
                            if !world.is_empty()
                                && (!plane_crosses_bounds(*plane, world)
                                    || !frustum.intersects_bounds_world(world, cam_pos))
                            {
                                continue;
                            }
                        }
                        let Some(geometry) = chunk.vertex_buf.as_ref() else {
                            continue;
                        };
                        let chunk_idx = base + local_idx;
                        if geometry.is_direct() {
                            view_caps.push_direct(
                                chunk_idx,
                                chunk.object_uniforms((chunk.origin - cam_pos).to_f32()),
                            );
                        } else {
                            storage_entries.push((chunk_idx, geometry));
                        }
                    }
                }
                if let Some(dst) = view_caps.plane_storage.get_mut(slot) {
                    dst.rebuild_unordered(ctx.device, ctx.queue, storage_entries.into_iter());
                }
            } else {
                for (group_idx, group_chunks) in chunks.chunks(SECTION_GROUP_SIZE).enumerate() {
                    if let Some(Some(group)) = groups.get(group_idx) {
                        if group.outside_frustum(&frustum, cam_pos) {
                            continue;
                        }
                        if let Some(gb) = group.world_bounds()
                            && !plane_crosses_bounds(*plane, gb)
                        {
                            continue;
                        }
                    }
                    let base = group_idx * SECTION_GROUP_SIZE;
                    for (local_idx, entry) in group_chunks.iter().enumerate() {
                        let Some(chunk) = entry else { continue };
                        // Unclipped chunks are not cut, so they have no cap.
                        if !chunk.visible
                            || chunk.vertex_count == 0
                            || chunk.clip_exempt
                            || Self::chunk_is_translucent(chunk, materials)
                        {
                            continue;
                        }
                        let placed = chunk.placed_bounds();
                        if chunk.section_bounds_trusted && !placed.is_empty() {
                            let world = Bounds3::from_corners(
                                chunk.origin + placed.min,
                                chunk.origin + placed.max,
                            );
                            if !world.is_empty()
                                && (!plane_crosses_bounds(*plane, world)
                                    || !frustum.intersects_bounds_world(world, cam_pos))
                            {
                                continue;
                            }
                        }
                        let Some(geometry) = chunk.vertex_buf.as_ref() else {
                            continue;
                        };
                        let chunk_idx = base + local_idx;
                        let uniforms = chunk.object_uniforms((chunk.origin - cam_pos).to_f32());
                        if packed_layout.is_some() && !geometry.is_direct() {
                            if let Some(dst) = view_caps.plane_fallback_packed.get_mut(slot) {
                                dst.push(geometry, uniforms, chunk_idx);
                            }
                        } else {
                            view_caps.push_direct(chunk_idx, uniforms);
                        }
                    }
                }
                if let Some(layout) = packed_layout
                    && let Some(dst) = view_caps.plane_fallback_packed.get_mut(slot)
                    && dst.has_packed()
                {
                    dst.upload(ctx.device, layout, ctx.queue);
                }
            }
            let direct_end = view_caps.direct_chunks.len();
            view_caps.set_plane_direct_range(slot, direct_start..direct_end);
        }
        view_caps.upload_direct_uniforms(ctx.device, ctx.queue, &p.object_layout);
        view_caps.cache_key = Some(cache_key);
    }

    fn prepare_style<W>(&mut self, ctx: &PrepareCtx<'_, W>, view_index: usize) {
        if !self.uses_style_pipelines() {
            return;
        }
        let Some(p) = self.pipelines.as_ref() else {
            return;
        };
        let has_storage = p.storage.is_some();
        let has_packed = p.packed.is_some();
        if !self
            .style_pipelines
            .as_ref()
            .is_some_and(|sp| sp.matches(ctx, has_storage, has_packed))
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.style_pipelines");
            let use_either = p.flat_support.is_some_and(|s| s.use_either)
                || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            let _depth = crate::shading::depth_write::scope(p.depth_write);
            let _bias = crate::shading::face_bias::scope(p.face_bias);
            self.style_pipelines = Some(StylePipelines::build(
                ctx,
                p.vertex_layout,
                &p.object_layout,
                p.packed.as_ref().map(|pk| &pk.layout),
                p.storage.as_ref().map(|st| &st.layout),
                p.flat_support.is_some(),
                use_either,
                true,
            ));
            self.style_pipelines_unclipped = None;
            let active_id = self.active_pipelines_id;
            for v in &mut self.views {
                if v.pipelines_id == active_id {
                    v.style_uniform = None;
                }
            }
        }
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        // Chunks sections never cut draw with an unclipped copy of the direct style pipelines,
        // compiled only while such chunks are drawn with clip planes active.
        if has_clip_planes
            && self.clip_exempt_chunks > 0
            && self.style_pipelines_unclipped.is_none()
        {
            let use_either = p.flat_support.is_some_and(|s| s.use_either)
                || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            let _depth = crate::shading::depth_write::scope(p.depth_write);
            let _bias = crate::shading::face_bias::scope(p.face_bias);
            self.style_pipelines_unclipped = Some(StylePipelines::build(
                ctx,
                p.vertex_layout,
                &p.object_layout,
                None,
                None,
                p.flat_support.is_some(),
                use_either,
                false,
            ));
        }
        let creases = self.visual_style == VisualStyle::Technical && self.has_edgeless_faces();
        let Some(sp) = self.style_pipelines.as_ref() else {
            return;
        };
        let face_u =
            StyleUniform::for_faces(self.visual_style, self.diagnostic_view, has_clip_planes);
        let edge_u = StyleUniform::for_edges(self.visual_style, has_clip_planes);
        let tech_edge_u = (self.visual_style == VisualStyle::Technical
            && !self.diagnostic_view.is_active()
            && sp.tech_edges.is_some())
        .then(|| {
            TechEdgeUniform::from_camera(
                ctx.camera,
                ctx.logical_size,
                ctx.active_px,
                ctx.msaa_samples,
                ctx.color_format,
                creases,
            )
        })
        .flatten();
        if let Some(view) = self.views.get_mut(view_index) {
            let uniform = view
                .style_uniform
                .get_or_insert_with(|| ViewStyleUniform::new(ctx.device, &sp.style_layout));
            uniform.update(ctx.queue, face_u, edge_u);
            uniform.update_tech_edges(ctx.device, ctx.queue, tech_edge_u);
        }
    }

    fn prepare_oit<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        view_index: usize,
        use_storage: bool,
        oit_active: bool,
    ) {
        if !oit_active {
            let had_any = self.oit_pipelines.is_some()
                || self.stashed_pipelines.iter().any(|s| s.oit.is_some());
            if had_any {
                self.oit_pipelines = None;
                for stashed in &mut self.stashed_pipelines {
                    stashed.oit = None;
                }
                self.shared_oit_draws.clear();
                self.shared_oit_paged.clear();
                self.shared_oit_direct.clear();
                self.shared_oit_rev = 0;
                self.shared_oit_mode = 0;
                for v in &mut self.views {
                    v.oit = None;
                }
            } else if let Some(view) = self.views.get_mut(view_index) {
                view.oit = None;
            }
            return;
        }

        let Some(p) = self.pipelines.as_ref() else {
            return;
        };
        let has_storage = p.storage.is_some();
        let has_custom_materials = self.materials.has_custom_materials();
        let storage_mat_layout = has_custom_materials
            .then(|| {
                p.materials
                    .as_ref()
                    .and_then(|m| m.storage.as_ref())
                    .map(|s| &s.layout)
            })
            .flatten();
        let has_storage_materials = storage_mat_layout.is_some();
        let has_packed = p.packed.is_some();
        if !self
            .oit_pipelines
            .as_ref()
            .is_some_and(|op| op.matches(ctx, has_storage, has_storage_materials, has_packed))
        {
            let use_either = p.flat_support.is_some_and(|s| s.use_either)
                || ctx.device.adapter_info().backend == wgpu::Backend::Gl;
            self.oit_pipelines = Some(OitPipelines::build(
                ctx,
                p.vertex_layout,
                &p.object_layout,
                p.packed.as_ref().map(|pk| &pk.layout),
                p.storage.as_ref().map(|st| &st.layout),
                storage_mat_layout,
                &p.globals_layout,
                p.custom_lighting,
                p.dynamic_uniforms,
                p.flat_support.is_some(),
                use_either,
            ));
            let active_id = self.active_pipelines_id;
            for v in &mut self.views {
                if v.pipelines_id == active_id {
                    v.oit = None;
                }
            }
        }
        let defer_composite = self
            .views
            .get(view_index)
            .is_some_and(|v| self.defer_oit_composite_for_view(v));
        if let Some(oit_pl) = self.oit_pipelines.as_mut() {
            if defer_composite {
                oit_pl.ensure_composite_resolved(ctx);
            }
            if ctx.selection_id_attachment() {
                oit_pl.ensure_select(
                    ctx,
                    p.vertex_layout,
                    &p.object_layout,
                    p.storage.as_ref().map(|st| &st.layout),
                    &p.globals_layout,
                );
            }
        }
        let Some(oit_pl) = self.oit_pipelines.as_ref() else {
            return;
        };
        let dynamic_uniforms = p.dynamic_uniforms;
        let is_xray = self.is_xray_active();
        let desired_mode: u8 = if is_xray { 2 } else { 1 };

        if use_storage
            && (self.shared_oit_rev != self.geometry_revision
                || self.shared_oit_mode != desired_mode)
        {
            self.shared_oit_direct.clear();
            self.shared_oit_paged.clear();
            let chunks = &self.chunks;
            let materials = &self.materials;
            let direct = &mut self.shared_oit_direct;
            let paged = &mut self.shared_oit_paged;
            let packed_iter = chunks.iter().enumerate().filter_map(|(slot, entry)| {
                let chunk = entry.as_ref()?;
                if chunk.vertex_count == 0 {
                    return None;
                }
                if !is_xray && !Self::chunk_is_translucent(chunk, materials) {
                    return None;
                }
                let geometry = chunk.vertex_buf.as_ref()?;
                if geometry.is_direct() {
                    direct.push(slot);
                    return None;
                }
                if matches!(geometry, VertexRange::Paged(_)) {
                    let mut draws = StorageDraws::default();
                    draws.push(geometry, slot);
                    paged.push((slot, draws));
                    return None;
                }
                Some((slot, geometry))
            });
            self.shared_oit_draws
                .rebuild_unordered(ctx.device, ctx.queue, packed_iter);
            self.shared_oit_rev = self.geometry_revision;
            self.shared_oit_mode = desired_mode;
        }

        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let global_flags = u32::from(is_xray) | (u32::from(has_clip_planes) << 1);
        let global_u = OitGlobalUniform {
            xray_opacity: self.xray_opacity,
            flags: global_flags,
            _pad: [0, 0],
        };
        let cam_pos = ctx.camera.position_3d();
        let Some(view) = self.views.get_mut(view_index) else {
            return;
        };
        let view_oit = view
            .oit
            .get_or_insert_with(|| ViewOitState::new(ctx.device, oit_pl, dynamic_uniforms));
        view_oit.active = true;
        view_oit.use_storage = use_storage;
        view_oit.use_materials = has_storage_materials;
        view_oit.update_global(ctx.queue, global_u);
        view_oit.clear_draws();

        let make_direct_meta = |chunk: &ChunkEntry| -> OitDirectUniform {
            let mat_gpu = self
                .materials
                .get(chunk.material_id)
                .unwrap_or(Material3D::DEFAULT)
                .to_gpu();
            OitDirectUniform {
                material: mat_gpu,
                chunk_opacity: chunk.opacity,
                chunk_flags: u32::from(chunk.ghost),
                xray_opacity: self.xray_opacity,
                // Bit 1 applies the section planes: unclipped chunks leave it clear.
                global_flags: if chunk.clip_exempt {
                    global_flags & !2
                } else {
                    global_flags
                },
            }
        };

        if use_storage {
            for &chunk_idx in &self.shared_oit_direct {
                if let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                    && chunk.visible
                    && chunk.vertex_count != 0
                {
                    view_oit.push_direct(
                        chunk_idx,
                        chunk.object_uniforms((chunk.origin - cam_pos).to_f32()),
                        make_direct_meta(chunk),
                    );
                }
            }
            view_oit.upload_direct(
                ctx.device,
                ctx.queue,
                &p.object_layout,
                &oit_pl.direct_meta_layout,
            );
        } else {
            let projection = ctx.camera.view_proj_relative(ctx.logical_size);
            let frustum = iletki_core::Frustum::from_view_proj_reverse_z(projection);
            let packed_layout = (!ctx.selection_id_attachment())
                .then(|| p.packed.as_ref().map(|pk| &pk.layout))
                .flatten();
            view_oit.update_packed_meta(
                ctx.queue,
                OitDirectUniform {
                    material: Material3D::DEFAULT.to_gpu(),
                    chunk_opacity: 1.0,
                    chunk_flags: 0,
                    xray_opacity: self.xray_opacity,
                    global_flags,
                },
            );
            for (chunk_idx, entry) in self.chunks.iter().enumerate() {
                let Some(chunk) = entry else { continue };
                if !chunk.visible || chunk.vertex_count == 0 {
                    continue;
                }
                if !is_xray && !Self::chunk_is_translucent(chunk, &self.materials) {
                    continue;
                }
                let placed = chunk.placed_bounds();
                if chunk.section_bounds_trusted && !placed.is_empty() {
                    let world =
                        Bounds3::from_corners(chunk.origin + placed.min, chunk.origin + placed.max);
                    if !world.is_empty() && !frustum.intersects_bounds_world(world, cam_pos) {
                        continue;
                    }
                }
                let Some(geometry) = chunk.vertex_buf.as_ref() else {
                    continue;
                };
                let uniforms = chunk.object_uniforms((chunk.origin - cam_pos).to_f32());
                let needs_per_chunk_meta = chunk.material_id != MaterialId::DEFAULT
                    || chunk.ghost
                    || chunk.opacity < 0.999
                    || chunk.clip_exempt;
                if packed_layout.is_some() && !geometry.is_direct() && !needs_per_chunk_meta {
                    view_oit.fallback_packed.push(geometry, uniforms, chunk_idx);
                } else {
                    view_oit.push_direct(chunk_idx, uniforms, make_direct_meta(chunk));
                }
            }
            if let Some(layout) = packed_layout
                && view_oit.fallback_packed.has_packed()
            {
                view_oit
                    .fallback_packed
                    .upload(ctx.device, layout, ctx.queue);
            }
            view_oit.upload_direct(
                ctx.device,
                ctx.queue,
                &p.object_layout,
                &oit_pl.direct_meta_layout,
            );
        }
    }

    fn prepare_gtao<W>(&mut self, ctx: &PrepareCtx<'_, W>, view_index: usize) {
        if !self.gtao.enabled || self.gtao_suppressed() || self.gtao.intensity <= 0.0 {
            if self.gtao_pipelines.is_some() {
                self.gtao_pipelines = None;
                for v in &mut self.views {
                    v.gtao = None;
                }
            } else if let Some(view) = self.views.get_mut(view_index) {
                view.gtao = None;
            }
            return;
        }
        if !gtao::supports_gtao(ctx.device, ctx.depth_format, ctx.msaa_samples) {
            if let Some(view) = self.views.get_mut(view_index) {
                view.gtao = None;
            }
            return;
        }
        let Some(uniform) = GtaoUniform::from_camera(
            ctx.camera,
            ctx.logical_size,
            ctx.active_px,
            ctx.msaa_samples,
            self.gtao,
        ) else {
            if let Some(view) = self.views.get_mut(view_index)
                && let Some(g) = view.gtao.as_mut()
            {
                g.active = false;
            }
            return;
        };
        if !self
            .gtao_pipelines
            .as_ref()
            .is_some_and(|gp| gp.matches(ctx))
        {
            self.gtao_pipelines = Some(GtaoPipelines::build(ctx));
            for v in &mut self.views {
                v.gtao = None;
            }
        }
        if let Some(view) = self.views.get_mut(view_index) {
            let state = view
                .gtao
                .get_or_insert_with(|| ViewGtaoState::new(ctx.device));
            state.active = true;
            state.update(ctx.queue, uniform);
        }
    }

    fn prepare_sorted_alpha<W>(
        &mut self,
        ctx: &PrepareCtx<'_, W>,
        view_index: usize,
        use_storage: bool,
        sorted_alpha_active: bool,
    ) {
        if !sorted_alpha_active {
            if let Some(sa) = self
                .views
                .get_mut(view_index)
                .and_then(|v| v.sorted_alpha.as_mut())
            {
                sa.clear();
            }
            return;
        }
        let Some(primary) = self.pipelines.as_ref() else {
            return;
        };
        let has_custom_materials = self.materials.has_custom_materials();
        let shared_direct_mat = primary
            .materials
            .as_ref()
            .map(|m| m.direct_material_layout.clone());
        let shared_storage_mat = primary
            .materials
            .as_ref()
            .and_then(|m| m.storage.as_ref())
            .map(|s| s.layout.clone());
        let object_layout = primary.object_layout.clone();
        let vertex_layout = primary.vertex_layout;
        let sa_pl = self
            .sorted_alpha_pipelines
            .get_or_insert_with(|| primary.new_depth_read_only_sharing_layouts());

        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let use_select = ctx.selection_id_attachment();
        let view_section_aa = self
            .views
            .get(view_index)
            .is_some_and(|v| v.use_antialiased_section);
        let cam_pos = ctx.camera.position_3d();
        let cam_fwd = ctx.camera.forward_3d();
        let view_proj = ctx.camera.view_proj_relative(ctx.logical_size);
        let frustum = iletki_core::Frustum::from_view_proj_reverse_z(view_proj);
        let section_volume =
            (!ctx.camera.clip_planes().is_empty()).then(|| SectionVolume::new(ctx.camera));

        let Some(view) = self.views.get_mut(view_index) else {
            return;
        };
        let sa = view.ensure_sorted_alpha();
        sa.clear();
        sa.use_storage = use_storage;

        for (chunk_idx, entry) in self.chunks.iter().enumerate() {
            let Some(chunk) = entry else { continue };
            if !chunk.visible
                || chunk.vertex_count == 0
                || !Self::chunk_is_translucent(chunk, &self.materials)
            {
                continue;
            }
            if chunk.vertex_buf.is_none() {
                continue;
            }
            let placed = chunk.placed_bounds();
            if chunk.section_bounds_trusted && !placed.is_empty() {
                let bounds =
                    Bounds3::from_corners(chunk.origin + placed.min, chunk.origin + placed.max);
                if !bounds.is_empty() && !frustum.intersects_bounds_world(bounds, cam_pos) {
                    continue;
                }
                let offset = (chunk.origin - cam_pos).to_f32();
                if section_volume
                    .as_ref()
                    .is_some_and(|sv| sv.excludes(placed, offset))
                {
                    continue;
                }
            }
            let center = if placed.is_empty() {
                chunk.origin
            } else {
                chunk.origin + (placed.min + placed.max) * 0.5
            };
            let dist = (center - cam_pos).dot(cam_fwd);
            let sort_key = if dist.is_finite() { dist } else { 0.0 };
            sa.sort_scratch.push((sort_key, chunk_idx));
        }
        if sa.sort_scratch.is_empty() {
            return;
        }
        // Sort farthest-to-nearest (descending view-forward depth), deterministic tie-break.
        sa.sort_scratch
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut need_direct = false;
        let mut need_storage = false;
        let mut need_repeated = false;
        let mut need_smooth = false;
        let mut need_flat = false;
        let mut has_clip_exempt = false;

        let sorted_indices: Vec<usize> = sa.sort_scratch.iter().map(|&(_, idx)| idx).collect();
        for chunk_idx in sorted_indices {
            let Some(Some(chunk)) = self.chunks.get(chunk_idx) else {
                continue;
            };
            let Some(geometry) = chunk.vertex_buf.as_ref() else {
                continue;
            };
            if geometry.is_flat() {
                need_flat = true;
            } else {
                need_smooth = true;
            }
            if chunk.clip_exempt {
                has_clip_exempt = true;
            }
            let is_direct = !use_storage || geometry.is_direct();
            if is_direct {
                need_direct = true;
                let draw_idx = sa.direct.len();
                let uniforms = chunk.object_uniforms((chunk.origin - cam_pos).to_f32());
                sa.direct.push(PreparedObject {
                    chunk: chunk_idx,
                    section_culled: false,
                    bridge_section_gap: false,
                    direct_slot: Some(sa.direct_uniforms.len()),
                    uniforms,
                });
                sa.direct_uniforms.push(uniforms);
                if use_storage {
                    sa.draws.push_color(geometry, draw_idx, false, false, false);
                }
            } else {
                if geometry.repeats() || matches!(geometry, VertexRange::Paged(_)) {
                    need_repeated = true;
                } else {
                    need_storage = true;
                }
                sa.draws.push_color(geometry, 0, false, false, true);
            }
        }
        if use_storage {
            sa.draws.upload_proto_buffers(ctx.device, ctx.queue);
        }
        if !sa.direct_uniforms.is_empty() {
            sa.upload(ctx.device, ctx.queue, &object_layout);
        }
        sa.active = true;

        if has_custom_materials {
            sa_pl.ensure_materials_with_shared_layouts(
                ctx,
                use_select,
                shared_direct_mat.as_ref(),
                shared_storage_mat.as_ref(),
            );
            if need_repeated
                && let Some(mat_storage) = sa_pl
                    .materials
                    .as_mut()
                    .and_then(|mats| mats.storage.as_mut())
            {
                let _depth = crate::shading::depth_write::scope(false);
                let _bias = crate::shading::face_bias::scope(0);
                mat_storage.ensure_repeated(ctx, vertex_layout);
            }
        }
        let demand = crate::shading::PipelineDemand {
            has_clip_planes,
            antialiased_section: view_section_aa,
            picking: false,
            use_select,
            has_selection: false,
            has_clip_exempt,
            need_color_faces: true,
            need_color_edges: false,
            need_non_cull_faces: true,
            need_cull_faces: false,
            has_smooth_faces: need_smooth,
            has_flat_faces: need_flat,
            need_direct_faces: need_direct,
            need_direct_edges: false,
            need_direct_pick: false,
            need_direct_object_pick: false,
            need_uniform_color_faces: false,
            need_packed_faces: false,
            need_packed_edges: false,
            need_packed_pick: false,
            need_storage_faces: need_storage,
            need_storage_edges: false,
            need_storage_pick: false,
            need_repeated_faces: need_repeated,
            need_repeated_edges: false,
            need_repeated_mask: false,
        };
        sa_pl.ensure_for_demand(ctx, demand);
    }

    fn paint_sorted_alpha<W>(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        let Some(view) = self
            .views
            .iter()
            .find(|view| view.id == ctx.viewport_id && !view.picking)
        else {
            return;
        };
        let Some(sa) = view.sorted_alpha.as_ref().filter(|s| s.active) else {
            return;
        };
        let Some(sp) = self.sorted_alpha_pipelines_for_view(view) else {
            return;
        };
        if let Some(globals_bg) = self.view_globals_bg(view) {
            pass.set_bind_group(3, globals_bg, &[]);
        }
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let aa = view.use_antialiased_section;
        let use_select = ctx.selection_id_attachment();
        let use_materials = self.materials.has_custom_materials();

        let (lit, lit_flat) = if use_select {
            let Some(sel) = &sp.select else {
                return;
            };
            if !has_clip_planes {
                (sel.lit_unclipped.as_ref(), sel.lit_flat_unclipped.as_ref())
            } else if aa && sp.section_aa.is_some() {
                sel.section
                    .as_ref()
                    .map_or((None, None), |s| (s.lit.as_ref(), s.lit_flat.as_ref()))
            } else {
                (sel.lit.as_ref(), sel.lit_flat.as_ref())
            }
        } else if !has_clip_planes {
            (sp.lit_unclipped.as_ref(), sp.lit_flat_unclipped.as_ref())
        } else if aa && sp.section_aa.is_some() {
            sp.section
                .as_ref()
                .map_or((None, None), |s| (s.lit.as_ref(), s.lit_flat.as_ref()))
        } else {
            (sp.lit.as_ref(), sp.lit_flat.as_ref())
        };
        let (lit_unclipped, lit_flat_unclipped) = if use_select {
            let Some(sel) = &sp.select else {
                return;
            };
            (sel.lit_unclipped.as_ref(), sel.lit_flat_unclipped.as_ref())
        } else {
            (sp.lit_unclipped.as_ref(), sp.lit_flat_unclipped.as_ref())
        };
        let direct_mat = use_materials
            .then(|| {
                let mats = sp.materials.as_ref()?;
                let set = if use_select {
                    mats.direct_select.as_ref()?
                } else {
                    &mats.direct
                };
                let (s, f) = set.select(has_clip_planes, aa, false);
                Some((s, f, &set.unclipped, set.flat_unclipped.as_ref()))
            })
            .flatten();

        let draw_direct = |pass: &mut wgpu::RenderPass<'_>, draw_idx: usize| {
            let Some(object) = sa.direct.get(draw_idx) else {
                return;
            };
            let Some(Some(chunk)) = self.chunks.get(object.chunk) else {
                return;
            };
            if !chunk.visible {
                return;
            }
            let Some(geometry) = chunk.vertex_buf.as_ref() else {
                return;
            };
            if !sa.bind(pass, draw_idx, sp.dynamic_uniforms) {
                return;
            }
            let is_flat = geometry.is_flat();
            let exempt = has_clip_planes && chunk.clip_exempt;
            let custom_mat = chunk.material_id != MaterialId::DEFAULT;
            if custom_mat
                && let Some((mat_s, mat_f, mat_u, mat_fu)) = direct_mat
                && self.materials.bind_direct(pass, chunk.material_id)
            {
                let pl = if exempt {
                    if is_flat {
                        mat_fu.unwrap_or(mat_u)
                    } else {
                        mat_u
                    }
                } else if is_flat {
                    mat_f.unwrap_or(mat_s)
                } else {
                    mat_s
                };
                pass.set_pipeline(pl);
            } else {
                let Some(pl) = (if exempt {
                    if is_flat {
                        lit_flat_unclipped.or(lit_unclipped)
                    } else {
                        lit_unclipped
                    }
                } else if is_flat {
                    lit_flat.or(lit)
                } else {
                    lit
                }) else {
                    return;
                };
                pass.set_pipeline(pl);
            }
            let slot_id = if use_select && chunk.has_picks {
                u32::try_from(object.chunk.saturating_add(1)).unwrap_or(0)
            } else {
                0
            };
            geometry.draw_direct_instance(pass, chunk.vertex_count, slot_id);
        };

        if sa.use_storage {
            if use_materials
                && let Some(storage_mat_bg) = view
                    .storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::material_bind_group)
                && let Some(mat_storage) = sp.materials.as_ref().and_then(|m| m.storage.as_ref())
            {
                let ((color, flat), rep) = if use_select {
                    mat_storage
                        .select
                        .as_ref()
                        .map_or(((None, None), None), |sel| {
                            (
                                sel.select_color(has_clip_planes, aa),
                                sel.select_repeated(has_clip_planes, aa),
                            )
                        })
                } else {
                    (
                        mat_storage.select_color(has_clip_planes, aa),
                        mat_storage.select_repeated(has_clip_planes, aa),
                    )
                };
                let paint_pipelines = PaintPipelines {
                    smooth: color.and_then(|c| c.faces.as_ref()),
                    flat,
                    repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
                    repeated_flat: rep.and_then(|(_, f)| f),
                    repeated_slots: None,
                    cull: None,
                };
                sa.draws.paint_with_paged(
                    pass,
                    storage_mat_bg,
                    &paint_pipelines,
                    gpu_cull::PagedRenderContext {
                        root: None,
                        expanded: Some(&self.paged_expanded_bufs),
                    },
                    draw_direct,
                );
                return;
            }
            if let Some(storage_bg) = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group)
            {
                let ((color, flat), rep) = if use_select {
                    sp.select
                        .as_ref()
                        .and_then(|sel| sel.storage.as_ref())
                        .map_or(((None, None), None), |st| {
                            (
                                st.select_color(has_clip_planes, aa),
                                st.select_repeated(has_clip_planes, aa),
                            )
                        })
                } else {
                    sp.storage.as_ref().map_or(((None, None), None), |st| {
                        (
                            st.select_color(has_clip_planes, aa),
                            st.select_repeated(has_clip_planes, aa)
                                .map(|(c, f, _)| (c, f)),
                        )
                    })
                };
                let paint_pipelines = PaintPipelines {
                    smooth: color.and_then(|c| c.faces.as_ref()),
                    flat,
                    repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
                    repeated_flat: rep.and_then(|(_, f)| f),
                    repeated_slots: None,
                    cull: None,
                };
                sa.draws.paint_with_paged(
                    pass,
                    storage_bg,
                    &paint_pipelines,
                    gpu_cull::PagedRenderContext {
                        root: None,
                        expanded: Some(&self.paged_expanded_bufs),
                    },
                    draw_direct,
                );
                return;
            }
        }
        for draw_idx in 0..sa.direct.len() {
            draw_direct(pass, draw_idx);
        }
    }

    /// Whether the depth prepass saves more shading in this view than its second geometry pass
    /// costs. The answer picks between two exact paths, so it affects only speed.
    fn depth_prepass_pays_off<W>(&mut self, ctx: &PrepareCtx<'_, W>) -> bool {
        // Only Vulkan promises invariant fragments across the two passes; elsewhere the prepass
        // stays opt-in. A pass over many chunks is GPU culling's job.
        if self.chunks.len() > overdraw::MAX_CHUNKS
            || ctx.device.adapter_info().backend != wgpu::Backend::Vulkan
        {
            return false;
        }
        let view_proj = ctx.camera.view_proj_relative(ctx.logical_size);
        let camera = ctx.camera.position_3d();
        let known = self
            .auto_prepass
            .iter()
            .position(|v| v.viewport == ctx.viewport_id);
        let last = known.and_then(|at| self.auto_prepass.get(at));
        if let Some(v) = last
            && v.geometry_revision == self.geometry_revision
            && v.view_proj == view_proj
            && v.camera == camera
            && v.active_px == ctx.active_px
        {
            return v.on;
        }
        let was_on = last.is_some_and(|v| v.on);
        if self.overdraw_revision != Some(self.geometry_revision) {
            self.overdraw_revision = Some(self.geometry_revision);
            self.overdraw.clear();
            let mut paged = 0_usize;
            for (chunk, areas) in self.chunks.iter().zip(&self.face_areas) {
                let Some(chunk) = chunk else { continue };
                if chunk.visible && chunk.vertex_count != 0 {
                    if matches!(chunk.vertex_buf, Some(VertexRange::Paged(_))) {
                        paged = paged.saturating_add(chunk.vertex_count as usize);
                    }
                    let placed = chunk.placed_bounds();
                    self.overdraw.push(
                        Bounds3::from_corners(chunk.origin + placed.min, chunk.origin + placed.max),
                        chunk.vertex_count,
                        overdraw::rotate_areas(*areas, chunk.rotation()),
                    );
                }
            }
            // GPU culling already drops what large chunks hide.
            if paged >= gpu_cull::MIN_CULLED_PAGE_ELEMENTS
                && ctx.supports_gpu_culling()
                && gpu_cull::supports(ctx.device)
            {
                self.overdraw.clear();
            }
        }
        let [w, h] = ctx.active_px.map(f64::from);
        let on = self.overdraw.pays_off(camera, view_proj, w * h, was_on);
        let answer = AutoPrepass {
            viewport: ctx.viewport_id,
            geometry_revision: self.geometry_revision,
            view_proj,
            camera,
            active_px: ctx.active_px,
            on,
        };
        match known.and_then(|at| self.auto_prepass.get_mut(at)) {
            Some(v) => *v = answer,
            None => self.auto_prepass.push(answer),
        }
        on
    }

    /// Lists the opaque faces near to far for the depth prepass, so the depth test rejects most of
    /// what lies behind before it is shaded and written. The prepass leaves the same depth in any
    /// order, and the colour pass keeps submission order, so ties resolve as without sorting.
    fn sort_depth_faces(
        chunks: &[Option<ChunkEntry>],
        materials: &MaterialTable,
        view: &mut ViewObjects,
        frustum: &iletki_core::Frustum,
        cam_pos: Vec3,
        mixed_culling: bool,
        skip_translucent: bool,
    ) {
        view.depth_keys.clear();
        for (index, chunk) in chunks.iter().enumerate() {
            let Some(chunk) = chunk else { continue };
            if !chunk.visible
                || chunk.vertex_count == 0
                || chunk.vertex_buf.is_none()
                || (skip_translucent && Self::chunk_is_translucent(chunk, materials))
            {
                continue;
            }
            let mut distance = 0.0;
            if chunk.section_bounds_trusted {
                let placed = chunk.placed_bounds();
                let bounds =
                    Bounds3::from_corners(chunk.origin + placed.min, chunk.origin + placed.max);
                if !bounds.is_empty() {
                    if !frustum.intersects_bounds_world(bounds, cam_pos) {
                        continue;
                    }
                    distance = iletki_wgpu::cull::bucket_distance_key(bounds, cam_pos).0;
                }
            }
            if view.depth_keys.len() == MAX_SORTED_DEPTH_CHUNKS {
                return;
            }
            view.depth_keys.push((distance, index));
        }
        view.depth_keys
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        view.depth_faces.clear();
        debug_assert!(view.draws.is_sorted_by_key(|o| o.chunk));
        let mut previous_cull = false;
        for &(_, index) in &view.depth_keys {
            let Some(Some(chunk)) = chunks.get(index) else {
                continue;
            };
            let Some(geometry) = chunk.vertex_buf.as_ref() else {
                continue;
            };
            let draw_index = if geometry.is_direct() {
                // Objects are listed by chunk index; culled chunks are not among them.
                let Ok(at) = view.draws.binary_search_by_key(&index, |o| o.chunk) else {
                    continue;
                };
                at
            } else {
                0
            };
            let cull = chunk.closed_solid && !Self::chunk_is_translucent(chunk, materials);
            if mixed_culling && cull != previous_cull {
                view.depth_faces.switch_face_culling(cull);
                previous_cull = cull;
            }
            view.depth_faces
                .push_color(geometry, draw_index, false, false, true);
        }
        view.depth_faces_ready = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn refresh_opaque_bundle<W>(
        ctx: &PrepareCtx<'_, W>,
        p: &ScenePipelines,
        view: &mut ViewObjects,
        geometry_rev: u64,
        pipelines_gen: u64,
        transforms_gen: u64,
        materials_gen: u64,
        use_materials: bool,
        has_clip_planes: bool,
        section_aa: bool,
        backface_cull: bool,
        draws_edges: bool,
        oit_active: bool,
        is_xray: bool,
        uses_style_pipelines: bool,
        globals_bg: Option<&wgpu::BindGroup>,
    ) {
        let can_bundle = view.retained_full_scene
            && !view.gpu_cull_active
            && !uses_style_pipelines
            && !is_xray
            && view.draws.is_empty()
            && view.storage_faces.can_record_bundle()
            && view.storage_edges.can_record_bundle()
            && (view.storage_faces.has_packed()
                || (draws_edges && view.has_edges && view.storage_edges.has_packed()));
        if !can_bundle {
            view.opaque_bundle = None;
            return;
        }
        let use_select = ctx.selection_id_attachment();
        let key = OpaqueBundleKey {
            geometry_rev,
            pipelines_gen,
            transforms_gen,
            materials_gen,
            use_materials,
            use_select,
            has_clip_planes,
            section_aa,
            backface_cull,
            draws_edges,
            oit_active,
            color_format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa_samples: ctx.msaa_samples,
        };
        if view
            .opaque_bundle
            .as_ref()
            .is_some_and(|(cached, _)| *cached == key)
        {
            return;
        }
        let needs_cull_pipeline = backface_cull || view.retained_mixed_culling;
        let storage_set = if use_materials {
            let mat_bg = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::material_bind_group);
            if use_select {
                p.materials
                    .as_ref()
                    .and_then(|m| m.storage.as_ref())
                    .and_then(|st| st.select.as_ref())
                    .zip(mat_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, section_aa),
                            pl.select_repeated(has_clip_planes, section_aa),
                            pl.select_cull_faces(has_clip_planes, needs_cull_pipeline),
                            bg,
                        )
                    })
            } else {
                p.materials
                    .as_ref()
                    .and_then(|m| m.storage.as_ref())
                    .zip(mat_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, section_aa),
                            pl.select_repeated(has_clip_planes, section_aa),
                            pl.select_cull_faces(has_clip_planes, needs_cull_pipeline),
                            bg,
                        )
                    })
            }
        } else {
            let storage_bg = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group);
            if use_select {
                p.select
                    .as_ref()
                    .and_then(|sel| sel.storage.as_ref())
                    .zip(storage_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, section_aa),
                            pl.select_repeated(has_clip_planes, section_aa),
                            pl.select_cull_faces(has_clip_planes, needs_cull_pipeline),
                            bg,
                        )
                    })
            } else {
                p.storage.as_ref().zip(storage_bg).map(|(pl, bg)| {
                    (
                        pl.select_color(has_clip_planes, section_aa),
                        pl.select_repeated(has_clip_planes, section_aa)
                            .map(|(c, f, _)| (c, f)),
                        pl.select_cull_faces(has_clip_planes, needs_cull_pipeline),
                        bg,
                    )
                })
            }
        };
        let Some(((color, flat), rep, cull_faces, storage_bg)) = storage_set else {
            view.opaque_bundle = None;
            return;
        };
        let single_fmt = [Some(ctx.color_format)];
        let mrt_fmt = [Some(ctx.color_format), Some(SELECTION_ID_FORMAT)];
        let color_formats: &[Option<wgpu::TextureFormat>] =
            if use_select { &mrt_fmt } else { &single_fmt };
        let mut enc =
            ctx.device
                .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: Some("iletki-3d static opaque bundle encoder"),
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
        if let Some(globals_bg) = view
            .globals
            .as_ref()
            .map(ViewGlobalsGpu::bind_group)
            .or(globals_bg)
        {
            enc.set_bind_group(3, globals_bg, &[]);
        }
        if view.storage_faces.has_packed() {
            let face_pipelines = PaintPipelines {
                smooth: color.and_then(|c| c.faces.as_ref()),
                flat,
                repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
                repeated_flat: rep.and_then(|(_, f)| f),
                repeated_slots: None,
                cull: cull_faces,
            }
            .for_faces(backface_cull);
            view.storage_faces
                .record_bundle(&mut enc, storage_bg, &face_pipelines);
        }
        if draws_edges && view.has_edges && view.storage_edges.has_packed() {
            let edge_pipelines = PaintPipelines {
                smooth: color.and_then(|c| c.edges.as_ref()),
                flat: None,
                repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.edges.as_ref())),
                repeated_flat: None,
                repeated_slots: None,
                cull: None,
            };
            view.storage_edges
                .record_bundle(&mut enc, storage_bg, &edge_pipelines);
        }
        let bundle = enc.finish(&wgpu::RenderBundleDescriptor {
            label: Some("iletki-3d static opaque bundle"),
        });
        view.opaque_bundle = Some((key, bundle));
    }

    fn sync_shared_selection(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        use_storage: bool,
    ) {
        if !use_storage && self.shared_storage_mask.has_packed() {
            self.shared_storage_mask.clear();
            self.shared_mask_rev = 0;
        }
        if self.selected_slots.is_empty() {
            if self.shared_mask_rev != self.selected_revision {
                self.shared_storage_mask.clear();
                self.shared_selected_envelope = None;
                self.shared_mask_rev = self.selected_revision;
                self.shared_mask_bounds_rev = self.selected_bounds_revision;
            }
            return;
        }
        let large_sel = self.selected_slots.len() > LARGE_SELECTION_ENVELOPE_THRESHOLD;
        let need_mask = use_storage && self.shared_mask_rev != self.selected_revision;
        let need_env = large_sel && self.shared_mask_bounds_rev != self.selected_bounds_revision;
        if !need_mask && !need_env {
            return;
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let _scope = iletki_wgpu::profiling::scope("scene.outline_mask_prepare");

        let mut env_bounds = Bounds3::EMPTY;
        let mut env_valid = true;
        let mut env_rel_min = [f32::INFINITY; 3];
        let mut env_rel_max = [f32::NEG_INFINITY; 3];
        let mut used_rel_env = false;
        let mut used_world_env = false;

        if need_mask {
            let mut fast_repeated = !self.repeated_face_pages.is_empty();
            if fast_repeated {
                self.repeated_mask_scratch.clear();
                let required = SELECT_META_VISIBLE | SELECT_META_HAS_VERTS;
                for slot in self.selected_slots.iter() {
                    let Some(&meta) = self.chunk_select_meta.get(slot) else {
                        continue;
                    };
                    if (meta.flags & required) != required {
                        continue;
                    }
                    if meta.repeated_face_page == u32::MAX {
                        fast_repeated = false;
                        break;
                    }
                    if let Ok(slot_u32) = u32::try_from(slot) {
                        self.repeated_mask_scratch
                            .push((meta.repeated_face_page, slot_u32));
                    }
                    if need_env && env_valid {
                        if (meta.flags & SELECT_META_BOUNDS_F32) != 0 {
                            env_rel_min[0] = env_rel_min[0].min(meta.bounds_rel[0]);
                            env_rel_min[1] = env_rel_min[1].min(meta.bounds_rel[1]);
                            env_rel_min[2] = env_rel_min[2].min(meta.bounds_rel[2]);
                            env_rel_max[0] = env_rel_max[0].max(meta.bounds_rel[3]);
                            env_rel_max[1] = env_rel_max[1].max(meta.bounds_rel[4]);
                            env_rel_max[2] = env_rel_max[2].max(meta.bounds_rel[5]);
                            used_rel_env = true;
                        } else if let Some(Some(chunk)) = self.chunks.get(slot) {
                            let placed = chunk.placed_bounds();
                            if placed.is_empty() || !chunk.origin.is_finite() {
                                env_valid = false;
                            } else {
                                env_bounds.include(chunk.origin + placed.min);
                                env_bounds.include(chunk.origin + placed.max);
                                used_world_env = true;
                            }
                        }
                    }
                }
            }
            if fast_repeated {
                self.shared_storage_mask.rebuild_repeated_only(
                    device,
                    queue,
                    &self.repeated_face_pages,
                    self.repeated_mask_scratch.iter().copied(),
                );
            } else {
                env_bounds = Bounds3::EMPTY;
                env_valid = true;
                used_rel_env = false;
                used_world_env = false;
                let chunks = &self.chunks;
                let selected = &self.selected_slots;
                let iter = selected.iter().filter_map(|slot| {
                    let chunk = chunks.get(slot)?.as_ref()?;
                    if !chunk.visible || chunk.vertex_count == 0 {
                        return None;
                    }
                    if need_env && env_valid {
                        let placed = chunk.placed_bounds();
                        if placed.is_empty() || !chunk.origin.is_finite() {
                            env_valid = false;
                        } else {
                            env_bounds.include(chunk.origin + placed.min);
                            env_bounds.include(chunk.origin + placed.max);
                            used_world_env = true;
                        }
                    }
                    let geometry = chunk.vertex_buf.as_ref()?;
                    Some((slot, geometry))
                });
                self.shared_storage_mask
                    .rebuild_unordered(device, queue, iter);
            }
            self.shared_mask_rev = self.selected_revision;
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            iletki_wgpu::profiling::count(
                "scene.outline_mask_draws",
                self.shared_storage_mask.count(),
            );
        } else if need_env {
            let required = SELECT_META_VISIBLE | SELECT_META_HAS_VERTS;
            for slot in self.selected_slots.iter() {
                let Some(&meta) = self.chunk_select_meta.get(slot) else {
                    continue;
                };
                if (meta.flags & required) != required {
                    continue;
                }
                if (meta.flags & SELECT_META_BOUNDS_F32) != 0 {
                    env_rel_min[0] = env_rel_min[0].min(meta.bounds_rel[0]);
                    env_rel_min[1] = env_rel_min[1].min(meta.bounds_rel[1]);
                    env_rel_min[2] = env_rel_min[2].min(meta.bounds_rel[2]);
                    env_rel_max[0] = env_rel_max[0].max(meta.bounds_rel[3]);
                    env_rel_max[1] = env_rel_max[1].max(meta.bounds_rel[4]);
                    env_rel_max[2] = env_rel_max[2].max(meta.bounds_rel[5]);
                    used_rel_env = true;
                } else if let Some(Some(chunk)) = self.chunks.get(slot) {
                    let placed = chunk.placed_bounds();
                    if placed.is_empty() || !chunk.origin.is_finite() {
                        env_valid = false;
                        break;
                    }
                    env_bounds.include(chunk.origin + placed.min);
                    env_bounds.include(chunk.origin + placed.max);
                    used_world_env = true;
                }
            }
        }

        if need_env {
            let anchor = self.transform_table.anchor();
            self.shared_selected_envelope = if !env_valid {
                None
            } else if used_rel_env && !used_world_env {
                let local = Bounds3::from_corners(
                    Vec3::new(
                        f64::from(env_rel_min[0]),
                        f64::from(env_rel_min[1]),
                        f64::from(env_rel_min[2]),
                    ),
                    Vec3::new(
                        f64::from(env_rel_max[0]),
                        f64::from(env_rel_max[1]),
                        f64::from(env_rel_max[2]),
                    ),
                );
                (!local.is_empty()).then_some((local, anchor))
            } else {
                if used_rel_env {
                    env_bounds.include(
                        anchor
                            + Vec3::new(
                                f64::from(env_rel_min[0]),
                                f64::from(env_rel_min[1]),
                                f64::from(env_rel_min[2]),
                            ),
                    );
                    env_bounds.include(
                        anchor
                            + Vec3::new(
                                f64::from(env_rel_max[0]),
                                f64::from(env_rel_max[1]),
                                f64::from(env_rel_max[2]),
                            ),
                    );
                }
                env_bounds.center().map(|center| {
                    let local =
                        Bounds3::from_corners(env_bounds.min - center, env_bounds.max - center);
                    (local, center)
                })
            };
            self.shared_mask_bounds_rev = self.selected_bounds_revision;
        }
    }

    fn prepare_packed_mask<W>(
        ctx: &PrepareCtx<'_, W>,
        layout: &wgpu::BindGroupLayout,
        chunks: &[Option<ChunkEntry>],
        selected_slots: &SelectionSet,
        view: &mut ViewObjects,
    ) -> bool {
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let _scope = iletki_wgpu::profiling::scope("scene.outline_mask_prepare");
        let selected = view.draws.iter().enumerate().filter_map(|(index, object)| {
            if !selected_slots.contains(object.chunk) {
                return None;
            }
            let chunk = chunks.get(object.chunk)?.as_ref()?;
            Some((index, object.uniforms, chunk.vertex_buf.as_ref()?))
        });
        if selected.clone().take(128).count() < 128 {
            return false;
        }
        view.mask.clear();
        for (index, uniforms, geometry) in selected {
            view.mask.push(geometry, uniforms, index);
        }
        view.mask.upload(ctx.device, layout, ctx.queue);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        iletki_wgpu::profiling::count("scene.outline_mask_draws", view.mask.counts().0);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_outline_mask<W>(
        &self,
        pipeline: Option<&wgpu::RenderPipeline>,
        unclipped: Option<&wgpu::RenderPipeline>,
        packed: Option<&wgpu::RenderPipeline>,
        storage: Option<&wgpu::RenderPipeline>,
        repeated_storage: Option<&wgpu::RenderPipeline>,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        let Some(view) = self
            .views
            .iter()
            .find(|view| view.id == ctx.viewport_id && !view.picking)
        else {
            return;
        };
        let Some(p) = self.pipelines_for_view(view) else {
            return;
        };
        let draw_direct = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
            let Some(direct_pl) = pipeline else {
                return;
            };
            if let Some(object) = view.draws.get(index)
                && self.selected_slots.contains(object.chunk)
                && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                && chunk.visible
                && let Some(vertices) = &chunk.vertex_buf
                && view.bind(pass, index, p.dynamic_uniforms)
            {
                // Chunks sections never cut keep their whole outline.
                if let Some(unclipped) = unclipped {
                    pass.set_pipeline(if chunk.clip_exempt {
                        unclipped
                    } else {
                        direct_pl
                    });
                }
                vertices.draw_direct(pass, chunk.vertex_count);
            }
        };
        if (storage.is_some() || repeated_storage.is_some())
            && let Some(storage_bg) = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group)
            && self.shared_storage_mask.has_packed()
        {
            self.shared_storage_mask.paint_position_only(
                pass,
                storage_bg,
                storage,
                repeated_storage,
                |pass, chunk_slot| {
                    if let Some(direct_pl) = pipeline
                        && let Some(draw_index) =
                            view.draws.iter().position(|d| d.chunk == chunk_slot)
                    {
                        pass.set_pipeline(direct_pl);
                        draw_direct(pass, draw_index);
                    }
                },
            );
        } else if let Some(packed) = packed
            && view.mask.has_packed()
        {
            let pipelines = PaintPipelines {
                smooth: Some(packed),
                flat: None,
                repeated_smooth: None,
                repeated_flat: None,
                repeated_slots: None,
                cull: None,
            };
            view.mask.paint(pass, &pipelines, false, |pass, index| {
                if let Some(direct_pl) = pipeline {
                    pass.set_pipeline(direct_pl);
                    draw_direct(pass, index);
                }
            });
        } else if let Some(direct_pl) = pipeline {
            pass.set_pipeline(direct_pl);
            for index in 0..view.draws.len() {
                draw_direct(pass, index);
            }
        }
    }

    fn paint_style_opaque(
        &self,
        p: &ScenePipelines,
        view: &ViewObjects,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let Some(sp) = self.style_pipelines_for_view(view) else {
            return;
        };
        let Some(style_u) = &view.style_uniform else {
            return;
        };
        let aa = view.use_antialiased_section;
        let sp_unclipped = self.style_pipelines_unclipped_for_view(view);
        let direct_set = sp.direct.variant(aa);
        let packed_set = sp.packed.as_ref().map(|set| set.variant(aa));
        let storage_set = sp.storage.as_ref().map(|set| set.variant(aa));
        let repeated_set = sp.storage_repeated.as_ref().map(|set| set.variant(aa));
        let is_overdraw = self.diagnostic_view == DiagnosticView::Overdraw;
        let is_wireframe = self.is_wireframe_active();
        let draw_faces = !is_wireframe || direct_set.wireframe_line.is_some();
        let draw_edges = self.draws_edges() && view.has_edges;

        let storage_bg = view
            .storage_binding
            .as_ref()
            .and_then(StorageViewBinding::bind_group);

        let face_bg = if is_wireframe {
            style_u.edge_bind_group()
        } else {
            style_u.face_bind_group()
        };

        if draw_faces {
            fn pick_style_face(
                set: &crate::style::StylePipelineSet,
                is_overdraw: bool,
                is_wireframe: bool,
            ) -> Option<(&wgpu::RenderPipeline, Option<&wgpu::RenderPipeline>)> {
                if is_overdraw {
                    Some((&set.overdraw, None))
                } else if is_wireframe {
                    set.wireframe_line.as_ref().map(|pl| (pl, None))
                } else {
                    Some((&set.opaque, set.opaque_flat.as_ref()))
                }
            }
            // Chunks sections never cut use the unclipped direct set, compiled while clip planes
            // are active and such chunks exist.
            let unclipped_faces =
                sp_unclipped.and_then(|u| pick_style_face(&u.direct, is_overdraw, is_wireframe));
            if let Some((direct_smooth, direct_flat)) =
                pick_style_face(direct_set, is_overdraw, is_wireframe)
            {
                let use_storage_faces = !is_wireframe
                    && storage_set.is_some()
                    && storage_bg.is_some()
                    && view.storage_faces.has_packed();
                let use_packed_faces = !is_wireframe
                    && !use_storage_faces
                    && packed_set.is_some()
                    && view.faces.has_packed();

                // Draw direct (or unbatched) faces first with `object_layout` at @group(1) so
                // switching @group(1) to storage/packed below never disturbs @group(2).
                let mut bound_direct_style = false;
                for index in 0..view.draws.len() {
                    if let Some(object) = view.draws.get(index)
                        && !object.section_culled
                        && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                        && chunk.visible
                        && !(is_wireframe && chunk.edge_buf.is_some())
                        && let Some(buffer) = &chunk.vertex_buf
                        && (!(use_storage_faces || use_packed_faces) || buffer.is_direct())
                        && view.bind(pass, index, p.dynamic_uniforms)
                    {
                        if !bound_direct_style {
                            pass.set_bind_group(2, face_bg, &[]);
                            bound_direct_style = true;
                        }
                        let (smooth, flat) = if chunk.clip_exempt
                            && let Some(unclipped) = unclipped_faces
                        {
                            unclipped
                        } else {
                            (direct_smooth, direct_flat)
                        };
                        let pl = if buffer.is_flat() {
                            flat.unwrap_or(smooth)
                        } else {
                            smooth
                        };
                        pass.set_pipeline(pl);
                        let slot = u32::try_from(object.chunk).unwrap_or(0);
                        buffer.draw_direct_instance(pass, chunk.vertex_count, slot);
                    }
                }

                if use_storage_faces
                    && let (Some(st_set), Some(st_bg)) = (storage_set, storage_bg)
                    && let Some((smooth, flat)) = pick_style_face(st_set, is_overdraw, is_wireframe)
                {
                    let rep =
                        repeated_set.and_then(|s| pick_style_face(s, is_overdraw, is_wireframe));
                    let pipes = PaintPipelines {
                        smooth: Some(smooth),
                        flat,
                        repeated_smooth: rep.map(|(s, _)| s),
                        repeated_flat: rep.and_then(|(_, f)| f),
                        repeated_slots: None,
                        cull: None,
                    };
                    pass.set_bind_group(2, face_bg, &[]);
                    view.storage_faces.paint_with_paged(
                        pass,
                        st_bg,
                        &pipes,
                        gpu_cull::PagedRenderContext {
                            root: None,
                            expanded: Some(&self.paged_expanded_bufs),
                        },
                        |_, _| {},
                    );
                } else if use_packed_faces
                    && let Some(pk_set) = packed_set
                    && let Some((smooth, flat)) = pick_style_face(pk_set, is_overdraw, is_wireframe)
                {
                    let pipes = PaintPipelines {
                        smooth: Some(smooth),
                        flat,
                        repeated_smooth: None,
                        repeated_flat: None,
                        repeated_slots: None,
                        cull: None,
                    };
                    pass.set_bind_group(2, face_bg, &[]);
                    view.faces.paint(pass, &pipes, false, |_, _| {});
                } else if is_wireframe
                    && let (Some(st_bg), Some(wire_pl)) = (
                        storage_bg,
                        repeated_set.and_then(|r| r.wireframe_line.as_ref()),
                    )
                {
                    let mut bound_wire = false;
                    let mut bound_page: Option<*const GeometryPage> = None;
                    for chunk in self.chunks.iter().flatten() {
                        if !chunk.visible || chunk.edge_buf.is_some() {
                            continue;
                        }
                        let Some(VertexRange::Paged(paged)) = &chunk.vertex_buf else {
                            continue;
                        };
                        if !bound_wire {
                            pass.set_pipeline(wire_pl);
                            pass.set_bind_group(1, st_bg, &[]);
                            pass.set_bind_group(2, face_bg, &[]);
                            bound_wire = true;
                        }
                        for slice in &paged.slices {
                            if slice.elements.end <= slice.elements.start {
                                continue;
                            }
                            let ptr = Arc::as_ptr(&slice.page);
                            if bound_page != Some(ptr) {
                                let Some(slot_binding) = slice.page.bind_vertices_with_expanded(
                                    pass,
                                    Some(&self.paged_expanded_bufs),
                                ) else {
                                    continue;
                                };
                                pass.set_vertex_buffer(slot_binding, slice.page.slots().slice(..));
                                if let Some(indices) = slice.page.indices() {
                                    pass.set_index_buffer(
                                        indices.slice(..),
                                        slice.page.index_format(),
                                    );
                                }
                                bound_page = Some(ptr);
                            }
                            if slice.page.indices().is_some() {
                                pass.draw_indexed(slice.elements.clone(), slice.base_vertex, 0..1);
                            } else {
                                pass.draw(slice.elements.clone(), 0..1);
                            }
                        }
                    }
                }
            }
        }

        if draw_edges {
            let edge_bg = style_u.edge_bind_group();
            let use_storage_edges =
                storage_set.is_some() && storage_bg.is_some() && view.storage_edges.has_packed();
            let use_packed_edges =
                !use_storage_edges && packed_set.is_some() && view.edges.has_packed();

            let mut bound_direct_edge = false;
            let mut edge_pipeline_unclipped: Option<bool> = None;
            for index in 0..view.draws.len() {
                if let Some(object) = view.draws.get(index)
                    && !object.section_culled
                    && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                    && chunk.visible
                    && let Some(buffer) = &chunk.edge_buf
                    && (!(use_storage_edges || use_packed_edges) || buffer.is_direct())
                    && view.bind(pass, index, p.dynamic_uniforms)
                {
                    if !bound_direct_edge {
                        pass.set_bind_group(2, edge_bg, &[]);
                        bound_direct_edge = true;
                    }
                    let unclipped = chunk.clip_exempt && sp_unclipped.is_some();
                    if edge_pipeline_unclipped != Some(unclipped) {
                        pass.set_pipeline(match (unclipped, sp_unclipped) {
                            (true, Some(u)) => &u.direct.edge,
                            _ => &direct_set.edge,
                        });
                        edge_pipeline_unclipped = Some(unclipped);
                    }
                    let slot = u32::try_from(object.chunk).unwrap_or(0);
                    buffer.draw_direct_instance(pass, chunk.edge_count, slot);
                }
            }

            if use_storage_edges && let (Some(st_set), Some(st_bg)) = (storage_set, storage_bg) {
                let pipes = PaintPipelines {
                    smooth: Some(&st_set.edge),
                    flat: None,
                    repeated_smooth: repeated_set.map(|r| &r.edge),
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                pass.set_bind_group(2, edge_bg, &[]);
                view.storage_edges
                    .paint(pass, st_bg, &pipes, false, |_, _| {});
            } else if use_packed_edges && let Some(pk_set) = packed_set {
                let pipes = PaintPipelines {
                    smooth: Some(&pk_set.edge),
                    flat: None,
                    repeated_smooth: None,
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                pass.set_bind_group(2, edge_bg, &[]);
                view.edges.paint(pass, &pipes, false, |_, _| {});
            }
        }
    }
}

impl<W> ViewportLayer<W> for Scene3DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn draw_order(&self) -> DrawOrder {
        self.draw_order
    }

    fn phases(&self) -> DrawPhaseMask {
        // An overlay layer draws in the gizmo pass, after the scene and its post-processing.
        let mut mask = if self.draw_order == DrawOrder::Over {
            DrawPhaseMask::GIZMO
        } else {
            DrawPhaseMask::OPAQUE
        };
        if self.visible_pick_chunks > 0 {
            mask = mask.union(DrawPhaseMask::PICKING);
        }
        let any_selected = self.selected_slots.iter().any(|index| {
            self.chunk_select_meta
                .get(index)
                .is_some_and(|meta| (meta.flags & SELECT_META_VISIBLE) != 0)
        });
        if any_selected {
            mask = mask.union(DrawPhaseMask::OUTLINE_MASK);
        }
        if (self.ground_shadow_active() && self.ground_shadows.has_casters())
            || self.sorted_alpha_active_cached()
        {
            mask = mask.union(DrawPhaseMask::TRANSPARENT);
        }
        mask
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn requires_stencil(&self, _viewport_id: ViewportId) -> bool {
        self.section_caps.enabled
    }

    fn pass_hooks(&self, viewport_id: ViewportId) -> PassHookMask {
        if self.draw_order == DrawOrder::Over {
            return PassHookMask::default();
        }
        let view = self
            .views
            .iter()
            .find(|view| view.id == viewport_id && !view.picking);
        let caps_active = self.section_caps.enabled
            && !self.caps_suppressed()
            && view.is_some_and(|v| {
                self.section_cap_pipelines_for_view(v).is_some()
                    && v.section_caps
                        .as_ref()
                        .is_some_and(ViewSectionCaps::is_active)
            });
        let oit_active = view.is_some_and(|v| {
            self.oit_pipelines_for_view(v).is_some() && v.oit.as_ref().is_some_and(|o| o.active)
        });
        let gtao_active = self.gtao.enabled
            && !self.gtao_suppressed()
            && self.gtao_pipelines.is_some()
            && view.is_some_and(|v| v.gtao.as_ref().is_some_and(|g| g.active));
        let tech_edges_active = self.visual_style == VisualStyle::Technical
            && !self.diagnostic_view.is_active()
            && view.is_some_and(|v| {
                self.style_pipelines_for_view(v)
                    .is_some_and(|sp| sp.tech_edges.is_some())
                    && v.style_uniform
                        .as_ref()
                        .is_some_and(ViewStyleUniform::tech_edges_active)
            });
        let silhouette_active =
            self.silhouette.is_some() && view.is_some_and(|v| v.silhouette_active);
        let contact_shadow_active = self.contact_shadows.is_some()
            && self.draw_order == DrawOrder::Normal
            && !self.gtao_suppressed()
            && view.is_some_and(|v| v.contact_shadow_active);
        let hidden_edges_active = self.defer_edges_to_post_opaque()
            && self.wide_edges_ready()
            && view.is_some_and(|v| v.has_edges);
        let mut mask = PassHookMask::NONE;
        if self.ground_shadow_active() && self.ground_shadows.needs_rebuild() {
            mask = mask.union(PassHookMask::PRE_SCENE);
        }
        if caps_active || hidden_edges_active || oit_active {
            mask = mask.union(PassHookMask::POST_OPAQUE);
        }
        if gtao_active || contact_shadow_active || tech_edges_active || silhouette_active {
            mask = mask.union(PassHookMask::POST_SCENE_RESOLVED);
        }
        mask
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        let [aw, ah] = ctx.active_px;
        if aw == 0 || ah == 0 {
            return;
        }
        if stage == PassHookStage::PreScene {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.pass_hook_pre");
            if self.ground_shadow_active() {
                let chunks = &self.chunks;
                self.ground_shadows.encode_pre_scene(encoder, ctx, |slot| {
                    let chunk = chunks.get(slot)?.as_ref()?;
                    Some((chunk.vertex_buf.as_ref()?, chunk.vertex_count))
                });
            }
            return;
        }
        let Some(view_idx) = self
            .views
            .iter()
            .position(|view| view.id == ctx.viewport_id && !view.picking)
        else {
            return;
        };

        if stage == PassHookStage::PostSceneResolved {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.pass_hook_post_resolved");
            let (Some(depth_sample), Some(resolved_color)) =
                (ctx.depth_sample_view, ctx.resolved_color_view)
            else {
                return;
            };
            if let Some(gtao_pl) = self.gtao_pipelines.as_ref()
                && let Some(view) = self.views.get_mut(view_idx)
                && let Some(view_gtao) = view.gtao.as_mut().filter(|g| g.active)
            {
                let targets = ViewGtaoTargets::ensure(
                    &mut view_gtao.targets,
                    ctx,
                    gtao_pl,
                    &view_gtao.uniform_buf,
                    depth_sample,
                );
                targets.encode(encoder, gtao_pl, ctx.active_px, resolved_color);
            }
            if let Some(cfg) = self.contact_shadows
                && self.draw_order == DrawOrder::Normal
                && !self.gtao_suppressed()
                && let Some(view) = self
                    .views
                    .get(view_idx)
                    .filter(|view| view.contact_shadow_active)
            {
                let light = view
                    .globals
                    .as_ref()
                    .map(ViewGlobalsGpu::lighting)
                    .unwrap_or(&self.lighting)
                    .sanitized();
                self.contact_shadow_pass.encode(
                    encoder,
                    ctx,
                    &cfg,
                    light.key_direction,
                    light.frame,
                    depth_sample,
                    resolved_color,
                );
            }
            // When GTAO or contact shadows are active, composite WBOIT onto the AO-shaded opaque
            // scene here so opaque screen-space occlusion never darkens transparent surfaces.
            if let Some(view) = self.views.get(view_idx)
                && let Some(oit_pl) = self.oit_pipelines_for_view(view)
                && self.defer_oit_composite_for_view(view)
                && let Some(view_oit) = view.oit.as_ref().filter(|o| o.active)
                && let Some(targets) = view_oit.targets.as_ref()
                && let Some(comp_pl) = oit_pl.composite_resolved.as_ref()
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d oit composite");
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
                #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                let timestamp_writes = None;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("iletki-3d oit composite resolved"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: resolved_color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, aw, ah);
                pass.set_pipeline(comp_pl);
                pass.set_bind_group(0, targets.composite_bind_group(), &[]);
                pass.draw(0..3, 0..1);
            }
            if self.visual_style == VisualStyle::Technical
                && !self.diagnostic_view.is_active()
                && let Some(view) = self.views.get_mut(view_idx)
                && let Some(style_u) = view
                    .style_uniform
                    .as_mut()
                    .filter(|s| s.tech_edges_active())
            {
                let pl_id = view.pipelines_id;
                let tech_pl = if pl_id == self.active_pipelines_id {
                    self.style_pipelines
                        .as_ref()
                        .and_then(|sp| sp.tech_edges.as_ref())
                } else {
                    self.stashed_pipelines
                        .iter()
                        .find(|s| s.id == pl_id)
                        .and_then(|s| s.style.as_ref())
                        .and_then(|sp| sp.tech_edges.as_ref())
                };
                if let Some(tech_pl) = tech_pl {
                    style_u.encode_tech_edges(encoder, ctx, tech_pl, depth_sample, resolved_color);
                }
            }
            if let Some(cfg) = self.silhouette
                && self
                    .views
                    .get(view_idx)
                    .is_some_and(|view| view.silhouette_active)
            {
                self.silhouettes
                    .encode(encoder, ctx, &cfg, depth_sample, resolved_color);
            }
            return;
        }

        if stage != PassHookStage::PostOpaque {
            return;
        }

        // Colour-pass targets for chunk-coloured caps, sized to this frame.
        if matches!(self.section_cap_colors, SectionCapColors::FromChunk { .. })
            && let Some(view) = self.views.get_mut(view_idx)
            && let Some(view_caps) = view.section_caps.as_mut()
        {
            let pl_id = view.pipelines_id;
            let colors = if pl_id == self.active_pipelines_id {
                self.section_cap_pipelines
                    .as_ref()
                    .and_then(|cap_pl| cap_pl.colors.as_ref())
            } else {
                self.stashed_pipelines
                    .iter()
                    .find(|s| s.id == pl_id)
                    .and_then(|s| s.section_caps.as_ref())
                    .and_then(|cap_pl| cap_pl.colors.as_ref())
            };
            if let Some(colors) = colors {
                let _ = crate::section_cap_colors::CapColorTargets::ensure(
                    &mut view_caps.color_targets,
                    ctx.device,
                    &colors.texture_layout,
                    ctx.allocated_px,
                );
            }
        }

        // 1. GPU Stencil Section Caps (writes opaque cap color + depth before WBOIT depth testing).
        if self.section_caps.enabled
            && !self.caps_suppressed()
            && ctx.depth_format.has_stencil_aspect()
            && let Some(view) = self.views.get(view_idx)
            && let (Some(p), Some(cap_pl)) = (
                self.pipelines_for_view(view),
                self.section_cap_pipelines_for_view(view),
            )
            && let Some(view_caps) = view.section_caps.as_ref()
        {
            let plane_count = view_caps.visible_count();
            let storage_bg = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group);

            for slot in 0..plane_count {
                if !view_caps.plane_has_geometry(slot) {
                    continue;
                }
                let (Some(plane_bg), Some(quad_bg)) = (
                    view_caps.plane_bind_group(slot),
                    view_caps.quad_bind_group(slot),
                ) else {
                    continue;
                };

                // Pass A: Two-sided stencil mark clipped strictly by this clip plane alone.
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d section cap stencil");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("iletki-3d section cap stencil"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: ctx.depth_stencil_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0),
                                store: wgpu::StoreOp::Store,
                            }),
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, aw, ah);
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);

                    let direct_range = view_caps.plane_direct_range(slot);
                    if !direct_range.is_empty()
                        && let Some(direct_pl) = cap_pl.direct_stencil.as_ref()
                    {
                        pass.set_pipeline(direct_pl);
                        pass.set_bind_group(2, plane_bg, &[]);
                        for direct_idx in direct_range {
                            if let Some(&chunk_idx) = view_caps.direct_chunks.get(direct_idx)
                                && let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                                && chunk.visible
                                && let Some(geometry) = chunk.vertex_buf.as_ref()
                                && view_caps.bind_direct(&mut pass, direct_idx, p.dynamic_uniforms)
                            {
                                geometry.draw_direct_position(&mut pass, chunk.vertex_count);
                            }
                        }
                    }

                    if view_caps.use_storage {
                        if let Some(plane_draws) = view_caps.plane_storage.get(slot)
                            && plane_draws.has_packed()
                            && (cap_pl.storage_stencil.is_some()
                                || cap_pl.storage_repeated_stencil.is_some())
                            && let Some(st_bg) = storage_bg
                        {
                            pass.set_bind_group(2, plane_bg, &[]);
                            plane_draws.paint_position_only(
                                &mut pass,
                                st_bg,
                                cap_pl.storage_stencil.as_ref(),
                                cap_pl.storage_repeated_stencil.as_ref(),
                                |_, _| {},
                            );
                        }
                    } else if let Some(plane_packed) = view_caps.plane_fallback_packed.get(slot)
                        && plane_packed.has_packed()
                        && let Some(packed_pl) = &cap_pl.packed_stencil
                    {
                        pass.set_bind_group(2, plane_bg, &[]);
                        plane_packed.paint_position_only(&mut pass, packed_pl, |_, _| {});
                    }
                }

                // Chunk-coloured caps: the nearest back face past the plane, per pixel.
                let face_colors = cap_pl
                    .colors
                    .as_ref()
                    .zip(view_caps.color_targets.as_ref())
                    .filter(|_| {
                        matches!(self.section_cap_colors, SectionCapColors::FromChunk { .. })
                    });
                if let Some((colors, targets)) = face_colors
                    && let Some(globals_bg) = self.view_globals_bg(view)
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("iletki-3d section cap face colour"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &targets.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &targets.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, aw, ah);
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);
                    pass.set_bind_group(2, plane_bg, &[]);
                    pass.set_bind_group(3, globals_bg, &[]);

                    let direct_range = view_caps.plane_direct_range(slot);
                    if !direct_range.is_empty() {
                        pass.set_pipeline(&colors.direct);
                        for direct_idx in direct_range {
                            if let Some(&chunk_idx) = view_caps.direct_chunks.get(direct_idx)
                                && let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                                && chunk.visible
                                && let Some(geometry) = chunk.vertex_buf.as_ref()
                                && view_caps.bind_direct(&mut pass, direct_idx, p.dynamic_uniforms)
                            {
                                geometry.draw_direct(&mut pass, chunk.vertex_count);
                            }
                        }
                    }
                    if view_caps.use_storage {
                        if let Some(plane_draws) = view_caps.plane_storage.get(slot)
                            && plane_draws.has_packed()
                            && let (Some(storage_pl), Some(st_bg)) = (&colors.storage, storage_bg)
                        {
                            let pipes = PaintPipelines {
                                smooth: Some(storage_pl),
                                flat: None,
                                repeated_smooth: colors.storage_repeated.as_ref(),
                                repeated_flat: None,
                                repeated_slots: None,
                                cull: None,
                            };
                            plane_draws.paint_with_paged(
                                &mut pass,
                                st_bg,
                                &pipes,
                                gpu_cull::PagedRenderContext {
                                    root: None,
                                    expanded: Some(&self.paged_expanded_bufs),
                                },
                                |_, _| {},
                            );
                        }
                    } else if let Some(plane_packed) = view_caps.plane_fallback_packed.get(slot)
                        && plane_packed.has_packed()
                        && let Some(packed_pl) = &colors.packed
                    {
                        let pipes = PaintPipelines {
                            smooth: Some(packed_pl),
                            flat: None,
                            repeated_smooth: None,
                            repeated_flat: None,
                            repeated_slots: None,
                            cull: None,
                        };
                        plane_packed.paint(&mut pass, &pipes, false, |_, _| {});
                    }
                }

                // Pass B: Plane-aligned cap quad filling nonzero stencil pixels and writing cap depth.
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d section cap fill");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("iletki-3d section cap fill"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.color_attachment_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: ctx.depth_stencil_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Discard,
                            }),
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, aw, ah);
                    pass.set_stencil_reference(0);
                    if let Some((colors, targets)) = face_colors {
                        pass.set_pipeline(&colors.fill);
                        pass.set_bind_group(2, &targets.bind_group, &[]);
                    } else {
                        pass.set_pipeline(&cap_pl.cap_quad);
                    }
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);
                    pass.set_bind_group(1, quad_bg, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
        }

        // 1.5. Hidden edges via R8Unorm Max-coverage mask -> single composite -> visible edges on top.
        if self.defer_edges_to_post_opaque()
            && self.wide_edges_ready()
            && self.views.get(view_idx).is_some_and(|view| view.has_edges)
        {
            if let Some(wide) = self.wide_edges.as_ref()
                && let Some(view) = self.views.get_mut(view_idx)
            {
                let _ = crate::wide_edges::ViewHiddenEdgeTargets::ensure(
                    &mut view.hidden_edges,
                    ctx.device,
                    wide.composite_layout(),
                    wide.params_buffer(),
                    ctx.allocated_px,
                    ctx.msaa_samples,
                );
            }
            if let (Some(wide), Some(view)) = (self.wide_edges.as_ref(), self.views.get(view_idx))
                && let (Some(p), Some(wide_pl), Some(mask_targets)) = (
                    self.pipelines_for_view(view),
                    wide.pipelines(),
                    view.hidden_edges.as_ref(),
                )
            {
                let has_clip_planes = !ctx.camera.clip_planes().is_empty();
                let (mask_view, mask_resolve) = mask_targets.mask_views();

                // Pass A: Rasterize all occluded edges into R8Unorm with Max blending so arbitrary
                // overdraw saturates at single-layer opacity without washing out the scene.
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d hidden edge mask");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("iletki-3d hidden edge mask"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: mask_view,
                            depth_slice: None,
                            resolve_target: mask_resolve,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: if mask_resolve.is_some() {
                                    wgpu::StoreOp::Discard
                                } else {
                                    wgpu::StoreOp::Store
                                },
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: ctx.depth_stencil_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: ctx.depth_format.has_stencil_aspect().then_some(
                                wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            ),
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, aw, ah);
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);
                    if let Some(globals_bg) = self.view_globals_bg(view) {
                        pass.set_bind_group(3, globals_bg, &[]);
                    }
                    if view.gpu_cull_active
                        && let (Some(gpu_scene), Some(gpu_view)) =
                            (self.gpu_cull_scene.as_ref(), view.gpu_cull.as_ref())
                    {
                        self.paint_gpu_cull_hidden_edges(
                            &mut pass,
                            view,
                            gpu_scene,
                            gpu_view,
                            false,
                            has_clip_planes,
                            true,
                        );
                    } else {
                        self.paint_wide_edges_mode(
                            &mut pass,
                            view,
                            p,
                            false,
                            has_clip_planes,
                            true,
                            true,
                        );
                    }
                }

                // Pass B: Composite the single-layer hidden-edge mask onto the scene color target,
                // then immediately draw all visible edges on top in the same render pass.
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d hidden composite");
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
                    #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                    let timestamp_writes = None;
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("iletki-3d hidden composite and visible edges"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.color_attachment_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: ctx.depth_stencil_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: ctx.depth_format.has_stencil_aspect().then_some(
                                wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            ),
                        }),
                        timestamp_writes,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, aw, ah);
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);
                    if let Some(composite_pl) = wide_pl.hidden_composite.as_ref() {
                        pass.set_pipeline(composite_pl);
                        pass.set_bind_group(1, mask_targets.composite_bind_group(), &[]);
                        pass.draw(0..3, 0..1);
                    }
                    if let Some(globals_bg) = self.view_globals_bg(view) {
                        pass.set_bind_group(3, globals_bg, &[]);
                    }
                    self.paint_deferred_visible_edges(&mut pass, view, p, has_clip_planes);
                }
            }
        }

        // 2. MSAA-Compatible Weighted Blended OIT (accum -> MSAA resolve -> fullscreen composite).
        if let Some(view) = self.views.get_mut(view_idx)
            && let Some(view_oit) = view.oit.as_mut().filter(|o| o.active)
        {
            let pl_id = view.pipelines_id;
            let oit_pl = if pl_id == self.active_pipelines_id {
                self.oit_pipelines.as_ref()
            } else {
                self.stashed_pipelines
                    .iter()
                    .find(|s| s.id == pl_id)
                    .and_then(|s| s.oit.as_ref())
            };
            if let Some(oit_pl) = oit_pl {
                let _ = ViewOitTargets::ensure(
                    &mut view_oit.targets,
                    ctx.device,
                    &oit_pl.composite_layout,
                    ctx.allocated_px,
                    ctx.msaa_samples,
                );
            }
        }
        let Some(view) = self.views.get(view_idx) else {
            return;
        };
        let Some(p) = self.pipelines_for_view(view) else {
            return;
        };
        let Some(oit_pl) = self.oit_pipelines_for_view(view) else {
            return;
        };
        let Some(view_oit) = view.oit.as_ref().filter(|o| o.active) else {
            return;
        };
        let Some(targets) = view_oit.targets.as_ref() else {
            return;
        };
        let (accum_view, accum_resolve) = targets.accum_views();
        let (reveal_view, reveal_resolve) = targets.reveal_views();
        let composite_bg = targets.composite_bind_group();
        let storage_bg = view.storage_binding.as_ref().and_then(|b| {
            if view_oit.use_materials {
                b.material_bind_group()
            } else {
                b.bind_group()
            }
        });

        // Pass 1: Accumulate weighted translucent colors & revealage against read-only scene depth.
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d oit accum");
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
            #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
            let timestamp_writes = None;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-3d oit accum"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: accum_view,
                        depth_slice: None,
                        resolve_target: accum_resolve,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: if accum_resolve.is_some() {
                                wgpu::StoreOp::Discard
                            } else {
                                wgpu::StoreOp::Store
                            },
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: reveal_view,
                        depth_slice: None,
                        resolve_target: reveal_resolve,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: if reveal_resolve.is_some() {
                                wgpu::StoreOp::Discard
                            } else {
                                wgpu::StoreOp::Store
                            },
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: ctx.depth_stencil_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: ctx.depth_format.has_stencil_aspect().then_some(
                        wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Discard,
                        },
                    ),
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, aw, ah);
            pass.set_bind_group(0, ctx.camera_bind_group, &[]);
            if let Some(globals_bg) = self.view_globals_bg(view) {
                pass.set_bind_group(3, globals_bg, &[]);
            }

            let storage_pipes = view_oit
                .use_storage
                .then(|| {
                    let variant = if view_oit.use_materials {
                        oit_pl.storage_materials.as_ref()
                    } else {
                        oit_pl.storage.as_ref()
                    };
                    variant.zip(storage_bg)
                })
                .flatten()
                .map(|(variant, st_bg)| {
                    let pipes = PaintPipelines {
                        smooth: Some(&variant.smooth),
                        flat: variant.flat.as_ref(),
                        repeated_smooth: Some(&variant.repeated_smooth),
                        repeated_flat: variant.repeated_flat.as_ref(),
                        repeated_slots: None,
                        cull: None,
                    };
                    (pipes, st_bg)
                });
            let paint_storage = |pass: &mut wgpu::RenderPass<'_>, draws: &StorageDraws| {
                let Some((pipes, st_bg)) = &storage_pipes else {
                    return;
                };
                pass.set_bind_group(2, view_oit.global_bind_group(), &[]);
                draws.paint_with_paged(
                    pass,
                    st_bg,
                    pipes,
                    gpu_cull::PagedRenderContext {
                        root: None,
                        expanded: Some(&self.paged_expanded_bufs),
                    },
                    |_, _| {},
                );
            };
            let mut paged = self.shared_oit_paged.iter().peekable();
            let mut active_flat: Option<bool> = None;
            for (direct_idx, &chunk_idx) in view_oit.direct_chunks.iter().enumerate() {
                while let Some((_, draws)) = paged.next_if(|(slot, _)| *slot < chunk_idx) {
                    paint_storage(&mut pass, draws);
                    active_flat = None;
                }
                if let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                    && chunk.visible
                    && chunk.vertex_count != 0
                    && let Some(geometry) = chunk.vertex_buf.as_ref()
                    && view_oit.bind_direct(&mut pass, direct_idx, p.dynamic_uniforms)
                {
                    let use_flat = geometry.is_flat() && oit_pl.direct_flat.is_some();
                    if active_flat != Some(use_flat) {
                        let pl = if use_flat {
                            oit_pl.direct_flat.as_ref().unwrap_or(&oit_pl.direct_smooth)
                        } else {
                            &oit_pl.direct_smooth
                        };
                        pass.set_pipeline(pl);
                        active_flat = Some(use_flat);
                    }
                    geometry.draw_direct(&mut pass, chunk.vertex_count);
                }
            }
            for (_, draws) in paged {
                paint_storage(&mut pass, draws);
            }

            if view_oit.use_storage {
                if self.shared_oit_draws.has_packed() {
                    paint_storage(&mut pass, &self.shared_oit_draws);
                }
            } else if view_oit.fallback_packed.has_packed()
                && let Some(packed_smooth) = &oit_pl.packed_smooth
            {
                view_oit.bind_packed_meta(&mut pass, p.dynamic_uniforms);
                let pipes = PaintPipelines {
                    smooth: Some(packed_smooth),
                    flat: oit_pl.packed_flat.as_ref(),
                    repeated_smooth: None,
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                view_oit
                    .fallback_packed
                    .paint(&mut pass, &pipes, false, |_, _| {});
            }
        }

        // Pass 1.5: Write translucent slot IDs for color-frame marquee selection preview.
        if let Some(sel_view) = ctx.selection_id_view {
            self.paint_oit_select(encoder, ctx, sel_view, view, view_oit, oit_pl, p);
        }

        // Pass 2: Fullscreen composite of resolved WBOIT buffers onto the scene color attachment.
        // Deferred to `PostSceneResolved` when GTAO or contact shadows run so opaque AO never
        // darkens transparent surfaces.
        if !self.defer_oit_composite_for_view(view) {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let gpu_timer = iletki_wgpu::profiling::pass("iletki-3d oit composite");
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let timestamp_writes = gpu_timer.as_ref().and_then(|t| t.render_writes());
            #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
            let timestamp_writes = None;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-3d oit composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.color_attachment_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, aw, ah);
            pass.set_pipeline(&oit_pl.composite);
            pass.set_bind_group(0, composite_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.prune_closed_viewports();
        if ctx.picking_rect_px().is_none() {
            let viewport_id = ctx.viewport_id;
            self.depth_prepass_views.retain(|id| *id != viewport_id);
            self.tie_probe_views.retain(|id| *id != viewport_id);
        }
        self.ensure_pipelines(ctx);
        if self.clip_exempt_chunks > 0
            && !ctx.camera.clip_planes().is_empty()
            && !self.selected_slots.is_empty()
            && let Some(p) = self.pipelines.as_mut()
        {
            p.ensure_unclipped_mask(ctx);
        }
        if let Some(globals) = self.globals.as_mut()
            && globals.sync(
                ctx.device,
                ctx.queue,
                &self.lighting,
                self.studio_ibl.as_ref(),
                &mut self.palette,
            )
        {
            for view in &mut self.views {
                view.opaque_bundle = None;
            }
        }
        let section = SectionAa::for_viewport(ctx).filter(|_| !ctx.camera.clip_planes().is_empty());
        let view_section_aa = section.is_some();
        let Some(p) = &self.pipelines else {
            return false;
        };
        let cam_pos = ctx.camera.position_3d();
        let mut pending = false;
        let pack_geometry = p.packed.is_some() || p.storage.is_some();
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let pack_geometry = pack_geometry && self.profile_batch_geometry;
        let use_storage = pack_geometry
            && p.storage.is_some()
            && self.transform_table.in_range_for_camera(cam_pos);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let use_indexed = self.profile_indexed_geometry;
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        let use_indexed = true;
        let flat_corner = p.flat_support.filter(|_| use_indexed).map(|s| s.corner);
        let repeat_pages = pack_geometry;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let repeat_pages = repeat_pages && self.profile_repeated_pages;
        let vertex_layout = p.vertex_layout;
        let limits = ctx.device.limits();
        let max_buffer_size = face_batch::face_page_buffer_size(ctx.device);
        // Edge buffers are storage-readable where wide edges can be drawn ([`EdgeStyle`]).
        let edge_usage = if p.storage.is_some() {
            wgpu::BufferUsages::STORAGE
        } else {
            wgpu::BufferUsages::empty()
        };
        let edge_max_buffer_size = if edge_usage.contains(wgpu::BufferUsages::STORAGE) {
            limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
        } else {
            limits.max_buffer_size
        };
        let [
            mut flat_builder,
            mut smooth_idx_builder,
            mut builder,
            mut edge_builder,
        ] = std::mem::take(&mut self.page_builders);
        flat_builder.reset(
            vertex_layout,
            PageKind::IndexedFlat,
            repeat_pages,
            use_storage,
            max_buffer_size,
            wgpu::BufferUsages::empty(),
        );
        smooth_idx_builder.reset(
            vertex_layout,
            PageKind::IndexedSmooth,
            repeat_pages,
            use_storage,
            max_buffer_size,
            wgpu::BufferUsages::empty(),
        );
        builder.reset(
            vertex_layout,
            PageKind::Unindexed,
            repeat_pages,
            use_storage,
            max_buffer_size,
            wgpu::BufferUsages::empty(),
        );
        edge_builder.reset(
            face_batch::VertexLayout::CompactEdge,
            PageKind::Unindexed,
            repeat_pages,
            use_storage,
            edge_max_buffer_size,
            edge_usage,
        );
        let mut uploaded_faces = Vec::new();
        let mut uploaded_edges = Vec::new();
        let mut uploaded_any = false;

        if !self.pending_prototype_instances.is_empty() {
            let pending_insts = std::mem::take(&mut self.pending_prototype_instances);
            for (chunk_index, proto_index) in pending_insts {
                let is_pending = self
                    .chunks
                    .get(chunk_index)
                    .and_then(Option::as_ref)
                    .is_some_and(ChunkEntry::is_pending_prototype);
                if !is_pending {
                    continue;
                }
                if let Some(proto) = self.prototypes.get_mut(proto_index)
                    && !proto.uploaded
                {
                    if let Some(mesh) = proto.pending_mesh.take() {
                        let picks = (mesh.pick_ids.len() == mesh.vertices.len()
                            && !mesh.pick_ids.is_empty())
                        .then_some(mesh.pick_ids.as_slice());
                        if !mesh.vertices.is_empty() {
                            let mut indexed_mode: Option<bool> = None;
                            if use_indexed && mesh.vertices.len().is_multiple_of(3) {
                                if let Some(corner) = flat_corner
                                    && provoking::first_triangle_is_flat(&mesh.vertices, picks)
                                    && provoking::build_provoking_indexed(
                                        &mesh.vertices,
                                        picks,
                                        corner,
                                        &mut self.dedup_scratch,
                                    )
                                {
                                    indexed_mode = Some(true);
                                } else if provoking::build_exact_indexed(
                                    &mesh.vertices,
                                    picks,
                                    &mut self.dedup_scratch,
                                ) {
                                    indexed_mode = Some(false);
                                }
                            }
                            let (page, stored_verts, stored_picks) =
                                if let Some(is_flat) = indexed_mode {
                                    let kind = if is_flat {
                                        PageKind::IndexedFlat
                                    } else {
                                        PageKind::IndexedSmooth
                                    };
                                    let idx_picks = (!self.dedup_scratch.picks.is_empty())
                                        .then_some(self.dedup_scratch.picks.as_slice());
                                    let page = GeometryPage::from_prototype(
                                        ctx.device,
                                        vertex_layout,
                                        kind,
                                        &self.dedup_scratch.vertices,
                                        Some(&self.dedup_scratch.indices),
                                        idx_picks,
                                        wgpu::BufferUsages::empty(),
                                    );
                                    let stored = idx_picks.map(|p| p.to_vec().into_boxed_slice());
                                    (page, self.dedup_scratch.vertices.len(), stored)
                                } else {
                                    let page = GeometryPage::from_prototype(
                                        ctx.device,
                                        vertex_layout,
                                        PageKind::Unindexed,
                                        &mesh.vertices,
                                        None,
                                        picks,
                                        wgpu::BufferUsages::empty(),
                                    );
                                    let stored = picks.map(|p| p.to_vec().into_boxed_slice());
                                    (page, mesh.vertices.len(), stored)
                                };
                            proto.face_page = page;
                            proto.stored_vert_count = stored_verts;
                            proto.vert_picks = stored_picks;
                        }
                        if !mesh.edges.is_empty() {
                            proto.edge_page = GeometryPage::from_prototype(
                                ctx.device,
                                face_batch::VertexLayout::CompactEdge,
                                PageKind::Unindexed,
                                &mesh.edges,
                                None,
                                None,
                                edge_usage,
                            );
                        }
                        if proto.removed {
                            proto.triangle_bvh = None;
                        }
                    }
                    proto.uploaded = true;
                }
                let Some(proto) = self.prototypes.get(proto_index) else {
                    continue;
                };
                let face_page = proto.face_page.clone();
                let edge_page = proto.edge_page.clone();
                let vertex_count = proto.vertex_count;
                let edge_count = proto.edge_count;
                let stored_vert_count = proto.stored_vert_count;
                let proto_vert_picks = proto.vert_picks.as_deref();

                let Some(Some(chunk)) = self.chunks.get_mut(chunk_index) else {
                    continue;
                };
                if let Some(extras) = chunk.extras.as_deref_mut() {
                    extras.pending_prototype = false;
                }
                self.pending_meshes = self.pending_meshes.saturating_sub(1);
                uploaded_any = true;
                self.revision.mark_static();
                if let Some(group) = self
                    .section_groups
                    .get_mut(chunk_index / SECTION_GROUP_SIZE)
                {
                    *group = None;
                }
                let old_has_verts = chunk.vertex_count != 0;
                chunk.vertex_count = if face_page.is_some() { vertex_count } else { 0 };
                chunk.edge_count = if edge_page.is_some() { edge_count } else { 0 };
                let clip_exempt = chunk.clip_exempt;
                let inst_pick = chunk.instance_pick();
                let direct_proto = clip_exempt || !use_storage;
                if let Some(page) = face_page {
                    if page.kind() == PageKind::IndexedFlat {
                        self.has_flat_faces = true;
                    } else {
                        self.has_smooth_faces = true;
                    }
                    if direct_proto {
                        self.has_direct_faces = true;
                        chunk.vertex_buf = Some(VertexRange::DirectPage(Arc::clone(&page)));
                        if let Some(id) = inst_pick
                            && stored_vert_count > 0
                        {
                            let composed: Vec<[u32; 2]> = if let Some(vp) = proto_vert_picks {
                                vp.iter()
                                    .map(|&v| compose_pick_id(id, PickId::from_rg32u(v)).to_rg32u())
                                    .collect()
                            } else {
                                vec![id.to_rg32u(); stored_vert_count]
                            };
                            chunk.pick_buf = Some(Box::new(ctx.device.create_buffer_init(
                                &wgpu::util::BufferInitDescriptor {
                                    label: Some("iletki-3d direct prototype pick IDs"),
                                    contents: bytemuck::cast_slice(&composed),
                                    usage: wgpu::BufferUsages::VERTEX,
                                },
                            )));
                            // Prototype instances keep their per-vertex pick stream.
                            chunk.uniform_pick = None;
                        }
                    } else {
                        self.has_repeated_pages = true;
                        self.has_repeated_faces = true;
                        let ptr = Arc::as_ptr(&page) as usize;
                        let page_idx =
                            if let Some(&existing) = self.repeated_face_page_map.get(&ptr) {
                                existing
                            } else if let Ok(idx) = u32::try_from(self.repeated_face_pages.len()) {
                                self.repeated_face_pages.push(Arc::clone(&page));
                                self.repeated_face_page_map.insert(ptr, idx);
                                idx
                            } else {
                                u32::MAX
                            };
                        if let Some(meta) = self.chunk_select_meta.get_mut(chunk_index) {
                            meta.repeated_face_page = page_idx;
                        }
                        chunk.vertex_buf = Some(VertexRange::Packed {
                            elements: 0..page.repeated_elements(),
                            page,
                            base_vertex: 0,
                            slot: chunk_index,
                        });
                    }
                }
                if let Some(page) = edge_page {
                    if direct_proto {
                        self.has_direct_edges = true;
                        chunk.edge_buf = Some(VertexRange::DirectPage(page));
                    } else {
                        self.has_repeated_pages = true;
                        self.has_repeated_edges = true;
                        chunk.edge_buf = Some(VertexRange::Packed {
                            elements: 0..page.repeated_elements(),
                            page,
                            base_vertex: 0,
                            slot: chunk_index,
                        });
                    }
                    if !self.wide_edges_full_rescan {
                        self.wide_edges_new_chunks.push(chunk_index);
                    }
                }
                if chunk.visible && !old_has_verts && chunk.vertex_count != 0 {
                    self.visible_face_chunks = self.visible_face_chunks.saturating_add(1);
                }
                if let Some(meta) = self.chunk_select_meta.get_mut(chunk_index) {
                    if chunk.vertex_count != 0 {
                        meta.flags |= SELECT_META_HAS_VERTS;
                    } else {
                        meta.flags &= !SELECT_META_HAS_VERTS;
                    }
                }
            }
            for proto in &mut self.prototypes {
                if proto.removed && proto.uploaded {
                    proto.face_page = None;
                    proto.edge_page = None;
                    proto.vert_picks = None;
                }
            }
        }

        let mut dirty_slots = if self.pending_meshes == 0 {
            self.pending_upload_slots.clear();
            Vec::new()
        } else {
            let mut slots = std::mem::take(&mut self.pending_upload_slots);
            if slots.len() > 1 {
                slots.sort_unstable();
                slots.dedup();
            }
            slots
        };
        let mut batch_handled = false;
        if self.pending_meshes >= 4 {
            #[derive(Clone, Copy)]
            enum FacePackStream {
                None,
                Flat,
                Smooth,
                Unindexed,
            }
            struct PendingJob {
                chunk_index: usize,
                local_bounds: Bounds3,
                mesh: Arc<Mesh3D>,
                pack: bool,
                pack_edges: bool,
                can_cluster: bool,
                can_page: bool,
                /// `Some(translucent)` for palette-indexed chunks (alpha comes from the palette).
                palette_translucent: Option<bool>,
            }
            struct PreprocessedJob {
                chunk_index: usize,
                mesh: Arc<Mesh3D>,
                orig_vertex_len: usize,
                orig_has_picks: bool,
                pack: bool,
                pack_edges: bool,
                use_paged: bool,
                face_bounds: bool,
                face_areas: [f32; 3],
                edge_bounds: bool,
                has_translucent: bool,
                face_ranges: Option<Box<FaceRanges>>,
                indexed_mode: Option<bool>,
                dedup_verts: Vec<crate::Vertex3D>,
                dedup_indices: Vec<u32>,
                dedup_picks: Vec<[u32; 2]>,
                face_stream: FacePackStream,
                pack_edge_stream: bool,
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                preprocess_us: usize,
            }
            let mut jobs: Vec<PendingJob> = Vec::new();
            #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
            let mut total_verts = 0usize;
            for chunk_index in dirty_slots.drain(..) {
                let Some(Some(chunk)) = self.chunks.get_mut(chunk_index) else {
                    continue;
                };
                let Some(mesh) = &chunk.pending_mesh else {
                    continue;
                };
                let pack =
                    pack_geometry && !chunk.clip_exempt && PageBuilder::can_pack(&mesh.vertices, 3);
                let pack_edges =
                    pack_geometry && !chunk.clip_exempt && PageBuilder::can_pack(&mesh.edges, 2);
                let can_cluster = pack_geometry
                    && !chunk.clip_exempt
                    && mesh.vertices.len() <= MAX_CLUSTER_VERTICES;
                let can_page = use_storage
                    && pack_geometry
                    && !chunk.clip_exempt
                    && vertex_layout == face_batch::VertexLayout::Separate
                    && mesh.vertices.len() > face_batch::MAX_VERTICES
                    && mesh.vertices.len().is_multiple_of(3);
                let picks_slice = (mesh.pick_ids.len() == mesh.vertices.len())
                    .then_some(mesh.pick_ids.as_slice());
                let likely_indexed = use_indexed
                    && mesh.vertices.len() <= MAX_DEDUP_VERTICES
                    && mesh.vertices.len().is_multiple_of(3)
                    && (flat_corner.is_some()
                        && provoking::first_triangle_is_flat(&mesh.vertices, picks_slice));
                let face_bytes = if likely_indexed {
                    mesh.vertices.len().saturating_mul(14)
                } else {
                    let mut b = size_of_val(mesh.vertices.as_slice());
                    if pack {
                        b = b.saturating_add(mesh.vertices.len().saturating_mul(size_of::<u32>()));
                    }
                    if pack || picks_slice.is_some() {
                        b = b.saturating_add(
                            mesh.vertices.len().saturating_mul(size_of::<[u32; 2]>()),
                        );
                    }
                    b
                };
                let mut bytes = face_bytes.saturating_add(size_of_val(mesh.edges.as_slice()));
                if pack_edges {
                    bytes = bytes.saturating_add(mesh.edges.len().saturating_mul(size_of::<u32>()));
                }
                if !ctx.uploads.reserve(bytes) {
                    pending = true;
                    self.pending_upload_slots.push(chunk_index);
                    continue;
                }
                if let Some(mesh) = chunk.pending_mesh.take() {
                    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
                    {
                        total_verts = total_verts.saturating_add(mesh.vertices.len());
                    }
                    self.pending_meshes -= 1;
                    jobs.push(PendingJob {
                        chunk_index,
                        local_bounds: chunk.local_bounds,
                        mesh,
                        pack,
                        pack_edges,
                        can_cluster,
                        can_page,
                        palette_translucent: chunk.palette_colors.then_some(chunk.has_translucent),
                    });
                }
            }
            if !jobs.is_empty() {
                batch_handled = true;
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _prep_profile = iletki_wgpu::profiling::scope("scene.upload_preprocess");
                #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
                let workers = std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(jobs.len());
                #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
                let workers = 1usize;
                // `index_workers`: threads a large chunk's indexing may use, one inside a worker.
                let preprocess_one = |mut job: PendingJob,
                                      scratch: &mut DedupScratch,
                                      index_workers: usize|
                 -> PreprocessedJob {
                    let check_flat = use_indexed
                        && flat_corner.is_some()
                        && job.mesh.vertices.len() <= MAX_DEDUP_VERTICES;
                    let init_picks = (job.mesh.pick_ids.len() == job.mesh.vertices.len())
                        .then_some(job.mesh.pick_ids.as_slice());
                    let (face_bounds, has_translucent, flat_eligible) =
                        provoking::analyze_vertices_single_pass(
                            job.local_bounds,
                            &job.mesh.vertices,
                            init_picks,
                            job.palette_translucent,
                            check_flat,
                        );
                    let edge_bounds = bounds_cover_vertices(job.local_bounds, &job.mesh.edges);
                    let face_areas = if job.chunk_index < overdraw::MAX_CHUNKS {
                        overdraw::projected_areas(&job.mesh.vertices)
                    } else {
                        [0.0; 3]
                    };
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let prep_start = std::time::Instant::now();
                    let orig_vertex_len = job.mesh.vertices.len();
                    let mut use_paged = job.can_page && !has_translucent;
                    // Merged vertices may still fit a shared page, which is culled in clusters
                    // together with the small chunks.
                    let may_fit =
                        use_paged && use_indexed && orig_vertex_len <= MAX_CLUSTER_VERTICES;
                    let clusters = if (!use_paged || may_fit)
                        && job.can_cluster
                        && !has_translucent
                        && job.mesh.vertices.len() >= cluster::MIN_CLUSTER_TRIS * 3
                    {
                        let mesh_mut = Arc::make_mut(&mut job.mesh);
                        cluster::cluster_mesh_triangles(
                            &mut mesh_mut.vertices,
                            &mut mesh_mut.pick_ids,
                            job.local_bounds,
                        )
                    } else {
                        None
                    };
                    let orig_has_picks =
                        !job.mesh.pick_ids.is_empty() && job.mesh.pick_ids.len() == orig_vertex_len;
                    let mut indexed_mode: Option<bool> = None;
                    if (!use_paged || may_fit) && use_indexed && orig_vertex_len.is_multiple_of(3) {
                        let picks = (job.mesh.pick_ids.len() == orig_vertex_len)
                            .then_some(job.mesh.pick_ids.as_slice());
                        if orig_vertex_len > MAX_DEDUP_VERTICES {
                            if provoking::build_large_exact_indexed(
                                &mut job.mesh,
                                index_workers,
                                scratch,
                            ) {
                                indexed_mode = Some(false);
                            }
                        } else if let Some(corner) = flat_corner
                            && flat_eligible
                        {
                            if provoking::build_provoking_indexed(
                                &job.mesh.vertices,
                                picks,
                                corner,
                                scratch,
                            ) {
                                indexed_mode = Some(true);
                            }
                        } else if provoking::build_exact_indexed(&job.mesh.vertices, picks, scratch)
                        {
                            indexed_mode = Some(false);
                        }
                    }
                    if may_fit {
                        use_paged = indexed_mode.is_none()
                            || scratch.vertices.len() > face_batch::MAX_VERTICES;
                        if use_paged {
                            indexed_mode = None;
                        }
                    }
                    let (dedup_verts, dedup_indices, dedup_picks) = if indexed_mode.is_some() {
                        (
                            std::mem::take(&mut scratch.vertices),
                            std::mem::take(&mut scratch.indices),
                            std::mem::take(&mut scratch.picks),
                        )
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    };
                    let will_pack_faces = if indexed_mode.is_some() {
                        pack_geometry && dedup_verts.len() <= face_batch::MAX_VERTICES
                    } else {
                        job.pack
                    };
                    let face_ranges = if will_pack_faces && orig_vertex_len != 0 {
                        let vcount = u32::try_from(orig_vertex_len).unwrap_or(0);
                        clusters
                            .map(|c| Box::new(FaceRanges::from_clusters(c, vcount)))
                            .or_else(|| FaceRanges::new(&job.mesh.vertices).map(Box::new))
                    } else {
                        None
                    };
                    // Release raw unindexed face/pick allocations on the worker thread once
                    // deduplicated buffers hold everything needed for upload.
                    if indexed_mode.is_some()
                        && let Some(mesh_mut) = Arc::get_mut(&mut job.mesh)
                    {
                        mesh_mut.vertices = Vec::new();
                        mesh_mut.pick_ids = Vec::new();
                    }
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let preprocess_us = prep_start.elapsed().as_micros() as usize;
                    PreprocessedJob {
                        chunk_index: job.chunk_index,
                        mesh: job.mesh,
                        orig_vertex_len,
                        orig_has_picks,
                        pack: job.pack,
                        pack_edges: job.pack_edges,
                        use_paged,
                        face_bounds,
                        face_areas,
                        edge_bounds,
                        has_translucent,
                        face_ranges,
                        indexed_mode,
                        dedup_verts,
                        dedup_indices,
                        dedup_picks,
                        face_stream: FacePackStream::None,
                        pack_edge_stream: false,
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        preprocess_us,
                    }
                };
                let mut results: Vec<Option<PreprocessedJob>> =
                    (0..jobs.len()).map(|_| None).collect();
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _workers_profile = iletki_wgpu::profiling::scope("upload.workers");
                    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
                    let use_threads = jobs.len() >= 4 && total_verts >= 8192 && workers > 1;
                    #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
                    if use_threads {
                        // Longest-job-first dynamic work-stealing avoids tail stalls from large chunks
                        // while writing each result back into its original chunk slot so page layouts
                        // remain 100% deterministic.
                        let mut order: Vec<usize> = (0..jobs.len()).collect();
                        if order.len() >= 16 {
                            order.sort_unstable_by(|&a, &b| {
                                let wa = jobs.get(a).map_or(0, |j| j.mesh.vertices.len());
                                let wb = jobs.get(b).map_or(0, |j| j.mesh.vertices.len());
                                wb.cmp(&wa).then_with(|| a.cmp(&b))
                            });
                        }
                        let job_slots: Vec<std::sync::Mutex<Option<PendingJob>>> = jobs
                            .into_iter()
                            .map(|j| std::sync::Mutex::new(Some(j)))
                            .collect();
                        let out_slots: Vec<std::sync::Mutex<Option<PreprocessedJob>>> = (0
                            ..job_slots.len())
                            .map(|_| std::sync::Mutex::new(None))
                            .collect();
                        let cursor = std::sync::atomic::AtomicUsize::new(0);
                        let run_worker = || {
                            let mut scratch = DedupScratch::default();
                            loop {
                                let pos = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&job_idx) = order.get(pos) else {
                                    break;
                                };
                                let taken = job_slots
                                    .get(job_idx)
                                    .and_then(|m| m.lock().ok())
                                    .and_then(|mut g| g.take());
                                if let Some(job) = taken {
                                    let done = preprocess_one(job, &mut scratch, 1);
                                    if let Some(out) = out_slots.get(job_idx)
                                        && let Ok(mut g) = out.lock()
                                    {
                                        *g = Some(done);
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
                        for (dst, slot) in results.iter_mut().zip(out_slots) {
                            *dst = slot.into_inner().ok().flatten();
                        }
                    } else {
                        for (job, slot_out) in jobs.into_iter().zip(results.iter_mut()) {
                            *slot_out = Some(preprocess_one(
                                job,
                                &mut self.dedup_scratch,
                                provoking::local_index_workers(),
                            ));
                        }
                    }
                    #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
                    {
                        for (job, slot_out) in jobs.into_iter().zip(results.iter_mut()) {
                            *slot_out = Some(preprocess_one(
                                job,
                                &mut self.dedup_scratch,
                                provoking::local_index_workers(),
                            ));
                        }
                    }
                }
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _pack_profile = iletki_wgpu::profiling::scope("upload.pack_push");
                for done in results.iter_mut().flatten() {
                    let chunk_index = done.chunk_index;
                    let Some(Some(chunk)) = self.chunks.get_mut(chunk_index) else {
                        continue;
                    };
                    uploaded_any = true;
                    self.revision.mark_static();
                    if let Some(group) = self
                        .section_groups
                        .get_mut(chunk_index / SECTION_GROUP_SIZE)
                    {
                        *group = None;
                    }
                    let orig_vertex_len = done.orig_vertex_len;
                    let pack = done.pack;
                    let pack_edges = done.pack_edges;
                    chunk.pick_bounds_trusted = done.face_bounds;
                    set_face_areas(&mut self.face_areas, chunk_index, done.face_areas);
                    // Unclipped chunks are never culled or capped by a section.
                    chunk.section_bounds_trusted =
                        done.face_bounds && done.edge_bounds && !chunk.clip_exempt;
                    chunk.small_packed = (pack || orig_vertex_len == 0)
                        && (pack_edges || done.mesh.edges.is_empty())
                        && orig_vertex_len.saturating_add(done.mesh.edges.len())
                            <= MAX_DEFERRED_SECTION_VERTICES;
                    let old_has_picks = chunk.has_picks;
                    let old_has_verts = chunk.vertex_count != 0;
                    let chunk_visible = chunk.visible;
                    chunk.has_translucent = done.has_translucent;
                    self.has_translucent_faces |= done.has_translucent;
                    if orig_vertex_len == 0 {
                        chunk.vertex_buf = None;
                        chunk.vertex_count = 0;
                        chunk.face_ranges = None;
                        chunk.pick_buf = None;
                        chunk.uniform_pick = None;
                        chunk.has_picks = false;
                    } else {
                        chunk.vertex_count = u32::try_from(orig_vertex_len).unwrap_or(0);
                        let picks = (done.mesh.pick_ids.len() == done.mesh.vertices.len()
                            && !done.mesh.pick_ids.is_empty())
                        .then_some(done.mesh.pick_ids.as_slice());
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            self.uploaded_chunks = self.uploaded_chunks.saturating_add(1);
                            self.uploaded_input_vertices =
                                self.uploaded_input_vertices.saturating_add(orig_vertex_len);
                            self.uploaded_preprocess_us = self
                                .uploaded_preprocess_us
                                .saturating_add(done.preprocess_us);
                            match done.indexed_mode {
                                Some(true) => {
                                    self.uploaded_flat_chunks =
                                        self.uploaded_flat_chunks.saturating_add(1);
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(done.dedup_verts.len());
                                }
                                Some(false) => {
                                    self.uploaded_smooth_indexed_chunks =
                                        self.uploaded_smooth_indexed_chunks.saturating_add(1);
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(done.dedup_verts.len());
                                }
                                None if !done.use_paged => {
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(orig_vertex_len);
                                }
                                None => {}
                            }
                        }
                        let face_ranges = done.face_ranges.take();
                        let paged_built = done
                            .use_paged
                            .then(|| {
                                face_batch::build_paged_geometry(
                                    ctx.device,
                                    vertex_layout,
                                    chunk_index,
                                    &done.mesh.vertices,
                                    picks,
                                    use_indexed,
                                    max_buffer_size,
                                    wgpu::BufferUsages::empty(),
                                )
                            })
                            .flatten();
                        if let Some(paged) = paged_built {
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            {
                                self.uploaded_stored_vertices = self
                                    .uploaded_stored_vertices
                                    .saturating_add(paged.stored_vertices);
                                if paged.stored_indices > 0 && !paged.flat {
                                    self.uploaded_smooth_indexed_chunks =
                                        self.uploaded_smooth_indexed_chunks.saturating_add(1);
                                }
                            }
                            self.has_packed_faces = true;
                            self.has_repeated_faces = true;
                            self.has_uniform_colors |= paged.uniform_color;
                            self.has_uniform_picks |= paged.uniform_pick.is_some();
                            if paged.flat {
                                self.has_flat_faces = true;
                            } else {
                                self.has_smooth_faces = true;
                            }
                            chunk.face_ranges = None;
                            chunk.pick_buf = None;
                            chunk.uniform_pick = paged.uniform_pick;
                            chunk.vertex_buf = Some(VertexRange::Paged(Box::new(paged)));
                        } else if let Some(is_flat) = done.indexed_mode {
                            let idx_verts = done.dedup_verts.as_slice();
                            let idx_indices = done.dedup_indices.as_slice();
                            let idx_picks = (!done.dedup_picks.is_empty())
                                .then_some(done.dedup_picks.as_slice());
                            if pack_geometry
                                && !chunk.clip_exempt
                                && idx_verts.len() <= face_batch::MAX_VERTICES
                            {
                                chunk.face_ranges = face_ranges;
                                chunk.pick_buf = None;
                                chunk.uniform_pick = None;
                                done.face_stream = if is_flat {
                                    FacePackStream::Flat
                                } else {
                                    FacePackStream::Smooth
                                };
                            } else {
                                chunk.face_ranges = None;
                                self.has_direct_faces = true;
                                if is_flat {
                                    self.has_flat_faces = true;
                                } else {
                                    self.has_smooth_faces = true;
                                }
                                let index_count = u32::try_from(idx_indices.len()).unwrap_or(0);
                                chunk.vertex_buf = Some(VertexRange::DirectIndexed {
                                    vertices: Box::new(VertexBuffers::upload_direct_faces(
                                        ctx.device,
                                        vertex_layout,
                                        idx_verts,
                                    )),
                                    indices: Box::new(face_batch::upload_index_buffer_u32(
                                        ctx.device,
                                        idx_indices,
                                    )),
                                    index_format: wgpu::IndexFormat::Uint32,
                                    index_count,
                                    flat: is_flat,
                                });
                                (chunk.pick_buf, chunk.uniform_pick) = upload_direct_picks(
                                    ctx.device,
                                    idx_picks,
                                    "iletki-3d indexed pick ids",
                                );
                                self.has_uniform_picks |= chunk.uniform_pick.is_some();
                                self.has_uniform_colors |= chunk
                                    .vertex_buf
                                    .as_ref()
                                    .is_some_and(VertexRange::is_uniform_color);
                            }
                        } else if pack {
                            chunk.face_ranges = face_ranges;
                            chunk.pick_buf = None;
                            chunk.uniform_pick = None;
                            done.face_stream = FacePackStream::Unindexed;
                        } else {
                            chunk.face_ranges = None;
                            self.has_direct_faces = true;
                            self.has_smooth_faces = true;
                            chunk.vertex_buf = Some(VertexRange::Direct(Box::new(
                                VertexBuffers::upload_direct_faces(
                                    ctx.device,
                                    vertex_layout,
                                    &done.mesh.vertices,
                                ),
                            )));
                            (chunk.pick_buf, chunk.uniform_pick) =
                                upload_direct_picks(ctx.device, picks, "iletki-3d pick ids");
                            self.has_uniform_picks |= chunk.uniform_pick.is_some();
                            self.has_uniform_colors |= chunk
                                .vertex_buf
                                .as_ref()
                                .is_some_and(VertexRange::is_uniform_color);
                        }
                        if done.use_paged
                            && self.dedup_scratch.indices.capacity() > MAX_DEDUP_VERTICES
                        {
                            self.dedup_scratch.release_outputs();
                        }
                        if done.use_paged
                            && !matches!(chunk.vertex_buf, Some(VertexRange::Paged(_)))
                        {
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            {
                                self.uploaded_stored_vertices = self
                                    .uploaded_stored_vertices
                                    .saturating_add(orig_vertex_len);
                            }
                        }
                        chunk.has_picks = done.orig_has_picks;
                    }
                    let new_has_picks = chunk.has_picks;
                    let new_has_verts = chunk.vertex_count != 0;
                    if chunk_visible {
                        if !old_has_picks && new_has_picks {
                            self.visible_pick_chunks = self.visible_pick_chunks.saturating_add(1);
                        } else if old_has_picks && !new_has_picks {
                            self.visible_pick_chunks = self.visible_pick_chunks.saturating_sub(1);
                        }
                        if !old_has_verts && new_has_verts {
                            self.visible_face_chunks = self.visible_face_chunks.saturating_add(1);
                        } else if old_has_verts && !new_has_verts {
                            self.visible_face_chunks = self.visible_face_chunks.saturating_sub(1);
                        }
                    }
                    self.transform_table.mark_chunk(
                        chunk_index,
                        chunk.origin,
                        chunk.visible,
                        chunk.has_picks,
                        chunk.ghost,
                        chunk.opacity,
                        chunk.material_id,
                    );
                    if let Some(meta) = self.chunk_select_meta.get_mut(chunk_index) {
                        meta.repeated_face_page = u32::MAX;
                        if chunk.vertex_count != 0 {
                            meta.flags |= SELECT_META_HAS_VERTS;
                        } else {
                            meta.flags &= !SELECT_META_HAS_VERTS;
                        }
                    }
                    let had_edges = chunk.edge_buf.is_some();
                    if done.mesh.edges.is_empty() {
                        if had_edges {
                            self.wide_edges_full_rescan = true;
                        }
                        chunk.edge_buf = None;
                        chunk.edge_count = 0;
                    } else {
                        if had_edges {
                            self.wide_edges_full_rescan = true;
                        }
                        chunk.edge_count = u32::try_from(done.mesh.edges.len()).unwrap_or(0);
                        if pack_edges {
                            done.pack_edge_stream = true;
                        } else {
                            self.has_direct_edges = true;
                            chunk.edge_buf =
                                Some(VertexRange::Direct(Box::new(VertexBuffers::upload_with(
                                    ctx.device,
                                    face_batch::VertexLayout::CompactEdge,
                                    &done.mesh.edges,
                                    edge_usage,
                                ))));
                            if !self.wide_edges_full_rescan {
                                self.wide_edges_new_chunks.push(chunk_index);
                            }
                        }
                    }
                }
                let mut flat_inputs = Vec::new();
                let mut smooth_inputs = Vec::new();
                let mut unindexed_inputs = Vec::new();
                let mut edge_inputs = Vec::new();
                for done in results.iter().flatten() {
                    match done.face_stream {
                        FacePackStream::Flat => flat_inputs.push(face_batch::PackChunkInput {
                            chunk: done.chunk_index,
                            vertices: done.dedup_verts.as_slice(),
                            indices: Some(done.dedup_indices.as_slice()),
                            picks: (!done.dedup_picks.is_empty())
                                .then_some(done.dedup_picks.as_slice()),
                        }),
                        FacePackStream::Smooth => smooth_inputs.push(face_batch::PackChunkInput {
                            chunk: done.chunk_index,
                            vertices: done.dedup_verts.as_slice(),
                            indices: Some(done.dedup_indices.as_slice()),
                            picks: (!done.dedup_picks.is_empty())
                                .then_some(done.dedup_picks.as_slice()),
                        }),
                        FacePackStream::Unindexed => {
                            let picks = (done.mesh.pick_ids.len() == done.mesh.vertices.len()
                                && !done.mesh.pick_ids.is_empty())
                            .then_some(done.mesh.pick_ids.as_slice());
                            unindexed_inputs.push(face_batch::PackChunkInput {
                                chunk: done.chunk_index,
                                vertices: done.mesh.vertices.as_slice(),
                                indices: None,
                                picks,
                            });
                        }
                        FacePackStream::None => {}
                    }
                    if done.pack_edge_stream {
                        edge_inputs.push(face_batch::PackChunkInput {
                            chunk: done.chunk_index,
                            vertices: done.mesh.edges.as_slice(),
                            indices: None,
                            picks: None,
                        });
                    }
                }
                if !flat_inputs.is_empty() {
                    face_batch::pack_and_upload_stream(
                        ctx.device,
                        face_batch::PackStreamConfig {
                            layout: vertex_layout,
                            kind: PageKind::IndexedFlat,
                            repeatable: repeat_pages,
                            global_slots: use_storage,
                            max_buffer_size,
                            extra_usage: wgpu::BufferUsages::empty(),
                        },
                        &flat_inputs,
                        workers,
                        &mut uploaded_faces,
                    );
                }
                if !smooth_inputs.is_empty() {
                    face_batch::pack_and_upload_stream(
                        ctx.device,
                        face_batch::PackStreamConfig {
                            layout: vertex_layout,
                            kind: PageKind::IndexedSmooth,
                            repeatable: repeat_pages,
                            global_slots: use_storage,
                            max_buffer_size,
                            extra_usage: wgpu::BufferUsages::empty(),
                        },
                        &smooth_inputs,
                        workers,
                        &mut uploaded_faces,
                    );
                }
                if !unindexed_inputs.is_empty() {
                    face_batch::pack_and_upload_stream(
                        ctx.device,
                        face_batch::PackStreamConfig {
                            layout: vertex_layout,
                            kind: PageKind::Unindexed,
                            repeatable: repeat_pages,
                            global_slots: use_storage,
                            max_buffer_size,
                            extra_usage: wgpu::BufferUsages::empty(),
                        },
                        &unindexed_inputs,
                        workers,
                        &mut uploaded_faces,
                    );
                }
                if !edge_inputs.is_empty() {
                    face_batch::pack_and_upload_stream(
                        ctx.device,
                        face_batch::PackStreamConfig {
                            layout: face_batch::VertexLayout::CompactEdge,
                            kind: PageKind::Unindexed,
                            repeatable: repeat_pages,
                            global_slots: use_storage,
                            max_buffer_size: edge_max_buffer_size,
                            extra_usage: edge_usage,
                        },
                        &edge_inputs,
                        workers,
                        &mut uploaded_edges,
                    );
                }
                ctx.uploads.finish_upload();
            }
        }
        if batch_handled {
            dirty_slots.clear();
        }
        for chunk_index in dirty_slots {
            let Some(Some(chunk)) = self.chunks.get_mut(chunk_index) else {
                continue;
            };
            let Some(mesh) = &chunk.pending_mesh else {
                continue;
            };
            let pack =
                pack_geometry && !chunk.clip_exempt && PageBuilder::can_pack(&mesh.vertices, 3);
            let pack_edges =
                pack_geometry && !chunk.clip_exempt && PageBuilder::can_pack(&mesh.edges, 2);
            {
                let picks_slice = (mesh.pick_ids.len() == mesh.vertices.len())
                    .then_some(mesh.pick_ids.as_slice());
                let likely_indexed = use_indexed
                    && mesh.vertices.len() <= MAX_DEDUP_VERTICES
                    && mesh.vertices.len().is_multiple_of(3)
                    && (flat_corner.is_some()
                        && provoking::first_triangle_is_flat(&mesh.vertices, picks_slice));
                let face_bytes = if likely_indexed {
                    // Provoking-indexed pages store ~35% as many vertices plus u16 indices.
                    mesh.vertices.len().saturating_mul(14)
                } else {
                    let mut b = size_of_val(mesh.vertices.as_slice());
                    if pack {
                        b = b.saturating_add(mesh.vertices.len().saturating_mul(size_of::<u32>()));
                    }
                    if pack || picks_slice.is_some() {
                        b = b.saturating_add(
                            mesh.vertices.len().saturating_mul(size_of::<[u32; 2]>()),
                        );
                    }
                    b
                };
                let mut bytes = face_bytes.saturating_add(size_of_val(mesh.edges.as_slice()));
                if pack_edges {
                    bytes = bytes.saturating_add(mesh.edges.len().saturating_mul(size_of::<u32>()));
                }
                if !ctx.uploads.reserve(bytes) {
                    pending = true;
                    self.pending_upload_slots.push(chunk_index);
                    continue;
                }
            }
            if let Some(mut mesh) = chunk.pending_mesh.take() {
                let old_has_picks = chunk.has_picks;
                let old_has_verts = chunk.vertex_count != 0;
                let chunk_visible = chunk.visible;
                uploaded_any = true;
                self.pending_meshes -= 1;
                self.revision.mark_static();
                if let Some(group) = self
                    .section_groups
                    .get_mut(chunk_index / SECTION_GROUP_SIZE)
                {
                    *group = None;
                }
                let check_flat = use_indexed
                    && flat_corner.is_some()
                    && mesh.vertices.len() <= MAX_DEDUP_VERTICES;
                let init_picks = (mesh.pick_ids.len() == mesh.vertices.len())
                    .then_some(mesh.pick_ids.as_slice());
                let (face_bounds, has_translucent, flat_eligible) =
                    provoking::analyze_vertices_single_pass(
                        chunk.local_bounds,
                        &mesh.vertices,
                        init_picks,
                        chunk.palette_colors.then_some(chunk.has_translucent),
                        check_flat,
                    );
                chunk.pick_bounds_trusted = face_bounds;
                if chunk_index < overdraw::MAX_CHUNKS {
                    let areas = overdraw::projected_areas(&mesh.vertices);
                    set_face_areas(&mut self.face_areas, chunk_index, areas);
                }
                // Unclipped chunks are never culled or capped by a section.
                chunk.section_bounds_trusted = face_bounds
                    && bounds_cover_vertices(chunk.local_bounds, &mesh.edges)
                    && !chunk.clip_exempt;
                chunk.small_packed = (pack || mesh.vertices.is_empty())
                    && (pack_edges || mesh.edges.is_empty())
                    && mesh.vertices.len().saturating_add(mesh.edges.len())
                        <= MAX_DEFERRED_SECTION_VERTICES;
                chunk.has_translucent = has_translucent;
                self.has_translucent_faces |= has_translucent;
                if mesh.vertices.is_empty() {
                    chunk.vertex_buf = None;
                    chunk.vertex_count = 0;
                    chunk.face_ranges = None;
                    chunk.pick_buf = None;
                    chunk.uniform_pick = None;
                    chunk.has_picks = false;
                } else {
                    chunk.vertex_count = u32::try_from(mesh.vertices.len()).unwrap_or(0);
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let prep_start = std::time::Instant::now();
                    let mut use_paged = use_storage
                        && pack_geometry
                        && !chunk.clip_exempt
                        && !has_translucent
                        && vertex_layout == face_batch::VertexLayout::Separate
                        && mesh.vertices.len() > face_batch::MAX_VERTICES
                        && mesh.vertices.len().is_multiple_of(3);
                    // As above: merged vertices may still fit a shared page.
                    let may_fit =
                        use_paged && use_indexed && mesh.vertices.len() <= MAX_CLUSTER_VERTICES;
                    let clusters = if (!use_paged || may_fit)
                        && pack_geometry
                        && !chunk.clip_exempt
                        && !chunk.has_translucent
                        && mesh.vertices.len() >= cluster::MIN_CLUSTER_TRIS * 3
                        && mesh.vertices.len() <= MAX_CLUSTER_VERTICES
                    {
                        let mesh_mut = Arc::make_mut(&mut mesh);
                        cluster::cluster_mesh_triangles(
                            &mut mesh_mut.vertices,
                            &mut mesh_mut.pick_ids,
                            chunk.local_bounds,
                        )
                    } else {
                        None
                    };
                    let mut indexed_mode: Option<bool> = None; // Some(true)=flat, Some(false)=smooth
                    if (!use_paged || may_fit)
                        && use_indexed
                        && mesh.vertices.len().is_multiple_of(3)
                    {
                        let picks = (mesh.pick_ids.len() == mesh.vertices.len())
                            .then_some(mesh.pick_ids.as_slice());
                        if mesh.vertices.len() > MAX_DEDUP_VERTICES {
                            if provoking::build_large_exact_indexed(
                                &mut mesh,
                                provoking::local_index_workers(),
                                &mut self.dedup_scratch,
                            ) {
                                indexed_mode = Some(false);
                            }
                        } else if let Some(corner) = flat_corner
                            && flat_eligible
                        {
                            if provoking::build_provoking_indexed(
                                &mesh.vertices,
                                picks,
                                corner,
                                &mut self.dedup_scratch,
                            ) {
                                indexed_mode = Some(true);
                            }
                        } else if provoking::build_exact_indexed(
                            &mesh.vertices,
                            picks,
                            &mut self.dedup_scratch,
                        ) {
                            indexed_mode = Some(false);
                        }
                    }
                    if may_fit {
                        use_paged = indexed_mode.is_none()
                            || self.dedup_scratch.vertices.len() > face_batch::MAX_VERTICES;
                        if use_paged {
                            indexed_mode = None;
                        }
                    }
                    let single_picks = (mesh.pick_ids.len() == mesh.vertices.len()
                        && !mesh.pick_ids.is_empty())
                    .then_some(mesh.pick_ids.as_slice());
                    let paged_built = use_paged
                        .then(|| {
                            face_batch::build_paged_geometry(
                                ctx.device,
                                vertex_layout,
                                chunk_index,
                                &mesh.vertices,
                                single_picks,
                                use_indexed,
                                max_buffer_size,
                                wgpu::BufferUsages::empty(),
                            )
                        })
                        .flatten();
                    if let Some(paged) = paged_built {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            self.uploaded_chunks = self.uploaded_chunks.saturating_add(1);
                            self.uploaded_input_vertices = self
                                .uploaded_input_vertices
                                .saturating_add(chunk.vertex_count as usize);
                            self.uploaded_preprocess_us = self
                                .uploaded_preprocess_us
                                .saturating_add(prep_start.elapsed().as_micros() as usize);
                            self.uploaded_stored_vertices = self
                                .uploaded_stored_vertices
                                .saturating_add(paged.stored_vertices);
                            if paged.stored_indices > 0 && !paged.flat {
                                self.uploaded_smooth_indexed_chunks =
                                    self.uploaded_smooth_indexed_chunks.saturating_add(1);
                            }
                        }
                        self.has_packed_faces = true;
                        self.has_repeated_faces = true;
                        self.has_uniform_colors |= paged.uniform_color;
                        self.has_uniform_picks |= paged.uniform_pick.is_some();
                        if paged.flat {
                            self.has_flat_faces = true;
                        } else {
                            self.has_smooth_faces = true;
                        }
                        chunk.face_ranges = None;
                        chunk.pick_buf = None;
                        chunk.uniform_pick = paged.uniform_pick;
                        chunk.has_picks = single_picks.is_some();
                        chunk.vertex_buf = Some(VertexRange::Paged(Box::new(paged)));
                    } else {
                        // Unchanged when the chunk is not indexed, the only case that reads it.
                        let picks = (mesh.pick_ids.len() == mesh.vertices.len())
                            .then_some(mesh.pick_ids.as_slice());
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            self.uploaded_chunks = self.uploaded_chunks.saturating_add(1);
                            // `vertex_count` holds the input length: indexing may have moved the
                            // vertices out of `mesh`.
                            self.uploaded_input_vertices = self
                                .uploaded_input_vertices
                                .saturating_add(chunk.vertex_count as usize);
                            self.uploaded_preprocess_us = self
                                .uploaded_preprocess_us
                                .saturating_add(prep_start.elapsed().as_micros() as usize);
                            match indexed_mode {
                                Some(true) => {
                                    self.uploaded_flat_chunks =
                                        self.uploaded_flat_chunks.saturating_add(1);
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(self.dedup_scratch.vertices.len());
                                }
                                Some(false) => {
                                    self.uploaded_smooth_indexed_chunks =
                                        self.uploaded_smooth_indexed_chunks.saturating_add(1);
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(self.dedup_scratch.vertices.len());
                                }
                                None => {
                                    self.uploaded_stored_vertices = self
                                        .uploaded_stored_vertices
                                        .saturating_add(mesh.vertices.len());
                                }
                            }
                        }

                        if let Some(is_flat) = indexed_mode {
                            let idx_verts = self.dedup_scratch.vertices.as_slice();
                            let idx_indices = self.dedup_scratch.indices.as_slice();
                            let idx_picks = (!self.dedup_scratch.picks.is_empty())
                                .then_some(self.dedup_scratch.picks.as_slice());
                            if pack_geometry
                                && !chunk.clip_exempt
                                && idx_verts.len() <= face_batch::MAX_VERTICES
                            {
                                chunk.face_ranges = clusters
                                    .map(|c| {
                                        Box::new(FaceRanges::from_clusters(c, chunk.vertex_count))
                                    })
                                    .or_else(|| FaceRanges::new(&mesh.vertices).map(Box::new));
                                let target_builder = if is_flat {
                                    &mut flat_builder
                                } else {
                                    &mut smooth_idx_builder
                                };
                                target_builder.push_indexed(
                                    chunk_index,
                                    idx_verts,
                                    idx_indices,
                                    idx_picks,
                                    ctx.device,
                                    &mut uploaded_faces,
                                );
                                chunk.pick_buf = None;
                                chunk.uniform_pick = None;
                            } else {
                                chunk.face_ranges = None;
                                self.has_direct_faces = true;
                                if is_flat {
                                    self.has_flat_faces = true;
                                } else {
                                    self.has_smooth_faces = true;
                                }
                                let index_count = u32::try_from(idx_indices.len()).unwrap_or(0);
                                chunk.vertex_buf = Some(VertexRange::DirectIndexed {
                                    vertices: Box::new(VertexBuffers::upload_direct_faces(
                                        ctx.device,
                                        vertex_layout,
                                        idx_verts,
                                    )),
                                    indices: Box::new(face_batch::upload_index_buffer_u32(
                                        ctx.device,
                                        idx_indices,
                                    )),
                                    index_format: wgpu::IndexFormat::Uint32,
                                    index_count,
                                    flat: is_flat,
                                });
                                (chunk.pick_buf, chunk.uniform_pick) = upload_direct_picks(
                                    ctx.device,
                                    idx_picks,
                                    "iletki-3d indexed pick ids",
                                );
                                self.has_uniform_picks |= chunk.uniform_pick.is_some();
                                self.has_uniform_colors |= chunk
                                    .vertex_buf
                                    .as_ref()
                                    .is_some_and(VertexRange::is_uniform_color);
                            }
                            // A large chunk's indexed geometry is uploaded; keep no copy of it.
                            if self.dedup_scratch.indices.capacity() > MAX_DEDUP_VERTICES {
                                self.dedup_scratch.release_outputs();
                            }
                        } else if pack {
                            chunk.face_ranges = clusters
                                .map(|c| Box::new(FaceRanges::from_clusters(c, chunk.vertex_count)))
                                .or_else(|| FaceRanges::new(&mesh.vertices).map(Box::new));
                            builder.push(
                                chunk_index,
                                &mesh.vertices,
                                picks,
                                ctx.device,
                                &mut uploaded_faces,
                            );
                            chunk.pick_buf = None;
                            chunk.uniform_pick = None;
                        } else {
                            chunk.face_ranges = None;
                            self.has_direct_faces = true;
                            self.has_smooth_faces = true;
                            chunk.vertex_buf = Some(VertexRange::Direct(Box::new(
                                VertexBuffers::upload_direct_faces(
                                    ctx.device,
                                    vertex_layout,
                                    &mesh.vertices,
                                ),
                            )));
                            (chunk.pick_buf, chunk.uniform_pick) =
                                upload_direct_picks(ctx.device, picks, "iletki-3d pick ids");
                            self.has_uniform_picks |= chunk.uniform_pick.is_some();
                            self.has_uniform_colors |= chunk
                                .vertex_buf
                                .as_ref()
                                .is_some_and(VertexRange::is_uniform_color);
                        }
                        chunk.has_picks = picks.is_some();
                    }
                }
                let new_has_picks = chunk.has_picks;
                let new_has_verts = chunk.vertex_count != 0;
                if chunk_visible {
                    if !old_has_picks && new_has_picks {
                        self.visible_pick_chunks = self.visible_pick_chunks.saturating_add(1);
                    } else if old_has_picks && !new_has_picks {
                        self.visible_pick_chunks = self.visible_pick_chunks.saturating_sub(1);
                    }
                    if !old_has_verts && new_has_verts {
                        self.visible_face_chunks = self.visible_face_chunks.saturating_add(1);
                    } else if old_has_verts && !new_has_verts {
                        self.visible_face_chunks = self.visible_face_chunks.saturating_sub(1);
                    }
                }
                self.transform_table.mark_chunk(
                    chunk_index,
                    chunk.origin,
                    chunk.visible,
                    chunk.has_picks,
                    chunk.ghost,
                    chunk.opacity,
                    chunk.material_id,
                );
                if let Some(meta) = self.chunk_select_meta.get_mut(chunk_index) {
                    meta.repeated_face_page = u32::MAX;
                    if chunk.vertex_count != 0 {
                        meta.flags |= SELECT_META_HAS_VERTS;
                    } else {
                        meta.flags &= !SELECT_META_HAS_VERTS;
                    }
                }
                let had_edges = chunk.edge_buf.is_some();
                if mesh.edges.is_empty() {
                    if had_edges {
                        self.wide_edges_full_rescan = true;
                    }
                    chunk.edge_buf = None;
                    chunk.edge_count = 0;
                } else {
                    if had_edges {
                        self.wide_edges_full_rescan = true;
                    }
                    chunk.edge_count = u32::try_from(mesh.edges.len()).unwrap_or(0);
                    if pack_edges {
                        edge_builder.push(
                            chunk_index,
                            &mesh.edges,
                            None,
                            ctx.device,
                            &mut uploaded_edges,
                        );
                    } else {
                        self.has_direct_edges = true;
                        chunk.edge_buf =
                            Some(VertexRange::Direct(Box::new(VertexBuffers::upload_with(
                                ctx.device,
                                face_batch::VertexLayout::CompactEdge,
                                &mesh.edges,
                                edge_usage,
                            ))));
                        if !self.wide_edges_full_rescan {
                            self.wide_edges_new_chunks.push(chunk_index);
                        }
                    }
                }
                ctx.uploads.finish_upload();
            }
        }
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _flush_profile =
                uploaded_any.then(|| iletki_wgpu::profiling::scope("scene.upload_flush"));
            flat_builder.flush(ctx.device, &mut uploaded_faces);
            smooth_idx_builder.flush(ctx.device, &mut uploaded_faces);
            builder.flush(ctx.device, &mut uploaded_faces);
            for (index, faces) in uploaded_faces {
                if faces.repeats() {
                    self.has_repeated_pages = true;
                    self.has_repeated_faces = true;
                } else {
                    self.has_packed_faces = true;
                }
                if faces.is_flat() {
                    self.has_flat_faces = true;
                } else {
                    self.has_smooth_faces = true;
                }
                if let VertexRange::Packed { page, .. } = &faces
                    && page.is_repeated_instanced()
                {
                    let ptr = Arc::as_ptr(page) as usize;
                    let page_idx = if let Some(&existing) = self.repeated_face_page_map.get(&ptr) {
                        existing
                    } else if let Ok(idx) = u32::try_from(self.repeated_face_pages.len()) {
                        self.repeated_face_pages.push(Arc::clone(page));
                        self.repeated_face_page_map.insert(ptr, idx);
                        idx
                    } else {
                        u32::MAX
                    };
                    if let Some(meta) = self.chunk_select_meta.get_mut(index) {
                        meta.repeated_face_page = page_idx;
                    }
                }
                if let Some(Some(chunk)) = self.chunks.get_mut(index) {
                    chunk.vertex_buf = Some(faces);
                }
            }

            edge_builder.flush(ctx.device, &mut uploaded_edges);
            for (index, edges) in uploaded_edges {
                if edges.repeats() {
                    self.has_repeated_pages = true;
                    self.has_repeated_edges = true;
                } else {
                    self.has_packed_edges = true;
                }
                if let Some(Some(chunk)) = self.chunks.get_mut(index) {
                    chunk.edge_buf = Some(edges);
                    if !self.wide_edges_full_rescan {
                        self.wide_edges_new_chunks.push(index);
                    }
                }
            }
        }
        if self.pending_meshes == 0 {
            flat_builder.release_scratch();
            smooth_idx_builder.release_scratch();
            builder.release_scratch();
            edge_builder.release_scratch();
        }
        self.page_builders = [flat_builder, smooth_idx_builder, builder, edge_builder];
        if uploaded_any {
            self.geometry_revision = self.geometry_revision.wrapping_add(1);
            self.scene_envelope = None;
            if !self.selected_slots.is_empty() {
                self.selected_revision = self.selected_revision.wrapping_add(1);
                self.selected_bounds_revision = self.selected_bounds_revision.wrapping_add(1);
            }
        }

        let picking = ctx.picking_rect_px();
        let oit_active = picking.is_none() && self.oit_active();
        let sorted_alpha_active = picking.is_none() && !oit_active && self.sorted_alpha_active();
        let skip_translucent_opaque = oit_active || sorted_alpha_active;
        if picking.is_none() {
            self.prepare_wide_edges(ctx);
        }
        let has_custom_materials = self.materials.has_custom_materials();
        if has_custom_materials
            && picking.is_none()
            && let Some(pipelines) = self.pipelines.as_mut()
        {
            pipelines.ensure_materials(ctx, ctx.selection_id_attachment());
            if (self.has_repeated_pages || self.has_repeated_faces)
                && let Some(mat_storage) = pipelines
                    .materials
                    .as_mut()
                    .and_then(|mats| mats.storage.as_mut())
            {
                let _depth = crate::shading::depth_write::scope(pipelines.depth_write);
                let _bias = crate::shading::face_bias::scope(pipelines.face_bias);
                mat_storage.ensure_repeated(ctx, vertex_layout);
            }
        }
        let uses_style = self.uses_style_pipelines();
        let is_xray = self.is_xray_active();
        let draws_edges = self.draws_edges();
        let wide_visible_ready =
            self.wide_visible_ready() || self.prepared_line_edges(ctx).is_some();
        let defer_edges_post_opaque = self.defer_edges_to_post_opaque();
        let prepass_requested = ctx.depth_prepass_requested()
            || (ctx.depth_prepass_auto() && use_storage && self.depth_prepass_pays_off(ctx));
        // The depth prepass covers opaque faces without custom materials or styles. Clipped faces
        // run the same clip test (`discard` or clip distances) in both passes, since both passes
        // run the same shaders. Section caps need nothing more: they run after the opaque passes,
        // read only the depth those leave, which the prepass keeps exact, and clear the stencil
        // themselves, which no face pipeline writes.
        let depth_roles_exact = picking.is_none()
            && self.draw_order == DrawOrder::Normal
            && !uses_style
            && !is_xray
            && !has_custom_materials
            && (skip_translucent_opaque || !self.has_translucent_faces)
            && self.pipelines.as_ref().is_some_and(|p| p.depth_write);
        let prepass_wanted = depth_roles_exact && prepass_requested;
        // Known from the previous frame: the first frame draws without the query's pipelines.
        let tie_probe_wanted = depth_roles_exact
            && self
                .gpu_cull_scene
                .as_ref()
                .is_some_and(|scene| scene.has_ordered);
        let active_pipelines_id = self.active_pipelines_id;
        let mut prepass_ready = false;
        let mut tie_probe_ready = false;
        if let Some(pipelines) = self.pipelines.as_mut() {
            let has_clip_planes = !ctx.camera.clip_planes().is_empty();
            let is_picking = picking.is_some();
            let use_select = !is_picking && ctx.selection_id_attachment();
            let has_selection = !is_picking && !self.selected_slots.is_empty();
            let need_thin_edges = !is_picking && draws_edges && !wide_visible_ready;
            let bf_cull = !is_picking && self.backface_culling && !has_clip_planes;
            let need_color_faces = !is_picking && !uses_style && !is_xray;
            let need_color_edges = !is_picking && !uses_style && need_thin_edges;
            let need_cull_faces = bf_cull && self.closed_solid_chunks > 0;
            let need_non_cull_faces =
                !bf_cull || self.open_solid_chunks > 0 || self.has_translucent_faces;

            let storage_pick_ok = pipelines.storage.as_ref().is_some_and(|s| s.pick_supported);
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let storage_pick_ok = storage_pick_ok && self.profile_batch_picking;
            let packed_pick_ok = pipelines
                .packed
                .as_ref()
                .is_some_and(|pk| pk.pick_supported);
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let packed_pick_ok = packed_pick_ok && self.profile_batch_picking;

            let any_faces =
                self.has_direct_faces || self.has_packed_faces || self.has_repeated_faces;
            let any_edges =
                self.has_direct_edges || self.has_packed_edges || self.has_repeated_edges;

            let (
                need_direct_faces,
                need_direct_edges,
                need_direct_pick,
                need_packed_faces,
                need_packed_edges,
                need_packed_pick,
                need_storage_faces,
                need_storage_edges,
                need_storage_pick,
                need_repeated_faces,
                need_repeated_edges,
                need_repeated_mask,
            ) = if use_storage {
                (
                    self.has_direct_faces,
                    self.has_direct_edges,
                    is_picking
                        && (self.has_direct_faces
                            || (!storage_pick_ok
                                && (self.has_packed_faces || self.has_repeated_faces))),
                    false,
                    false,
                    false,
                    self.has_packed_faces,
                    self.has_packed_edges,
                    is_picking
                        && storage_pick_ok
                        && (self.has_packed_faces || self.has_repeated_faces),
                    self.has_repeated_faces,
                    self.has_repeated_edges,
                    self.has_repeated_faces,
                )
            } else {
                let packed_avail = pack_geometry && pipelines.packed.is_some();
                (
                    any_faces,
                    any_edges,
                    is_picking && any_faces,
                    packed_avail && !use_select && self.has_packed_faces,
                    packed_avail && !use_select && self.has_packed_edges,
                    is_picking
                        && packed_avail
                        && packed_pick_ok
                        && (self.has_packed_faces || self.has_repeated_faces),
                    false,
                    false,
                    false,
                    packed_avail && !use_select && self.has_repeated_faces,
                    packed_avail && !use_select && self.has_repeated_edges,
                    false,
                )
            };

            let demand = crate::shading::PipelineDemand {
                has_clip_planes,
                antialiased_section: view_section_aa,
                picking: is_picking,
                use_select,
                has_selection,
                has_clip_exempt: self.clip_exempt_chunks > 0,
                need_color_faces,
                need_color_edges,
                need_non_cull_faces,
                need_cull_faces,
                has_smooth_faces: self.has_smooth_faces,
                has_flat_faces: self.has_flat_faces,
                need_direct_faces,
                need_direct_edges,
                need_direct_pick,
                need_direct_object_pick: need_direct_pick && self.has_uniform_picks,
                need_uniform_color_faces: (need_direct_faces || need_repeated_faces)
                    && self.has_uniform_colors,
                need_packed_faces,
                need_packed_edges,
                need_packed_pick,
                need_storage_faces,
                need_storage_edges,
                need_storage_pick,
                need_repeated_faces,
                need_repeated_edges,
                need_repeated_mask,
            };
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.pipelines");
            pipelines.ensure_for_demand(ctx, demand);
            let plain_edge_demand =
                (!is_picking && defer_edges_post_opaque && use_select && need_color_edges)
                    .then_some(crate::shading::PipelineDemand {
                        use_select: false,
                        need_color_faces: false,
                        ..demand
                    });
            if let Some(plain_edge_demand) = plain_edge_demand {
                pipelines.ensure_for_demand(ctx, plain_edge_demand);
            }
            if tie_probe_wanted {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.tie_probe_pipelines");
                let (_, probe) = match &mut self.tie_probe_pipelines {
                    Some(set) if set.0 == active_pipelines_id => set,
                    slot => slot.insert((
                        active_pipelines_id,
                        pipelines.new_depth_prepass_sharing_layouts(DepthRole::TieProbe),
                    )),
                };
                probe.ensure_for_demand(ctx, faces_only(demand));
                tie_probe_ready = true;
            }
            if prepass_wanted {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.depth_prepass_pipelines");
                let set = match &mut self.depth_prepass_pipelines {
                    Some(set) if set.source_id == active_pipelines_id => set,
                    slot => slot.insert(DepthPrepassPipelines {
                        source_id: active_pipelines_id,
                        depth_only: pipelines
                            .new_depth_prepass_sharing_layouts(DepthRole::DepthOnly),
                        equal: pipelines.new_depth_prepass_sharing_layouts(DepthRole::Equal),
                    }),
                };
                let no_masks = crate::shading::PipelineDemand {
                    has_selection: false,
                    ..demand
                };
                set.equal.ensure_for_demand(ctx, no_masks);
                if let Some(plain_edge_demand) = plain_edge_demand {
                    set.equal.ensure_for_demand(ctx, plain_edge_demand);
                }
                set.depth_only.ensure_for_demand(ctx, faces_only(demand));
                prepass_ready = true;
            }
        }
        // Single-colour chunks, before the early returns below: every chunk is uploaded by now.
        if self.has_uniform_colors {
            // Draws since the previous prepare: [sibling pipeline, expanded stream, skipped].
            let draws = face_batch::take_uniform_color_counts();
            let scan = self.refresh_uniform_color_scan();
            let keep = self.uniform_colors_need_expansion(scan.shaded_chunks);
            let saved = match scan.synced {
                Some((synced, saved)) if synced == keep => {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    iletki_wgpu::profiling::count("scene.uniform_color_expanded_chunks", 0);
                    saved
                }
                _ => Self::sync_uniform_colors(
                    &mut self.chunks,
                    &mut self.uniform_color_expander,
                    &mut self.paged_expanded_bufs,
                    keep,
                    ctx,
                ),
            };
            self.uniform_color_scan = Some(UniformColorScan {
                synced: Some((keep, saved)),
                ..scan
            });
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            {
                iletki_wgpu::profiling::count("scene.uniform_color_variant_draws", draws[0]);
                iletki_wgpu::profiling::count("scene.uniform_color_expanded_draws", draws[1]);
                iletki_wgpu::profiling::count("scene.uniform_color_missing_draws", draws[2]);
                iletki_wgpu::profiling::count(
                    "scene.uniform_color_expansion_kept",
                    usize::from(keep),
                );
                iletki_wgpu::profiling::count(
                    "scene.uniform_color_saved_kib",
                    usize::try_from(saved / 1024).unwrap_or(usize::MAX),
                );
            }
            let _ = draws;
        } else {
            let _ = face_batch::take_uniform_color_counts();
        }
        // Later early returns keep this frame's answer.
        if prepass_ready {
            self.depth_prepass_views.push(ctx.viewport_id);
        }
        if tie_probe_ready {
            self.tie_probe_views.push(ctx.viewport_id);
        }
        if use_storage {
            self.transform_table.sync(ctx.device, ctx.queue);
            if has_custom_materials && picking.is_none() {
                self.materials.sync_ssbo(ctx.device, ctx.queue);
            }
        }
        if has_custom_materials
            && picking.is_none()
            && let Some(p) = self.pipelines.as_ref()
            && let Some(mats) = p.materials.as_ref()
        {
            self.materials.sync_direct(
                ctx.device,
                ctx.queue,
                &mats.direct_material_layout,
                p.dynamic_uniforms,
            );
        }
        // Hidden edges need every chunk's edges, also of chunks GPU occlusion culling drops: they
        // get their own list, culled by the frustum and sections only.
        // `Under` and `Over` layers do not use two-phase Hi-Z occlusion culling: `Over` paints in
        // the gizmo pass (where Phase 2 never runs) and `Under` must finish before `Normal` layers
        // write depth so it never overwrites them in Phase 2.
        let want_gpu_cull = use_storage
            && picking.is_none()
            && self.draw_order == DrawOrder::Normal
            && !self.uses_style_pipelines()
            && !is_xray
            && ctx.supports_gpu_culling()
            && gpu_cull::supports(ctx.device);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let want_gpu_cull = want_gpu_cull && self.profile_gpu_culling;
        if want_gpu_cull {
            let cull_key = (
                self.geometry_revision,
                skip_translucent_opaque,
                draws_edges,
                false,
            );
            if self.gpu_cull_built_key != cull_key {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.gpu_cull_scene");
                let materials = &self.materials;
                #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
                let min_culled_page_elements = gpu_cull::MIN_CULLED_PAGE_ELEMENTS;
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let min_culled_page_elements = self.profile_min_culled_page_elements;
                self.gpu_cull_scene = GpuCullScene::build(
                    ctx.device,
                    self.geometry_revision,
                    self.chunks
                        .iter()
                        .enumerate()
                        .filter_map(|(chunk_index, entry)| {
                            let chunk = entry.as_ref()?;
                            if chunk.vertex_count == 0 && chunk.edge_count == 0 {
                                return None;
                            }
                            let translucent = Self::chunk_is_translucent(chunk, materials);
                            let vertex_buf = if skip_translucent_opaque && translucent {
                                None
                            } else {
                                chunk.vertex_buf.as_ref()
                            };
                            let edge_buf = draws_edges.then_some(chunk.edge_buf.as_ref()).flatten();
                            if vertex_buf.is_none() && edge_buf.is_none() {
                                return None;
                            }
                            Some(CullChunkInput {
                                chunk_index,
                                origin: chunk.origin,
                                local_bounds: chunk.local_bounds,
                                trusted: chunk.section_bounds_trusted,
                                translucent,
                                closed_solid: chunk.closed_solid,
                                vertex_buf,
                                face_ranges: chunk.face_ranges.as_deref(),
                                edge_buf,
                            })
                        }),
                    min_culled_page_elements,
                );
                self.gpu_cull_built_key = cull_key;
                self.gpu_cull_bounds_dirty = false;
            }
            // Scenes too small for GPU culling never pay for compiling its shaders.
            if self.gpu_cull_scene.is_some() && self.gpu_cull_pipelines.is_none() {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.gpu_cull_pipelines");
                self.gpu_cull_pipelines =
                    Some(GpuCullPipelines::new(ctx.device, ctx.pipeline_cache()));
            }
            if self.hidden_edges_active()
                && let Some(pipelines) = self.gpu_cull_pipelines.as_mut()
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.gpu_cull_pipelines");
                pipelines.ensure_hidden(ctx.device, ctx.pipeline_cache());
            }
            if self.gpu_cull_bounds_dirty && self.gpu_cull_scene.is_some() {
                let bounds = self.world_bounds();
                if let Some(gpu_scene) = self.gpu_cull_scene.as_mut() {
                    gpu_scene.update_world_bounds(bounds);
                }
                self.gpu_cull_bounds_dirty = false;
            }
        }
        if picking.is_none() {
            self.sync_shared_selection(ctx.device, ctx.queue, use_storage);
        }
        let Some(p) = self.pipelines.as_ref() else {
            return pending;
        };
        let batch = p.dynamic_uniforms;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let batch = batch && self.profile_batch_uniforms;
        let index = self
            .views
            .iter()
            .position(|view| view.id == ctx.viewport_id && view.picking == picking.is_some())
            .unwrap_or_else(|| {
                let index = self.views.len();
                let mut view = ViewObjects::new(ctx, batch, picking.is_some());
                view.pipelines_id = self.active_pipelines_id;
                self.views.push(view);
                index
            });
        let Some(view) = self.views.get_mut(index) else {
            return pending;
        };
        if view.pipelines_id != self.active_pipelines_id {
            view.reset_pipeline_bindings(self.active_pipelines_id);
        }
        view.use_antialiased_section = view_section_aa;
        if let Some(globals) = self.globals.as_ref() {
            let view_globals = view
                .globals
                .get_or_insert_with(|| ViewGlobalsGpu::new(ctx.device, globals));
            if view_globals.sync(
                ctx.device,
                ctx.queue,
                globals,
                &self.lighting,
                self.studio_ibl.as_ref(),
            ) {
                view.opaque_bundle = None;
            }
        }
        if use_storage && let Some(storage_pl) = &p.storage {
            let binding = view
                .storage_binding
                .get_or_insert_with(|| StorageViewBinding::new(ctx.device));
            binding.update(
                ctx.device,
                ctx.queue,
                &storage_pl.layout,
                &self.transform_table,
                cam_pos,
            );
            if let Some(mat_storage) = p.materials.as_ref().and_then(|m| m.storage.as_ref()) {
                binding.update_materials(
                    ctx.device,
                    &mat_storage.layout,
                    &self.transform_table,
                    &self.materials,
                );
            }
        }
        if picking.is_none() {
            self.prepare_section_caps(ctx, index, use_storage);
            self.prepare_style(ctx, index);
            self.prepare_gtao(ctx, index);
            let depth_sampleable =
                !matches!(
                    ctx.camera.projection,
                    iletki_core::Projection::Ortho2D { .. }
                ) && gtao::supports_depth_sampling(ctx.device, ctx.depth_format, ctx.msaa_samples);
            let sil_active = self.silhouette.is_some() && depth_sampleable;
            let cs_active = self.contact_shadows.is_some()
                && self.draw_order == DrawOrder::Normal
                && !self.gtao_suppressed()
                && depth_sampleable;
            if let Some(view) = self.views.get_mut(index) {
                view.silhouette_active = sil_active;
                view.contact_shadow_active = cs_active;
            }
            self.prepare_oit(ctx, index, use_storage, oit_active);
            self.prepare_sorted_alpha(ctx, index, use_storage, sorted_alpha_active);
            if let Some(cfg) = self.ground_shadow
                && self.draw_order == DrawOrder::Normal
                && !self.gtao_suppressed()
                && let Some(p) = self.pipelines.as_ref()
            {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _profile = iletki_wgpu::profiling::scope("scene.ground_shadow_prepare");
                let vertex_layout = p.vertex_layout;
                let storage_layout = p.storage.as_ref().map(|s| &s.layout);
                let caster_rev = (self.geometry_revision, self.caster_transform_rev);
                let chunks = &self.chunks;
                let materials = &self.materials;
                let transform_table = &self.transform_table;
                self.ground_shadows.prepare(
                    ctx,
                    &cfg,
                    caster_rev,
                    vertex_layout,
                    storage_layout,
                    transform_table,
                    || {
                        chunks
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, entry)| {
                                let chunk = entry.as_ref()?;
                                if !chunk.visible
                                    || chunk.vertex_count == 0
                                    || Self::chunk_is_translucent(chunk, materials)
                                {
                                    return None;
                                }
                                let vertex_buf = chunk.vertex_buf.as_ref()?;
                                Some(GroundCaster {
                                    slot,
                                    origin: chunk.origin,
                                    placed_bounds: chunk.placed_bounds(),
                                    rotation: chunk.gpu_rotation(),
                                    object_flags: chunk.object_flags(),
                                    vertex_buf,
                                })
                            })
                            .collect()
                    },
                );
            }
        }
        let draws_edges = self.draws_edges();
        let hidden_edges = self.hidden_edges_active();
        // Wide edges and deferred hidden+visible edges draw outside the face render bundle.
        let line_edges = self.prepared_line_edges(ctx);
        let wide_edges = self.wide_visible_ready();
        let bundle_edges = draws_edges
            && !wide_edges
            && line_edges.is_none()
            && !self.defer_edges_to_post_opaque();
        let edge_vertex_scale = if wide_edges {
            crate::wide_edges::VERTEX_SCALE
        } else if line_edges.is_some() {
            crate::wide_edges::LINE_VERTEX_SCALE
        } else {
            0
        };
        let uses_style = self.uses_style_pipelines();
        let Some(p) = self.pipelines.as_ref() else {
            return pending;
        };
        let Some(view) = self.views.get_mut(index) else {
            return pending;
        };
        view.line_edges = line_edges;
        if picking.is_none() {
            let update = {
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let _scope = iletki_wgpu::profiling::scope("scene.outline_bounds_prepare");
                if self.selected_slots.len() > LARGE_SELECTION_ENVELOPE_THRESHOLD {
                    view.outline_bounds.update_envelope(
                        ctx,
                        self.revision,
                        self.shared_selected_envelope,
                    )
                } else {
                    view.outline_bounds.update(
                        ctx,
                        self.revision,
                        self.chunks.len(),
                        self.selected_slots.iter().filter_map(|index| {
                            let chunk = self.chunks.get(index)?.as_ref()?;
                            (chunk.visible && chunk.vertex_count != 0)
                                .then(|| (index, chunk.placed_bounds(), chunk.origin))
                        }),
                    )
                }
            };
            match update {
                OutlineUpdate::Unchanged => return pending,
                OutlineUpdate::Selection if self.selected_slots.is_empty() => {
                    view.mask.clear();
                    return pending;
                }
                OutlineUpdate::Selection
                    if use_storage
                        && (view.storage_faces.has_packed()
                            || view.retained_full_scene
                            || view.gpu_cull_active) =>
                {
                    return pending;
                }
                OutlineUpdate::Selection
                    if pack_geometry && !use_storage && view.faces.has_packed() =>
                {
                    if let Some(packed) = &p.packed
                        && Self::prepare_packed_mask(
                            ctx,
                            &packed.layout,
                            &self.chunks,
                            &self.selected_slots,
                            view,
                        )
                    {
                        // A dense mask uses the cached face ranges and its own uniform pages.
                        // Direct face draws already have their own transform slots.
                        return pending;
                    }
                }
                OutlineUpdate::Selection | OutlineUpdate::View => {}
            }
        }

        view.depth_faces_ready = false;
        let projection = ctx.camera.view_proj_relative(ctx.logical_size);
        let frustum = iletki_core::Frustum::from_view_proj_reverse_z(projection);
        let pick_volume = picking.map(|rect| PickVolume::new(projection, ctx.active_px, rect));
        let cull_sections = !ctx.camera.clip_planes().is_empty()
            && (picking.is_some() || section == Some(SectionAa::Raster));
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let cull_sections = cull_sections && self.profile_section_culling;
        let bridge_sections_enabled = picking.is_none() && cull_sections && pack_geometry;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let bridge_sections_enabled = bridge_sections_enabled && self.profile_section_bridging;
        let section_volume = cull_sections.then(|| SectionVolume::new(ctx.camera));
        let group_visibility = self.chunks.len() >= SECTION_GROUP_SIZE * 4;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let group_visibility = group_visibility && self.profile_section_groups;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let profiling = iletki_wgpu::profiling::active();

        // A single page can contain both closed solids and two-sided shells.
        // Keep contiguous runs batched, but never merge across a change in
        // rasterizer culling. The GPU-driven path already separates buckets.
        let mixed_culling = picking.is_none()
            && self.backface_culling
            && ctx.camera.clip_planes().is_empty()
            && self.closed_solid_chunks != 0
            && (self.open_solid_chunks != 0
                || (!skip_translucent_opaque && self.has_translucent_faces));
        let mut previous_cull = false;
        let mut face_switch = |chunk: &ChunkEntry| {
            let cull = chunk.closed_solid && !Self::chunk_is_translucent(chunk, &self.materials);
            let changed = cull != previous_cull;
            previous_cull = cull;
            changed.then_some(cull)
        };

        if use_storage {
            view.faces.clear();
            view.edges.clear();
            view.mask.clear();
            if picking.is_none() {
                if want_gpu_cull
                    && let (Some(gpu_pipelines), Some(gpu_scene)) =
                        (&self.gpu_cull_pipelines, &self.gpu_cull_scene)
                {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    let _visibility = iletki_wgpu::profiling::scope("scene.visibility");
                    let mut uniforms = CullViewUniforms::build(
                        ctx.camera,
                        ctx.logical_size,
                        ctx.dpi_scale,
                        ctx.active_px,
                        self.transform_table.anchor(),
                        cull_sections,
                        self.backface_culling,
                        gpu_scene,
                    );
                    uniforms.edge_vertex_scale = edge_vertex_scale;
                    if GpuCullView::ensure_and_update(
                        &mut view.gpu_cull,
                        ctx.device,
                        ctx.queue,
                        gpu_pipelines,
                        gpu_scene,
                        &self.transform_table,
                        &uniforms,
                        cam_pos,
                        hidden_edges,
                    )
                    .is_some()
                    {
                        view.retained_full_scene = false;
                        view.opaque_bundle = None;
                        view.gpu_cull_active = true;
                        view.draws.clear();
                        view.direct_uniforms.clear();
                        view.storage_faces.clear();
                        view.storage_edges.clear();
                        view.has_edges = gpu_scene.has_edges;

                        for &chunk_index in &gpu_scene.extra_chunks {
                            let Some(Some(chunk)) = self.chunks.get(chunk_index) else {
                                continue;
                            };
                            if !chunk.visible || (chunk.vertex_count == 0 && chunk.edge_count == 0)
                            {
                                continue;
                            }
                            let placed = chunk.placed_bounds();
                            if chunk.section_bounds_trusted {
                                let bounds = Bounds3::from_corners(
                                    chunk.origin + placed.min,
                                    chunk.origin + placed.max,
                                );
                                if !bounds.is_empty()
                                    && !frustum.intersects_bounds_world(bounds, cam_pos)
                                {
                                    continue;
                                }
                            }
                            let offset_rel = (chunk.origin - cam_pos).to_f32();
                            if chunk.section_bounds_trusted
                                && section_volume
                                    .as_ref()
                                    .is_some_and(|v| v.excludes(placed, offset_rel))
                            {
                                continue;
                            }
                            let skip_face = (oit_active && is_xray)
                                || (skip_translucent_opaque
                                    && Self::chunk_is_translucent(chunk, &self.materials));
                            let face_extra = (!skip_face)
                                .then(|| {
                                    chunk.vertex_buf.as_ref().filter(|v| {
                                        !gpu_cull::face_in_gpu_cull(
                                            v,
                                            chunk.face_ranges.is_some(),
                                            gpu_scene.cull_pages,
                                        )
                                    })
                                })
                                .flatten();
                            let edge_extra = chunk
                                .edge_buf
                                .as_ref()
                                .filter(|e| !gpu_cull::edge_in_gpu_cull(e));
                            let needs_direct = face_extra.is_some_and(VertexRange::is_direct)
                                || edge_extra.is_some_and(VertexRange::is_direct);
                            let draw_index = if needs_direct {
                                let idx = view.draws.len();
                                let uniforms = chunk.object_uniforms(offset_rel);
                                view.draws.push(PreparedObject {
                                    chunk: chunk_index,
                                    section_culled: false,
                                    bridge_section_gap: false,
                                    direct_slot: Some(view.direct_uniforms.len()),
                                    uniforms,
                                });
                                view.direct_uniforms.push(uniforms);
                                idx
                            } else {
                                0
                            };
                            if let Some(geometry) = face_extra {
                                view.storage_faces
                                    .push_color(geometry, draw_index, false, false, true);
                            }
                            if let Some(geometry) = edge_extra {
                                view.has_edges = true;
                                view.storage_edges
                                    .push_color(geometry, draw_index, false, false, true);
                            }
                        }
                        view.storage_faces
                            .upload_proto_buffers(ctx.device, ctx.queue);
                        view.storage_edges
                            .upload_proto_buffers(ctx.device, ctx.queue);
                        if !view.direct_uniforms.is_empty() {
                            view.upload(ctx.device, ctx.queue, &p.object_layout);
                        }
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        if profiling {
                            iletki_wgpu::profiling::count("scene.gpu_cull_active", 1);
                            iletki_wgpu::profiling::count(
                                "scene.gpu_cull_items",
                                gpu_scene.item_count as usize,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.paged_pages",
                                gpu_scene.paged_pages,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.paged_slices",
                                gpu_scene.paged_slices,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.paged_clusters",
                                gpu_scene.paged_clusters,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.paged_metadata_bytes",
                                gpu_scene.paged_metadata_bytes,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.gpu_cull_hidden_list_bytes",
                                view.gpu_cull
                                    .as_ref()
                                    .map_or(0, |v| v.hidden_list_bytes() as usize),
                            );
                            iletki_wgpu::profiling::count("scene.retained_hit", 1);
                            iletki_wgpu::profiling::count(
                                "scene.scanned_slots",
                                gpu_scene.extra_chunks.len(),
                            );
                            iletki_wgpu::profiling::count(
                                "scene.opaque_draws",
                                gpu_scene
                                    .buckets
                                    .len()
                                    .saturating_add(view.storage_faces.count())
                                    .saturating_add(view.storage_edges.count()),
                            );
                            iletki_wgpu::profiling::count("scene.face_page_writes", 0);
                            iletki_wgpu::profiling::count("scene.edge_page_writes", 0);
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_chunks",
                                self.uploaded_chunks,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_flat_chunks",
                                self.uploaded_flat_chunks,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_smooth_indexed_chunks",
                                self.uploaded_smooth_indexed_chunks,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_input_vertices",
                                self.uploaded_input_vertices,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_stored_vertices",
                                self.uploaded_stored_vertices,
                            );
                            iletki_wgpu::profiling::count(
                                "scene.uploaded_preprocess_us",
                                self.uploaded_preprocess_us,
                            );
                        }
                        return pending;
                    }
                }
                view.gpu_cull_active = false;
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let visibility = iletki_wgpu::profiling::scope("scene.visibility");
                let env = self.scene_envelope.get_or_insert_with(|| {
                    let mut bounds = SectionGroup::default();
                    let mut all_trusted = true;
                    let mut all_small_packed = true;
                    let mut has_packed = false;
                    for chunk in self.chunks.iter().flatten() {
                        if chunk.vertex_count == 0 && chunk.edge_count == 0 {
                            continue;
                        }
                        if chunk.section_bounds_trusted {
                            bounds.include(chunk.origin, chunk.placed_bounds());
                        } else {
                            bounds.mark_untrusted();
                            all_trusted = false;
                        }
                        all_small_packed &= chunk.small_packed;
                        has_packed |= chunk.vertex_buf.as_ref().is_some_and(|v| !v.is_direct())
                            || chunk.edge_buf.as_ref().is_some_and(|e| !e.is_direct());
                    }
                    SceneEnvelope {
                        bounds,
                        all_trusted,
                        all_small_packed,
                        has_packed,
                    }
                });
                let retain_eligible = env.has_packed
                    && env.all_trusted
                    && self.hidden_chunks.saturating_mul(16) <= self.chunks.len();
                let frustum_all_inside =
                    retain_eligible && env.bounds.inside_frustum(&frustum, cam_pos);
                let fast_retain = frustum_all_inside
                    && (!cull_sections
                        || section_volume.as_ref().is_some_and(|volume| {
                            env.bounds.section_relation(volume, cam_pos) == SectionRelation::Inside
                        }));
                let all_small_packed = env.all_small_packed;

                self.section_relations.clear();
                let mut crossing_groups = 0usize;
                let mut outside_groups = 0usize;
                let mut crossing_frustum_groups = 0usize;
                if !fast_retain && group_visibility {
                    self.section_groups
                        .resize_with(self.chunks.len().div_ceil(SECTION_GROUP_SIZE), || None);
                    for (cached, chunks) in self
                        .section_groups
                        .iter_mut()
                        .zip(self.chunks.chunks(SECTION_GROUP_SIZE))
                    {
                        let group = cached.get_or_insert_with(|| {
                            let mut bounds = SectionGroup::default();
                            for chunk in chunks.iter().flatten() {
                                if chunk.section_bounds_trusted {
                                    bounds.include(chunk.origin, chunk.placed_bounds());
                                } else if chunk.vertex_count != 0 || chunk.edge_count != 0 {
                                    bounds.mark_untrusted();
                                }
                            }
                            bounds
                        });
                        let relation = section_volume
                            .as_ref()
                            .map_or(SectionRelation::Crossing, |volume| {
                                group.section_relation(volume, cam_pos)
                            });
                        let outside_frustum = group.outside_frustum(&frustum, cam_pos);
                        let outside = outside_frustum
                            || (relation == SectionRelation::Outside && group.all_trusted());
                        let inside_frustum = !outside && group.inside_frustum(&frustum, cam_pos);
                        outside_groups += usize::from(outside);
                        crossing_frustum_groups += usize::from(!outside && !inside_frustum);
                        crossing_groups +=
                            usize::from(relation == SectionRelation::Crossing && !outside);
                        self.section_relations
                            .push((relation, inside_frustum, outside));
                    }
                }
                let group_count = self.section_relations.len();
                let bridge_sections = bridge_sections_enabled
                    && group_count != 0
                    && crossing_groups >= group_count - group_count / 4;
                // Keep the retained full-scene draw list when:
                // 1. All geometry fits inside the frustum and (if clipped) inside or bridged; or
                // 2. Every chunk is tiny and >=75% of groups are visible (avoiding thousands of
                //    fragmented instanced draw splits to frustum-cull a few percent of boxes); or
                // 3. Unclipped view where 0 groups are outside and >=94% are wholly inside.
                let retain_small = retain_eligible
                    && all_small_packed
                    && group_count != 0
                    && outside_groups.saturating_mul(4) < group_count
                    && (!cull_sections || bridge_sections);
                let retain_near_full = retain_eligible
                    && !cull_sections
                    && group_count != 0
                    && outside_groups == 0
                    && crossing_frustum_groups.saturating_mul(16) <= group_count;
                let can_retain_full = fast_retain || retain_small || retain_near_full;

                if can_retain_full {
                    let rebuilt = !view.retained_full_scene
                        || view.retained_mixed_culling != mixed_culling
                        || view.retained_geometry_rev != self.geometry_revision;
                    if rebuilt {
                        view.opaque_bundle = None;
                        view.retained_mixed_culling = mixed_culling;
                        view.draws.clear();
                        view.direct_uniforms.clear();
                        view.storage_faces.clear();
                        view.storage_edges.clear();
                        let mut has_edges = false;
                        for (chunk_index, entry) in self.chunks.iter().enumerate() {
                            let Some(chunk) = entry else { continue };
                            if chunk.vertex_count == 0 && chunk.edge_count == 0 {
                                continue;
                            }
                            let skip_face = (oit_active && is_xray)
                                || (skip_translucent_opaque
                                    && Self::chunk_is_translucent(chunk, &self.materials));
                            let face_buf =
                                (!skip_face).then_some(chunk.vertex_buf.as_ref()).flatten();
                            let edge_buf = chunk.edge_buf.as_ref();
                            if mixed_culling
                                && face_buf.is_some()
                                && let Some(enabled) = face_switch(chunk)
                            {
                                view.storage_faces.switch_face_culling(enabled);
                            }
                            let face_direct = face_buf.is_some_and(VertexRange::is_direct);
                            let edge_direct = edge_buf.is_some_and(VertexRange::is_direct);
                            if face_direct || edge_direct {
                                if !chunk.visible {
                                    continue;
                                }
                                let draw_index = view.draws.len();
                                let uniforms =
                                    chunk.object_uniforms((chunk.origin - cam_pos).to_f32());
                                view.draws.push(PreparedObject {
                                    chunk: chunk_index,
                                    section_culled: false,
                                    bridge_section_gap: false,
                                    direct_slot: Some(view.direct_uniforms.len()),
                                    uniforms,
                                });
                                view.direct_uniforms.push(uniforms);
                                if let Some(geometry) = face_buf {
                                    view.storage_faces
                                        .push_color(geometry, draw_index, false, false, true);
                                }
                                if let Some(geometry) = edge_buf {
                                    has_edges = true;
                                    view.storage_edges
                                        .push_color(geometry, draw_index, false, false, true);
                                }
                            } else {
                                if let Some(geometry) = face_buf {
                                    view.storage_faces
                                        .push_color(geometry, 0, false, false, true);
                                }
                                if let Some(geometry) = edge_buf {
                                    has_edges = true;
                                    view.storage_edges
                                        .push_color(geometry, 0, false, false, true);
                                }
                            }
                        }
                        view.retained_geometry_rev = self.geometry_revision;
                        view.retained_full_scene = true;
                        view.retained_has_edges = has_edges;
                        view.has_edges = has_edges;
                        view.storage_faces
                            .upload_proto_buffers(ctx.device, ctx.queue);
                        view.storage_edges
                            .upload_proto_buffers(ctx.device, ctx.queue);
                        if !view.direct_uniforms.is_empty() {
                            view.upload(ctx.device, ctx.queue, &p.object_layout);
                        }
                    } else {
                        view.has_edges = view.retained_has_edges;
                        if !view.draws.is_empty() {
                            view.direct_uniforms.clear();
                            for object in &mut view.draws {
                                if let Some(Some(chunk)) = self.chunks.get(object.chunk) {
                                    object.uniforms =
                                        chunk.object_uniforms((chunk.origin - cam_pos).to_f32());
                                    object.direct_slot = Some(view.direct_uniforms.len());
                                    view.direct_uniforms.push(object.uniforms);
                                }
                            }
                            if !view.direct_uniforms.is_empty() {
                                view.upload(ctx.device, ctx.queue, &p.object_layout);
                            }
                        }
                    }
                    if prepass_ready {
                        Self::sort_depth_faces(
                            &self.chunks,
                            &self.materials,
                            view,
                            &frustum,
                            cam_pos,
                            mixed_culling,
                            skip_translucent_opaque,
                        );
                        view.depth_faces.upload_proto_buffers(ctx.device, ctx.queue);
                    }
                    let bundle_backface_cull = self.backface_culling
                        && ctx.camera.clip_planes().is_empty()
                        && self.open_solid_chunks == 0
                        && (skip_translucent_opaque || !self.has_translucent_faces);
                    let view_pl_id = view.pipelines_id;
                    let view_aa = view.use_antialiased_section;
                    Self::refresh_opaque_bundle(
                        ctx,
                        p,
                        view,
                        self.geometry_revision,
                        view_pl_id,
                        self.transform_table.generation(),
                        self.materials.ssbo_generation(),
                        has_custom_materials,
                        !ctx.camera.clip_planes().is_empty(),
                        view_aa,
                        bundle_backface_cull,
                        bundle_edges,
                        skip_translucent_opaque,
                        is_xray,
                        // A depth prepass paints without the bundle (recorded for single pass).
                        uses_style || prepass_ready,
                        self.globals.as_ref().map(SceneGlobalsGpu::bind_group),
                    );
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    drop(visibility);
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    if profiling {
                        let draws = view
                            .storage_faces
                            .count()
                            .saturating_add(view.storage_edges.count());
                        iletki_wgpu::profiling::count("scene.retained_hit", usize::from(!rebuilt));
                        iletki_wgpu::profiling::count(
                            "scene.scanned_slots",
                            if rebuilt {
                                self.chunks.len()
                            } else {
                                group_count
                            },
                        );
                        iletki_wgpu::profiling::count("scene.opaque_draws", draws);
                        iletki_wgpu::profiling::count("scene.face_page_writes", 0);
                        iletki_wgpu::profiling::count("scene.edge_page_writes", 0);
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_chunks",
                            self.uploaded_chunks,
                        );
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_flat_chunks",
                            self.uploaded_flat_chunks,
                        );
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_smooth_indexed_chunks",
                            self.uploaded_smooth_indexed_chunks,
                        );
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_input_vertices",
                            self.uploaded_input_vertices,
                        );
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_stored_vertices",
                            self.uploaded_stored_vertices,
                        );
                        iletki_wgpu::profiling::count(
                            "scene.uploaded_preprocess_us",
                            self.uploaded_preprocess_us,
                        );
                    }
                    return pending;
                }

                // Culled storage path: single pass over visible groups directly into StorageDraws.
                view.retained_full_scene = false;
                view.opaque_bundle = None;
                view.draws.clear();
                view.direct_uniforms.clear();
                view.storage_faces.clear();
                view.storage_edges.clear();
                view.has_edges = false;
                let [width, height] = ctx.active_px;
                let viewport_volume =
                    PickVolume::new(projection, ctx.active_px, [0, 0, width, height]);
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let (
                    mut culled_chunks,
                    mut culled_triangles,
                    mut section_tests,
                    mut frustum_tests,
                    mut opaque_triangles,
                    mut deferred_chunks,
                    mut omitted_face_vertices,
                    mut scanned_slots,
                ) = (
                    0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
                );

                for (group_index, chunks) in self.chunks.chunks(SECTION_GROUP_SIZE).enumerate() {
                    let (relation, inside_frustum, skip_group) = self
                        .section_relations
                        .get(group_index)
                        .copied()
                        .unwrap_or((SectionRelation::Crossing, false, false));
                    if skip_group {
                        continue;
                    }
                    let bridge_group = bridge_sections && relation == SectionRelation::Crossing;
                    let defer_small = bridge_group && inside_frustum;
                    for (slot, chunk) in chunks.iter().enumerate() {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            scanned_slots += 1;
                        }
                        let Some(chunk) = chunk else { continue };
                        if !chunk.visible || (chunk.vertex_count == 0 && chunk.edge_count == 0) {
                            continue;
                        }
                        let placed = chunk.placed_bounds();
                        if !inside_frustum || !chunk.section_bounds_trusted {
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            if profiling {
                                frustum_tests += 1;
                            }
                            let bounds = Bounds3::from_corners(
                                chunk.origin + placed.min,
                                chunk.origin + placed.max,
                            );
                            if !bounds.is_empty()
                                && !frustum.intersects_bounds_world(bounds, cam_pos)
                            {
                                continue;
                            }
                        }
                        let mut cached_offset: Option<[f32; 3]> = None;
                        let mut offset_rel = || {
                            *cached_offset.get_or_insert_with(|| (chunk.origin - cam_pos).to_f32())
                        };
                        let section_culled = chunk.section_bounds_trusted
                            && match relation {
                                SectionRelation::Outside => true,
                                SectionRelation::Inside => false,
                                SectionRelation::Crossing if defer_small && chunk.small_packed => {
                                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                                    if profiling {
                                        deferred_chunks += 1;
                                    }
                                    false
                                }
                                SectionRelation::Crossing => {
                                    section_volume.as_ref().is_some_and(|volume| {
                                        #[cfg(all(
                                            feature = "profiling",
                                            not(target_arch = "wasm32")
                                        ))]
                                        if profiling {
                                            section_tests += 1;
                                        }
                                        volume.excludes(placed, offset_rel())
                                    })
                                }
                            };
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        if profiling {
                            let triangles = chunk.vertex_count as usize / 3;
                            if section_culled {
                                culled_chunks += 1;
                                culled_triangles += triangles;
                            } else {
                                opaque_triangles += triangles;
                            }
                        }
                        let skip_face = (oit_active && is_xray)
                            || (skip_translucent_opaque
                                && Self::chunk_is_translucent(chunk, &self.materials));
                        view.has_edges |= chunk.edge_count != 0 && !section_culled;
                        let face_buf = (!skip_face).then_some(chunk.vertex_buf.as_ref()).flatten();
                        let edge_buf = chunk.edge_buf.as_ref();
                        if mixed_culling
                            && face_buf.is_some()
                            && let Some(enabled) = face_switch(chunk)
                        {
                            view.storage_faces.switch_face_culling(enabled);
                        }
                        let face_direct = face_buf.is_some_and(VertexRange::is_direct);
                        let edge_direct = edge_buf.is_some_and(VertexRange::is_direct);
                        let chunk_slot = group_index * SECTION_GROUP_SIZE + slot;
                        let draw_index = if (face_direct
                            && (!section_culled || self.selected_slots.contains(chunk_slot)))
                            || (edge_direct && !section_culled)
                        {
                            let idx = view.draws.len();
                            let uniforms = chunk.object_uniforms(offset_rel());
                            view.draws.push(PreparedObject {
                                chunk: chunk_slot,
                                section_culled,
                                bridge_section_gap: bridge_group,
                                direct_slot: Some(view.direct_uniforms.len()),
                                uniforms,
                            });
                            view.direct_uniforms.push(uniforms);
                            idx
                        } else {
                            0
                        };
                        if let Some(geometry) = face_buf {
                            if !section_culled
                                && !face_direct
                                && let VertexRange::Paged(paged) = geometry
                            {
                                let section_ref = section_volume.as_ref().filter(|_| {
                                    relation != SectionRelation::Inside
                                        || !chunk.section_bounds_trusted
                                });
                                let volume = (!inside_frustum || !chunk.section_bounds_trusted)
                                    .then_some(&viewport_volume);
                                let cull_backfaces = self.backface_culling
                                    && chunk.closed_solid
                                    && !Self::chunk_is_translucent(chunk, &self.materials)
                                    && ctx.camera.clip_planes().is_empty();
                                if volume.is_some() || section_ref.is_some() || cull_backfaces {
                                    let offset = offset_rel();
                                    let cam_fwd = ctx.camera.forward_3d().to_f32();
                                    let is_perspective = matches!(
                                        ctx.camera.projection,
                                        Projection::Perspective3D { .. }
                                    );
                                    let (cone_offset, cone_fwd) =
                                        chunk.local_cone_frame(offset, cam_fwd);
                                    for slice in &paged.slices {
                                        let slice_bounds =
                                            chunk.place_local_bounds(slice.local_bounds);
                                        let slice_vis = volume.map_or_else(
                                            || {
                                                section_ref.is_none_or(|s| {
                                                    !s.excludes(slice_bounds, offset)
                                                })
                                            },
                                            |v| v.intersects(slice_bounds, offset, section_ref),
                                        );
                                        if !slice_vis {
                                            continue;
                                        }
                                        let mut run: Option<std::ops::Range<u32>> = None;
                                        for c in &slice.clusters {
                                            if c.count == 0 {
                                                continue;
                                            }
                                            let vis = (!cull_backfaces
                                                || !c.is_backfacing(
                                                    cone_offset,
                                                    cone_fwd,
                                                    is_perspective,
                                                ))
                                                && {
                                                    let b = chunk.place_local_bounds(c.bounds);
                                                    volume.map_or_else(
                                                        || {
                                                            section_ref.is_none_or(|s| {
                                                                !s.excludes(b, offset)
                                                            })
                                                        },
                                                        |v| v.intersects(b, offset, section_ref),
                                                    )
                                                };
                                            if vis {
                                                let start =
                                                    slice.elements.start.saturating_add(c.start);
                                                let end = start.saturating_add(c.count);
                                                if let Some(r) = run.as_mut()
                                                    && r.end == start
                                                {
                                                    r.end = end;
                                                } else if let Some(prev) = run.replace(start..end) {
                                                    view.storage_faces.push_paged_slice_subrange(
                                                        &slice.page,
                                                        slice.base_vertex,
                                                        prev,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(r) = run {
                                            view.storage_faces.push_paged_slice_subrange(
                                                &slice.page,
                                                slice.base_vertex,
                                                r,
                                            );
                                        }
                                    }
                                } else {
                                    view.storage_faces.push_color(
                                        geometry,
                                        draw_index,
                                        false,
                                        bridge_group,
                                        true,
                                    );
                                }
                            } else if !section_culled
                                && !face_direct
                                && let Some(ranges) = &chunk.face_ranges
                            {
                                let section_ref = section_volume.as_ref().filter(|_| {
                                    relation != SectionRelation::Inside
                                        || !chunk.section_bounds_trusted
                                });
                                let volume = (!inside_frustum || !chunk.section_bounds_trusted)
                                    .then_some(&viewport_volume);
                                let cull_backfaces = self.backface_culling
                                    && chunk.closed_solid
                                    && !Self::chunk_is_translucent(chunk, &self.materials)
                                    && ctx.camera.clip_planes().is_empty();
                                if volume.is_some() || section_ref.is_some() || cull_backfaces {
                                    let offset = offset_rel();
                                    let cam_fwd = ctx.camera.forward_3d().to_f32();
                                    let is_perspective = matches!(
                                        ctx.camera.projection,
                                        Projection::Perspective3D { .. }
                                    );
                                    let (cone_offset, cone_fwd) =
                                        chunk.local_cone_frame(offset, cam_fwd);
                                    let _omitted = ranges.visit_visible(
                                        |cluster| {
                                            if cull_backfaces
                                                && cluster.is_backfacing(
                                                    cone_offset,
                                                    cone_fwd,
                                                    is_perspective,
                                                )
                                            {
                                                return false;
                                            }
                                            let bounds = chunk.place_local_bounds(cluster.bounds);
                                            volume.map_or_else(
                                                || {
                                                    section_ref
                                                        .is_none_or(|s| !s.excludes(bounds, offset))
                                                },
                                                |volume| {
                                                    volume.intersects(bounds, offset, section_ref)
                                                },
                                            )
                                        },
                                        |range| {
                                            if let Some(sub) = geometry.packed_subrange(range) {
                                                view.storage_faces.push(&sub, 0);
                                            }
                                        },
                                    );
                                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                                    {
                                        omitted_face_vertices += _omitted as usize;
                                    }
                                } else {
                                    view.storage_faces.push_color(
                                        geometry,
                                        draw_index,
                                        false,
                                        bridge_group,
                                        true,
                                    );
                                }
                            } else {
                                view.storage_faces.push_color(
                                    geometry,
                                    draw_index,
                                    section_culled,
                                    bridge_group,
                                    true,
                                );
                            }
                        }
                        if let Some(geometry) = edge_buf {
                            view.storage_edges.push_color(
                                geometry,
                                draw_index,
                                section_culled,
                                bridge_group,
                                true,
                            );
                        }
                    }
                }
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                drop(visibility);
                if prepass_ready {
                    Self::sort_depth_faces(
                        &self.chunks,
                        &self.materials,
                        view,
                        &frustum,
                        cam_pos,
                        mixed_culling,
                        skip_translucent_opaque,
                    );
                    view.depth_faces.upload_proto_buffers(ctx.device, ctx.queue);
                }
                view.storage_faces
                    .upload_proto_buffers(ctx.device, ctx.queue);
                view.storage_edges
                    .upload_proto_buffers(ctx.device, ctx.queue);
                if !view.direct_uniforms.is_empty() {
                    view.upload(ctx.device, ctx.queue, &p.object_layout);
                }
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                if profiling {
                    let bridged_triangles = view.storage_faces.section_gap_vertices() / 3;
                    let omitted_ranges = omitted_face_vertices / 3;
                    let draws = view
                        .storage_faces
                        .count()
                        .saturating_add(view.storage_edges.count());
                    iletki_wgpu::profiling::count("scene.retained_hit", 0);
                    iletki_wgpu::profiling::count("scene.range_culled_triangles", omitted_ranges);
                    iletki_wgpu::profiling::count(
                        "scene.section_bridged_triangles",
                        bridged_triangles,
                    );
                    iletki_wgpu::profiling::count(
                        "scene.section_bridged_edge_vertices",
                        view.storage_edges.section_gap_vertices(),
                    );
                    iletki_wgpu::profiling::count(
                        "scene.section_crossing_groups",
                        if cull_sections { crossing_groups } else { 0 },
                    );
                    iletki_wgpu::profiling::count("scene.section_chunk_tests", section_tests);
                    iletki_wgpu::profiling::count("scene.section_deferred_chunks", deferred_chunks);
                    iletki_wgpu::profiling::count("scene.frustum_chunk_tests", frustum_tests);
                    iletki_wgpu::profiling::count(
                        "scene.opaque_triangles",
                        (opaque_triangles + bridged_triangles).saturating_sub(omitted_ranges),
                    );
                    iletki_wgpu::profiling::count("scene.scanned_slots", scanned_slots);
                    iletki_wgpu::profiling::count("scene.section_culled_chunks", culled_chunks);
                    iletki_wgpu::profiling::count(
                        "scene.section_culled_triangles",
                        culled_triangles.saturating_sub(bridged_triangles),
                    );
                    iletki_wgpu::profiling::count("scene.face_page_writes", 0);
                    iletki_wgpu::profiling::count("scene.edge_page_writes", 0);
                    iletki_wgpu::profiling::count("scene.opaque_draws", draws);
                    iletki_wgpu::profiling::count("scene.uploaded_chunks", self.uploaded_chunks);
                    iletki_wgpu::profiling::count(
                        "scene.uploaded_flat_chunks",
                        self.uploaded_flat_chunks,
                    );
                    iletki_wgpu::profiling::count(
                        "scene.uploaded_smooth_indexed_chunks",
                        self.uploaded_smooth_indexed_chunks,
                    );
                    iletki_wgpu::profiling::count(
                        "scene.uploaded_input_vertices",
                        self.uploaded_input_vertices,
                    );
                    iletki_wgpu::profiling::count(
                        "scene.uploaded_stored_vertices",
                        self.uploaded_stored_vertices,
                    );
                    iletki_wgpu::profiling::count(
                        "scene.uploaded_preprocess_us",
                        self.uploaded_preprocess_us,
                    );
                }
                return pending;
            }

            // Picking path with storage transforms.
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let visibility = iletki_wgpu::profiling::scope("scene.visibility");
            view.retained_full_scene = false;
            view.opaque_bundle = None;
            view.gpu_cull_active = false;
            view.draws.clear();
            view.direct_uniforms.clear();
            view.storage_faces.clear();
            view.storage_edges.clear();
            view.has_edges = false;
            let storage_pick = p.storage.as_ref().is_some_and(|s| s.pick_supported);
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let storage_pick = storage_pick && self.profile_batch_picking;
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let mut omitted_face_vertices = 0usize;
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let mut candidates = 0usize;
            let chunks = &self.chunks;
            let mut emit_pick_chunk = |chunk_idx: usize, flags: u8| {
                let Some(Some(chunk)) = chunks.get(chunk_idx) else {
                    return;
                };
                if !chunk.visible || !chunk.has_picks || chunk.vertex_count == 0 {
                    return;
                }
                let Some(geometry) = &chunk.vertex_buf else {
                    return;
                };
                let (pick_inside, sec_inside, offset_rel) = if flags == PICK_FLAG_INSIDE_BOTH {
                    (true, true, None)
                } else if flags == PICK_FLAG_INSIDE_PICK {
                    if chunk.clip_exempt || section_volume.is_none() {
                        (true, true, None)
                    } else {
                        let offset = (chunk.origin - cam_pos).to_f32();
                        let sec_in = if let Some(sv) = section_volume.as_ref()
                            && chunk.pick_bounds_trusted
                        {
                            match sv.classify_bounds(chunk.placed_bounds(), offset) {
                                SectionRelation::Outside => return,
                                SectionRelation::Inside => true,
                                SectionRelation::Crossing => false,
                            }
                        } else {
                            false
                        };
                        (true, sec_in, Some(offset))
                    }
                } else {
                    let offset = (chunk.origin - cam_pos).to_f32();
                    let (pick_in, sec_in) = if chunk.pick_bounds_trusted {
                        let pick_in = if let Some(pv) = pick_volume.as_ref() {
                            match pv.classify(chunk.placed_bounds(), offset, true) {
                                PickRelation::Outside => return,
                                PickRelation::Inside => true,
                                PickRelation::Crossing => false,
                            }
                        } else {
                            true
                        };
                        let sec_in = if chunk.clip_exempt {
                            true
                        } else if let Some(sv) = section_volume.as_ref() {
                            match sv.classify_bounds(chunk.placed_bounds(), offset) {
                                SectionRelation::Outside => return,
                                SectionRelation::Inside => true,
                                SectionRelation::Crossing => false,
                            }
                        } else {
                            true
                        };
                        (pick_in, sec_in)
                    } else {
                        (false, chunk.clip_exempt || section_volume.is_none())
                    };
                    (pick_in, sec_in, Some(offset))
                };
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                {
                    candidates += 1;
                }
                if storage_pick && !geometry.is_direct() {
                    if geometry.is_prototype() {
                        view.storage_faces.push_prototype_pick(
                            geometry,
                            chunk_idx,
                            chunk.instance_pick().map(PickId::to_rg32u),
                        );
                    } else if let VertexRange::Paged(paged) = geometry
                        && (!pick_inside || !sec_inside)
                    {
                        push_paged_pick(
                            &mut view.storage_faces,
                            paged,
                            chunk,
                            offset_rel.unwrap_or_else(|| (chunk.origin - cam_pos).to_f32()),
                            pick_volume.as_ref().filter(|_| !pick_inside),
                            section_volume
                                .as_ref()
                                .filter(|_| !sec_inside && !chunk.clip_exempt),
                        );
                    } else if let Some(ranges) = &chunk.face_ranges
                        && (!pick_inside || !sec_inside)
                    {
                        let pick_ref = pick_volume.as_ref().filter(|_| !pick_inside);
                        let sec_ref = section_volume
                            .as_ref()
                            .filter(|_| !sec_inside && !chunk.clip_exempt);
                        if pick_ref.is_some() || sec_ref.is_some() {
                            let offset =
                                offset_rel.unwrap_or_else(|| (chunk.origin - cam_pos).to_f32());
                            let _omitted = ranges.visit_visible(
                                |cluster| {
                                    let bounds = chunk.place_local_bounds(cluster.bounds);
                                    pick_ref.map_or_else(
                                        || sec_ref.is_none_or(|s| !s.excludes(bounds, offset)),
                                        |volume| volume.intersects(bounds, offset, sec_ref),
                                    )
                                },
                                |range| {
                                    view.storage_faces.push_packed_subrange(geometry, range);
                                },
                            );
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            {
                                omitted_face_vertices += _omitted as usize;
                            }
                        } else {
                            view.storage_faces.push(geometry, 0);
                        }
                    } else {
                        view.storage_faces.push(geometry, 0);
                    }
                } else {
                    let offset = offset_rel.unwrap_or_else(|| (chunk.origin - cam_pos).to_f32());
                    let draw_index = view.draws.len();
                    let uniforms = chunk.object_uniforms(offset);
                    view.draws.push(PreparedObject {
                        chunk: chunk_idx,
                        section_culled: false,
                        bridge_section_gap: false,
                        direct_slot: Some(view.direct_uniforms.len()),
                        uniforms,
                    });
                    view.direct_uniforms.push(uniforms);
                    if storage_pick {
                        view.storage_faces.push(geometry, draw_index);
                    }
                }
            };
            if group_visibility && storage_pick {
                let pick_rev = (self.geometry_revision, self.caster_transform_rev);
                let rebuild_bvh = self.pick_bvh.as_ref().is_none_or(|c| c.rev != pick_rev);
                if rebuild_bvh {
                    self.pick_bvh = Some(build_pick_bvh(pick_rev, chunks));
                }
                if let Some(cached) = self.pick_bvh.as_ref() {
                    let bvh = &cached.bvh;
                    let pages = &cached.pages;
                    bvh.query(
                        pick_volume.as_ref(),
                        section_volume.as_ref(),
                        cam_pos,
                        chunks.len(),
                        &mut self.pick_scratch,
                    );
                    self.pick_scratch.visit_in_order(|chunk_idx, flags| {
                        if let Some(span) = bvh.packed_span(chunk_idx)
                            && (flags == PICK_FLAG_INSIDE_BOTH || !span.needs_chunk_check())
                        {
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            {
                                candidates += 1;
                            }
                            view.storage_faces.push_staged_packed_span(
                                span.page_idx(),
                                span.base_vertex,
                                span.elem_start,
                                span.elem_end,
                            );
                            return;
                        }
                        let Some(Some(chunk)) = chunks.get(chunk_idx) else {
                            return;
                        };
                        if !chunk.visible || !chunk.has_picks || chunk.vertex_count == 0 {
                            return;
                        }
                        if chunk.vertex_buf.is_none() {
                            return;
                        }
                        let (pick_inside, sec_inside, offset_rel) =
                            if flags == PICK_FLAG_INSIDE_BOTH {
                                (true, true, None)
                            } else if flags == PICK_FLAG_INSIDE_PICK {
                                if chunk.clip_exempt || section_volume.is_none() {
                                    (true, true, None)
                                } else {
                                    let offset = (chunk.origin - cam_pos).to_f32();
                                    let sec_in = if let Some(sv) = section_volume.as_ref()
                                        && chunk.pick_bounds_trusted
                                    {
                                        match sv.classify_bounds(chunk.placed_bounds(), offset) {
                                            SectionRelation::Outside => return,
                                            SectionRelation::Inside => true,
                                            SectionRelation::Crossing => false,
                                        }
                                    } else {
                                        false
                                    };
                                    (true, sec_in, Some(offset))
                                }
                            } else {
                                let offset = (chunk.origin - cam_pos).to_f32();
                                let (pick_in, sec_in) = if chunk.pick_bounds_trusted {
                                    let pick_in = if let Some(pv) = pick_volume.as_ref() {
                                        match pv.classify(chunk.placed_bounds(), offset, true) {
                                            PickRelation::Outside => return,
                                            PickRelation::Inside => true,
                                            PickRelation::Crossing => false,
                                        }
                                    } else {
                                        true
                                    };
                                    let sec_in = if chunk.clip_exempt {
                                        true
                                    } else if let Some(sv) = section_volume.as_ref() {
                                        match sv.classify_bounds(chunk.placed_bounds(), offset) {
                                            SectionRelation::Outside => return,
                                            SectionRelation::Inside => true,
                                            SectionRelation::Crossing => false,
                                        }
                                    } else {
                                        true
                                    };
                                    (pick_in, sec_in)
                                } else {
                                    (false, chunk.clip_exempt || section_volume.is_none())
                                };
                                (pick_in, sec_in, Some(offset))
                            };
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        {
                            candidates += 1;
                        }
                        if let Some(span) = bvh.packed_span(chunk_idx) {
                            if let Some(ranges) = &chunk.face_ranges
                                && (!pick_inside || !sec_inside)
                            {
                                let pick_ref = pick_volume.as_ref().filter(|_| !pick_inside);
                                let sec_ref = section_volume
                                    .as_ref()
                                    .filter(|_| !sec_inside && !chunk.clip_exempt);
                                if pick_ref.is_some() || sec_ref.is_some() {
                                    let offset = offset_rel
                                        .unwrap_or_else(|| (chunk.origin - cam_pos).to_f32());
                                    let _omitted = ranges.visit_visible(
                                        |cluster| {
                                            let bounds = chunk.place_local_bounds(cluster.bounds);
                                            pick_ref.map_or_else(
                                                || {
                                                    sec_ref
                                                        .is_none_or(|s| !s.excludes(bounds, offset))
                                                },
                                                |volume| volume.intersects(bounds, offset, sec_ref),
                                            )
                                        },
                                        |range| {
                                            let start = span.elem_start.saturating_add(range.start);
                                            let end = span
                                                .elem_start
                                                .saturating_add(range.end)
                                                .min(span.elem_end);
                                            view.storage_faces.push_staged_packed_span(
                                                span.page_idx(),
                                                span.base_vertex,
                                                start,
                                                end,
                                            );
                                        },
                                    );
                                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                                    {
                                        omitted_face_vertices += _omitted as usize;
                                    }
                                    return;
                                }
                            }
                            view.storage_faces.push_staged_packed_span(
                                span.page_idx(),
                                span.base_vertex,
                                span.elem_start,
                                span.elem_end,
                            );
                        } else if let Some(geometry) = chunk.vertex_buf.as_ref()
                            && geometry.is_prototype()
                        {
                            view.storage_faces.push_prototype_pick(
                                geometry,
                                chunk_idx,
                                chunk.instance_pick().map(PickId::to_rg32u),
                            );
                        } else if let Some(VertexRange::Paged(paged)) = &chunk.vertex_buf {
                            push_paged_pick(
                                &mut view.storage_faces,
                                paged,
                                chunk,
                                offset_rel.unwrap_or_else(|| (chunk.origin - cam_pos).to_f32()),
                                pick_volume.as_ref().filter(|_| !pick_inside),
                                section_volume
                                    .as_ref()
                                    .filter(|_| !sec_inside && !chunk.clip_exempt),
                            );
                        } else {
                            let offset =
                                offset_rel.unwrap_or_else(|| (chunk.origin - cam_pos).to_f32());
                            let draw_index = view.draws.len();
                            let uniforms = chunk.object_uniforms(offset);
                            view.draws.push(PreparedObject {
                                chunk: chunk_idx,
                                section_culled: false,
                                bridge_section_gap: false,
                                direct_slot: Some(view.direct_uniforms.len()),
                                uniforms,
                            });
                            view.direct_uniforms.push(uniforms);
                            view.storage_faces.push_staged_direct(draw_index);
                        }
                    });
                    // Group pre-coalesced spans per geometry page in O(N) time so each active page
                    // binds once; use multi-draw indirect on marquee-sized batches while keeping
                    // small click/hover lists free of indirect buffer uploads.
                    const MIN_PICK_INDIRECT_DRAWS: usize = 128;
                    view.storage_faces.finish_grouped_packed(
                        ctx.device,
                        ctx.queue,
                        pages,
                        MIN_PICK_INDIRECT_DRAWS,
                    );
                }
            } else if group_visibility {
                let pick_rev = (self.geometry_revision, self.caster_transform_rev);
                let rebuild_bvh = self.pick_bvh.as_ref().is_none_or(|c| c.rev != pick_rev);
                if rebuild_bvh {
                    self.pick_bvh = Some(build_pick_bvh(pick_rev, chunks));
                }
                if let Some(cached) = self.pick_bvh.as_ref() {
                    cached.bvh.query(
                        pick_volume.as_ref(),
                        section_volume.as_ref(),
                        cam_pos,
                        chunks.len(),
                        &mut self.pick_scratch,
                    );
                    self.pick_scratch.visit_in_order(emit_pick_chunk);
                }
            } else {
                for chunk_idx in 0..chunks.len() {
                    emit_pick_chunk(chunk_idx, crate::pick_bvh::PICK_FLAG_CROSSING);
                }
            }
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            drop(visibility);
            view.storage_faces
                .upload_proto_buffers(ctx.device, ctx.queue);
            if !view.direct_uniforms.is_empty() {
                view.upload(ctx.device, ctx.queue, &p.object_layout);
            }
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            if profiling {
                iletki_wgpu::profiling::count(
                    "scene.range_culled_triangles",
                    omitted_face_vertices / 3,
                );
                iletki_wgpu::profiling::count("scene.candidates", candidates);
                let draws = if storage_pick && view.storage_faces.has_packed() {
                    view.storage_faces.count()
                } else {
                    view.draws.len()
                };
                iletki_wgpu::profiling::count("scene.pick_draws", draws);
            }
            return pending;
        }

        // Fallback path (OpenGL / WebGL2 / storage transforms disabled).
        view.retained_full_scene = false;
        view.opaque_bundle = None;
        view.gpu_cull_active = false;
        view.storage_faces.clear();
        view.storage_edges.clear();
        view.draws.clear();
        view.has_edges = false;
        view.faces.clear();
        view.edges.clear();
        view.mask.clear();
        view.direct_uniforms.clear();

        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let visibility = iletki_wgpu::profiling::scope("scene.visibility");
        let bridge_sections = bridge_sections_enabled;
        self.section_relations.clear();
        let mut crossing_groups = 0;
        if group_visibility && (picking.is_none() || section_volume.is_some()) {
            self.section_groups
                .resize_with(self.chunks.len().div_ceil(SECTION_GROUP_SIZE), || None);
            for (cached, chunks) in self
                .section_groups
                .iter_mut()
                .zip(self.chunks.chunks(SECTION_GROUP_SIZE))
            {
                let group = cached.get_or_insert_with(|| {
                    let mut bounds = SectionGroup::default();
                    for chunk in chunks.iter().flatten() {
                        if chunk.section_bounds_trusted {
                            bounds.include(chunk.origin, chunk.placed_bounds());
                        } else if chunk.vertex_count != 0 || chunk.edge_count != 0 {
                            bounds.mark_untrusted();
                        }
                    }
                    bounds
                });
                let relation = section_volume
                    .as_ref()
                    .map_or(SectionRelation::Crossing, |volume| {
                        group.section_relation(volume, cam_pos)
                    });
                let outside = (picking.is_none() && group.outside_frustum(&frustum, cam_pos))
                    || (relation == SectionRelation::Outside && group.all_trusted());
                let inside_frustum =
                    picking.is_none() && !outside && group.inside_frustum(&frustum, cam_pos);
                crossing_groups +=
                    usize::from(relation == SectionRelation::Crossing && inside_frustum);
                self.section_relations
                    .push((relation, inside_frustum, outside));
            }
        }
        // Use batching across gaps when at least three quarters of the groups intersect a
        // section inside the frustum. Localized scenes usually expose long runs of clipped
        // groups, where the existing CPU rejection avoids more useful vertex work.
        let group_count = self.section_relations.len();
        let bridge_sections =
            bridge_sections && group_count != 0 && crossing_groups >= group_count - group_count / 4;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let (mut culled_chunks, mut culled_triangles, mut section_tests, mut frustum_tests) =
            (0, 0, 0, 0);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let mut opaque_triangles = 0;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let mut deferred_chunks = 0;
        for (group_index, chunks) in self.chunks.chunks(SECTION_GROUP_SIZE).enumerate() {
            let (relation, inside_frustum, skip_group) = self
                .section_relations
                .get(group_index)
                .copied()
                .unwrap_or((SectionRelation::Crossing, false, false));
            if skip_group {
                continue;
            }
            let bridge_group = bridge_sections && relation == SectionRelation::Crossing;
            let defer_small = bridge_group && inside_frustum;
            let pick_section = section_volume
                .as_ref()
                .filter(|_| relation != SectionRelation::Inside);
            for (slot, chunk) in chunks.iter().enumerate() {
                let Some(chunk) = chunk else { continue };
                if !chunk.visible || (chunk.vertex_count == 0 && chunk.edge_count == 0) {
                    continue;
                }
                let placed = chunk.placed_bounds();
                let offset_rel = (chunk.origin - cam_pos).to_f32();
                if let Some(volume) = &pick_volume {
                    if !chunk.has_picks
                        || (relation == SectionRelation::Outside && chunk.section_bounds_trusted)
                        || (chunk.pick_bounds_trusted
                            && !volume.intersects(
                                placed,
                                offset_rel,
                                pick_section.filter(|_| !chunk.clip_exempt),
                            ))
                    {
                        continue;
                    }
                } else if !inside_frustum || !chunk.section_bounds_trusted {
                    #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                    if profiling {
                        frustum_tests += 1;
                    }
                    let bounds =
                        Bounds3::from_corners(chunk.origin + placed.min, chunk.origin + placed.max);
                    if !bounds.is_empty() && !frustum.intersects_bounds_world(bounds, cam_pos) {
                        continue;
                    }
                }
                let section_culled = picking.is_none()
                    && chunk.section_bounds_trusted
                    && match relation {
                        SectionRelation::Outside => true,
                        SectionRelation::Inside => false,
                        SectionRelation::Crossing if defer_small && chunk.small_packed => {
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            if profiling {
                                deferred_chunks += 1;
                            }
                            false
                        }
                        SectionRelation::Crossing => {
                            section_volume.as_ref().is_some_and(|volume| {
                                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                                if profiling {
                                    section_tests += 1;
                                }
                                volume.excludes(placed, offset_rel)
                            })
                        }
                    };
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                if profiling && picking.is_none() {
                    let triangles = chunk.vertex_count as usize / 3;
                    if section_culled {
                        culled_chunks += 1;
                        culled_triangles += triangles;
                    } else {
                        opaque_triangles += triangles;
                    }
                }
                view.has_edges |= chunk.edge_count != 0 && !section_culled;
                view.draws.push(PreparedObject {
                    chunk: group_index * SECTION_GROUP_SIZE + slot,
                    section_culled,
                    bridge_section_gap: bridge_group,
                    direct_slot: None,
                    uniforms: chunk.object_uniforms(offset_rel),
                });
            }
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        drop(visibility);

        // Small visible subsets use direct draws. Each larger pass preserves chunk order
        // and stages aligned uniforms only for direct draws or a selected mask.
        let use_packed = pack_geometry && !ctx.selection_id_attachment() && view.draws.len() >= 128;
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let use_packed = use_packed && (picking.is_none() || self.profile_batch_picking);
        let packed_layout = p
            .packed
            .as_ref()
            .filter(|packed| use_packed && (picking.is_none() || packed.pick_supported))
            .map(|packed| &packed.layout);
        let packed_mask = picking.is_none()
            && self.selected_slots.len() >= 128
            && packed_layout.is_some_and(|layout| {
                Self::prepare_packed_mask(ctx, layout, &self.chunks, &self.selected_slots, view)
            });
        let [width, height] = ctx.active_px;
        let viewport_volume = PickVolume::new(projection, ctx.active_px, [0, 0, width, height]);
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        let mut omitted_face_vertices = 0usize;
        {
            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
            let _profile = iletki_wgpu::profiling::scope("scene.geometry_batch");
            for (index, object) in view.draws.iter_mut().enumerate() {
                let Some(Some(chunk)) = self.chunks.get(object.chunk) else {
                    continue;
                };
                let mut direct = packed_layout.is_none()
                    || (picking.is_none()
                        && self.selected_slots.contains(object.chunk)
                        && !packed_mask);
                if packed_layout.is_some() {
                    let skip_face = picking.is_none()
                        && ((oit_active && is_xray)
                            || (skip_translucent_opaque
                                && Self::chunk_is_translucent(chunk, &self.materials)));
                    if !skip_face && let Some(geometry) = &chunk.vertex_buf {
                        if mixed_culling && let Some(enabled) = face_switch(chunk) {
                            view.faces.switch_face_culling(enabled);
                        }
                        let custom_mat =
                            picking.is_none() && chunk.material_id != MaterialId::DEFAULT;
                        // A direct face can still be selected even when its opaque draw is culled.
                        direct |= geometry.is_direct() || custom_mat;
                        if custom_mat {
                            if !object.section_culled {
                                view.faces.push_direct(index);
                            }
                        } else if !object.section_culled
                            && let Some(ranges) = &chunk.face_ranges
                        {
                            let (relation, inside_frustum, _) = self
                                .section_relations
                                .get(object.chunk / SECTION_GROUP_SIZE)
                                .copied()
                                .unwrap_or((SectionRelation::Crossing, false, false));
                            let section = section_volume.as_ref().filter(|_| {
                                relation != SectionRelation::Inside || !chunk.section_bounds_trusted
                            });
                            let volume = pick_volume.as_ref().or_else(|| {
                                (!inside_frustum || !chunk.section_bounds_trusted)
                                    .then_some(&viewport_volume)
                            });
                            let offset = object.uniforms.offset_rel;
                            let cull_backfaces = picking.is_none()
                                && self.backface_culling
                                && chunk.closed_solid
                                && !Self::chunk_is_translucent(chunk, &self.materials)
                                && ctx.camera.clip_planes().is_empty();
                            if volume.is_some() || section.is_some() || cull_backfaces {
                                let cam_fwd = ctx.camera.forward_3d().to_f32();
                                let is_perspective = matches!(
                                    ctx.camera.projection,
                                    Projection::Perspective3D { .. }
                                );
                                let (cone_offset, cone_fwd) =
                                    chunk.local_cone_frame(offset, cam_fwd);
                                let _omitted = ranges.visit_visible(
                                    |cluster| {
                                        if cull_backfaces
                                            && cluster.is_backfacing(
                                                cone_offset,
                                                cone_fwd,
                                                is_perspective,
                                            )
                                        {
                                            return false;
                                        }
                                        let bounds = chunk.place_local_bounds(cluster.bounds);
                                        volume.map_or_else(
                                            || section.is_none_or(|s| !s.excludes(bounds, offset)),
                                            |volume| volume.intersects(bounds, offset, section),
                                        )
                                    },
                                    |range| {
                                        if let Some(range) = geometry.packed_subrange(range) {
                                            view.faces.push(&range, object.uniforms, index);
                                        }
                                    },
                                );
                                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                                {
                                    omitted_face_vertices += _omitted as usize;
                                }
                            } else {
                                view.faces.push(geometry, object.uniforms, index);
                            }
                        } else {
                            view.faces.push_color(
                                geometry,
                                object.uniforms,
                                index,
                                object.section_culled,
                                object.bridge_section_gap,
                                picking.is_none(),
                            );
                        }
                    }
                    if picking.is_none()
                        && let Some(geometry) = &chunk.edge_buf
                    {
                        direct |= !object.section_culled && geometry.is_direct();
                        view.edges.push_color(
                            geometry,
                            object.uniforms,
                            index,
                            object.section_culled,
                            object.bridge_section_gap,
                            true,
                        );
                    }
                }
                if direct {
                    object.direct_slot = Some(view.direct_uniforms.len());
                    view.direct_uniforms.push(object.uniforms);
                }
            }
            if let Some(layout) = packed_layout {
                view.faces.upload(ctx.device, layout, ctx.queue);
                view.edges.upload(ctx.device, layout, ctx.queue);
            }
        }
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        if profiling {
            let bridged_triangles = view.faces.section_gap_vertices() / 3;
            let omitted_ranges = omitted_face_vertices / 3;
            iletki_wgpu::profiling::count("scene.range_culled_triangles", omitted_ranges);
            iletki_wgpu::profiling::count("scene.section_bridged_triangles", bridged_triangles);
            iletki_wgpu::profiling::count(
                "scene.section_bridged_edge_vertices",
                view.edges.section_gap_vertices(),
            );
            iletki_wgpu::profiling::count(
                "scene.section_crossing_groups",
                if cull_sections { crossing_groups } else { 0 },
            );
            iletki_wgpu::profiling::count("scene.section_chunk_tests", section_tests);
            iletki_wgpu::profiling::count("scene.section_deferred_chunks", deferred_chunks);
            iletki_wgpu::profiling::count("scene.frustum_chunk_tests", frustum_tests);
            iletki_wgpu::profiling::count(
                "scene.opaque_triangles",
                (opaque_triangles + bridged_triangles).saturating_sub(omitted_ranges),
            );
            iletki_wgpu::profiling::count("scene.scanned_slots", self.chunks.len());
            iletki_wgpu::profiling::count("scene.candidates", view.draws.len());
            iletki_wgpu::profiling::count("scene.section_culled_chunks", culled_chunks);
            iletki_wgpu::profiling::count(
                "scene.section_culled_triangles",
                culled_triangles.saturating_sub(bridged_triangles),
            );
            let pass = if picking.is_some() {
                "scene.pick_draws"
            } else {
                "scene.opaque_draws"
            };
            let draws = if packed_layout.is_some() {
                let (faces, face_pages) = view.faces.counts();
                let (edges, edge_pages) = view.edges.counts();
                iletki_wgpu::profiling::count("scene.face_page_writes", face_pages);
                iletki_wgpu::profiling::count("scene.edge_page_writes", edge_pages);
                faces.saturating_add(edges)
            } else {
                view.draws
                    .iter()
                    .filter(|object| !object.section_culled)
                    .filter_map(|object| self.chunks.get(object.chunk)?.as_ref())
                    .map(|chunk| {
                        usize::from(chunk.vertex_buf.is_some())
                            + usize::from(picking.is_none() && chunk.edge_buf.is_some())
                    })
                    .sum()
            };
            iletki_wgpu::profiling::count("scene.uploaded_chunks", self.uploaded_chunks);
            iletki_wgpu::profiling::count("scene.uploaded_flat_chunks", self.uploaded_flat_chunks);
            iletki_wgpu::profiling::count(
                "scene.uploaded_smooth_indexed_chunks",
                self.uploaded_smooth_indexed_chunks,
            );
            iletki_wgpu::profiling::count(
                "scene.uploaded_input_vertices",
                self.uploaded_input_vertices,
            );
            iletki_wgpu::profiling::count(
                "scene.uploaded_stored_vertices",
                self.uploaded_stored_vertices,
            );
            iletki_wgpu::profiling::count(
                "scene.uploaded_preprocess_us",
                self.uploaded_preprocess_us,
            );
            iletki_wgpu::profiling::count(pass, draws);
        }
        view.upload(ctx.device, ctx.queue, &p.object_layout);
        pending
    }

    fn supports_multisampled_outline_mask(&self) -> bool {
        self.pipelines
            .as_ref()
            .is_some_and(ScenePipelines::supports_multisampled_mask)
    }

    fn paint_multisampled_outline_mask(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        let Some(view) = self
            .views
            .iter()
            .find(|view| view.id == ctx.viewport_id && !view.picking)
        else {
            return;
        };
        let Some(p) = self.pipelines_for_view(view) else {
            return;
        };
        if let Some(globals_bg) = self.view_globals_bg(view) {
            pass.set_bind_group(3, globals_bg, &[]);
        }
        let aa = view.use_antialiased_section;
        let mask = p
            .section
            .as_ref()
            .filter(|_| aa)
            .and_then(|section| section.multisampled_mask.as_ref())
            .or(p.multisampled_mask.as_ref());
        let packed = p.packed.as_ref().and_then(|packed| {
            packed
                .section_mask
                .as_ref()
                .filter(|_| aa)
                .or(packed.multisampled_mask.as_ref())
        });
        let storage = p.storage.as_ref().and_then(|storage| {
            storage
                .section_mask
                .as_ref()
                .filter(|_| aa)
                .or(storage.multisampled_mask.as_ref())
        });
        let repeated_storage = p.storage.as_ref().and_then(|storage| {
            let rep = storage.repeated.as_ref()?;
            rep.section_mask
                .as_ref()
                .filter(|_| aa)
                .or(rep.multisampled_mask.as_ref())
        });
        if mask.is_some() || packed.is_some() || storage.is_some() || repeated_storage.is_some() {
            let unclipped = p
                .unclipped_mask
                .as_ref()
                .and_then(|(_, multisampled)| multisampled.as_ref());
            self.paint_outline_mask(
                mask,
                unclipped,
                packed,
                storage,
                repeated_storage,
                pass,
                ctx,
            );
        }
    }

    fn outline_mask_rect(&self, ctx: &PaintCtx<'_, W>) -> Option<[u32; 4]> {
        self.views
            .iter()
            .find(|view| view.id == ctx.viewport_id && !view.picking)?
            .outline_bounds
            .rect()
    }

    fn supports_color_frame_selection(&self) -> bool {
        let supported = !self.uses_style_pipelines() && !self.is_xray_active();
        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
        {
            supported && self.profile_storage_transforms
        }
        #[cfg(not(all(feature = "profiling", not(target_arch = "wasm32"))))]
        {
            supported
        }
    }

    fn selection_slot_count(&self) -> u32 {
        u32::try_from(self.chunks.len()).unwrap_or(u32::MAX)
    }

    fn uses_gpu_culling(&self, viewport_id: ViewportId) -> bool {
        self.draw_order == DrawOrder::Normal
            && self.gpu_cull_pipelines.is_some()
            && self.gpu_cull_scene.is_some()
            && self
                .views
                .iter()
                .any(|view| view.id == viewport_id && !view.picking && view.gpu_cull_active)
    }

    fn encode_gpu_cull_phase1(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
    ) {
        if let (Some(pipelines), Some(scene)) = (&self.gpu_cull_pipelines, &self.gpu_cull_scene)
            && let Some(view) = self
                .views
                .iter()
                .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
            && let Some(gpu_view) = &view.gpu_cull
        {
            gpu_view.encode_phase1(encoder, pipelines, scene);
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
        if let (Some(pipelines), Some(scene)) = (&self.gpu_cull_pipelines, &self.gpu_cull_scene)
            && let Some(view) = self
                .views
                .iter_mut()
                .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
            && let Some(gpu_view) = view.gpu_cull.as_mut()
        {
            gpu_view.encode_phase2(
                ctx.device,
                encoder,
                pipelines,
                scene,
                hiz_view,
                hiz_generation,
            );
        }
    }

    fn paint_phase2(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
    ) {
        let role = if ctx.depth_prepass() {
            DepthRole::Equal
        } else {
            DepthRole::Shaded
        };
        self.paint_phase2_layer(phase, pass, ctx, role);
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        let role = if ctx.depth_prepass() {
            DepthRole::Equal
        } else {
            DepthRole::Shaded
        };
        self.paint_layer(phase, pass, ctx, role);
    }

    fn phase2_tie_query(&self, viewport_id: ViewportId) -> Option<&wgpu::QuerySet> {
        let view = self
            .views
            .iter()
            .find(|v| v.id == viewport_id && !v.picking && v.gpu_cull_active)?;
        if !self.tie_probe_views.contains(&viewport_id) {
            return None;
        }
        self.depth_pipelines_for_view(view, DepthRole::TieProbe)?;
        view.gpu_cull.as_ref()?.tie_query()
    }

    fn paint_phase2_ties(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        self.paint_phase2_layer(DrawPhase::Opaque, pass, ctx, DepthRole::TieProbe);
    }

    fn encode_phase2_order(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &GpuCullCtx<'_, W>,
        tie_query: bool,
    ) {
        if let (Some(pipelines), Some(scene)) = (&self.gpu_cull_pipelines, &self.gpu_cull_scene)
            && let Some(gpu_view) = self
                .views
                .iter()
                .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
                .and_then(|view| view.gpu_cull.as_ref())
        {
            gpu_view.encode_ordered_redraw(encoder, pipelines, scene, tie_query);
        }
    }

    fn depth_prepass_ready(&self, viewport_id: ViewportId) -> bool {
        self.depth_prepass_views.contains(&viewport_id)
            && self.views.iter().any(|view| {
                view.id == viewport_id
                    && !view.picking
                    && self
                        .depth_pipelines_for_view(view, DepthRole::Equal)
                        .is_some()
            })
    }

    fn paint_depth_prepass(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        self.paint_layer(DrawPhase::Opaque, pass, ctx, DepthRole::DepthOnly);
    }

    fn paint_depth_prepass_phase2(&self, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        self.paint_phase2_layer(DrawPhase::Opaque, pass, ctx, DepthRole::DepthOnly);
    }
}

impl Scene3DLayer {
    fn paint_phase2_layer<W>(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
        role: DepthRole,
    ) {
        if phase != DrawPhase::Opaque {
            return;
        }
        let Some(gpu_scene) = &self.gpu_cull_scene else {
            return;
        };
        let Some(view) = self
            .views
            .iter()
            .find(|v| v.id == ctx.viewport_id && !v.picking && v.gpu_cull_active)
        else {
            return;
        };
        let Some(p) = self.depth_pipelines_for_view(view, role) else {
            return;
        };
        if let Some(globals_bg) = self.view_globals_bg(view) {
            pass.set_bind_group(3, globals_bg, &[]);
        }
        let Some(gpu_view) = &view.gpu_cull else {
            return;
        };
        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let aa = view.use_antialiased_section;
        let use_select = ctx.selection_id_attachment();
        let use_materials = self.materials.has_custom_materials();
        let bf_cull = self.backface_culling;
        let storage_set = if use_materials {
            let mat_bg = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::material_bind_group);
            if use_select {
                p.materials
                    .as_ref()
                    .and_then(|m| m.storage.as_ref())
                    .and_then(|st| st.select.as_ref())
                    .zip(mat_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, aa),
                            pl.select_repeated(has_clip_planes, aa),
                            pl.select_cull_faces(has_clip_planes, bf_cull),
                            bg,
                        )
                    })
            } else {
                p.materials
                    .as_ref()
                    .and_then(|m| m.storage.as_ref())
                    .zip(mat_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, aa),
                            pl.select_repeated(has_clip_planes, aa),
                            pl.select_cull_faces(has_clip_planes, bf_cull),
                            bg,
                        )
                    })
            }
        } else {
            let storage_bg = view
                .storage_binding
                .as_ref()
                .and_then(StorageViewBinding::bind_group);
            if use_select {
                p.select
                    .as_ref()
                    .and_then(|sel| sel.storage.as_ref())
                    .zip(storage_bg)
                    .map(|(pl, bg)| {
                        (
                            pl.select_color(has_clip_planes, aa),
                            pl.select_repeated(has_clip_planes, aa),
                            pl.select_cull_faces(has_clip_planes, bf_cull),
                            bg,
                        )
                    })
            } else {
                p.storage.as_ref().zip(storage_bg).map(|(pl, bg)| {
                    (
                        pl.select_color(has_clip_planes, aa),
                        pl.select_repeated(has_clip_planes, aa)
                            .map(|(c, f, _)| (c, f)),
                        pl.select_cull_faces(has_clip_planes, bf_cull),
                        bg,
                    )
                })
            }
        };
        let Some(((color, flat), rep, cull_faces, storage_bg)) = storage_set else {
            return;
        };
        let face_pipelines = PaintPipelines {
            smooth: color.and_then(|c| c.faces.as_ref()),
            flat,
            repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
            repeated_flat: rep.and_then(|(_, f)| f),
            repeated_slots: None,
            cull: cull_faces,
        };
        let edge_pipelines = PaintPipelines {
            smooth: color.and_then(|c| c.edges.as_ref()),
            flat: None,
            repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.edges.as_ref())),
            repeated_flat: None,
            repeated_slots: None,
            cull: None,
        };
        if role.skips_color() || (self.defer_edges_to_post_opaque() && self.wide_edges_ready()) {
            gpu_scene.paint_phase2(
                pass,
                gpu_view,
                storage_bg,
                &face_pipelines,
                None,
                gpu_cull::PagedRenderContext {
                    root: Some(p),
                    expanded: Some(&self.paged_expanded_bufs),
                },
            );
            return;
        }
        let wide = self
            .pulled_visible_edges(view, use_select)
            .and_then(|(w, targets, pattern)| {
                let plain_bg = view
                    .storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::bind_group)?;
                let page_pl = if has_clip_planes {
                    targets.page.as_ref()
                } else {
                    targets.page_unclipped.as_ref().or(targets.page.as_ref())
                };
                let rep_pl = if has_clip_planes {
                    targets.repeated.as_ref()
                } else {
                    targets
                        .repeated_unclipped
                        .as_ref()
                        .or(targets.repeated.as_ref())
                };
                (page_pl.is_some() || rep_pl.is_some()).then_some((
                    w,
                    pattern,
                    (page_pl, rep_pl),
                    plain_bg,
                ))
            });
        if let Some((w, pattern, (page, repeated), plain_bg)) = wide {
            gpu_scene.paint_phase2(
                pass,
                gpu_view,
                storage_bg,
                &face_pipelines,
                None,
                gpu_cull::PagedRenderContext {
                    root: Some(p),
                    expanded: Some(&self.paged_expanded_bufs),
                },
            );
            crate::trace::in_pass(pass, "iletki-3d wide edges gpu cull", |pass| {
                gpu_scene.paint_wide_edges(
                    pass,
                    gpu_view,
                    plain_bg,
                    pattern.indices,
                    (page, repeated),
                    |pg| w.page_group(pg),
                );
            });
            // Extra direct/repeated edges (hybrid scenes).
            if view.has_edges && (view.storage_edges.has_packed() || !view.draws.is_empty()) {
                self.paint_wide_edges(pass, view, p, use_select, has_clip_planes, false);
            }
            self.paint_gpu_cull_hidden_edges(
                pass,
                view,
                gpu_scene,
                gpu_view,
                use_select,
                has_clip_planes,
                false,
            );
            return;
        }
        gpu_scene.paint_phase2(
            pass,
            gpu_view,
            storage_bg,
            &face_pipelines,
            Some(&edge_pipelines),
            gpu_cull::PagedRenderContext {
                root: Some(p),
                expanded: Some(&self.paged_expanded_bufs),
            },
        );

        // Draw any extra direct/repeated edges (hybrid scenes).
        if self.draws_edges()
            && view.has_edges
            && (view.storage_edges.has_packed() || !view.draws.is_empty())
        {
            let edge_direct = if use_select {
                p.select.as_ref().and_then(|sel| {
                    if !has_clip_planes {
                        sel.edge_unclipped.as_ref()
                    } else {
                        sel.section
                            .as_ref()
                            .filter(|_| aa)
                            .and_then(|s| s.edge.as_ref())
                            .or(sel.edge.as_ref())
                    }
                })
            } else if !has_clip_planes {
                p.edge_unclipped.as_ref()
            } else {
                p.section
                    .as_ref()
                    .filter(|_| aa)
                    .and_then(|s| s.edge.as_ref())
                    .or(p.edge.as_ref())
            };
            // Unclipped chunks ([`ChunkOptions::clipped`]) keep the unclipped edge pipeline.
            let edge_unclipped = if use_select {
                p.select
                    .as_ref()
                    .and_then(|sel| sel.edge_unclipped.as_ref())
            } else {
                p.edge_unclipped.as_ref()
            };
            let draw_direct_edge = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
                let Some(direct_pl) = edge_direct else {
                    return;
                };
                if let Some(object) = view.draws.get(index)
                    && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                    && chunk.visible
                    && let Some(buffer) = &chunk.edge_buf
                    && buffer.is_direct()
                    && view.bind(pass, index, p.dynamic_uniforms)
                {
                    let pl = if has_clip_planes && chunk.clip_exempt {
                        edge_unclipped.unwrap_or(direct_pl)
                    } else {
                        direct_pl
                    };
                    pass.set_pipeline(pl);
                    buffer.draw_direct(pass, chunk.edge_count);
                }
            };
            if view.storage_edges.has_packed() {
                let edge_pipes = PaintPipelines {
                    smooth: color.and_then(|c| c.edges.as_ref()),
                    flat: None,
                    repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.edges.as_ref())),
                    repeated_flat: None,
                    repeated_slots: None,
                    cull: None,
                };
                view.storage_edges
                    .paint(pass, storage_bg, &edge_pipes, false, draw_direct_edge);
            } else {
                for index in 0..view.draws.len() {
                    draw_direct_edge(pass, index);
                }
            }
        }
        self.paint_gpu_cull_hidden_edges(
            pass,
            view,
            gpu_scene,
            gpu_view,
            use_select,
            has_clip_planes,
            false,
        );
    }

    fn paint_layer<W>(
        &self,
        phase: DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        ctx: &PaintCtx<'_, W>,
        role: DepthRole,
    ) {
        if phase == DrawPhase::Transparent {
            if self.ground_shadow_active() {
                crate::trace::in_pass(pass, "iletki-3d ground shadow quad", |pass| {
                    self.ground_shadows.paint(pass, ctx);
                });
            }
            if self.sorted_alpha_active_cached() {
                crate::trace::in_pass(pass, "iletki-3d sorted alpha", |pass| {
                    self.paint_sorted_alpha(pass, ctx);
                });
            }
            return;
        }
        // An overlay layer paints its opaque work in the gizmo pass.
        let phase = if phase == DrawPhase::Gizmo && self.draw_order == DrawOrder::Over {
            DrawPhase::Opaque
        } else {
            phase
        };
        let Some(view) = self.views.iter().find(|view| {
            view.id == ctx.viewport_id && view.picking == (phase == DrawPhase::Picking)
        }) else {
            return;
        };
        let role = if phase == DrawPhase::Opaque {
            role
        } else {
            DepthRole::Shaded
        };
        let Some(p) = self.depth_pipelines_for_view(view, role) else {
            return;
        };
        let depth_only = role == DepthRole::DepthOnly;
        if let Some(globals_bg) = self.view_globals_bg(view) {
            pass.set_bind_group(3, globals_bg, &[]);
        }

        let has_clip_planes = !ctx.camera.clip_planes().is_empty();
        let aa = view.use_antialiased_section;
        let use_select = phase == DrawPhase::Opaque && ctx.selection_id_attachment();
        let (lit, lit_flat, lit_cull, lit_flat_cull, edge) = if use_select {
            let Some(sel) = &p.select else {
                return;
            };
            if !has_clip_planes {
                (
                    sel.lit_unclipped.as_ref(),
                    sel.lit_flat_unclipped.as_ref(),
                    sel.lit_unclipped_cull.as_ref(),
                    sel.lit_flat_unclipped_cull.as_ref(),
                    sel.edge_unclipped.as_ref(),
                )
            } else if aa && p.section_aa.is_some() {
                sel.section
                    .as_ref()
                    .map_or((None, None, None, None, None), |section| {
                        (
                            section.lit.as_ref(),
                            section.lit_flat.as_ref(),
                            None,
                            None,
                            section.edge.as_ref(),
                        )
                    })
            } else {
                (
                    sel.lit.as_ref(),
                    sel.lit_flat.as_ref(),
                    None,
                    None,
                    sel.edge.as_ref(),
                )
            }
        } else if !has_clip_planes {
            (
                p.lit_unclipped.as_ref(),
                p.lit_flat_unclipped.as_ref(),
                p.lit_unclipped_cull.as_ref(),
                p.lit_flat_unclipped_cull.as_ref(),
                p.edge_unclipped.as_ref(),
            )
        } else if aa && p.section_aa.is_some() {
            p.section
                .as_ref()
                .map_or((None, None, None, None, None), |section| {
                    (
                        section.lit.as_ref(),
                        section.lit_flat.as_ref(),
                        None,
                        None,
                        section.edge.as_ref(),
                    )
                })
        } else {
            (
                p.lit.as_ref(),
                p.lit_flat.as_ref(),
                None,
                None,
                p.edge.as_ref(),
            )
        };

        // Unclipped chunks ([`ChunkOptions::clipped`]) keep the unclipped direct pipelines while
        // clip planes are active.
        let (lit_unclipped, lit_flat_unclipped, edge_unclipped) = if use_select {
            let Some(sel) = &p.select else {
                return;
            };
            (
                sel.lit_unclipped.as_ref(),
                sel.lit_flat_unclipped.as_ref(),
                sel.edge_unclipped.as_ref(),
            )
        } else {
            (
                p.lit_unclipped.as_ref(),
                p.lit_flat_unclipped.as_ref(),
                p.edge_unclipped.as_ref(),
            )
        };

        match phase {
            DrawPhase::Opaque => {
                if self.uses_style_pipelines() {
                    self.paint_style_opaque(p, view, pass);
                    return;
                }
                let draws_edges = self.draws_edges();
                let oit_active = self.oit_active_cached();
                let sorted_alpha_active = !oit_active && self.sorted_alpha_active_cached();
                let skip_translucent_opaque = oit_active || sorted_alpha_active;
                let is_xray = self.is_xray_active();
                let use_materials = self.materials.has_custom_materials();
                let bf_cull = self.backface_culling && !has_clip_planes;
                let all_closed_cull = bf_cull
                    && self.open_solid_chunks == 0
                    && (skip_translucent_opaque || !self.has_translucent_faces);
                let direct_mat = use_materials
                    .then(|| {
                        let mats = p.materials.as_ref()?;
                        let set = if use_select {
                            mats.direct_select.as_ref()?
                        } else {
                            &mats.direct
                        };
                        Some((
                            (
                                set.select(has_clip_planes, aa, false),
                                set.select(has_clip_planes, aa, bf_cull),
                            ),
                            (set.select(false, aa, false), set.select(false, aa, bf_cull)),
                        ))
                    })
                    .flatten();
                let storage_set = if use_materials {
                    let mat_bg = view
                        .storage_binding
                        .as_ref()
                        .and_then(StorageViewBinding::material_bind_group);
                    if use_select {
                        p.materials
                            .as_ref()
                            .and_then(|m| m.storage.as_ref())
                            .and_then(|st| st.select.as_ref())
                            .zip(mat_bg)
                            .map(|(pl, bg)| {
                                (
                                    pl.select_color(has_clip_planes, aa),
                                    pl.select_repeated(has_clip_planes, aa),
                                    pl.select_cull_faces(has_clip_planes, bf_cull),
                                    bg,
                                )
                            })
                    } else {
                        p.materials
                            .as_ref()
                            .and_then(|m| m.storage.as_ref())
                            .zip(mat_bg)
                            .map(|(pl, bg)| {
                                (
                                    pl.select_color(has_clip_planes, aa),
                                    pl.select_repeated(has_clip_planes, aa),
                                    pl.select_cull_faces(has_clip_planes, bf_cull),
                                    bg,
                                )
                            })
                    }
                } else {
                    let storage_bg = view
                        .storage_binding
                        .as_ref()
                        .and_then(StorageViewBinding::bind_group);
                    if use_select {
                        p.select
                            .as_ref()
                            .and_then(|sel| sel.storage.as_ref())
                            .zip(storage_bg)
                            .map(|(pl, bg)| {
                                (
                                    pl.select_color(has_clip_planes, aa),
                                    pl.select_repeated(has_clip_planes, aa),
                                    pl.select_cull_faces(has_clip_planes, bf_cull),
                                    bg,
                                )
                            })
                    } else {
                        p.storage.as_ref().zip(storage_bg).map(|(pl, bg)| {
                            (
                                pl.select_color(has_clip_planes, aa),
                                pl.select_repeated(has_clip_planes, aa)
                                    .map(|(c, f, _)| (c, f)),
                                pl.select_cull_faces(has_clip_planes, bf_cull),
                                bg,
                            )
                        })
                    }
                };
                if view.gpu_cull_active
                    && let (
                        Some(gpu_scene),
                        Some(gpu_view),
                        Some(((color, flat), rep, cull_faces, storage_bg)),
                    ) = (&self.gpu_cull_scene, &view.gpu_cull, storage_set)
                {
                    let face_pipelines = PaintPipelines {
                        smooth: color.and_then(|c| c.faces.as_ref()),
                        flat,
                        repeated_smooth: rep.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
                        repeated_flat: rep.and_then(|(_, f)| f),
                        repeated_slots: None,
                        cull: cull_faces,
                    };
                    gpu_scene.paint_phase1(
                        pass,
                        gpu_view,
                        storage_bg,
                        &face_pipelines,
                        gpu_cull::PagedRenderContext {
                            root: Some(p),
                            expanded: Some(&self.paged_expanded_bufs),
                        },
                    );
                    // Draw any direct/repeated face extras in Phase 1 (hybrid scenes).
                    if view.storage_faces.has_packed() || !view.draws.is_empty() {
                        let draw_direct_face = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
                            if let Some(object) = view.draws.get(index)
                                && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                                && chunk.visible
                                && let Some(buffer) = &chunk.vertex_buf
                                && buffer.is_direct()
                                && view.bind(pass, index, p.dynamic_uniforms)
                            {
                                let chunk_cull = bf_cull
                                    && chunk.closed_solid
                                    && !Self::chunk_is_translucent(chunk, &self.materials);
                                let exempt = has_clip_planes && chunk.clip_exempt;
                                let custom_mat = chunk.material_id != MaterialId::DEFAULT;
                                let (smooth_pl, flat_pl) = if custom_mat
                                    && let Some((clipped_mat, unclipped_mat)) = direct_mat
                                    && self.materials.bind_direct(pass, chunk.material_id)
                                {
                                    let (m_nocull, m_cull) =
                                        if exempt { unclipped_mat } else { clipped_mat };
                                    let (s, f) = if chunk_cull { m_cull } else { m_nocull };
                                    (Some(s), f)
                                } else if chunk_cull
                                    && (lit_cull.is_some() || lit_flat_cull.is_some())
                                {
                                    (lit_cull, lit_flat_cull)
                                } else if exempt {
                                    (lit_unclipped, lit_flat_unclipped)
                                } else {
                                    (lit, lit_flat)
                                };
                                let use_flat = buffer.is_flat() && flat_pl.is_some();
                                let Some(pl) = (if use_flat {
                                    flat_pl.or(smooth_pl)
                                } else {
                                    smooth_pl
                                }) else {
                                    return;
                                };
                                let slot_id = if use_select && chunk.has_picks {
                                    u32::try_from(object.chunk)
                                        .unwrap_or(u32::MAX - 1)
                                        .saturating_add(1)
                                } else {
                                    0
                                };
                                if buffer.is_uniform_color()
                                    && let Some(variant) = p.uniform_color_variant(pl)
                                {
                                    pass.set_pipeline(variant);
                                    buffer.draw_direct_instance_uniform_color(
                                        pass,
                                        chunk.vertex_count,
                                        slot_id,
                                    );
                                    return;
                                }
                                pass.set_pipeline(pl);
                                buffer.draw_direct_instance(pass, chunk.vertex_count, slot_id);
                            }
                        };
                        if view.storage_faces.has_packed() {
                            let extra_pipelines = if all_closed_cull && let Some(c) = cull_faces {
                                PaintPipelines {
                                    smooth: c.smooth,
                                    flat: c.flat,
                                    repeated_smooth: c.repeated_smooth,
                                    repeated_flat: c.repeated_flat,
                                    repeated_slots: None,
                                    cull: None,
                                }
                            } else {
                                PaintPipelines {
                                    smooth: color.and_then(|c| c.faces.as_ref()),
                                    flat,
                                    repeated_smooth: rep
                                        .and_then(|(c, _)| c.and_then(|c| c.faces.as_ref())),
                                    repeated_flat: rep.and_then(|(_, f)| f),
                                    repeated_slots: None,
                                    cull: None,
                                }
                            };
                            view.storage_faces.paint_with_paged(
                                pass,
                                storage_bg,
                                &extra_pipelines,
                                gpu_cull::PagedRenderContext {
                                    root: Some(p),
                                    expanded: Some(&self.paged_expanded_bufs),
                                },
                                draw_direct_face,
                            );
                        } else {
                            for index in 0..view.draws.len() {
                                draw_direct_face(pass, index);
                            }
                        }
                    }
                    return;
                }
                if !is_xray
                    && role == DepthRole::Shaded
                    && let Some((bundle_key, bundle)) = &view.opaque_bundle
                    && bundle_key.geometry_rev == self.geometry_revision
                    && bundle_key.pipelines_gen == view.pipelines_id
                    && bundle_key.transforms_gen == self.transform_table.generation()
                    && bundle_key.materials_gen == self.materials.ssbo_generation()
                    && bundle_key.use_materials == use_materials
                    && bundle_key.use_select == use_select
                    && bundle_key.has_clip_planes == has_clip_planes
                    && bundle_key.section_aa == aa
                    && bundle_key.backface_cull == all_closed_cull
                    && bundle_key.draws_edges
                        == (draws_edges
                            && self.pulled_visible_edges(view, use_select).is_none()
                            && !self.defer_edges_to_post_opaque())
                    && bundle_key.oit_active == skip_translucent_opaque
                {
                    pass.execute_bundles(std::iter::once(bundle));
                    // Restore @group(0) so subsequent layers in the same pass keep camera bindings.
                    pass.set_bind_group(0, ctx.camera_bind_group, &[]);
                    if !self.defer_edges_to_post_opaque()
                        && draws_edges
                        && view.has_edges
                        && (self.wide_edges_ready() || view.line_edges.is_some())
                    {
                        if let Some(globals_bg) = self.view_globals_bg(view) {
                            pass.set_bind_group(3, globals_bg, &[]);
                        }
                        self.paint_wide_edges(pass, view, p, use_select, has_clip_planes, false);
                        if self.hidden_edges_active() {
                            self.paint_wide_edges(pass, view, p, use_select, has_clip_planes, true);
                        }
                    }
                    return;
                }
                let packed = (!use_select)
                    .then(|| {
                        p.packed
                            .as_ref()
                            .map(|pl| pl.select_color(has_clip_planes, aa))
                    })
                    .flatten();
                let packed_cull = (!use_select && bf_cull)
                    .then(|| {
                        p.packed
                            .as_ref()
                            .and_then(|pl| pl.select_cull_faces(has_clip_planes, true))
                    })
                    .flatten();
                let all_packed_cull = packed_cull.filter(|_| all_closed_cull);
                let repeated = (!use_select)
                    .then(|| {
                        p.packed
                            .as_ref()
                            .and_then(|pl| pl.select_repeated(has_clip_planes, aa))
                    })
                    .flatten();
                let passes = [
                    (
                        lit,
                        lit_flat,
                        all_packed_cull
                            .and_then(|c| c.smooth)
                            .or_else(|| packed.and_then(|(c, _)| c.and_then(|c| c.faces.as_ref()))),
                        all_packed_cull.map_or_else(|| packed.and_then(|(_, f)| f), |c| c.flat),
                        &view.faces,
                        &view.storage_faces,
                        false,
                    ),
                    (
                        edge,
                        None,
                        packed.and_then(|(c, _)| c.and_then(|c| c.edges.as_ref())),
                        None,
                        &view.edges,
                        &view.storage_edges,
                        true,
                    ),
                ];
                for (
                    direct_pipeline,
                    direct_flat,
                    packed_pipeline,
                    packed_flat,
                    draws,
                    storage_draws,
                    edges,
                ) in passes
                {
                    if edges
                        && (depth_only
                            || !view.has_edges
                            || !draws_edges
                            || (self.defer_edges_to_post_opaque() && self.wide_edges_ready()))
                    {
                        continue;
                    }
                    if edges
                        && self.paint_wide_edges(pass, view, p, use_select, has_clip_planes, false)
                    {
                        continue;
                    }
                    if !edges && is_xray {
                        continue;
                    }
                    let draw_direct =
                        |pass: &mut wgpu::RenderPass<'_>,
                         index: usize,
                         active_direct: &mut Option<(bool, bool, bool, bool)>| {
                            let Some(object) = view.draws.get(index) else {
                                return;
                            };
                            if object.section_culled {
                                return;
                            }
                            let Some(Some(chunk)) = self.chunks.get(object.chunk) else {
                                return;
                            };
                            if !chunk.visible {
                                return;
                            }
                            if !edges
                                && ((oit_active && is_xray)
                                    || (skip_translucent_opaque
                                        && Self::chunk_is_translucent(chunk, &self.materials)))
                            {
                                return;
                            }
                            let (geometry, count) = if edges {
                                (&chunk.edge_buf, chunk.edge_count)
                            } else {
                                (&chunk.vertex_buf, chunk.vertex_count)
                            };
                            if let Some(buffer) = geometry
                                && view.bind(pass, index, p.dynamic_uniforms)
                            {
                                let chunk_cull = !edges
                                    && bf_cull
                                    && chunk.closed_solid
                                    && !Self::chunk_is_translucent(chunk, &self.materials);
                                let use_mat = !edges
                                    && chunk.material_id != MaterialId::DEFAULT
                                    && direct_mat.is_some()
                                    && self.materials.bind_direct(pass, chunk.material_id);
                                let exempt = has_clip_planes && chunk.clip_exempt;
                                let (base_pl, flat_pl) = if use_mat
                                    && let Some((clipped_mat, unclipped_mat)) = direct_mat
                                {
                                    let (m_nocull, m_cull) =
                                        if exempt { unclipped_mat } else { clipped_mat };
                                    let (s, f) = if chunk_cull { m_cull } else { m_nocull };
                                    (Some(s), f)
                                } else if chunk_cull && (lit_cull.is_some() || lit_flat_cull.is_some())
                                {
                                    (lit_cull, lit_flat_cull)
                                } else if exempt {
                                    if edges {
                                        (edge_unclipped, None)
                                    } else {
                                        (lit_unclipped, lit_flat_unclipped)
                                    }
                                } else {
                                    (direct_pipeline, direct_flat)
                                };
                                let use_flat = !edges && buffer.is_flat() && flat_pl.is_some();
                                let slot_id = if use_select && !edges && chunk.has_picks {
                                    u32::try_from(object.chunk)
                                        .unwrap_or(u32::MAX - 1)
                                        .saturating_add(1)
                                } else {
                                    0
                                };
                                if !edges && buffer.is_uniform_color() {
                                    // A single-colour chunk draws with the uniform-colour
                                    // sibling of its pipeline, else with the expanded stream.
                                    let Some(pl) = (if use_flat {
                                        flat_pl.or(base_pl)
                                    } else {
                                        base_pl
                                    }) else {
                                        return;
                                    };
                                    *active_direct = None;
                                    if let Some(variant) = p.uniform_color_variant(pl) {
                                        pass.set_pipeline(variant);
                                        buffer.draw_direct_instance_uniform_color(
                                            pass, count, slot_id,
                                        );
                                    } else {
                                        pass.set_pipeline(pl);
                                        buffer.draw_direct_instance(pass, count, slot_id);
                                    }
                                    return;
                                }
                                if *active_direct != Some((use_flat, use_mat, chunk_cull, exempt)) {
                                    let Some(pl) = (if use_flat {
                                        flat_pl.or(base_pl)
                                    } else {
                                        base_pl
                                    }) else {
                                        return;
                                    };
                                    pass.set_pipeline(pl);
                                    *active_direct = Some((use_flat, use_mat, chunk_cull, exempt));
                                }
                                buffer.draw_direct_instance(pass, count, slot_id);
                            }
                        };
                    if let Some(((color, flat), rep, cull_faces, storage_bg)) = storage_set
                        && storage_draws.has_packed()
                    {
                        let paint_pipelines = PaintPipelines {
                            smooth: color.and_then(|c| {
                                if edges {
                                    c.edges.as_ref()
                                } else {
                                    c.faces.as_ref()
                                }
                            }),
                            flat: if edges { None } else { flat },
                            repeated_smooth: rep.and_then(|(c, _)| {
                                c.and_then(|c| {
                                    if edges {
                                        c.edges.as_ref()
                                    } else {
                                        c.faces.as_ref()
                                    }
                                })
                            }),
                            repeated_flat: if edges {
                                None
                            } else {
                                rep.and_then(|(_, f)| f)
                            },
                            repeated_slots: None,
                            cull: if edges { None } else { cull_faces },
                        }
                        .for_faces(!edges && all_closed_cull);
                        let storage_draws = if depth_only && view.depth_faces_ready {
                            &view.depth_faces
                        } else {
                            storage_draws
                        };
                        storage_draws.paint_with_paged(
                            pass,
                            storage_bg,
                            &paint_pipelines,
                            gpu_cull::PagedRenderContext {
                                root: Some(p),
                                expanded: Some(&self.paged_expanded_bufs),
                            },
                            |pass, index| {
                                let mut active_direct = None;
                                draw_direct(pass, index, &mut active_direct);
                            },
                        );
                    } else if draws.has_packed()
                        && (packed_pipeline.is_some()
                            || packed_flat.is_some()
                            || repeated.is_some())
                    {
                        let paint_pipelines = PaintPipelines {
                            smooth: packed_pipeline,
                            flat: packed_flat,
                            repeated_smooth: if !edges {
                                all_packed_cull.and_then(|c| c.repeated_smooth).or_else(|| {
                                    repeated.and_then(|(c, _, _)| c.and_then(|c| c.faces.as_ref()))
                                })
                            } else {
                                repeated.and_then(|(c, _, _)| c.and_then(|c| c.edges.as_ref()))
                            },
                            repeated_flat: if edges {
                                None
                            } else {
                                all_packed_cull
                                    .and_then(|c| c.repeated_flat)
                                    .or_else(|| repeated.and_then(|(_, f, _)| f))
                            },
                            repeated_slots: repeated.map(|(_, _, slots)| slots),
                            cull: if edges { None } else { packed_cull },
                        };
                        draws.paint(pass, &paint_pipelines, false, |pass, index| {
                            let mut active_direct = None;
                            draw_direct(pass, index, &mut active_direct);
                        });
                    } else {
                        let mut active_direct = None;
                        for index in 0..view.draws.len() {
                            draw_direct(pass, index, &mut active_direct);
                        }
                    }
                }
                // Inline hidden edges (only when not deferred to the PostOpaque Max-coverage mask).
                if !depth_only
                    && !self.defer_edges_to_post_opaque()
                    && draws_edges
                    && view.has_edges
                    && self.hidden_edges_active()
                {
                    self.paint_wide_edges(pass, view, p, use_select, has_clip_planes, true);
                }
            }
            DrawPhase::OutlineMask => {
                self.paint_outline_mask(
                    p.mask.as_ref(),
                    p.unclipped_mask.as_ref().map(|(single, _)| single),
                    p.packed.as_ref().and_then(|packed| packed.mask.as_ref()),
                    p.storage.as_ref().and_then(|storage| storage.mask.as_ref()),
                    p.storage
                        .as_ref()
                        .and_then(|storage| storage.repeated.as_ref())
                        .and_then(|rep| rep.mask.as_ref()),
                    pass,
                    ctx,
                );
            }
            DrawPhase::Picking => {
                let direct_pick = if has_clip_planes {
                    p.pick.as_ref()
                } else {
                    p.pick_unclipped.as_ref()
                };
                // Chunks with one pick id draw with the position-only pipelines,
                // then the stream pipeline in effect is restored for the callers.
                let object_pick = if has_clip_planes {
                    p.pick_object.as_ref()
                } else {
                    p.pick_object_unclipped.as_ref()
                };
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                let pick_counts = std::cell::Cell::new([0usize; 2]);
                let draw_direct = |pass: &mut wgpu::RenderPass<'_>, index: usize| {
                    if let Some(object) = view.draws.get(index)
                        && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                        && chunk.visible
                        && let Some(vertices) = &chunk.vertex_buf
                        && chunk.uniform_pick.is_some()
                        && view.bind(pass, index, p.dynamic_uniforms)
                    {
                        let pl = if has_clip_planes && chunk.clip_exempt {
                            p.pick_object_unclipped.as_ref().or(object_pick)
                        } else {
                            object_pick
                        };
                        if let Some(pl) = pl {
                            pass.set_pipeline(pl);
                            vertices.draw_direct_pick_object(pass, chunk.vertex_count);
                            #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                            {
                                let [object_draws, stream_draws] = pick_counts.get();
                                pick_counts.set([object_draws + 1, stream_draws]);
                            }
                            if !has_clip_planes && let Some(dp) = direct_pick {
                                pass.set_pipeline(dp);
                            }
                        }
                        return;
                    }
                    if let Some(object) = view.draws.get(index)
                        && let Some(Some(chunk)) = self.chunks.get(object.chunk)
                        && chunk.visible
                        && let Some(vertices) = &chunk.vertex_buf
                        && view.bind(pass, index, p.dynamic_uniforms)
                    {
                        #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                        if chunk.pick_buf.is_some() {
                            let [object_draws, stream_draws] = pick_counts.get();
                            pick_counts.set([object_draws, stream_draws + 1]);
                        }
                        if has_clip_planes {
                            let Some(pl) = (if chunk.clip_exempt {
                                p.pick_unclipped.as_ref().or(direct_pick)
                            } else {
                                direct_pick
                            }) else {
                                return;
                            };
                            pass.set_pipeline(pl);
                        }
                        vertices.draw_direct_pick(
                            pass,
                            chunk.pick_buf.as_deref(),
                            chunk.vertex_count,
                        );
                    }
                };
                let storage_pick = p.storage.as_ref().and_then(|storage| {
                    if has_clip_planes {
                        storage.pick.as_ref()
                    } else {
                        storage.pick_unclipped.as_ref()
                    }
                });
                let storage_rep_pick = p
                    .storage
                    .as_ref()
                    .and_then(|storage| storage.repeated.as_ref())
                    .map(|rep| {
                        if has_clip_planes {
                            RepeatedPickPipelines {
                                vert: rep.pick_vert.as_ref(),
                                inst: rep.pick_inst.as_ref(),
                                composed: rep.pick_composed.as_ref(),
                            }
                        } else {
                            RepeatedPickPipelines {
                                vert: rep.pick_vert_unclipped.as_ref(),
                                inst: rep.pick_inst_unclipped.as_ref(),
                                composed: rep.pick_composed_unclipped.as_ref(),
                            }
                        }
                    });
                let storage_bg = view
                    .storage_binding
                    .as_ref()
                    .and_then(StorageViewBinding::bind_group);
                let packed_pick = p.packed.as_ref().and_then(|packed| {
                    if has_clip_planes {
                        packed.pick.as_ref()
                    } else {
                        packed.pick_unclipped.as_ref()
                    }
                });
                if let (Some(pipeline), Some(storage_bg)) = (storage_pick, storage_bg)
                    && view.storage_faces.has_packed()
                {
                    let paint_pipelines = PaintPipelines {
                        smooth: Some(pipeline),
                        flat: None,
                        repeated_smooth: None,
                        repeated_flat: None,
                        repeated_slots: None,
                        cull: None,
                    };
                    view.storage_faces.paint_picking(
                        pass,
                        storage_bg,
                        &paint_pipelines,
                        storage_rep_pick.as_ref(),
                        |pass, index| {
                            if let Some(dp) = direct_pick {
                                pass.set_pipeline(dp);
                                draw_direct(pass, index);
                            }
                        },
                    );
                } else if let Some(pipeline) = packed_pick
                    && view.faces.has_packed()
                {
                    let paint_pipelines = PaintPipelines {
                        smooth: Some(pipeline),
                        flat: None,
                        repeated_smooth: None,
                        repeated_flat: None,
                        repeated_slots: None,
                        cull: None,
                    };
                    view.faces
                        .paint(pass, &paint_pipelines, true, |pass, index| {
                            if let Some(dp) = direct_pick {
                                pass.set_pipeline(dp);
                                draw_direct(pass, index);
                            }
                        });
                } else if let Some(dp) = direct_pick {
                    pass.set_pipeline(dp);
                    for index in 0..view.draws.len() {
                        draw_direct(pass, index);
                    }
                }
                #[cfg(all(feature = "profiling", not(target_arch = "wasm32")))]
                {
                    let [object_draws, stream_draws] = pick_counts.get();
                    iletki_wgpu::profiling::count("scene.pick_direct_object_draws", object_draws);
                    iletki_wgpu::profiling::count("scene.pick_direct_stream_draws", stream_draws);
                }
            }
            _ => {}
        }
    }
}

/// Adds the clusters of a paged chunk that `pick` and `section` may contain to a pick draw list.
/// `None` contains every cluster.
fn push_paged_pick(
    draws: &mut StorageDraws,
    paged: &face_batch::PagedGeometry,
    chunk: &ChunkEntry,
    offset: [f32; 3],
    pick: Option<&PickVolume>,
    section: Option<&SectionVolume>,
) {
    let visible = |bounds: Bounds3| {
        let bounds = chunk.place_local_bounds(bounds);
        pick.map_or_else(
            || section.is_none_or(|s| !s.excludes(bounds, offset)),
            |v| v.intersects(bounds, offset, section),
        )
    };
    let all = pick.is_none() && section.is_none();
    for slice in &paged.slices {
        if all {
            draws.push_paged_slice_subrange(&slice.page, slice.base_vertex, slice.elements.clone());
            continue;
        }
        if !visible(slice.local_bounds) {
            continue;
        }
        // Adjacent ranges are merged by the list.
        for c in &slice.clusters {
            if c.count != 0 && visible(c.bounds) {
                let start = slice.elements.start.saturating_add(c.start);
                draws.push_paged_slice_subrange(
                    &slice.page,
                    slice.base_vertex,
                    start..start.saturating_add(c.count),
                );
            }
        }
    }
}

/// Uploads the per-vertex pick ids of a direct chunk, or keeps the one id when every vertex
/// carries the same `[u32; 2]` (object and sub id), so no sub-object id is lost.
fn upload_direct_picks(
    device: &wgpu::Device,
    ids: Option<&[[u32; 2]]>,
    label: &'static str,
) -> (Option<Box<wgpu::Buffer>>, Option<[u32; 2]>) {
    let Some(ids) = ids else {
        return (None, None);
    };
    if let Some(first) = ids.first()
        && ids.iter().all(|id| id == first)
    {
        return (None, Some(*first));
    }
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(ids),
        usage: wgpu::BufferUsages::VERTEX,
    });
    (Some(Box::new(buffer)), None)
}

struct CachedPickBvh {
    rev: (u64, u64),
    bvh: PickBvh,
    pages: Vec<Arc<GeometryPage>>,
}

fn build_pick_bvh(rev: (u64, u64), chunks: &[Option<ChunkEntry>]) -> CachedPickBvh {
    let mut pages: Vec<Arc<GeometryPage>> = Vec::new();
    let mut page_map: HashMap<usize, u32> = HashMap::new();
    let mut last_ptr: usize = 0;
    let mut last_idx: u32 = 0;
    let bvh = PickBvh::build(
        chunks.len(),
        chunks.iter().enumerate().filter_map(|(idx, entry)| {
            let chunk = entry.as_ref()?;
            if !chunk.visible || !chunk.has_picks || chunk.vertex_count == 0 {
                return None;
            }
            let geometry = chunk.vertex_buf.as_ref()?;
            let chunk_index = u32::try_from(idx).ok()?;
            let placed = chunk.placed_bounds();
            let trusted = chunk.pick_bounds_trusted
                && chunk.origin.is_finite()
                && !placed.is_empty()
                && placed.min.is_finite()
                && placed.max.is_finite();
            let needs_chunk_check = chunk.face_ranges.is_some() || !trusted;
            let packed = if let VertexRange::Packed {
                page,
                elements,
                base_vertex,
                ..
            } = geometry
                && elements.start < elements.end
                && !page.is_prototype()
            {
                let ptr = Arc::as_ptr(page) as usize;
                let page_idx = if ptr == last_ptr && !pages.is_empty() {
                    last_idx
                } else if let Some(&existing) = page_map.get(&ptr) {
                    last_ptr = ptr;
                    last_idx = existing;
                    existing
                } else if let Ok(new_idx) = u32::try_from(pages.len())
                    && new_idx < (1u32 << 31) - 1
                {
                    pages.push(Arc::clone(page));
                    page_map.insert(ptr, new_idx);
                    last_ptr = ptr;
                    last_idx = new_idx;
                    new_idx
                } else {
                    u32::MAX
                };
                if page_idx != u32::MAX {
                    PackedPickSpan::new(
                        page_idx,
                        *base_vertex,
                        elements.start,
                        elements.end,
                        needs_chunk_check,
                    )
                } else {
                    PackedPickSpan::NONE
                }
            } else {
                PackedPickSpan::NONE
            };
            let (world, max_local_extent) = if trusted {
                let wmin = chunk.origin + placed.min;
                let wmax = chunk.origin + placed.max;
                let ext = placed
                    .min
                    .x
                    .abs()
                    .max(placed.max.x.abs())
                    .max(placed.min.y.abs().max(placed.max.y.abs()))
                    .max(placed.min.z.abs().max(placed.max.z.abs()));
                (Bounds3::from_corners(wmin, wmax), ext)
            } else {
                (Bounds3::EMPTY, 0.0)
            };
            Some(PickBvhEntry {
                chunk_index,
                world,
                max_local_extent,
                trusted,
                clip_exempt: chunk.clip_exempt,
                packed,
            })
        }),
    );
    CachedPickBvh { rev, bvh, pages }
}

impl SpatialQuery for Scene3DLayer {
    fn world_bounds(&self) -> Bounds3 {
        Scene3DLayer::world_bounds(self)
    }

    fn raycast(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Option<RayHit> {
        self.cpu_bvh.as_mut()?.raycast(ray, clip_planes, max_t)
    }

    fn raycast_all(&mut self, ray: Ray, clip_planes: &[Plane], max_t: f64) -> Vec<RayHit> {
        self.cpu_bvh
            .as_mut()
            .map_or_else(Vec::new, |bvh| bvh.raycast_all(ray, clip_planes, max_t))
    }

    fn scene_bvh_mut(&mut self) -> Option<&mut SceneBvh> {
        self.cpu_bvh.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::PickId;

    #[test]
    fn insertion_reuses_the_lowest_vacant_slot_and_rejects_stale_handles() {
        let mut scene = Scene3DLayer::new(1);
        let insert = |scene: &mut Scene3DLayer| scene.insert(Mesh3D::at_origin(Vec3::ZERO));
        let first = insert(&mut scene);
        let second = insert(&mut scene);
        let third = insert(&mut scene);
        scene.remove(third);
        scene.remove(first);
        scene.remove(first);

        let replacement_first = insert(&mut scene);
        scene.remove(first);
        assert_eq!(replacement_first.index, first.index);
        assert!(scene.chunk_mut(replacement_first).is_some());
        assert!(scene.chunk_mut(first).is_none());
        assert_eq!(insert(&mut scene).index, third.index);
        assert_eq!(insert(&mut scene).index, 3);
        assert!(scene.chunk_mut(second).is_some());
    }

    #[test]
    fn pending_uploads_and_selection_follow_chunk_lifetimes() {
        let mut scene = Scene3DLayer::new(1);
        let first = scene.insert(Mesh3D::at_origin(Vec3::ZERO));
        let second = scene.insert(Mesh3D::at_origin(Vec3::ZERO));
        scene.set_selected(first, true);
        scene.set_selected(first, true);
        scene.set_selected(second, true);
        scene.set_visible(second, false);
        assert!(ViewportLayer::<()>::phases(&scene).contains(DrawPhase::OutlineMask));

        scene.remove(first);
        assert_eq!(scene.pending_meshes, 1);
        assert!(!ViewportLayer::<()>::phases(&scene).contains(DrawPhase::OutlineMask));
        let replacement = scene.insert(Mesh3D::at_origin(Vec3::ZERO));
        scene.set_selected(first, true);
        scene.remove(first);
        assert_eq!(scene.pending_meshes, 2);
        assert!(!scene.is_selected(replacement));

        scene.set_visible(second, true);
        assert!(ViewportLayer::<()>::phases(&scene).contains(DrawPhase::OutlineMask));
        scene.clear_selection();
        assert!(!scene.is_selected(second));
        assert!(scene.selected_slots.is_empty());
    }

    #[test]
    fn cpu_bvh_enable_and_insert_are_lazy_until_queried() {
        let mut scene = Scene3DLayer::new(1);
        for i in 0..4 {
            let mut m = Mesh3D::at_origin(Vec3::new(f64::from(i) * 10.0, 0.0, 0.0));
            m.push_box(
                Vec3::ZERO,
                Vec3::splat(1.0),
                [200, 200, 200, 255],
                PickId::NONE,
                false,
            );
            let _ = scene.insert(m);
        }
        scene.set_cpu_bvh_enabled(true);
        {
            let bvh = scene.cpu_bvh().expect("cpu_bvh enabled");
            assert_eq!(bvh.built_blas_count(), 0);
            assert_eq!(bvh.pending_blas_count(), 4);
        }

        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0)).expect("ray");
        let hit = scene.raycast(ray, &[], f64::INFINITY);
        assert!(hit.is_some());
        {
            let bvh = scene.cpu_bvh().expect("cpu_bvh enabled");
            assert_eq!(bvh.built_blas_count(), 1);
            assert_eq!(bvh.pending_blas_count(), 3);
        }

        let mut extra = Mesh3D::at_origin(Vec3::new(40.0, 0.0, 0.0));
        extra.push_box(
            Vec3::ZERO,
            Vec3::splat(1.0),
            [200, 200, 200, 255],
            PickId::NONE,
            false,
        );
        let _ = scene.insert(extra);
        {
            let bvh = scene.cpu_bvh().expect("cpu_bvh enabled");
            assert_eq!(bvh.built_blas_count(), 1);
            assert_eq!(bvh.pending_blas_count(), 4);
        }

        let warmed = scene
            .cpu_bvh_mut()
            .expect("cpu_bvh enabled")
            .warmup_blas_budget(2);
        assert_eq!(warmed, 2);
        {
            let bvh = scene.cpu_bvh().expect("cpu_bvh enabled");
            assert_eq!(bvh.built_blas_count(), 3);
            assert_eq!(bvh.pending_blas_count(), 2);
        }

        scene
            .cpu_bvh_mut()
            .expect("cpu_bvh enabled")
            .build_all_blas();
        let bvh = scene.cpu_bvh().expect("cpu_bvh enabled");
        assert_eq!(bvh.built_blas_count(), 5);
        assert_eq!(bvh.pending_blas_count(), 0);
    }

    #[test]
    fn chunk_entry_size_stays_compact() {
        assert!(size_of::<ChunkEntry>() <= 240);
    }

    #[test]
    fn palette_used_dedups_repeated_and_interleaved_indices() {
        let mut scene = Scene3DLayer::new(1);
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
        for c in [3_u32, 3, 3, 1, 1, 3, 2, 2, 1, 5, 5, 2] {
            mesh.vertices.push(Vertex3D::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                crate::palette_index_color(c),
            ));
        }
        let id = scene.insert_with_options(mesh, ChunkOptions::new().palette_indexed(true));
        let entry = scene.chunks.get(id.index).and_then(|s| s.as_ref());
        assert_eq!(entry.map(ChunkEntry::palette_used), Some(&[1, 2, 3, 5][..]));
    }

    #[test]
    fn oversized_upload_bounds_keep_packable_chunks_eligible() {
        const {
            assert!(MAX_CLUSTER_VERTICES >= face_batch::MAX_VERTICES);
            assert!(MAX_DEDUP_VERTICES >= MAX_CLUSTER_VERTICES);
        }
    }
}
