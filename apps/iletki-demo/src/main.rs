//! Interactive native desktop demo & stress tester for `iletki` (`winit` + `wgpu`).
//!
//! Run with:
//! ```text
//! cargo run --release -p iletki-demo
//! ```
//!
//! Controls:
//! - Middle/Right drag: Orbit (3D) or Pan (2D); hold Shift to Pan in 3D
//! - Scroll wheel: Dolly / Zoom
//! - Shift + Left drag: Select visible 3D objects within a rectangle
//! - Left click: 64-bit GPU Pick (highlights selected 3D chunk with Jump-Flood outline + moves gizmo)
//! - `1` : 3D Architectural Scene (Shaded with Edges + JFA Outline + Grid + Gizmo)
//! - `2` : 2D National-Grid CAD Stress (500,000 segments at UTM 661km / 4491km)
//! - `3` : 100,000-Instance 3D City Stress (1.2M triangles in 1 draw call)
//! - `4` : 3D PBR Studio Showcase (Metallic-Roughness GGX + HDR IBL + 3-Cascade CSM + AgX)
//! - `5` : 3D LiDAR Point Cloud at UTM 661km (`f64` Octree + Eye-Dome Lighting + Colormap LUTs)
//! - `E` : Cycle PBR IBL preset (Scene 4) / Toggle LiDAR Eye-Dome Lighting (Scene 5)
//! - `Q` : Toggle 4-Way CAD Quad-View (Top / Persp / Front / Right in 1 CommandEncoder)
//! - `C` : Toggle 3D Section Clip Plane (works in Arch3D, PBR Studio, and 661km UTM LiDAR)
//! - `K` : Cycle Section Caps (Off / Solid / Hatch / CrossHatch)
//! - `A` : Toggle Full-Res Depth-Only GTAO (Ambient Occlusion)
//! - `S` : Cycle VisualStyle (Scene 1) / ToneMap (Scene 4) / Scientific Colormap (Scene 5)
//! - `D` : Cycle DiagnosticView (Scene 1) / Toggle CSM Shadows (Scene 4) / Splat Style (Scene 5)
//! - `G` : Toggle Ghost (WBOIT) on selected 3D part(s)
//! - `O` : Toggle Weighted Blended OIT for translucent vertex-alpha meshes
//! - `N` : Toggle live `f64` CPU-BVH CAD Snapping (Endpoint/Intersection/Midpoint/Center/Perp/Edge/Face/Grid)
//! - `X` : Cycle Hierarchical Selection Filter (`All` / `Vertex` / `Edge` / `Face` / `Part` / `Assembly`)
//! - `H` : Toggle Through-Selection Policy (`VisibleOnly` vs `Through` — repeated clicks cycle rear hits)
//! - `U` : Toggle 3D Orientation ViewCube (hover & click any of 26 faces/edges/corners)
//! - `L` : Toggle Linear Distance Dimension tool (snaps to M7.1 `f64` anchors with live rubber-band preview)
//! - `P` : Toggle Angular Dimension tool (3-point angle arc with live `°` preview)
//! - `B` : Drop an `f64` Spot Coordinate callout (`X / Y / Z`) at the hovered snap point
//! - `Backspace` / `Delete` : Clear placed dimensions & annotations
//! - `M` : Toggle `OnDemand` (0 static draws on idle) vs `Continuous`
//! - `R` : Reset camera
//!
//! Set `ILETKI_DEMO_MODEL=/path/to/model.{stl,obj,glb,las,iltmesh}` to inspect a 3D mesh or LiDAR
//! point cloud interactively via `iletki-io`.

#![allow(clippy::print_stdout, clippy::print_stderr)]

#[path = "../../../crates/iletki/examples/assembly_fixture/mod.rs"]
mod assembly_fixture;
mod latency;
mod preview;

use iletki::gpu::wgpu;
use iletki::{
    Annotation, AnnotationPlugin, AnnotationStyle, Blackboard, Bounds2, Bounds3, Cad2DRig,
    CadSnapPlugin, Camera, CameraTransition, Chunk3DId, ColorMap, ColorMode, DashPattern,
    DiagnosticView, DirtyFlags, DrawStyle2D, EdlConfig, ElevationAxis, EnvironmentPreset,
    Grid3DConfig, GridStyle, GtaoConfig, HatchPattern, HatchStyle, InfiniteGrid3DLayer, Instance3D,
    InstancedMesh3DLayer, LineCap, LineJoin, MeasureMode, Mesh2D, Mesh3D, Modifiers, OperatorCtx,
    OperatorOutcome, OrbitPivotTarget, OrbitRig, OutlineConfig, PassTargetDesc, PbrEnvironment,
    PbrMaterial, PbrMesh, PbrScene3DLayer, PbrTexture, PendingPick, PendingSlotPreview, PickHit,
    PickId, Plane, PointCloud, PointCloud3DLayer, PointCloudConfig, PointShape, PointSizeMode,
    PointerButton, Projection, Scene2DLayer, Scene3DLayer, ScrollUnit, SectionCapConfig,
    SectionCapPattern, SelectionCandidate, SelectionFilter, SelectionLevel, SelectionMask,
    SelectionPolicy, ShadowConfig, SnapConfig, SnapKind, SnapMask, StandardView, StrokeStyle2D,
    ToneMap, TransformGizmoLayer, Vec2, Vec3, ViewCubeConfig, ViewCubePlugin, ViewportConfig,
    ViewportHost, ViewportInput, ViewportLayer, ViewportMode, ViewportPlugin, VisualStyle,
    imported_mesh_to_mesh3d, insert_imported_point_cloud, load_glb_bytes, load_las_bytes,
    load_obj_bytes, load_stl_bytes, order_to_depth, refine_gpu_pick, select_scene,
};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowAttributes, WindowId};

const PICK_POLL_INTERVAL: Duration = Duration::from_micros(150);
const MAX_MOVING_PREVIEW_AGE: Duration = Duration::from_millis(50);
const TITLE_UPDATE_INTERVAL: Duration = Duration::from_millis(350);

const MARQUEE_SHADER: &str = r#"
@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.48, 0.09, 1.0);
}
"#;

fn marquee_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("marquee border"),
        source: wgpu::ShaderSource::Wgsl(MARQUEE_SHADER.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("marquee border"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn marquee_border(
    pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    rect: [u32; 4],
) {
    let [x, y, w, h] = rect;
    pass.set_pipeline(pipeline);
    for [x, y, w, h] in [
        [x, y, w, 1],
        [x, y + h - 1, w, 1],
        [x, y, 1, h],
        [x + w - 1, y, 1, h],
    ] {
        pass.set_scissor_rect(x, y, w, h);
        pass.draw(0..3, 0..1);
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    loop {
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemoScene {
    Arch3D,
    Cad2D,
    Instanced100k,
    PbrStudio,
    LidarPoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectionPreset {
    All,
    Vertex,
    Edge,
    Face,
    Part,
    Assembly,
}

impl SelectionPreset {
    fn next(self) -> Self {
        match self {
            Self::All => Self::Vertex,
            Self::Vertex => Self::Edge,
            Self::Edge => Self::Face,
            Self::Face => Self::Part,
            Self::Part => Self::Assembly,
            Self::Assembly => Self::All,
        }
    }

    fn mask(self) -> SelectionMask {
        match self {
            Self::All => SelectionMask::ALL,
            Self::Vertex => SelectionMask::VERTEX,
            Self::Edge => SelectionMask::EDGE,
            Self::Face => SelectionMask::FACE,
            Self::Part => SelectionMask::PART,
            Self::Assembly => SelectionMask::ASSEMBLY,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Vertex => "Vertex",
            Self::Edge => "Edge",
            Self::Face => "Face",
            Self::Part => "Part",
            Self::Assembly => "Assembly",
        }
    }
}

fn snap_kind_label(kind: SnapKind) -> &'static str {
    match kind {
        SnapKind::Endpoint => "Endpoint",
        SnapKind::Intersection => "Intersection",
        SnapKind::Midpoint => "Midpoint",
        SnapKind::Center => "Center",
        SnapKind::Perpendicular => "Perp",
        SnapKind::NearestEdge => "Edge",
        SnapKind::FacePlane => "Face",
        SnapKind::Grid => "Grid",
    }
}

fn measure_mode_label(mode: MeasureMode) -> &'static str {
    match mode {
        MeasureMode::Off => "",
        MeasureMode::Linear { start: None } => " | Tool:Linear(pt1)",
        MeasureMode::Linear { start: Some(_) } => " | Tool:Linear(pt2)",
        MeasureMode::Angle { vertex: None, .. } => " | Tool:Angle(vertex)",
        MeasureMode::Angle { first: None, .. } => " | Tool:Angle(ray1)",
        MeasureMode::Angle { .. } => " | Tool:Angle(ray2)",
        MeasureMode::Spot => " | Tool:Spot",
    }
}

fn selection_level_label(level: SelectionLevel) -> &'static str {
    match level {
        SelectionLevel::Vertex => "Vertex",
        SelectionLevel::Edge => "Edge",
        SelectionLevel::Face => "Face",
        SelectionLevel::Part => "Part",
        SelectionLevel::Assembly => "Assembly",
    }
}

struct ChunkMeta {
    pick_object: u32,
    chunk_id: Chunk3DId,
    gizmo_pos: Vec3,
    name: &'static str,
}

#[derive(Clone, PartialEq)]
struct PickView {
    scene: DemoScene,
    camera: Camera,
    size: [u32; 2],
    dpi: f64,
    revision: iletki::gpu::LayerRevision,
}

impl PickView {
    fn same_surface(&self, other: &Self) -> bool {
        self.scene == other.scene
            && self.size == other.size
            && self.dpi.to_bits() == other.dpi.to_bits()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PickKind {
    Click,
    Preview,
    Commit,
}

struct PickRequest {
    rect: [u32; 4],
    view: PickView,
    event: Option<usize>,
    kind: PickKind,
    epoch: u64,
    input_at: Instant,
}

enum PendingSelection {
    Exact(PendingPick),
    ColorFrame(PendingSlotPreview),
}

struct SubmittedPick {
    pick: PendingSelection,
    request: PickRequest,
    submitted_at: Instant,
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pass_desc: PassTargetDesc,

    // Viewports: main + 3 orthographic quad-view companions.
    vp_main: ViewportHost,
    vp_top: ViewportHost,
    vp_front: ViewportHost,
    vp_right: ViewportHost,

    // Camera rigs & smooth transition
    orbit_rig: OrbitRig,
    cad2d_rig: Cad2DRig,
    transition: CameraTransition,
    last_frame_time: Instant,

    // Shared scene layers
    scene_3d: Scene3DLayer,
    chunks_3d: Vec<ChunkMeta>,
    chunk_by_object: HashMap<u32, usize>,
    committed_selection: HashSet<Chunk3DId>,
    visible_selection: HashSet<Chunk3DId>,
    slot_preview_active: bool,
    visible_slot_preview: Vec<(u32, Chunk3DId)>,
    next_slot_preview: Vec<(u32, Chunk3DId)>,
    preview_view: Option<(PickView, Instant)>,
    grid_3d: InfiniteGrid3DLayer,
    gizmo_3d: TransformGizmoLayer,
    viewcube_3d: ViewCubePlugin,
    annotations_3d: AnnotationPlugin,
    snap_plugin: CadSnapPlugin,
    blackboard: Blackboard,
    instanced_3d: InstancedMesh3DLayer,
    pbr_3d: PbrScene3DLayer,
    points_3d: PointCloud3DLayer,
    lidar_origin: Vec3,
    lidar_z_range: (f64, f64),
    lidar_mode_idx: u8,
    lidar_size_idx: u8,
    scene_2d: Scene2DLayer,
    origin_2d: Vec2,

    // Interactive state
    active_scene: DemoScene,
    quad_view: bool,
    clip_enabled: bool,
    modifiers: Modifiers,
    last_cursor: Vec2,
    press_pos: Option<Vec2>,
    marquee_origin: Option<Vec2>,
    marquee_rect: Option<[u32; 4]>,
    marquee_border: wgpu::RenderPipeline,
    snap_elapsed_us: f64,
    selection_preset: SelectionPreset,
    selection_policy: SelectionPolicy,
    through_cycle: (Option<Vec2>, usize),
    last_click_logical: Vec2,
    pick_epoch: u64,
    pending_pick: Option<SubmittedPick>,
    queued_pick: Option<PickRequest>,
    queued_color_frame_preview: Option<PickRequest>,
    preview_pacing: preview::PreviewPacing,
    frames_in_flight: Arc<AtomicUsize>,
    deferred_redraw: bool,
    latency: Option<latency::Trace>,
    #[cfg(feature = "profiling")]
    pick_profile: bool,
    no_mrt_preview: bool,
    bench_fit: Option<(Vec3, f64)>,
    bench_edits: Vec<(Chunk3DId, Vec3)>,
    bench_dual: bool,
    initial_streaming_done: bool,
    last_pick_text: String,
    timing_samples: u8,
    title_updated_at: Instant,
    smoothed_frame_ms: f64,
    smoothed_encode_ms: f64,
}

impl GpuState {
    fn new(window: Arc<Window>, bench: Option<latency::Options>) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| format!("create_surface failed: {e}"))?;

        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..wgpu::RequestAdapterOptions::default()
        }))
        .map_err(|e| format!("request_adapter failed: {e}"))?;

        let info = adapter.get_info();
        println!("iletki-demo GPU: {} ({:?})", info.name, info.backend);

        let features = wgpu::Features::CLIP_DISTANCES
            | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
            | wgpu::Features::DEPTH32FLOAT_STENCIL8;
        #[cfg(feature = "profiling")]
        let pick_profile = std::env::var_os("ILETKI_PICK_PROFILE").is_some();
        let no_mrt_preview = std::env::var_os("ILETKI_NO_MRT_PREVIEW").is_some();
        #[cfg(feature = "profiling")]
        let features = if pick_profile {
            features | wgpu::Features::TIMESTAMP_QUERY
        } else {
            features
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-demo device"),
            required_features: adapter.features() & features,
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface reported no supported formats".to_string())?;
        let present_mode = if let Some(mode) = bench.as_ref().and_then(|options| options.present) {
            if !caps.present_modes.contains(&mode) {
                return Err(format!(
                    "present mode {mode:?} is unsupported by this surface"
                ));
            }
            mode
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };

        let mut surface_config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| "surface reported no default configuration".to_string())?;
        surface_config.format = format;
        surface_config.present_mode = present_mode;
        if let Some(depth) = bench.as_ref().and_then(|options| options.depth) {
            surface_config.desired_maximum_frame_latency = depth;
        }
        if bench.is_some() {
            println!(
                "latency surface: {width}x{height}, {present_mode:?}, requested depth {}",
                surface_config.desired_maximum_frame_latency
            );
        }
        surface.configure(&device, &surface_config);

        let make_vp = |px: [u32; 2]| {
            ViewportHost::new_with_adapter(
                &device,
                &adapter,
                ViewportConfig {
                    color_format: format,
                    msaa_samples: 4,
                    clear_color: [0.09, 0.11, 0.15, 1.0],
                    mode: ViewportMode::OnDemand,
                    initial_px: px,
                    outline: OutlineConfig {
                        color: [1.0, 0.55, 0.05, 1.0],
                        width_px: 4.0,
                    },
                    ..ViewportConfig::default()
                },
            )
        };

        let vp_main = make_vp([width, height]).map_err(|e| e.to_string())?;
        let vp_top =
            make_vp([(width / 2).max(1), (height / 2).max(1)]).map_err(|e| e.to_string())?;
        let vp_front =
            make_vp([(width / 2).max(1), (height / 2).max(1)]).map_err(|e| e.to_string())?;
        let vp_right =
            make_vp([(width / 2).max(1), (height / 2).max(1)]).map_err(|e| e.to_string())?;

        let mut bench_fit = None;
        let mut bench_edits = Vec::new();
        let mut initial_scene = DemoScene::Arch3D;
        let mut loaded_lidar: Option<(PointCloud3DLayer, Vec3, (f64, f64))> = None;
        let interactive_bvh = bench.is_none();
        let (scene_3d, chunks_3d) = match bench.as_ref().map(|b| &b.scene) {
            Some(latency::Scene::Wide) => {
                bench_fit = Some((Vec3::new(64.0, 312.0, 0.8), 626.0));
                let style = bench.as_ref().map_or(latency::Style::Faces, |b| b.style);
                bench_scene(
                    (0..20_000).map(|index| latency::wide_mesh(index, style)),
                    &mut bench_edits,
                    false,
                )
            }
            Some(latency::Scene::Shuffled) => {
                let center = f64::from(100_000_u32.div_ceil(64));
                bench_fit = Some((Vec3::new(63.0, center, 0.8), center * 2.0));
                let style = bench.as_ref().map_or(latency::Style::Faces, |b| b.style);
                let mut order: Vec<u32> = (0..100_000).collect();
                order.sort_unstable_by_key(|index| index.wrapping_mul(0x9e37_79b9));
                bench_scene(
                    order
                        .into_iter()
                        .map(|index| latency::wide_mesh(index, style)),
                    &mut bench_edits,
                    false,
                )
            }
            Some(latency::Scene::Model(path)) => {
                let fixture = assembly_fixture::load(path).map_err(|error| error.to_string())?;
                let center = fixture.bounds.center().ok_or("model bounds are empty")?;
                let radius = fixture.bounds.radius() * 2.6;
                if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
                    return Err("model camera bounds are invalid".into());
                }
                bench_fit = Some((center, radius));
                println!(
                    "latency model: {} chunks, {} triangles",
                    fixture.meshes.len(),
                    fixture.triangles
                );
                bench_scene(fixture.meshes, &mut bench_edits, false)
            }
            _ => {
                if let Some(path_os) = std::env::var_os("ILETKI_DEMO_MODEL") {
                    let path = std::path::Path::new(&path_os);
                    let ext = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_ascii_lowercase);
                    match ext.as_deref() {
                        Some("stl" | "obj" | "glb") => {
                            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                            let imported = match ext.as_deref() {
                                Some("stl") => load_stl_bytes(&bytes),
                                Some("obj") => load_obj_bytes(&bytes),
                                _ => load_glb_bytes(&bytes),
                            }
                            .map_err(|e| e.to_string())?;
                            let mut bounds = Bounds3::EMPTY;
                            let mut meshes = Vec::with_capacity(imported.meshes.len());
                            let mut tri_count = 0usize;
                            for (idx, m) in imported.meshes.iter().enumerate() {
                                let wb = m.world_bounds();
                                if !wb.is_empty() {
                                    bounds.include(wb.min);
                                    bounds.include(wb.max);
                                }
                                let obj_id =
                                    u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
                                let m3d = imported_mesh_to_mesh3d(
                                    m,
                                    [200, 206, 214, 255],
                                    PickId::new(1, obj_id, 0),
                                );
                                tri_count = tri_count.saturating_add(m3d.vertices.len() / 3);
                                meshes.push(m3d);
                            }
                            let center = bounds.center().ok_or("model bounds are empty")?;
                            let radius = bounds.radius().max(0.5) * 2.2;
                            if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
                                return Err("model camera bounds are invalid".into());
                            }
                            bench_fit = Some((center, radius));
                            let t_bvh = Instant::now();
                            let out = bench_scene(meshes, &mut bench_edits, interactive_bvh);
                            println!(
                                "iletki-io model: {} meshes, {} triangles (CPU-BVH built in {:.1} ms)",
                                out.1.len(),
                                tri_count,
                                t_bvh.elapsed().as_secs_f64() * 1e3
                            );
                            out
                        }
                        Some("las") => {
                            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                            let cloud = load_las_bytes(&bytes).map_err(|e| e.to_string())?;
                            let wb = cloud.world_bounds();
                            let z_range = if wb.is_empty() {
                                (cloud.origin.z - 5.0, cloud.origin.z + 5.0)
                            } else {
                                (wb.min.z, wb.max.z.max(wb.min.z + 0.1))
                            };
                            let mut pc_layer = PointCloud3DLayer::new(10);
                            pc_layer.set_config(PointCloudConfig {
                                shape: PointShape::Circle,
                                size: PointSizeMode::Pixels(3.5),
                                lod_point_budget: Some(250_000),
                            });
                            pc_layer.set_edl(EdlConfig::enabled());
                            let _ = insert_imported_point_cloud(&mut pc_layer, &cloud, Some(10));
                            println!(
                                "iletki-io LAS: {} points anchored at ({:.2}, {:.2}, {:.2})",
                                pc_layer.point_count(),
                                cloud.origin.x,
                                cloud.origin.y,
                                cloud.origin.z
                            );
                            loaded_lidar = Some((pc_layer, cloud.origin, z_range));
                            initial_scene = DemoScene::LidarPoints;
                            build_arch_3d(interactive_bvh)
                        }
                        _ => {
                            let fixture =
                                assembly_fixture::load(path).map_err(|error| error.to_string())?;
                            let center = fixture.bounds.center().ok_or("model bounds are empty")?;
                            let radius = fixture.bounds.radius() * 2.2;
                            if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
                                return Err("model camera bounds are invalid".into());
                            }
                            bench_fit = Some((center, radius));
                            let t_bvh = Instant::now();
                            let out =
                                bench_scene(fixture.meshes, &mut bench_edits, interactive_bvh);
                            println!(
                                "demo model: {} chunks, {} triangles (CPU-BVH built in {:.1} ms)",
                                out.1.len(),
                                fixture.triangles,
                                t_bvh.elapsed().as_secs_f64() * 1e3
                            );
                            out
                        }
                    }
                } else {
                    build_arch_3d(interactive_bvh)
                }
            }
        };
        let grid_3d = InfiniteGrid3DLayer::new(2, Grid3DConfig::default());
        let mut gizmo_3d = TransformGizmoLayer::new(3, 1);
        gizmo_3d.origin = Some(Vec3::new(-0.8, 0.4, 3.0));
        let mut viewcube_3d = ViewCubePlugin::new(6, ViewCubeConfig::default());
        viewcube_3d.set_visible(interactive_bvh);
        let mut annotations_3d = AnnotationPlugin::new(7);
        annotations_3d.set_visible(interactive_bvh);
        let grid_z = bench_fit.map_or(0.0, |(c, _)| c.z);
        let mut snap_plugin = CadSnapPlugin::new(
            8,
            SnapConfig {
                mask: SnapMask::ALL,
                tolerance_px: 14.0,
                visible_only: true,
                reference_point: None,
                construction_plane: Plane::from_normal_point(Vec3::Z, Vec3::new(0.0, 0.0, grid_z)),
                grid_spacing: Some(0.5),
            },
        );
        snap_plugin.set_enabled(interactive_bvh);
        if interactive_bvh && bench_fit.is_none() {
            annotations_3d.insert(Annotation::linear_dimension(
                Vec3::new(-4.0, -3.0, 4.45),
                Vec3::new(4.0, -3.0, 4.45),
                Vec3::new(0.0, -0.45, 0.45),
            ));
            annotations_3d.insert(
                Annotation::callout(
                    Vec3::new(1.8, -0.8, 5.65),
                    "HVAC UNIT",
                    Vec2::new(36.0, -26.0),
                )
                .with_style(AnnotationStyle {
                    line_color: [110, 215, 255, 240],
                    border_color: [110, 215, 255, 210],
                    ..AnnotationStyle::default()
                }),
            );
        }

        let instanced_3d = build_instanced_100k();
        let pbr_3d = if bench.is_none() {
            build_pbr_studio()
        } else {
            PbrScene3DLayer::new(9)
        };
        let (points_3d, lidar_origin, lidar_z_range) = if let Some(loaded) = loaded_lidar {
            loaded
        } else if bench.is_none() {
            build_lidar_utm()
        } else {
            (PointCloud3DLayer::new(10), Vec3::ZERO, (0.0, 10.0))
        };

        let origin_2d = Vec2::new(661_858.0, 4_491_159.0);
        let mut scene_2d = Scene2DLayer::new(4);
        if bench.is_none() {
            let mut mesh_2d = build_cad_2d(origin_2d, format.is_srgb());
            mesh_2d.optimize_spatial();
            scene_2d.upload_static_mesh(&device, &queue, &mesh_2d);
        }
        let bench_dual = bench.as_ref().is_some_and(|options| options.dual);
        let clip_enabled = bench
            .as_ref()
            .is_some_and(|options| options.style == latency::Style::Section);
        let latency = bench.map(|options| latency::Trace::new(options, &device, format));

        let chunk_by_object = chunks_3d
            .iter()
            .enumerate()
            .map(|(index, chunk)| (chunk.pick_object, index))
            .collect();
        let committed_selection: HashSet<_> = chunks_3d
            .iter()
            .map(|chunk| chunk.chunk_id)
            .filter(|&id| scene_3d.is_selected(id))
            .collect();
        let visible_selection = committed_selection.clone();
        let marquee_border = marquee_pipeline(&device, format);
        let preview_pacing = preview::PreviewPacing::new(
            window
                .current_monitor()
                .and_then(|monitor| monitor.refresh_rate_millihertz()),
        );
        let mut state = Self {
            window,
            surface,
            surface_config,
            device,
            queue,
            pass_desc: PassTargetDesc {
                format,
                sample_count: 1,
                depth_format: None,
                blend_alpha: false,
            },
            vp_main,
            vp_top,
            vp_front,
            vp_right,
            orbit_rig: OrbitRig::new(Vec3::new(0.0, 0.0, 1.8), Vec3::Z),
            cad2d_rig: Cad2DRig::default(),
            transition: CameraTransition::default(),
            last_frame_time: Instant::now(),
            scene_3d,
            chunks_3d,
            chunk_by_object,
            committed_selection,
            visible_selection,
            slot_preview_active: false,
            visible_slot_preview: Vec::new(),
            next_slot_preview: Vec::new(),
            preview_view: None,
            grid_3d,
            gizmo_3d,
            viewcube_3d,
            annotations_3d,
            snap_plugin,
            blackboard: Blackboard::new(),
            instanced_3d,
            pbr_3d,
            points_3d,
            lidar_origin,
            lidar_z_range,
            lidar_mode_idx: 0,
            lidar_size_idx: 0,
            scene_2d,
            origin_2d,
            active_scene: initial_scene,
            quad_view: false,
            clip_enabled,
            modifiers: Modifiers::default(),
            last_cursor: Vec2::ZERO,
            press_pos: None,
            marquee_origin: None,
            marquee_rect: None,
            marquee_border,
            snap_elapsed_us: 0.0,
            selection_preset: SelectionPreset::All,
            selection_policy: SelectionPolicy::VisibleOnly,
            through_cycle: (None, 0),
            last_click_logical: Vec2::ZERO,
            pick_epoch: 0,
            pending_pick: None,
            queued_pick: None,
            queued_color_frame_preview: None,
            preview_pacing,
            frames_in_flight: Arc::new(AtomicUsize::new(0)),
            deferred_redraw: false,
            latency,
            #[cfg(feature = "profiling")]
            pick_profile,
            no_mrt_preview,
            bench_fit,
            bench_edits,
            bench_dual,
            initial_streaming_done: false,
            last_pick_text: String::from("Click any 3D object to pick"),
            timing_samples: 0,
            title_updated_at: Instant::now(),
            smoothed_frame_ms: 0.0,
            smoothed_encode_ms: 0.0,
        };
        #[cfg(feature = "profiling")]
        if std::env::var_os("ILETKI_DIRECT_PICK").is_some() {
            state.scene_3d.set_profile_batch_picking(false);
        }
        state.reset_cameras();
        if let Some((center, radius)) = state.bench_fit {
            *state.vp_main.camera_mut() = Camera::perspective_3d(
                center + Vec3::new(0.0, -radius, radius * 0.65),
                center,
                Vec3::Z,
                55_f64.to_radians(),
                radius / 1500.0,
            );
            *state.vp_top.camera_mut() = Camera::ortho_3d(
                center + Vec3::Z * radius,
                center,
                Vec3::Y,
                radius,
                radius / 1500.0,
                radius * 3.0,
            );
            state.orbit_rig.pivot = center;
            state.gizmo_3d.origin = None;
            state.apply_clip_planes();
        }
        state.update_title();
        Ok(state)
    }

    fn reset_cameras(&mut self) {
        match self.active_scene {
            DemoScene::Arch3D => {
                if let Some((center, radius)) = self.bench_fit {
                    *self.vp_main.camera_mut() = Camera::perspective_3d(
                        center + Vec3::new(0.0, -radius, radius * 0.65),
                        center,
                        Vec3::Z,
                        55_f64.to_radians(),
                        radius / 1500.0,
                    );
                    *self.vp_top.camera_mut() = Camera::ortho_3d(
                        center + Vec3::Z * radius,
                        center,
                        Vec3::Y,
                        radius,
                        radius / 1500.0,
                        radius * 3.0,
                    );
                    *self.vp_front.camera_mut() = Camera::ortho_3d(
                        center - Vec3::Y * radius,
                        center,
                        Vec3::Z,
                        radius,
                        radius / 1500.0,
                        radius * 3.0,
                    );
                    *self.vp_right.camera_mut() = Camera::ortho_3d(
                        center + Vec3::X * radius,
                        center,
                        Vec3::Z,
                        radius,
                        radius / 1500.0,
                        radius * 3.0,
                    );
                    self.orbit_rig.pivot = center;
                } else {
                    *self.vp_main.camera_mut() = Camera::perspective_3d(
                        Vec3::new(9.5, -10.5, 7.5),
                        Vec3::new(0.0, 0.0, 1.8),
                        Vec3::Z,
                        std::f64::consts::FRAC_PI_4,
                        0.05,
                    );
                    self.orbit_rig.pivot = Vec3::new(0.0, 0.0, 1.8);
                    *self.vp_top.camera_mut() = Camera::ortho_3d(
                        Vec3::new(0.0, 0.0, 20.0),
                        Vec3::new(0.0, 0.0, 1.5),
                        Vec3::Y,
                        14.0,
                        0.1,
                        100.0,
                    );
                    *self.vp_front.camera_mut() = Camera::ortho_3d(
                        Vec3::new(0.0, -20.0, 2.0),
                        Vec3::new(0.0, 0.0, 2.0),
                        Vec3::Z,
                        12.0,
                        0.1,
                        100.0,
                    );
                    *self.vp_right.camera_mut() = Camera::ortho_3d(
                        Vec3::new(20.0, 0.0, 2.0),
                        Vec3::new(0.0, 0.0, 2.0),
                        Vec3::Z,
                        12.0,
                        0.1,
                        100.0,
                    );
                }
            }
            DemoScene::Cad2D => {
                *self.vp_main.camera_mut() =
                    Camera::ortho_2d(self.origin_2d + Vec2::new(250.0, 250.0), 3.0);
                self.quad_view = false;
            }
            DemoScene::Instanced100k => {
                *self.vp_main.camera_mut() = Camera::perspective_3d(
                    Vec3::new(35.0, -45.0, 28.0),
                    Vec3::new(0.0, 0.0, 2.0),
                    Vec3::Z,
                    std::f64::consts::FRAC_PI_3,
                    0.1,
                );
                self.orbit_rig.pivot = Vec3::new(0.0, 0.0, 2.0);
                self.quad_view = false;
            }
            DemoScene::PbrStudio => {
                *self.vp_main.camera_mut() = Camera::perspective_3d(
                    Vec3::new(7.4, -10.2, 5.4),
                    Vec3::new(0.0, 0.0, 1.25),
                    Vec3::Z,
                    42.0_f64.to_radians(),
                    0.05,
                );
                self.orbit_rig.pivot = Vec3::new(0.0, 0.0, 1.25);
                self.quad_view = false;
            }
            DemoScene::LidarPoints => {
                let target = self.lidar_origin + Vec3::new(0.0, 0.0, 2.6);
                *self.vp_main.camera_mut() = Camera::perspective_3d(
                    self.lidar_origin + Vec3::new(22.0, -28.0, 17.0),
                    target,
                    Vec3::Z,
                    45.0_f64.to_radians(),
                    0.1,
                );
                self.orbit_rig.pivot = target;
                self.quad_view = false;
            }
        }
        self.apply_clip_planes();
        self.resize_viewports();
    }

    fn mark_3d_dirty(&mut self) {
        for vp in [
            &mut self.vp_main,
            &mut self.vp_top,
            &mut self.vp_front,
            &mut self.vp_right,
        ] {
            vp.mark_dirty(DirtyFlags::STATIC_SCENE);
        }
    }

    fn apply_clip_planes(&mut self) {
        let clip_origin = if self.active_scene == DemoScene::LidarPoints {
            self.lidar_origin
        } else {
            self.bench_fit
                .map_or(Vec3::new(0.0, -0.35, 0.0), |fit| fit.0)
        };
        let clip = if self.clip_enabled {
            Plane::from_normal_point(Vec3::Y, clip_origin)
        } else {
            None
        };
        for vp in [
            &mut self.vp_main,
            &mut self.vp_top,
            &mut self.vp_front,
            &mut self.vp_right,
        ] {
            if let Some(p) = clip {
                vp.camera_mut().set_clip_planes(&[p]);
            } else {
                vp.camera_mut().clear_clip_planes();
            }
            vp.mark_dirty(DirtyFlags::ALL);
        }
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&self.device, &self.surface_config);
        self.resize_viewports();
    }

    fn resize_viewports(&mut self) {
        let w = self.surface_config.width.max(1);
        let h = self.surface_config.height.max(1);
        let dpi = self.window.scale_factor() as f32;
        if self.bench_dual {
            let left = (w / 2).max(1);
            self.vp_top.resize(&self.device, [left, h], dpi);
            self.vp_main
                .resize(&self.device, [(w - left).max(1), h], dpi);
        } else if self.quad_view && self.active_scene == DemoScene::Arch3D {
            let qw = (w / 2).max(1);
            let qh = (h / 2).max(1);
            self.vp_top.resize(&self.device, [qw, qh], dpi);
            self.vp_main.resize(&self.device, [w - qw, qh], dpi);
            self.vp_front.resize(&self.device, [qw, h - qh], dpi);
            self.vp_right.resize(&self.device, [w - qw, h - qh], dpi);
        } else {
            self.vp_main.resize(&self.device, [w, h], dpi);
        }
    }

    fn update_2d_overlay(&mut self, cursor_logical: Vec2) {
        let logical = self.vp_main.logical_size();
        let visible = self
            .vp_main
            .camera()
            .visible_2d(logical)
            .unwrap_or(Bounds2::EMPTY);
        let zoom = match self.vp_main.camera().projection {
            Projection::Ortho2D { zoom, .. } => zoom,
            _ => 1.0,
        };
        let linear = self.surface_config.format.is_srgb();
        let mut overlay = Mesh2D::default();
        iletki::cad2d::overlay::push_adaptive_grid(
            &mut overlay,
            visible,
            zoom,
            GridStyle::default(),
            linear,
        );
        if let Some(world) = self
            .vp_main
            .camera()
            .screen_to_world_2d(cursor_logical, logical)
        {
            iletki::cad2d::overlay::push_crosshair(
                &mut overlay,
                visible,
                world,
                [255, 255, 255, 190],
                linear,
            );
        }
        self.scene_2d.set_overlay(&overlay);
        self.vp_main.mark_dirty(DirtyFlags::OVERLAY);
    }

    fn pick_view(&self, kind: PickKind) -> PickView {
        let revision = match self.active_scene {
            DemoScene::Arch3D if kind != PickKind::Click => {
                ViewportLayer::<()>::revision(&self.scene_3d).static_only()
            }
            DemoScene::Arch3D => ViewportLayer::<()>::revision(&self.scene_3d),
            // The demo's 2D geometry is immutable. Cursor overlay writes are unrelated to picks.
            DemoScene::Cad2D => iletki::gpu::LayerRevision::default(),
            DemoScene::Instanced100k => ViewportLayer::<()>::revision(&self.instanced_3d),
            DemoScene::PbrStudio => ViewportLayer::<()>::revision(&self.pbr_3d),
            DemoScene::LidarPoints => ViewportLayer::<()>::revision(&self.points_3d),
        };
        PickView {
            scene: self.active_scene,
            camera: self.vp_main.camera().clone(),
            size: self.vp_main.size().active_px,
            dpi: self.window.scale_factor(),
            revision,
        }
    }

    fn active_selection_filter(&self) -> SelectionFilter {
        SelectionFilter {
            mask: self.selection_preset.mask(),
            policy: self.selection_policy,
            tolerance_px: 12.0,
            layer_filter: None,
        }
    }

    fn arch_scene_bounds(&self) -> Bounds3 {
        if let Some((center, radius)) = self.bench_fit {
            let half = Vec3::splat((radius * 0.45).max(1.0));
            Bounds3::from_corners(center - half, center + half)
        } else {
            Bounds3::from_corners(Vec3::new(-4.5, -3.5, 0.0), Vec3::new(4.5, 3.5, 5.7))
        }
    }

    fn route_arch_plugins(&mut self, input: &ViewportInput) -> OperatorOutcome {
        if self.active_scene != DemoScene::Arch3D
            || self.quad_view
            || self.bench_dual
            || self.latency.is_some()
        {
            return OperatorOutcome::ignored();
        }
        let viewport_size = self.vp_main.logical_size();
        let scene_bounds = self.arch_scene_bounds();
        let mut cam = self.vp_main.camera().clone();
        let cam_before = cam.clone();
        let mut combined = OperatorOutcome::ignored();

        {
            let mut ctx = OperatorCtx {
                camera: &mut cam,
                transition: &mut self.transition,
                viewport_size,
                scene_bounds,
                spatial: Some(&mut self.scene_3d),
                blackboard: &mut self.blackboard,
            };

            // 1. ViewCubePlugin (PRIORITY_HUD_WIDGET = 100)
            if ViewportPlugin::<()>::enabled(&self.viewcube_3d) {
                let out = ViewportPlugin::<()>::on_input(&mut self.viewcube_3d, input, &mut ctx);
                let consumed = out.is_consumed();
                combined.merge(out);
                if consumed {
                    self.snap_plugin.clear_hover();
                }
            }

            // 2. CadSnapPlugin (PRIORITY_TOOL = 50)
            if !combined.is_consumed() && ViewportPlugin::<()>::enabled(&self.snap_plugin) {
                let t0 = Instant::now();
                let out = ViewportPlugin::<()>::on_input(&mut self.snap_plugin, input, &mut ctx);
                if matches!(input, ViewportInput::PointerMove { .. }) {
                    self.snap_elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
                }
                combined.merge(out);
            }

            // 3. AnnotationPlugin (PRIORITY_TOOL - 5 = 45)
            if !combined.is_consumed() && ViewportPlugin::<()>::enabled(&self.annotations_3d) {
                let out = ViewportPlugin::<()>::on_input(&mut self.annotations_3d, input, &mut ctx);
                combined.merge(out);
            }
        }

        if cam != cam_before {
            *self.vp_main.camera_mut() = cam;
        }
        if let Some(OrbitPivotTarget(pivot)) = self.blackboard.remove::<OrbitPivotTarget>()
            && pivot.is_finite()
        {
            self.orbit_rig.pivot = pivot;
        }
        if let Some(region) = self.viewcube_3d.take_last_clicked() {
            self.last_frame_time = Instant::now();
            self.last_pick_text = format!("ViewCube -> {}", region.label());
            self.update_title();
        }
        if self.annotations_3d.take_last_placed().is_some() {
            self.last_pick_text = format!(
                "Placed annotation ({} total)",
                self.annotations_3d.layer().len()
            );
            self.update_title();
        }
        if !combined.dirty.is_empty() {
            self.vp_main.mark_dirty(combined.dirty);
            self.update_title();
            self.window.request_redraw();
        }
        combined
    }

    fn update_snap_hover(&mut self, cursor_logical: Vec2) {
        let ev = ViewportInput::PointerMove {
            pos: cursor_logical,
            delta: Vec2::ZERO,
            modifiers: self.modifiers,
        };
        let _ = self.route_arch_plugins(&ev);
    }

    fn apply_analytical_selection(
        &mut self,
        candidate: SelectionCandidate,
        through_tag: Option<(usize, usize)>,
    ) {
        self.preview_view = None;
        self.committed_selection.clear();
        self.snap_plugin
            .set_selection_geometry(Some(candidate.geometry));
        let mut name = "Object";
        let chunk_id = candidate
            .instance_id
            .and_then(|slot| self.scene_3d.chunk_id_at_slot(slot as usize));
        if let Some(chunk_id) = chunk_id {
            self.committed_selection.insert(chunk_id);
            if let Some(meta) = self.chunks_3d.iter().find(|m| m.chunk_id == chunk_id) {
                name = meta.name;
            }
        } else if let Some(meta) = self
            .chunk_by_object
            .get(&candidate.raw_pick_id.object)
            .and_then(|&idx| self.chunks_3d.get(idx))
        {
            self.committed_selection.insert(meta.chunk_id);
            name = meta.name;
        }
        self.gizmo_3d.origin = Some(candidate.world_pos);
        self.sync_highlights(None);
        self.vp_main.mark_dirty(DirtyFlags::GIZMO);
        let p = candidate.world_pos;
        let lvl = selection_level_label(candidate.level);
        if let Some((idx, total)) = through_tag {
            self.last_pick_text = format!(
                "[{}/{total}] {lvl} {name} (obj={} sub={}) @ ({:.2}, {:.2}, {:.2})",
                idx + 1,
                candidate.pick_id.object,
                candidate.pick_id.sub,
                p.x,
                p.y,
                p.z
            );
        } else {
            self.last_pick_text = format!(
                "{lvl}: {name} (obj={} sub={}) @ ({:.2}, {:.2}, {:.2})",
                candidate.pick_id.object, candidate.pick_id.sub, p.x, p.y, p.z
            );
        }
        self.update_title();
        self.window.request_redraw();
    }

    fn handle_through_click(&mut self, logical_pos: Vec2) {
        let logical = self.vp_main.logical_size();
        let cam = self.vp_main.camera().clone();
        let filter = self.active_selection_filter();
        let hits = self.scene_3d.cpu_bvh_mut().map_or_else(Vec::new, |bvh| {
            select_scene(bvh, &cam, logical_pos, logical, filter)
        });
        if hits.is_empty() {
            self.through_cycle = (None, 0);
            self.preview_view = None;
            self.committed_selection.clear();
            self.snap_plugin.set_selection_geometry(None);
            self.sync_highlights(None);
            self.gizmo_3d.origin = None;
            self.vp_main.mark_dirty(DirtyFlags::GIZMO);
            self.last_pick_text = String::from("Through: empty");
            self.update_title();
            self.window.request_redraw();
            return;
        }
        let same_spot = self
            .through_cycle
            .0
            .is_some_and(|prev| (prev - logical_pos).length() <= 6.0);
        let idx = if same_spot {
            (self.through_cycle.1 + 1) % hits.len()
        } else {
            0
        };
        self.through_cycle = (Some(logical_pos), idx);
        if let Some(&sel) = hits.get(idx) {
            self.apply_analytical_selection(sel, Some((idx, hits.len())));
        }
    }

    fn handle_pick(&mut self, logical_pos: Vec2) {
        self.last_click_logical = logical_pos;
        if self.active_scene == DemoScene::Arch3D
            && self.latency.is_none()
            && !self.quad_view
            && !self.bench_dual
            && self.scene_3d.cpu_bvh_enabled()
        {
            if self.snap_plugin.is_enabled()
                && let Some(snapped) = self.snap_plugin.hovered()
            {
                self.snap_plugin.set_reference_point(Some(snapped.position));
            }
            if self.selection_policy == SelectionPolicy::Through {
                self.handle_through_click(logical_pos);
                return;
            }
        }
        let now = Instant::now();
        let dpi = self.window.scale_factor();
        let px = (logical_pos.x * dpi).round().max(0.0) as u32;
        let px = if self.bench_dual {
            let Some(local) = px.checked_sub(self.surface_config.width / 2) else {
                return;
            };
            local
        } else {
            px
        };
        let py = (logical_pos.y * dpi).round().max(0.0) as u32;
        let event = self
            .latency
            .as_mut()
            .and_then(|trace| trace.live("click", now));
        self.request_pick(
            [px.saturating_sub(2), py.saturating_sub(2), 5, 5],
            PickKind::Click,
            event,
        );
    }

    fn pick_status(&mut self, event: Option<usize>, status: &'static str, hits: Option<usize>) {
        if let Some(trace) = &mut self.latency
            && let Some(id) = event
        {
            trace.selection_status(id, status, hits);
        }
    }

    fn marquee_at(&self, origin: Vec2, cursor: Vec2) -> Option<[u32; 4]> {
        if !origin.is_finite() || !cursor.is_finite() || origin == cursor {
            return None;
        }
        let dpi = self.window.scale_factor();
        let [w, h] = self.vp_main.size().active_px;
        let x = (origin.x.min(cursor.x) * dpi)
            .floor()
            .clamp(0.0, f64::from(w)) as u32;
        let y = (origin.y.min(cursor.y) * dpi)
            .floor()
            .clamp(0.0, f64::from(h)) as u32;
        let right = (origin.x.max(cursor.x) * dpi)
            .ceil()
            .clamp(0.0, f64::from(w)) as u32;
        let bottom = (origin.y.max(cursor.y) * dpi)
            .ceil()
            .clamp(0.0, f64::from(h)) as u32;
        (right > x && bottom > y).then_some([
            x,
            y,
            right.saturating_sub(x),
            bottom.saturating_sub(y),
        ])
    }

    fn update_marquee(&mut self, origin: Vec2, kind: PickKind, now: Instant) {
        let rect = self.marquee_at(origin, self.last_cursor);
        let redraw_border =
            kind != PickKind::Preview || self.marquee_rect.is_none() || rect.is_none();
        if kind == PickKind::Preview {
            if rect == self.marquee_rect {
                return;
            }
            self.marquee_rect = rect;
        } else {
            self.marquee_rect = None;
        }
        if let Some(rect) = rect {
            let label = if kind == PickKind::Commit {
                "marquee-release"
            } else {
                "marquee"
            };
            let event = self
                .latency
                .as_mut()
                .and_then(|trace| trace.live(label, now));
            self.request_pick(rect, kind, event);
        } else if kind == PickKind::Preview {
            self.invalidate_picks();
        } else {
            self.cancel_selection();
        }
        if redraw_border {
            self.window.request_redraw();
        }
    }

    fn cancel_selection(&mut self) {
        self.marquee_origin = None;
        self.marquee_rect = None;
        self.invalidate_picks();
        self.window.request_redraw();
    }

    fn invalidate_picks(&mut self) {
        self.preview_pacing = preview::PreviewPacing::new(
            self.window
                .current_monitor()
                .and_then(|monitor| monitor.refresh_rate_millihertz()),
        );
        self.pick_epoch = self.pick_epoch.wrapping_add(1);
        self.vp_main.set_color_frame_selection_rect(None);
        if let Some(queued) = self.queued_pick.take() {
            self.pick_status(queued.event, "cancelled", None);
        }
        if let Some(queued) = self.queued_color_frame_preview.take() {
            self.pick_status(queued.event, "cancelled", None);
            self.vp_main.record_selection_preview_superseded();
        }
        self.clear_preview("cancelled");
    }

    fn clear_preview(&mut self, status: &'static str) {
        if self.preview_view.take().is_some() {
            self.preview_pacing.frame_started();
            if let Some(trace) = &mut self.latency {
                trace.invalidate_selection_frame(status);
            }
            self.sync_highlights(None);
        }
    }

    fn uses_color_frame_preview(&self) -> bool {
        !self.no_mrt_preview
            && self.active_scene == DemoScene::Arch3D
            && !self.quad_view
            && self.vp_main.supports_color_frame_selection(&self.device)
    }

    fn request_pick(&mut self, rect: [u32; 4], kind: PickKind, event: Option<usize>) {
        if self.quad_view {
            self.pick_status(event, "unsupported-view", None);
            return;
        }
        if let (Some(trace), Some(id)) = (&mut self.latency, event) {
            trace.selection_rect(id, rect);
        }
        let now = Instant::now();
        let request = PickRequest {
            rect,
            view: self.pick_view(kind),
            event,
            kind,
            epoch: self.pick_epoch,
            input_at: now,
        };
        if kind == PickKind::Preview {
            self.preview_pacing.input(now);
            if self
                .queued_pick
                .as_ref()
                .is_some_and(|queued| queued.kind == PickKind::Commit)
            {
                self.pick_status(event, "coalesced-before-submit", None);
                return;
            }
            if self.uses_color_frame_preview() {
                if let Some(old) = self.queued_color_frame_preview.replace(request) {
                    self.pick_status(old.event, "coalesced-before-submit", None);
                    self.vp_main.record_selection_preview_superseded();
                }
                self.vp_main.set_color_frame_selection_rect(Some(rect));
                self.window.request_redraw();
                return;
            }
        } else {
            self.vp_main.set_color_frame_selection_rect(None);
            if let Some(old) = self.queued_color_frame_preview.take() {
                self.pick_status(old.event, "coalesced-before-submit", None);
                self.vp_main.record_selection_preview_superseded();
            }
        }
        if let Some(old) = self.queued_pick.replace(request) {
            self.pick_status(old.event, "coalesced-before-submit", None);
        }
        self.submit_queued_pick(now);
    }

    fn submit_queued_pick(&mut self, now: Instant) {
        if self.pending_pick.is_some()
            || self
                .queued_pick_deadline()
                .is_some_and(|deadline| now < deadline)
        {
            return;
        }
        let Some(request) = self.queued_pick.take() else {
            return;
        };
        if request.epoch == self.pick_epoch
            && (request.kind == PickKind::Commit || request.view == self.pick_view(request.kind))
        {
            if request.kind == PickKind::Preview {
                self.preview_pacing.submitted(now);
            }
            self.begin_pick(request);
        } else {
            self.pick_status(request.event, "stale-before-submit", None);
        }
    }

    fn queued_pick_deadline(&self) -> Option<Instant> {
        self.queued_pick
            .as_ref()
            .filter(|request| request.kind == PickKind::Preview)?;
        self.preview_pacing.deadline()
    }

    fn begin_pick(&mut self, mut request: PickRequest) {
        let rect = request.rect;
        if request.kind == PickKind::Preview && self.uses_color_frame_preview() {
            if let Some(old) = self.queued_color_frame_preview.replace(request) {
                self.pick_status(old.event, "coalesced-before-submit", None);
                self.vp_main.record_selection_preview_superseded();
            }
            self.vp_main.set_color_frame_selection_rect(Some(rect));
            self.window.request_redraw();
            return;
        }
        if request.kind != PickKind::Preview {
            self.vp_main.set_color_frame_selection_rect(None);
            if let Some(old) = self.queued_color_frame_preview.take() {
                self.pick_status(old.event, "coalesced-before-submit", None);
                self.vp_main.record_selection_preview_superseded();
            }
        }
        #[cfg(feature = "profiling")]
        if self.pick_profile
            && self
                .latency
                .as_ref()
                .is_some_and(|trace| trace.ticks >= 65 && trace.ticks.is_multiple_of(4))
            && !iletki::gpu::profiling::active()
        {
            iletki::gpu::profiling::begin(&self.device);
        }
        self.pick_status(request.event, "encoding", None);
        let pick = match self.active_scene {
            DemoScene::Arch3D if request.kind != PickKind::Click => self.vp_main.begin_pick_rect(
                &self.device,
                &self.queue,
                &(),
                &mut [&mut self.scene_3d],
                rect,
            ),
            DemoScene::Arch3D => {
                let mut layers: [&mut dyn ViewportLayer<()>; 3] =
                    [&mut self.scene_3d, &mut self.grid_3d, &mut self.gizmo_3d];
                self.vp_main
                    .begin_pick_rect(&self.device, &self.queue, &(), &mut layers, rect)
            }
            DemoScene::Instanced100k => {
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.instanced_3d];
                self.vp_main
                    .begin_pick_rect(&self.device, &self.queue, &(), &mut layers, rect)
            }
            DemoScene::Cad2D => {
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.scene_2d];
                self.vp_main
                    .begin_pick_rect(&self.device, &self.queue, &(), &mut layers, rect)
            }
            DemoScene::PbrStudio => {
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.pbr_3d];
                self.vp_main
                    .begin_pick_rect(&self.device, &self.queue, &(), &mut layers, rect)
            }
            DemoScene::LidarPoints => {
                let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.points_3d];
                self.vp_main
                    .begin_pick_rect(&self.device, &self.queue, &(), &mut layers, rect)
            }
        };
        if let Ok(pick) = pick {
            // Picking can itself finish progressive uploads during preparation.
            request.view = self.pick_view(request.kind);
            self.pick_status(request.event, "submitted", None);
            self.pending_pick = Some(SubmittedPick {
                pick: PendingSelection::Exact(pick),
                request,
                submitted_at: Instant::now(),
            });
        } else {
            self.pick_status(request.event, "error", None);
            if request.kind == PickKind::Commit {
                self.clear_preview("cancelled");
            }
        }
    }

    fn preview_deadline(&self) -> Option<Instant> {
        let (view, input_at) = self.preview_view.as_ref()?;
        (*view != self.pick_view(PickKind::Preview)).then(|| *input_at + MAX_MOVING_PREVIEW_AGE)
    }

    fn clear_stale_preview(&mut self, now: Instant) {
        if self
            .preview_deadline()
            .is_some_and(|deadline| now >= deadline)
        {
            self.clear_preview("stale-before-frame");
            self.window.request_redraw();
        }
    }

    fn poll_pick(&mut self, from_render: bool) {
        let now = Instant::now();
        self.clear_stale_preview(now);
        let Some(pending) = &mut self.pending_pick else {
            return;
        };
        enum ReadyResult {
            Exact(Result<Vec<PickHit>, iletki::ViewportError>),
            Slots(Result<Vec<u32>, iletki::ViewportError>, u64),
        }
        let ready = match &mut pending.pick {
            PendingSelection::Exact(pick) => match pick.try_read() {
                Poll::Ready(res) => ReadyResult::Exact(res),
                Poll::Pending => return,
            },
            PendingSelection::ColorFrame(preview) => {
                let target_gen = preview.snapshot().target_generation;
                match preview.try_read() {
                    Poll::Ready(res) => ReadyResult::Slots(res, target_gen),
                    Poll::Pending => return,
                }
            }
        };
        let Some(SubmittedPick {
            mut request,
            submitted_at,
            ..
        }) = self.pending_pick.take()
        else {
            return;
        };
        let is_color_frame = matches!(ready, ReadyResult::Slots(..));
        let ready_len = match &ready {
            ReadyResult::Exact(Ok(hits)) => Some(hits.len()),
            ReadyResult::Slots(Ok(slots), _) => Some(slots.len()),
            _ => None,
        };
        if let Some(len) = ready_len {
            self.pick_status(request.event, "ready", Some(len));
        }
        let current = self.pick_view(request.kind);
        let preview = request.kind == PickKind::Preview;
        let commit_queued = self
            .queued_pick
            .as_ref()
            .is_some_and(|queued| queued.kind == PickKind::Commit);
        let target_ok = match &ready {
            ReadyResult::Slots(_, target_gen) => *target_gen == self.vp_main.target_generation(),
            ReadyResult::Exact(_) => true,
        };
        let recent_preview = preview
            && target_ok
            && !commit_queued
            && request.view.same_surface(&current)
            && now.saturating_duration_since(request.input_at) < MAX_MOVING_PREVIEW_AGE;
        if request.epoch != self.pick_epoch || self.quad_view {
            self.pick_status(request.event, "cancelled", None);
            if is_color_frame {
                self.vp_main.record_selection_preview_superseded();
            }
            return;
        }
        if preview {
            self.preview_pacing.pick_ready(submitted_at, now);
        }
        if (request.view != current || !target_ok) && !recent_preview {
            if request.kind == PickKind::Commit {
                request.view = current;
                self.begin_pick(request);
                return;
            }
            self.pick_status(request.event, "stale", None);
            if is_color_frame {
                self.vp_main.record_selection_preview_stale();
            }
        } else {
            match ready {
                ReadyResult::Exact(Ok(hits)) => {
                    let event = request.event;
                    if let Some(trace) = &mut self.latency
                        && let Some(id) = event
                    {
                        trace.hit(id, hits.first().map(|hit| hit.id.to_u64()));
                    }
                    self.apply_pick(&hits, request);
                    if let Some(trace) = &mut self.latency
                        && let Some(id) = event
                    {
                        trace.selection_redraw(id);
                    }
                    if preview {
                        self.preview_pacing.request_frame(Instant::now());
                    }
                    if !from_render {
                        self.window.request_redraw();
                    }
                }
                ReadyResult::Slots(Ok(slots), _) => {
                    let event = request.event;
                    self.preview_view = Some((request.view, request.input_at));
                    self.sync_slot_preview(&slots);
                    let count = self.visible_slot_preview.len();
                    self.last_pick_text = format!("{count} selected");
                    self.vp_main.record_selection_preview_displayed();
                    if let (Some(trace), Some(id)) = (&mut self.latency, event) {
                        trace.highlighted(id, count);
                        trace.selection_redraw(id);
                    }
                    self.preview_pacing.request_frame(Instant::now());
                    if !from_render {
                        self.window.request_redraw();
                    }
                }
                ReadyResult::Exact(Err(_)) | ReadyResult::Slots(Err(_), _) => {
                    self.pick_status(request.event, "error", None);
                    if request.kind == PickKind::Commit {
                        self.clear_preview("cancelled");
                    }
                }
            }
        }
        if !from_render
            && self.pending_pick.is_none()
            && (self.queued_color_frame_preview.is_some() || self.deferred_redraw)
        {
            self.deferred_redraw = false;
            self.window.request_redraw();
        }
    }

    fn sync_slot_preview(&mut self, slots: &[u32]) {
        if !self.slot_preview_active {
            let mut changed = !self.visible_selection.is_empty();
            for id in self.visible_selection.drain() {
                self.scene_3d.set_selected(id, false);
            }
            self.visible_slot_preview.clear();
            for &slot in slots {
                if let Some(id) = self.scene_3d.chunk_id_at_slot(slot as usize) {
                    self.scene_3d.set_selected(id, true);
                    self.visible_slot_preview.push((slot, id));
                    changed = true;
                }
            }
            self.slot_preview_active = true;
            if changed {
                self.vp_main.mark_dirty(DirtyFlags::SELECTION);
                if self.bench_dual {
                    self.vp_top.mark_dirty(DirtyFlags::SELECTION);
                }
            }
            return;
        }
        self.next_slot_preview.clear();
        let mut old_iter = self.visible_slot_preview.iter().copied().peekable();
        let mut new_iter = slots.iter().copied().peekable();
        let mut changed = false;
        while let (Some(&(old_slot, old_id)), Some(&new_slot)) = (old_iter.peek(), new_iter.peek())
        {
            match old_slot.cmp(&new_slot) {
                std::cmp::Ordering::Less => {
                    self.scene_3d.set_selected(old_id, false);
                    changed = true;
                    old_iter.next();
                }
                std::cmp::Ordering::Greater => {
                    if let Some(new_id) = self.scene_3d.chunk_id_at_slot(new_slot as usize) {
                        self.scene_3d.set_selected(new_id, true);
                        self.next_slot_preview.push((new_slot, new_id));
                        changed = true;
                    }
                    new_iter.next();
                }
                std::cmp::Ordering::Equal => {
                    if let Some(new_id) = self.scene_3d.chunk_id_at_slot(new_slot as usize) {
                        if new_id != old_id {
                            self.scene_3d.set_selected(old_id, false);
                            self.scene_3d.set_selected(new_id, true);
                            changed = true;
                        }
                        self.next_slot_preview.push((new_slot, new_id));
                    } else {
                        self.scene_3d.set_selected(old_id, false);
                        changed = true;
                    }
                    old_iter.next();
                    new_iter.next();
                }
            }
        }
        for (_, old_id) in old_iter {
            self.scene_3d.set_selected(old_id, false);
            changed = true;
        }
        for new_slot in new_iter {
            if let Some(new_id) = self.scene_3d.chunk_id_at_slot(new_slot as usize) {
                self.scene_3d.set_selected(new_id, true);
                self.next_slot_preview.push((new_slot, new_id));
                changed = true;
            }
        }
        std::mem::swap(&mut self.visible_slot_preview, &mut self.next_slot_preview);
        if changed {
            self.vp_main.mark_dirty(DirtyFlags::SELECTION);
            if self.bench_dual {
                self.vp_top.mark_dirty(DirtyFlags::SELECTION);
            }
        }
    }

    fn sync_highlights(&mut self, preview: Option<HashSet<Chunk3DId>>) {
        if self.slot_preview_active {
            self.visible_selection.clear();
            self.visible_selection
                .extend(self.visible_slot_preview.drain(..).map(|(_, id)| id));
            self.slot_preview_active = false;
        }
        let desired = preview.as_ref().unwrap_or(&self.committed_selection);
        for &id in self.visible_selection.difference(desired) {
            self.scene_3d.set_selected(id, false);
        }
        for &id in desired.difference(&self.visible_selection) {
            self.scene_3d.set_selected(id, true);
        }
        if self.visible_selection != *desired {
            self.visible_selection = preview.unwrap_or_else(|| self.committed_selection.clone());
            self.vp_main.mark_dirty(DirtyFlags::SELECTION);
            if self.bench_dual {
                self.vp_top.mark_dirty(DirtyFlags::SELECTION);
            }
        }
    }

    fn apply_pick(&mut self, hits: &[PickHit], request: PickRequest) {
        if request.kind != PickKind::Click {
            let selected: HashSet<_> = hits
                .iter()
                .filter(|hit| hit.id.layer == 1)
                .filter_map(|hit| self.chunk_by_object.get(&hit.id.object))
                .filter_map(|&index| self.chunks_3d.get(index))
                .map(|chunk| chunk.chunk_id)
                .collect();
            if request.kind == PickKind::Commit {
                self.preview_view = None;
                self.committed_selection = selected;
                self.sync_highlights(None);
            } else {
                self.preview_view = Some((request.view, request.input_at));
                self.sync_highlights(Some(selected));
            }
            if request.kind == PickKind::Commit {
                self.gizmo_3d.origin = None;
                self.vp_main.mark_dirty(DirtyFlags::GIZMO);
            }
            self.last_pick_text = format!("{} selected", self.visible_selection.len());
            if let (Some(trace), Some(event)) = (&mut self.latency, request.event) {
                trace.highlighted(event, self.visible_selection.len());
                if request.kind == PickKind::Commit {
                    trace.release_digest(event, hits);
                }
            }
        } else if let Some(hit) = hits.first() {
            if self.active_scene == DemoScene::Arch3D
                && self.latency.is_none()
                && !self.quad_view
                && !self.bench_dual
                && hit.id.layer == 1
            {
                let logical = self.vp_main.logical_size();
                let cam = self.vp_main.camera().clone();
                let filter = self.active_selection_filter();
                let refined = self.scene_3d.cpu_bvh_mut().and_then(|bvh| {
                    refine_gpu_pick(bvh, &cam, self.last_click_logical, logical, *hit, filter)
                });
                if let Some(refined) = refined {
                    self.apply_analytical_selection(refined, None);
                    return;
                }
            }
            if self.active_scene == DemoScene::Arch3D && hit.id.layer == 1 {
                self.preview_view = None;
                self.committed_selection.clear();
                self.snap_plugin.set_selection_geometry(None);
                if let Some(meta) = self
                    .chunk_by_object
                    .get(&hit.id.object)
                    .and_then(|&index| self.chunks_3d.get(index))
                {
                    self.committed_selection.insert(meta.chunk_id);
                    self.gizmo_3d.origin = Some(meta.gizmo_pos);
                    self.last_pick_text = format!(
                        "Picked {} (obj={} face={})",
                        meta.name, hit.id.object, hit.id.sub
                    );
                }
                self.sync_highlights(None);
                self.vp_main.mark_dirty(DirtyFlags::GIZMO);
            } else {
                self.snap_plugin.set_selection_geometry(None);
                self.last_pick_text = if let Some(wp) = hit.world_pos {
                    format!(
                        "Picked layer={} obj={} at ({:.2}, {:.2}, {:.2})",
                        hit.id.layer, hit.id.object, wp.x, wp.y, wp.z
                    )
                } else {
                    format!(
                        "Picked layer={} obj={} sub={}",
                        hit.id.layer, hit.id.object, hit.id.sub
                    )
                };
            }
        } else {
            if self.active_scene == DemoScene::Arch3D
                && self.latency.is_none()
                && !self.quad_view
                && !self.bench_dual
            {
                let logical = self.vp_main.logical_size();
                let cam = self.vp_main.camera().clone();
                let filter = self.active_selection_filter();
                let first = self.scene_3d.cpu_bvh_mut().and_then(|bvh| {
                    select_scene(bvh, &cam, self.last_click_logical, logical, filter)
                        .into_iter()
                        .next()
                });
                if let Some(sel) = first {
                    self.apply_analytical_selection(sel, None);
                    return;
                }
            }
            if self.active_scene == DemoScene::Arch3D {
                self.preview_view = None;
                self.committed_selection.clear();
                self.snap_plugin.set_selection_geometry(None);
                self.snap_plugin.set_reference_point(None);
                self.sync_highlights(None);
                self.gizmo_3d.origin = None;
                self.vp_main.mark_dirty(DirtyFlags::GIZMO);
            }
            self.last_pick_text = String::from("Empty background");
        }
    }

    fn update_title(&self) {
        let scene_name = match self.active_scene {
            DemoScene::Arch3D => {
                if self.quad_view {
                    "3D Quad-View"
                } else {
                    "3D Arch"
                }
            }
            DemoScene::Cad2D => "2D 500k CAD (UTM)",
            DemoScene::Instanced100k => "3D 100k Instances (1.2M tris)",
            DemoScene::PbrStudio => "3D PBR Studio (GGX + IBL + CSM)",
            DemoScene::LidarPoints => "3D LiDAR Point Cloud (UTM f64)",
        };
        let mode = match self.vp_main.mode() {
            ViewportMode::OnDemand => "OnDemand",
            ViewportMode::Continuous => "Continuous",
        };
        let clip = if self.clip_enabled {
            if self.active_scene == DemoScene::Arch3D {
                let cap = self.scene_3d.section_caps();
                if cap.enabled {
                    match cap.pattern {
                        SectionCapPattern::Solid => " | CLIP+CAP:Solid",
                        SectionCapPattern::Hatch => " | CLIP+CAP:Hatch",
                        SectionCapPattern::CrossHatch => " | CLIP+CAP:Cross",
                    }
                } else {
                    " | CLIP"
                }
            } else {
                " | CLIP"
            }
        } else {
            ""
        };
        let scene_tags = match self.active_scene {
            DemoScene::Arch3D => {
                let gtao = if self.scene_3d.gtao().enabled {
                    " | GTAO"
                } else {
                    ""
                };
                let oit = if self.scene_3d.oit_enabled() {
                    " | OIT"
                } else {
                    ""
                };
                let style_tag = match self.scene_3d.diagnostic_view() {
                    DiagnosticView::None => match self.scene_3d.visual_style() {
                        VisualStyle::ShadedWithEdges => "",
                        VisualStyle::Shaded => " | Style:Shaded",
                        VisualStyle::Technical => " | Style:Technical",
                        VisualStyle::Wireframe => " | Style:Wireframe",
                        VisualStyle::XRay => " | Style:XRay",
                    },
                    DiagnosticView::Normals => " | Diag:Normals",
                    DiagnosticView::Facets => " | Diag:Facets",
                    DiagnosticView::Backfaces => " | Diag:Backfaces",
                    DiagnosticView::Overdraw => " | Diag:Overdraw",
                    DiagnosticView::Chunks => " | Diag:Chunks",
                    DiagnosticView::Depth => " | Diag:Depth",
                };
                let snap_tag = if self.scene_3d.cpu_bvh_enabled() {
                    if !self.snap_plugin.is_enabled() {
                        String::from(" | Snap:OFF")
                    } else if let Some(s) = self.snap_plugin.hovered() {
                        let p = s.position;
                        format!(
                            " | Snap:{} ({:.2},{:.2},{:.2}) {:.1}µs",
                            snap_kind_label(s.kind),
                            p.x,
                            p.y,
                            p.z,
                            self.snap_elapsed_us
                        )
                    } else {
                        String::from(" | Snap:ON")
                    }
                } else {
                    String::new()
                };
                let sel_tag = if self.scene_3d.cpu_bvh_enabled() {
                    let pol = if self.selection_policy == SelectionPolicy::Through {
                        "+Through"
                    } else {
                        ""
                    };
                    format!(" | Sel:{}{pol}", self.selection_preset.label())
                } else {
                    String::new()
                };
                let tool_tag = measure_mode_label(self.annotations_3d.mode());
                let vc_tag = match self.viewcube_3d.hovered() {
                    Some(r) => format!(" | Cube:{}", r.label()),
                    None => String::new(),
                };
                format!("{gtao}{oit}{style_tag}{snap_tag}{sel_tag}{tool_tag}{vc_tag}")
            }
            DemoScene::PbrStudio => {
                let env = self.pbr_3d.environment();
                let ibl = match env.preset {
                    EnvironmentPreset::Studio => "Studio",
                    EnvironmentPreset::OutdoorSky => "OutdoorSky",
                    EnvironmentPreset::Warehouse => "Warehouse",
                    EnvironmentPreset::Custom { .. } => "Custom",
                };
                let tm = match env.tone_map {
                    ToneMap::AgX => "AgX",
                    ToneMap::Aces => "ACES",
                    ToneMap::PbrNeutral => "Neutral",
                    ToneMap::Linear => "Linear",
                };
                let csm = if env.shadows.enabled { "ON" } else { "OFF" };
                format!(" | IBL:{ibl} | ToneMap:{tm} | CSM:{csm}")
            }
            DemoScene::LidarPoints => {
                let edl = if self.points_3d.edl().enabled {
                    "ON"
                } else {
                    "OFF"
                };
                let cm = match self.lidar_mode_idx {
                    0 => "RGB",
                    1 => "Elev:Turbo",
                    2 => "Scalar:Viridis",
                    3 => "Scalar:Plasma",
                    4 => "Scalar:Inferno",
                    _ => "Scalar:Coolwarm",
                };
                let sz = match self.lidar_size_idx {
                    0 => "Circle 3.5px",
                    1 => "Square 4.5px",
                    _ => "World 12cm",
                };
                format!(
                    " | {} pts | EDL:{edl} | Color:{cm} | Splat:{sz}",
                    self.points_3d.point_count()
                )
            }
            DemoScene::Cad2D | DemoScene::Instanced100k => String::new(),
        };
        let hint = match self.active_scene {
            DemoScene::PbrStudio => "[1-5:Scenes E:IBL S:ToneMap D:CSM C:Clip]",
            DemoScene::LidarPoints => "[1-5:Scenes E:EDL S:ColorMap D:Splat C:Clip]",
            _ => "[1-5:Scenes L:Dim P:Angle B:Spot U:Cube N:Snap X:Sel H:Through]",
        };
        let frame_label = if self.timing_samples == 1 {
            "Startup frame"
        } else {
            "Frame"
        };
        self.window.set_title(&format!(
            "iletki-demo | {scene_name} | {mode}{clip}{scene_tags} | CPU {:.2} ms | {frame_label} {:.2} ms | {} | {hint}",
            self.smoothed_encode_ms, self.smoothed_frame_ms, self.last_pick_text
        ));
    }

    fn animate_to_view(&mut self, view: Option<StandardView>) {
        if self.active_scene != DemoScene::Arch3D {
            return;
        }
        let bounds = Bounds3::from_corners(Vec3::new(-4.5, -3.5, 0.0), Vec3::new(4.5, 3.5, 5.7));
        let logical = self.vp_main.logical_size();
        let from = self.vp_main.camera().clone();
        let (mut target_cam, pivot) = match view {
            Some(v) => Camera::standard_view_3d(v, bounds, logical, 1.25, true),
            None => {
                let mut fitted = from.clone();
                let p = fitted
                    .fit_3d(bounds, logical, 1.25)
                    .unwrap_or(Vec3::new(0.0, 0.0, 2.0));
                (fitted, p)
            }
        };
        if self.clip_enabled
            && let Some(clip) = Plane::from_normal_point(Vec3::Y, Vec3::new(0.0, -0.35, 0.0))
        {
            target_cam.set_clip_planes(&[clip]);
        }
        self.orbit_rig.pivot = pivot;
        self.transition.start(from, target_cam, 0.35);
        self.last_frame_time = Instant::now();
    }

    fn dispatch_input(&mut self, event: &ViewportInput) -> bool {
        let outcome = if self.active_scene == DemoScene::Cad2D {
            self.vp_main.on_input(event, &mut self.cad2d_rig)
        } else {
            self.vp_main.on_input(event, &mut self.orbit_rig)
        };
        outcome
            .iter()
            .any(|command| matches!(command, iletki::ViewportCommand::RequestRedraw))
    }

    fn track_live_input(&mut self, kind: &'static str, started: Instant) {
        if let Some(trace) = &mut self.latency
            && let Some(id) = trace.live(kind, started)
        {
            trace.redraw(id);
        }
    }

    fn replay_latency(&mut self, now: Instant) {
        if !self.initial_streaming_done {
            return;
        }
        let Some(trace) = &mut self.latency else {
            return;
        };
        let Some((tick, event)) = trace.tick(now) else {
            return;
        };
        let action = trace.options.action;
        let motion = trace.options.motion;
        let region = trace.options.region;
        let width = trace.options.rect_size;
        let release = if action == latency::Action::Marquee {
            trace.replay_release(now)
        } else {
            None
        };
        let [w, h] = self.vp_main.size().active_px;
        let center = self.vp_main.logical_size() * 0.5;
        let sign = if tick % 2 == 0 { 1.0 } else { -1.0 };
        let modifiers = Modifiers {
            shift: action == latency::Action::Pan,
            ..Modifiers::default()
        };
        match action {
            latency::Action::Click => {
                let x = if tick % 2 == 0 { w / 2 } else { w / 8 };
                self.request_pick(
                    [x.saturating_sub(2), (h / 2).saturating_sub(2), 5, 5],
                    PickKind::Click,
                    Some(event),
                );
                return;
            }
            latency::Action::Marquee => {
                if motion == latency::Motion::Orbit {
                    if tick == 0 {
                        self.dispatch_input(&ViewportInput::PointerDown {
                            pos: center,
                            button: PointerButton::Middle,
                            modifiers,
                        });
                    }
                    self.dispatch_input(&ViewportInput::PointerMove {
                        pos: center,
                        delta: Vec2::new(6.0 * sign, sign),
                        modifiers,
                    });
                }
                if motion == latency::Motion::Combined
                    && let Some((focus, radius)) = self.bench_fit
                {
                    let angle = f64::from(tick % 60) * std::f64::consts::TAU / 60.0;
                    let eye = focus
                        + Vec3::new(radius * angle.sin(), -radius * angle.cos(), radius * 0.65);
                    *self.vp_main.camera_mut() = Camera::perspective_3d(
                        eye,
                        focus,
                        Vec3::Z,
                        55_f64.to_radians(),
                        radius / 1500.0,
                    );
                }
                if matches!(motion, latency::Motion::Edit | latency::Motion::Combined)
                    && tick.is_multiple_of(6)
                {
                    let edited = tick.is_multiple_of(12);
                    let offset = if edited { 0.2 } else { 0.0 };
                    for &(id, origin) in &self.bench_edits {
                        self.scene_3d.set_origin(id, origin + Vec3::X * offset);
                        if motion == latency::Motion::Combined {
                            self.scene_3d.set_visible(id, !edited);
                        }
                    }
                }
                if matches!(motion, latency::Motion::Section | latency::Motion::Combined) {
                    self.rotate_bench_section(tick);
                }
                let (x, y) = match region {
                    latency::Region::Mixed => (if tick % 2 == 0 { w / 2 } else { w / 8 }, h / 2),
                    region => {
                        let x = match region {
                            latency::Region::Filled => w / 2,
                            latency::Region::Boundary => w / 3,
                            _ => 0,
                        };
                        let offset = (tick % 32) as i32 - 16;
                        (
                            x.saturating_add_signed(offset),
                            (h / 2).saturating_add_signed(offset / 2),
                        )
                    }
                };
                let [width, height] = [width.min(w), width.min(h)];
                let rect = [
                    x.saturating_sub(width / 2).min(w - width),
                    y.saturating_sub(height / 2).min(h - height),
                    width,
                    height,
                ];
                if motion != latency::Motion::Static {
                    self.window.request_redraw();
                }
                self.request_pick(rect, PickKind::Preview, Some(event));
                if let Some(release) = release {
                    self.request_pick(rect, PickKind::Commit, Some(release));
                }
                return;
            }
            latency::Action::Live => return,
            latency::Action::Zoom => {
                self.dispatch_input(&ViewportInput::Scroll {
                    pos: center,
                    delta: Vec2::new(0.0, sign),
                    unit: ScrollUnit::Line,
                    modifiers,
                });
            }
            latency::Action::Orbit | latency::Action::Pan | latency::Action::Edit => {
                if tick == 0 {
                    self.dispatch_input(&ViewportInput::PointerDown {
                        pos: center,
                        button: PointerButton::Middle,
                        modifiers,
                    });
                }
                if action == latency::Action::Edit && tick % 6 == 0 {
                    let offset = if tick % 12 == 0 { 0.2 } else { 0.0 };
                    for &(id, origin) in &self.bench_edits {
                        self.scene_3d.set_origin(id, origin + Vec3::X * offset);
                    }
                }
                self.dispatch_input(&ViewportInput::PointerMove {
                    pos: center,
                    delta: Vec2::new(6.0 * sign, sign),
                    modifiers,
                });
            }
        }
        if self.clip_enabled {
            self.rotate_bench_section(tick);
        }
        if let Some(trace) = &mut self.latency {
            trace.redraw(event);
        }
        self.window.request_redraw();
    }

    fn rotate_bench_section(&mut self, tick: u32) {
        if let Some((focus, _)) = self.bench_fit {
            let angle = f64::from(tick % 60) * std::f64::consts::TAU / 60.0;
            if let Some(plane) =
                Plane::from_normal_point(Vec3::new(angle.sin(), angle.cos(), 0.15), focus)
            {
                self.vp_main.camera_mut().set_clip_planes(&[plane]);
                if self.bench_dual {
                    self.vp_top.camera_mut().set_clip_planes(&[plane]);
                }
            }
        }
    }

    fn trace_surface_failure(&mut self, started: Instant, status: &'static str) {
        if let Some(trace) = &mut self.latency {
            trace.frame(latency::Frame {
                id: trace.frame_id(),
                started: trace.ns(started),
                acquired: trace.ns(Instant::now()),
                encoded: 0,
                viewport_encoded: 0,
                submitted: 0,
                presented: 0,
                status,
                streaming: false,
                dynamic_drawn: false,
                preview_view_changed: false,
            });
        }
    }

    fn pending_preview(&self) -> Option<&SubmittedPick> {
        self.pending_pick
            .as_ref()
            .filter(|pending| pending.request.kind == PickKind::Preview)
    }

    fn preview_active(&self) -> bool {
        self.marquee_origin.is_some()
            || self.preview_view.is_some()
            || self.pending_preview().is_some()
            || self.queued_color_frame_preview.is_some()
            || self
                .queued_pick
                .as_ref()
                .is_some_and(|request| request.kind == PickKind::Preview)
    }

    fn render_backlogged(&self, now: Instant) -> bool {
        if self.uses_color_frame_preview() && self.pending_preview().is_some() {
            // While an MRT color-frame selection capture is already executing on the GPU, defer
            // any intermediate redraw so poll_pick observes completion immediately and coalesces
            // the highlight display with the next tick's capture into a single frame.
            return true;
        }
        let in_flight = self.frames_in_flight.load(Ordering::Relaxed);
        if in_flight == 0 || !self.preview_active() {
            return false;
        }
        if in_flight >= 2 {
            return true;
        }
        // Only cap overlap to 1 frame while a pick readback is actively pending so a second heavy
        // scene cannot stall it; allow encoding the next tick while a light highlight frame finishes.
        self.pending_preview().is_some()
            && self
                .preview_pacing
                .gpu_backlogged(now, self.pending_preview().map(|pick| pick.submitted_at))
    }

    fn render(&mut self) -> Result<(), iletki::ViewportError> {
        let frame_start = Instant::now();
        self.poll_pick(true);
        if self.render_backlogged(frame_start) {
            self.deferred_redraw = true;
            return Ok(());
        }
        self.deferred_redraw = false;
        self.preview_pacing.frame_started();
        #[cfg(feature = "profiling")]
        if self.pick_profile
            && self.latency.as_ref().is_some_and(|trace| trace.ticks >= 65)
            && self.vp_main.dirty().contains(DirtyFlags::SELECTION)
            && !iletki::gpu::profiling::active()
        {
            iletki::gpu::profiling::begin(&self.device);
        }
        let frame_gap = frame_start.saturating_duration_since(self.last_frame_time);
        let dt = frame_gap.as_secs_f64().min(0.1);
        self.last_frame_time = frame_start;
        if self.transition.is_active() {
            let changed = self.transition.tick(dt, self.vp_main.camera_mut());
            if changed {
                self.vp_main.mark_dirty(DirtyFlags::CAMERA);
            }
        }
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.surface_config);
                self.trace_surface_failure(frame_start, "reconfigured");
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                self.trace_surface_failure(frame_start, "timeout");
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                self.trace_surface_failure(frame_start, "occluded");
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.trace_surface_failure(frame_start, "validation");
                return Ok(());
            }
        };
        let acquired = Instant::now();
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iletki-demo frame"),
            });

        let w = self.surface_config.width.max(1);
        let h = self.surface_config.height.max(1);

        self.clear_stale_preview(Instant::now());
        let mut color_frame_preview_req =
            if self.uses_color_frame_preview() && self.pending_pick.is_none() {
                self.queued_color_frame_preview
                    .take()
                    .filter(|req| req.epoch == self.pick_epoch)
            } else {
                None
            };
        if let Some(req) = &color_frame_preview_req {
            self.preview_pacing.submitted(frame_start);
            self.pick_status(req.event, "encoding", None);
            self.vp_main.set_color_frame_selection_rect(Some(req.rect));
        } else if !self.preview_active() {
            self.vp_main.set_color_frame_selection_rect(None);
        }
        let mut streaming = false;
        let mut dynamic_drawn = false;
        if (self.quad_view || self.bench_dual) && self.active_scene == DemoScene::Arch3D {
            let qw = (w / 2) as f32;
            let qh = (h / 2) as f32;
            let rw = (w - w / 2) as f32;
            let rh = (h - h / 2) as f32;
            let mut views = [
                (
                    &mut self.vp_top,
                    [0.0, 0.0, qw, if self.bench_dual { h as f32 } else { qh }],
                ),
                (
                    &mut self.vp_main,
                    [qw, 0.0, rw, if self.bench_dual { h as f32 } else { qh }],
                ),
                (&mut self.vp_front, [0.0, qh, qw, rh]),
                (&mut self.vp_right, [qw, qh, rw, rh]),
            ];
            let count = if self.bench_dual { 2 } else { 4 };
            for (idx, (viewport, _)) in views.iter_mut().take(count).enumerate() {
                let stats = if idx == 1 && !self.bench_dual {
                    viewport.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut [
                            &mut self.scene_3d,
                            &mut self.grid_3d,
                            &mut self.gizmo_3d,
                            self.annotations_3d.layer_mut(),
                            self.viewcube_3d.layer_mut(),
                        ],
                        self.pass_desc,
                    )?
                } else {
                    viewport.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut [
                            &mut self.scene_3d,
                            &mut self.grid_3d,
                            &mut self.gizmo_3d,
                            self.annotations_3d.layer_mut(),
                        ],
                        self.pass_desc,
                    )?
                };
                streaming |= stats.streaming_pending;
                dynamic_drawn |= stats.dynamic_drawn;
            }
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-demo quad blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (viewport, [x, y, width, height]) in views.iter().take(count) {
                pass.set_viewport(*x, *y, *width, *height, 0.0, 1.0);
                viewport.paint_into_pass(&mut pass, self.pass_desc);
            }
        } else {
            let stats = match self.active_scene {
                DemoScene::Arch3D => {
                    let mut layers: [&mut dyn ViewportLayer<()>; 6] = [
                        &mut self.scene_3d,
                        &mut self.grid_3d,
                        &mut self.gizmo_3d,
                        self.annotations_3d.layer_mut(),
                        self.snap_plugin.overlay_mut(),
                        self.viewcube_3d.layer_mut(),
                    ];
                    self.vp_main.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut layers,
                        self.pass_desc,
                    )?
                }
                DemoScene::Cad2D => {
                    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.scene_2d];
                    self.vp_main.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut layers,
                        self.pass_desc,
                    )?
                }
                DemoScene::Instanced100k => {
                    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.instanced_3d];
                    self.vp_main.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut layers,
                        self.pass_desc,
                    )?
                }
                DemoScene::PbrStudio => {
                    let mut layers: [&mut dyn ViewportLayer<()>; 2] =
                        [&mut self.pbr_3d, &mut self.grid_3d];
                    self.vp_main.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut layers,
                        self.pass_desc,
                    )?
                }
                DemoScene::LidarPoints => {
                    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut self.points_3d];
                    self.vp_main.prepare_for_pass(
                        &self.device,
                        &self.queue,
                        &mut enc,
                        &(),
                        &mut layers,
                        self.pass_desc,
                    )?
                }
            };
            streaming |= stats.streaming_pending;
            dynamic_drawn |= stats.dynamic_drawn;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iletki-demo blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.vp_main.paint_into_pass(&mut pass, self.pass_desc);
            if let Some(rect) = self.marquee_rect {
                marquee_border(&mut pass, &self.marquee_border, rect);
            }
        }

        let viewport_encoded = self.latency.as_ref().map(|_| Instant::now());
        if let Some(trace) = &self.latency
            && w >= 48
            && h >= 8
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("latency optical marker"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_viewport(0.0, 0.0, 48.0, 8.0, 0.0, 1.0);
            pass.set_pipeline(&trace.marker);
            let id = trace.frame_id();
            pass.draw(0..3, id..id.saturating_add(1));
        }
        let commands = enc.finish();
        let encoded = Instant::now();
        self.queue.submit([commands]);
        if let Some(mut req) = color_frame_preview_req.take() {
            if let Some(preview) = self
                .vp_main
                .take_color_frame_selection_preview(&self.device)
            {
                req.view = self.pick_view(req.kind);
                self.pick_status(req.event, "submitted", None);
                self.pending_pick = Some(SubmittedPick {
                    pick: PendingSelection::ColorFrame(preview),
                    request: req,
                    submitted_at: Instant::now(),
                });
            } else {
                self.pick_status(req.event, "error", None);
            }
        }
        if self.preview_active() {
            self.frames_in_flight.fetch_add(1, Ordering::Relaxed);
            let in_flight = self.frames_in_flight.clone();
            self.queue.on_submitted_work_done(move || {
                in_flight.fetch_sub(1, Ordering::Relaxed);
            });
        }
        let submitted = self.latency.as_ref().map(|_| Instant::now());
        if let Some(trace) = &self.latency {
            trace.track_gpu(&self.queue, trace.frame_id());
        }
        if self.latency.as_ref().is_none_or(|trace| {
            trace.options.notify || trace.options.action == latency::Action::Live
        }) {
            self.window.pre_present_notify();
        }
        self.queue.present(output);
        let presented = Instant::now();
        let preview_view_changed = self.latency.is_some() && self.preview_deadline().is_some();
        if let (Some(trace), Some(viewport_encoded), Some(submitted)) =
            (&mut self.latency, viewport_encoded, submitted)
        {
            trace.frame(latency::Frame {
                id: trace.frame_id(),
                started: trace.ns(frame_start),
                acquired: trace.ns(acquired),
                encoded: trace.ns(encoded),
                viewport_encoded: trace.ns(viewport_encoded),
                submitted: trace.ns(submitted),
                presented: trace.ns(presented),
                status: "present-called",
                streaming,
                dynamic_drawn,
                preview_view_changed,
            });
        }

        #[cfg(feature = "profiling")]
        if self.pick_profile && iletki::gpu::profiling::active() && self.pending_pick.is_none() {
            match iletki::gpu::profiling::finish(&self.device, &self.queue) {
                Ok(capture) => {
                    for (name, elapsed) in capture.cpu {
                        println!("profile,cpu,{name},{}", elapsed.as_nanos());
                    }
                    for (name, elapsed) in capture.gpu {
                        println!("profile,gpu,{name},{}", elapsed.as_nanos());
                    }
                    for (name, count) in capture.counters {
                        println!("profile,count,{name},{count}");
                    }
                }
                Err(error) => eprintln!("pick profile failed: {error}"),
            }
        }

        // Keep the startup frame and any previous burst of on-demand redraws out of the
        // timing shown for a fresh interaction.
        let reset_timing = self.timing_samples < 2 || frame_gap >= TITLE_UPDATE_INTERVAL;
        let smooth = |previous: f64, elapsed: Duration| {
            let ms = elapsed.as_secs_f64() * 1000.0;
            if reset_timing {
                ms
            } else {
                previous * 0.9 + ms * 0.1
            }
        };
        self.smoothed_frame_ms = smooth(
            self.smoothed_frame_ms,
            presented.duration_since(frame_start),
        );
        self.smoothed_encode_ms = smooth(self.smoothed_encode_ms, encoded.duration_since(acquired));
        self.timing_samples = self.timing_samples.saturating_add(1).min(2);
        if reset_timing || self.title_updated_at.elapsed() >= TITLE_UPDATE_INTERVAL {
            self.update_title();
            self.title_updated_at = Instant::now();
        }
        if !streaming && !self.initial_streaming_done {
            self.initial_streaming_done = true;
            if let Some(trace) = &mut self.latency {
                trace.start_replay(presented);
            }
        }
        if streaming
            || self.vp_main.mode() == ViewportMode::Continuous
            || self.transition.is_active()
        {
            self.window.request_redraw();
        }
        Ok(())
    }
}

struct DemoApp {
    state: Option<GpuState>,
    bench: Option<latency::Options>,
}

impl ApplicationHandler for DemoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let [width, height] = self
            .bench
            .as_ref()
            .map_or([1280, 800], latency::Options::dimensions);
        let mut attrs = WindowAttributes::default()
            .with_title("iletki-demo")
            .with_inner_size(PhysicalSize::new(width, height));
        if let Some(bench) = self.bench.as_ref().filter(|bench| bench.full_hd) {
            let monitor = if let Some(name) = &bench.monitor {
                let Some(monitor) = event_loop
                    .available_monitors()
                    .find(|monitor| monitor.name().as_ref() == Some(name))
                else {
                    eprintln!("latency benchmark monitor not found: {name}");
                    event_loop.exit();
                    return;
                };
                Some(monitor)
            } else {
                event_loop.primary_monitor()
            };
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(monitor)));
        }
        let Ok(window) = event_loop.create_window(attrs) else {
            event_loop.exit();
            return;
        };
        match GpuState::new(Arc::new(window), self.bench.take()) {
            Ok(state) => {
                state.window.request_redraw();
                self.state = Some(state);
            }
            Err(err) => {
                eprintln!("iletki-demo init failed: {err}");
                event_loop.exit();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &mut self.state {
            state.poll_pick(false);
            let now = Instant::now();
            state.replay_latency(now);
            state.submit_queued_pick(Instant::now());
            let mut deadline = state
                .pending_pick
                .as_ref()
                .map(|_| Instant::now() + PICK_POLL_INTERVAL)
                .or_else(|| state.queued_pick_deadline());
            if state.deferred_redraw {
                let _ = state.device.poll(wgpu::PollType::Poll);
                if state.render_backlogged(Instant::now()) {
                    let poll = Instant::now() + PICK_POLL_INTERVAL;
                    deadline = Some(deadline.map_or(poll, |existing| existing.min(poll)));
                } else {
                    state.window.request_redraw();
                }
            }
            if let Some(expiry) = state.preview_deadline() {
                deadline = Some(deadline.map_or(expiry, |existing| existing.min(expiry)));
            }
            if let Some(trace) = &state.latency {
                if trace.pending_gpu() {
                    let _ = state.device.poll(wgpu::PollType::Poll);
                }
                if trace.finished(
                    now,
                    state.pending_pick.is_some()
                        || state.queued_pick.is_some()
                        || state.queued_color_frame_preview.is_some(),
                ) {
                    if let Err(error) = trace.write(&state.window, state.vp_main.camera()) {
                        eprintln!("latency trace write failed: {error}");
                    }
                    event_loop.exit();
                    return;
                }
                if let Some(next) = trace.deadline(now) {
                    deadline = Some(deadline.map_or(next, |existing| existing.min(next)));
                }
            }
            event_loop.set_control_flow(deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else {
            return;
        };
        let replay = s
            .latency
            .as_ref()
            .is_some_and(|trace| trace.options.action != latency::Action::Live);
        match event {
            WindowEvent::CloseRequested => {
                if let Some(trace) = &s.latency
                    && let Err(error) = trace.write(&s.window, s.vp_main.camera())
                {
                    eprintln!("latency trace write failed: {error}");
                }
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if [size.width, size.height] != [s.surface_config.width, s.surface_config.height] {
                    s.cancel_selection();
                }
                s.resize(size);
                s.window.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                s.cancel_selection();
                s.resize_viewports();
            }
            WindowEvent::Focused(false) if !replay => {
                s.press_pos = None;
                s.cancel_selection();
                let _ = s.route_arch_plugins(&ViewportInput::FocusLost);
                s.dispatch_input(&ViewportInput::FocusLost);
            }
            WindowEvent::ModifiersChanged(m) if !replay => {
                let st = m.state();
                s.modifiers = Modifiers {
                    shift: st.shift_key(),
                    ctrl: st.control_key(),
                    alt: st.alt_key(),
                    meta: st.super_key(),
                };
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if replay {
                    if event.physical_key == PhysicalKey::Code(KeyCode::Escape) {
                        event_loop.exit();
                    }
                    return;
                }
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape
                            if s.marquee_origin.is_some()
                                || s.preview_view.is_some()
                                || s.queued_pick
                                    .as_ref()
                                    .is_some_and(|request| request.kind == PickKind::Commit)
                                || s.pending_pick.as_ref().is_some_and(|pending| {
                                    pending.request.kind == PickKind::Commit
                                }) =>
                        {
                            s.cancel_selection()
                        }
                        KeyCode::Escape if s.annotations_3d.mode() != MeasureMode::Off => {
                            s.annotations_3d.set_mode(MeasureMode::Off);
                            s.last_pick_text = String::from("Measurement tool cancelled");
                        }
                        KeyCode::Escape
                            if s.snap_plugin.reference_point().is_some()
                                || s.snap_plugin.selection_geometry().is_some() =>
                        {
                            s.snap_plugin.set_reference_point(None);
                            s.snap_plugin.set_selection_geometry(None);
                            s.through_cycle = (None, 0);
                        }
                        KeyCode::Escape => event_loop.exit(),
                        KeyCode::Digit1 => {
                            s.cancel_selection();
                            s.active_scene = DemoScene::Arch3D;
                            s.reset_cameras();
                        }
                        KeyCode::Digit2 => {
                            s.cancel_selection();
                            s.active_scene = DemoScene::Cad2D;
                            s.reset_cameras();
                        }
                        KeyCode::Digit3 => {
                            s.cancel_selection();
                            s.active_scene = DemoScene::Instanced100k;
                            s.reset_cameras();
                        }
                        KeyCode::Digit4 => {
                            s.cancel_selection();
                            s.active_scene = DemoScene::PbrStudio;
                            s.reset_cameras();
                        }
                        KeyCode::Digit5 => {
                            s.cancel_selection();
                            s.active_scene = DemoScene::LidarPoints;
                            s.reset_cameras();
                        }
                        KeyCode::KeyE => match s.active_scene {
                            DemoScene::PbrStudio => {
                                let mut env = s.pbr_3d.environment();
                                env.preset = match env.preset {
                                    EnvironmentPreset::Studio => EnvironmentPreset::OutdoorSky,
                                    EnvironmentPreset::OutdoorSky => EnvironmentPreset::Warehouse,
                                    _ => EnvironmentPreset::Studio,
                                };
                                s.pbr_3d.set_environment(env);
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            DemoScene::LidarPoints => {
                                let cur = s.points_3d.edl();
                                s.points_3d.set_edl(if cur.enabled {
                                    EdlConfig::default()
                                } else {
                                    EdlConfig::enabled()
                                });
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            _ => {}
                        },
                        KeyCode::KeyQ => {
                            if s.active_scene == DemoScene::Arch3D {
                                s.cancel_selection();
                                s.quad_view = !s.quad_view;
                                s.resize_viewports();
                            }
                        }
                        KeyCode::KeyC => {
                            s.clip_enabled = !s.clip_enabled;
                            s.apply_clip_planes();
                            s.update_snap_hover(s.last_cursor);
                        }
                        KeyCode::KeyK => {
                            if s.active_scene == DemoScene::Arch3D {
                                let spacing = s.bench_fit.map_or(0.28_f32, |(_, r)| {
                                    ((r as f32) * 0.008).clamp(0.15, 2.0)
                                });
                                let cur = s.scene_3d.section_caps();
                                let next = if !cur.enabled {
                                    SectionCapConfig::solid([0.85, 0.28, 0.22, 1.0])
                                } else {
                                    match cur.pattern {
                                        SectionCapPattern::Solid => SectionCapConfig::hatch(
                                            [0.92, 0.90, 0.86, 1.0],
                                            [0.16, 0.19, 0.24, 1.0],
                                            spacing,
                                        ),
                                        SectionCapPattern::Hatch => SectionCapConfig::cross_hatch(
                                            [0.92, 0.90, 0.86, 1.0],
                                            [0.16, 0.19, 0.24, 1.0],
                                            spacing,
                                        ),
                                        SectionCapPattern::CrossHatch => {
                                            SectionCapConfig::default()
                                        }
                                    }
                                };
                                s.scene_3d.set_section_caps(next);
                                if next.enabled && !s.clip_enabled {
                                    s.clip_enabled = true;
                                    s.apply_clip_planes();
                                }
                                s.mark_3d_dirty();
                            }
                        }
                        KeyCode::KeyA => {
                            if s.active_scene == DemoScene::Arch3D {
                                let cur = s.scene_3d.gtao();
                                if cur.enabled {
                                    s.scene_3d.set_gtao(GtaoConfig::default());
                                } else {
                                    let radius = s.bench_fit.map_or(0.95_f32, |(_, r)| {
                                        ((r as f32) * 0.025).clamp(0.5, 2.5)
                                    });
                                    let cfg = GtaoConfig::with_radius(radius);
                                    s.scene_3d.set_gtao(cfg);
                                }
                                s.mark_3d_dirty();
                            }
                        }
                        KeyCode::KeyS => match s.active_scene {
                            DemoScene::Arch3D => {
                                s.scene_3d.set_diagnostic_view(DiagnosticView::None);
                                let next = match s.scene_3d.visual_style() {
                                    VisualStyle::ShadedWithEdges => VisualStyle::Shaded,
                                    VisualStyle::Shaded => VisualStyle::Technical,
                                    VisualStyle::Technical => VisualStyle::Wireframe,
                                    VisualStyle::Wireframe => VisualStyle::XRay,
                                    VisualStyle::XRay => VisualStyle::ShadedWithEdges,
                                };
                                s.scene_3d.set_visual_style(next);
                                s.mark_3d_dirty();
                            }
                            DemoScene::PbrStudio => {
                                let mut env = s.pbr_3d.environment();
                                env.tone_map = match env.tone_map {
                                    ToneMap::AgX => ToneMap::Aces,
                                    ToneMap::Aces => ToneMap::PbrNeutral,
                                    ToneMap::PbrNeutral => ToneMap::Linear,
                                    ToneMap::Linear => ToneMap::AgX,
                                };
                                s.pbr_3d.set_environment(env);
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            DemoScene::LidarPoints => {
                                s.lidar_mode_idx = (s.lidar_mode_idx + 1) % 6;
                                let (z_min, z_max) = s.lidar_z_range;
                                let next_mode = match s.lidar_mode_idx {
                                    0 => ColorMode::VertexColor,
                                    1 => ColorMode::Elevation {
                                        map: ColorMap::Turbo,
                                        axis: ElevationAxis::Z,
                                        min: z_min,
                                        max: z_max,
                                    },
                                    2 => ColorMode::Scalar {
                                        map: ColorMap::Viridis,
                                        min: 0.0,
                                        max: 100.0,
                                    },
                                    3 => ColorMode::Scalar {
                                        map: ColorMap::Plasma,
                                        min: 0.0,
                                        max: 100.0,
                                    },
                                    4 => ColorMode::Scalar {
                                        map: ColorMap::Inferno,
                                        min: 0.0,
                                        max: 100.0,
                                    },
                                    _ => ColorMode::Scalar {
                                        map: ColorMap::Coolwarm,
                                        min: 0.0,
                                        max: 100.0,
                                    },
                                };
                                s.points_3d.set_color_mode(next_mode);
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            _ => {}
                        },
                        KeyCode::KeyD => match s.active_scene {
                            DemoScene::Arch3D => {
                                let next = match s.scene_3d.diagnostic_view() {
                                    DiagnosticView::None => DiagnosticView::Normals,
                                    DiagnosticView::Normals => DiagnosticView::Facets,
                                    DiagnosticView::Facets => DiagnosticView::Backfaces,
                                    DiagnosticView::Backfaces => DiagnosticView::Overdraw,
                                    DiagnosticView::Overdraw => DiagnosticView::Chunks,
                                    DiagnosticView::Chunks => DiagnosticView::Depth,
                                    DiagnosticView::Depth => DiagnosticView::None,
                                };
                                s.scene_3d.set_diagnostic_view(next);
                                s.mark_3d_dirty();
                            }
                            DemoScene::PbrStudio => {
                                let mut env = s.pbr_3d.environment();
                                env.shadows.enabled = !env.shadows.enabled;
                                s.pbr_3d.set_environment(env);
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            DemoScene::LidarPoints => {
                                s.lidar_size_idx = (s.lidar_size_idx + 1) % 3;
                                let cfg = match s.lidar_size_idx {
                                    0 => PointCloudConfig {
                                        shape: PointShape::Circle,
                                        size: PointSizeMode::Pixels(3.5),
                                        lod_point_budget: Some(250_000),
                                    },
                                    1 => PointCloudConfig {
                                        shape: PointShape::Square,
                                        size: PointSizeMode::Pixels(4.5),
                                        lod_point_budget: Some(250_000),
                                    },
                                    _ => PointCloudConfig {
                                        shape: PointShape::Circle,
                                        size: PointSizeMode::World {
                                            diameter: 0.12,
                                            min_px: 1.5,
                                            max_px: 18.0,
                                        },
                                        lod_point_budget: Some(250_000),
                                    },
                                };
                                s.points_3d.set_config(cfg);
                                s.vp_main.mark_dirty(DirtyFlags::STATIC_SCENE);
                            }
                            _ => {}
                        },
                        KeyCode::KeyG => {
                            if s.active_scene == DemoScene::Arch3D {
                                let targets: Vec<Chunk3DId> = if !s.committed_selection.is_empty() {
                                    s.committed_selection.iter().copied().collect()
                                } else {
                                    s.chunks_3d
                                        .first()
                                        .map(|meta| meta.chunk_id)
                                        .into_iter()
                                        .collect()
                                };
                                if let Some(&first) = targets.first() {
                                    let next_ghost = !s.scene_3d.is_chunk_ghost(first);
                                    for id in targets {
                                        s.scene_3d.set_chunk_ghost(id, next_ghost);
                                    }
                                    s.mark_3d_dirty();
                                }
                            }
                        }
                        KeyCode::KeyO => {
                            if s.active_scene == DemoScene::Arch3D {
                                let next = !s.scene_3d.oit_enabled();
                                s.scene_3d.set_oit_enabled(next);
                                s.mark_3d_dirty();
                            }
                        }
                        KeyCode::KeyN => {
                            if s.active_scene == DemoScene::Arch3D && s.scene_3d.cpu_bvh_enabled() {
                                let next = !s.snap_plugin.is_enabled();
                                s.snap_plugin.set_enabled(next);
                                if next {
                                    s.update_snap_hover(s.last_cursor);
                                }
                            }
                        }
                        KeyCode::KeyX => {
                            if s.active_scene == DemoScene::Arch3D && s.scene_3d.cpu_bvh_enabled() {
                                s.selection_preset = s.selection_preset.next();
                                s.through_cycle = (None, 0);
                            }
                        }
                        KeyCode::KeyH => {
                            if s.active_scene == DemoScene::Arch3D && s.scene_3d.cpu_bvh_enabled() {
                                s.selection_policy = match s.selection_policy {
                                    SelectionPolicy::VisibleOnly => SelectionPolicy::Through,
                                    SelectionPolicy::Through => SelectionPolicy::VisibleOnly,
                                };
                                s.snap_plugin.config_mut().visible_only =
                                    s.selection_policy == SelectionPolicy::VisibleOnly;
                                s.through_cycle = (None, 0);
                                s.update_snap_hover(s.last_cursor);
                            }
                        }
                        KeyCode::KeyU => {
                            if s.active_scene == DemoScene::Arch3D {
                                let next = !s.viewcube_3d.is_visible();
                                s.viewcube_3d.set_visible(next);
                            }
                        }
                        KeyCode::KeyL => {
                            if s.active_scene == DemoScene::Arch3D && s.scene_3d.cpu_bvh_enabled() {
                                let next = match s.annotations_3d.mode() {
                                    MeasureMode::Linear { .. } => MeasureMode::Off,
                                    _ => {
                                        s.snap_plugin.set_enabled(true);
                                        s.last_pick_text = String::from(
                                            "Linear Dimension: click start point (snapped)",
                                        );
                                        MeasureMode::Linear { start: None }
                                    }
                                };
                                s.annotations_3d.set_mode(next);
                            }
                        }
                        KeyCode::KeyP => {
                            if s.active_scene == DemoScene::Arch3D && s.scene_3d.cpu_bvh_enabled() {
                                let next = match s.annotations_3d.mode() {
                                    MeasureMode::Angle { .. } => MeasureMode::Off,
                                    _ => {
                                        s.snap_plugin.set_enabled(true);
                                        s.last_pick_text =
                                            String::from("Angular Dimension: click corner vertex");
                                        MeasureMode::Angle {
                                            vertex: None,
                                            first: None,
                                        }
                                    }
                                };
                                s.annotations_3d.set_mode(next);
                            }
                        }
                        KeyCode::KeyB => {
                            if s.active_scene == DemoScene::Arch3D
                                && let Some(snapped) = s.snap_plugin.hovered()
                            {
                                s.annotations_3d.insert(Annotation::spot_coordinate(
                                    snapped.position,
                                    Vec2::new(28.0, -24.0),
                                ));
                                let p = snapped.position;
                                s.last_pick_text = format!(
                                    "Placed Spot Coordinate ({:.2}, {:.2}, {:.2})",
                                    p.x, p.y, p.z
                                );
                            }
                        }
                        KeyCode::Backspace | KeyCode::Delete => {
                            if s.active_scene == DemoScene::Arch3D {
                                s.annotations_3d.clear();
                                s.last_pick_text = String::from("Cleared all annotations");
                            }
                        }
                        KeyCode::KeyM => {
                            let next = match s.vp_main.mode() {
                                ViewportMode::OnDemand => ViewportMode::Continuous,
                                ViewportMode::Continuous => ViewportMode::OnDemand,
                            };
                            s.vp_main.set_mode(next);
                        }
                        KeyCode::KeyR => {
                            s.transition.cancel();
                            s.reset_cameras();
                        }
                        KeyCode::KeyF => s.animate_to_view(None),
                        KeyCode::KeyT => s.animate_to_view(Some(StandardView::Top)),
                        KeyCode::KeyV => s.animate_to_view(Some(StandardView::Isometric)),
                        _ => {}
                    }
                    s.update_title();
                    s.window.request_redraw();
                }
            }
            WindowEvent::MouseInput { state, button, .. } if !replay => {
                let mapped = match button {
                    MouseButton::Middle | MouseButton::Right => Some(PointerButton::Middle),
                    MouseButton::Left => Some(PointerButton::Primary),
                    _ => None,
                };
                if let Some(btn) = mapped {
                    let ev = match state {
                        ElementState::Pressed => ViewportInput::PointerDown {
                            pos: s.last_cursor,
                            button: btn,
                            modifiers: s.modifiers,
                        },
                        ElementState::Released => ViewportInput::PointerUp {
                            pos: s.last_cursor,
                            button: btn,
                            modifiers: s.modifiers,
                        },
                    };
                    if btn == PointerButton::Middle && state == ElementState::Pressed {
                        s.transition.cancel();
                    }
                    if btn == PointerButton::Primary {
                        if state == ElementState::Pressed
                            && s.modifiers.shift
                            && s.active_scene == DemoScene::Arch3D
                            && !s.quad_view
                            && !s.bench_dual
                        {
                            s.cancel_selection();
                            s.transition.cancel();
                            s.press_pos = None;
                            s.marquee_origin = Some(s.last_cursor);
                            return;
                        }
                        if state == ElementState::Released
                            && let Some(origin) = s.marquee_origin.take()
                        {
                            s.update_marquee(origin, PickKind::Commit, Instant::now());
                            return;
                        }
                        if s.route_arch_plugins(&ev).is_consumed() {
                            s.press_pos = None;
                            s.window.request_redraw();
                            return;
                        }
                        match state {
                            ElementState::Pressed => s.press_pos = Some(s.last_cursor),
                            ElementState::Released => {
                                if let Some(down) = s.press_pos.take()
                                    && (s.last_cursor - down).length() < 5.0
                                {
                                    s.handle_pick(s.last_cursor);
                                }
                            }
                        }
                    } else {
                        let _ = s.route_arch_plugins(&ev);
                    }
                    s.dispatch_input(&ev);
                    s.window.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } if !replay => {
                let started = Instant::now();
                let dpi = s.window.scale_factor();
                let pos = Vec2::new(position.x / dpi, position.y / dpi);
                let delta = pos - s.last_cursor;
                s.last_cursor = pos;
                if let Some(origin) = s.marquee_origin {
                    s.update_marquee(origin, PickKind::Preview, started);
                    return;
                }
                let ev = ViewportInput::PointerMove {
                    pos,
                    delta,
                    modifiers: s.modifiers,
                };
                if s.dispatch_input(&ev) {
                    s.track_live_input("drag", started);
                }
                if s.active_scene == DemoScene::Cad2D {
                    s.update_2d_overlay(pos);
                } else if s.active_scene == DemoScene::Arch3D && s.press_pos.is_none() {
                    s.update_snap_hover(pos);
                }
                if !s.vp_main.dirty().is_empty() {
                    s.window.request_redraw();
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !replay => {
                let started = Instant::now();
                s.transition.cancel();
                let (d, unit) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        (Vec2::new(f64::from(x), f64::from(y)), ScrollUnit::Line)
                    }
                    MouseScrollDelta::PixelDelta(p) => (Vec2::new(p.x, p.y), ScrollUnit::Pixel),
                };
                let ev = ViewportInput::Scroll {
                    pos: s.last_cursor,
                    delta: d,
                    unit,
                    modifiers: s.modifiers,
                };
                if s.dispatch_input(&ev) {
                    s.track_live_input("zoom", started);
                }
                if s.active_scene == DemoScene::Cad2D {
                    s.update_2d_overlay(s.last_cursor);
                } else if s.active_scene == DemoScene::Arch3D {
                    s.update_snap_hover(s.last_cursor);
                }
                s.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = s.render() {
                    eprintln!("viewport rendering failed: {error}");
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
}

fn bench_scene(
    meshes: impl IntoIterator<Item = Mesh3D>,
    edits: &mut Vec<(Chunk3DId, Vec3)>,
    enable_bvh: bool,
) -> (Scene3DLayer, Vec<ChunkMeta>) {
    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(enable_bvh);
    let mut meta = Vec::new();
    for (index, mesh) in meshes.into_iter().enumerate() {
        let origin = mesh.origin;
        let pick = mesh.pick_ids.first().copied().map(PickId::from_rg32u);
        let id = scene.insert(mesh);
        if index % 100 == 0 {
            edits.push((id, origin));
        }
        if let Some(pick) = pick {
            meta.push(ChunkMeta {
                pick_object: pick.object,
                chunk_id: id,
                gizmo_pos: origin,
                name: "Assembly part",
            });
        }
    }
    (scene, meta)
}

fn build_arch_3d(enable_bvh: bool) -> (Scene3DLayer, Vec<ChunkMeta>) {
    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(enable_bvh);
    let mut meta = Vec::new();
    // Use translucent dark edge lines so the surface colors show through.
    let edge = [12, 16, 24, 110];

    let mut add = |name: &'static str,
                   obj_id: u32,
                   origin: Vec3,
                   min: Vec3,
                   max: Vec3,
                   color: [u8; 4],
                   gizmo_pos: Vec3,
                   selected: bool| {
        let mut m = Mesh3D::at_origin(origin);
        m.push_box_with_edges(min, max, color, edge, PickId::new(1, obj_id, 0), true);
        let chunk_id = scene.insert(m);
        if selected {
            scene.set_selected(chunk_id, true);
        }
        meta.push(ChunkMeta {
            pick_object: obj_id,
            chunk_id,
            gizmo_pos,
            name,
        });
    };

    add(
        "Foundation Slab",
        1,
        Vec3::ZERO,
        Vec3::new(-4.5, -3.5, 0.0),
        Vec3::new(4.5, 3.5, 0.4),
        [150, 160, 175, 255],
        Vec3::new(0.0, 0.0, 0.4),
        false,
    );
    for (i, (cx, cy)) in [(-3.5, -2.5), (3.5, -2.5), (3.5, 2.5), (-3.5, 2.5)]
        .into_iter()
        .enumerate()
    {
        add(
            "Steel Column",
            10 + (i as u32),
            Vec3::new(cx, cy, 0.402),
            Vec3::new(-0.35, -0.35, 0.0),
            Vec3::new(0.35, 0.35, 3.596),
            [70, 130, 210, 255],
            Vec3::new(cx, cy, 2.2),
            false,
        );
    }
    add(
        "Mezzanine Deck",
        20,
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(-4.0, -3.0, 0.0),
        Vec3::new(4.0, 3.0, 0.45),
        [190, 195, 205, 255],
        Vec3::new(0.0, 0.0, 4.45),
        false,
    );
    add(
        "Core Block",
        99,
        Vec3::new(-0.8, 0.4, 0.402),
        Vec3::new(-1.2, -1.0, 0.0),
        Vec3::new(1.2, 1.0, 2.6),
        [65, 195, 130, 255],
        Vec3::new(-0.8, 0.4, 3.0),
        true,
    );
    add(
        "Roof Mechanical Unit",
        30,
        Vec3::new(1.8, -0.8, 4.452),
        Vec3::new(-0.9, -0.8, 0.0),
        Vec3::new(0.9, 0.8, 1.2),
        [215, 95, 80, 255],
        Vec3::new(1.8, -0.8, 5.65),
        false,
    );

    (scene, meta)
}

fn build_instanced_100k() -> InstancedMesh3DLayer {
    let mut proto = Mesh3D::at_origin(Vec3::ZERO);
    proto.push_box(
        Vec3::new(-0.35, -0.35, 0.0),
        Vec3::new(0.35, 0.35, 1.0),
        [255, 255, 255, 255],
        PickId::NONE,
        false,
    );
    let mut instances = Vec::with_capacity(100_000);
    for i in 0..100_000u32 {
        let gx = (i % 316) as f32 - 158.0;
        let gy = (i / 316) as f32 - 158.0;
        let dist = (gx * gx + gy * gy).sqrt();
        let h = 1.2
            + (dist * 0.14).cos().abs() * 5.0
            + ((gx * 0.25).sin() * (gy * 0.25).cos()).abs() * 3.0;
        let r = (70.0 + (h / 9.2) * 170.0).min(255.0) as u8;
        let g = (130.0 + (1.0 - (h / 9.2).min(1.0)) * 90.0).min(255.0) as u8;
        instances.push(Instance3D::new(
            [gx * 1.3, gy * 1.3, 0.0],
            [1.0, 1.0, h],
            [r, g, 220, 255],
            PickId::new(5, i, 0),
        ));
    }
    let mut layer = InstancedMesh3DLayer::new(5, Vec3::ZERO, proto);
    layer.set_instances(instances);
    layer
}

fn build_cad_2d(origin: Vec2, linear: bool) -> Mesh2D {
    let mut mesh = Mesh2D::default();
    let style_grid = DrawStyle2D::new(
        [90, 180, 255, 220],
        linear,
        order_to_depth(10, 100),
        PickId::NONE,
    );
    for i in 0..500_000u32 {
        let bx = f64::from(i % 500) * 2.0;
        let by = f64::from(i / 500) * 1.0;
        let p0 = origin + Vec2::new(bx, by);
        let p1 = if i % 2 == 0 {
            p0 + Vec2::new(1.8, 0.0)
        } else {
            p0 + Vec2::new(0.0, 0.9)
        };
        if i % 25 == 0 {
            mesh.push_wide_line(
                p0,
                p1,
                2.5,
                DrawStyle2D::new(
                    [235, 220, 130, 255],
                    linear,
                    order_to_depth(30, 100),
                    PickId::new(4, i, 0),
                ),
            );
        } else {
            mesh.push_line(p0, p1, style_grid);
        }
    }
    // M7.3 CAD Vector Showcase right at the initial camera center (origin + (250, 250)):
    // holed polygons with ANSI31 / ANSI37 / Brick / Dots parametric hatches, Bézier splines,
    // circular & elliptical arcs, dashed centerlines, and Miter/Bevel/Round joins at UTM 661 km!
    let c = origin + Vec2::new(250.0, 250.0);
    let wall_outer = [
        c + Vec2::new(-110.0, -55.0),
        c + Vec2::new(-25.0, -55.0),
        c + Vec2::new(-25.0, 20.0),
        c + Vec2::new(-110.0, 20.0),
    ];
    let wall_hole = [
        c + Vec2::new(-88.0, -35.0),
        c + Vec2::new(-47.0, -35.0),
        c + Vec2::new(-47.0, 0.0),
        c + Vec2::new(-88.0, 0.0),
    ];
    mesh.push_hatch(
        &wall_outer,
        &[&wall_hole],
        &HatchStyle::new(HatchPattern::Ansi31, 4.5)
            .with_origin(c)
            .with_line_width(1.2)
            .with_background_fill([28, 46, 72, 230]),
        DrawStyle2D::new(
            [135, 205, 255, 240],
            linear,
            order_to_depth(55, 100),
            PickId::new(4, 900_001, 0),
        ),
    );
    mesh.push_polyline_styled(
        &wall_outer,
        true,
        StrokeStyle2D::solid(3.0).with_join(LineJoin::Miter),
        DrawStyle2D::new(
            [235, 245, 255, 255],
            linear,
            order_to_depth(65, 100),
            PickId::new(4, 900_002, 0),
        ),
    );
    mesh.push_polyline_styled(
        &wall_hole,
        true,
        StrokeStyle2D::solid(2.5).with_join(LineJoin::Bevel),
        DrawStyle2D::new(
            [255, 195, 90, 255],
            linear,
            order_to_depth(66, 100),
            PickId::new(4, 900_003, 0),
        ),
    );

    // Brick-hatched masonry room + ANSI37 cross-hatched core + Dots concrete pad.
    let brick_poly = [
        c + Vec2::new(-10.0, -55.0),
        c + Vec2::new(65.0, -55.0),
        c + Vec2::new(65.0, 10.0),
        c + Vec2::new(-10.0, 10.0),
    ];
    mesh.push_hatch(
        &brick_poly,
        &[],
        &HatchStyle::new(HatchPattern::Brick, 9.0)
            .with_origin(c)
            .with_line_width(1.1)
            .with_background_fill([58, 34, 30, 225]),
        DrawStyle2D::new(
            [235, 145, 110, 235],
            linear,
            order_to_depth(56, 100),
            PickId::new(4, 900_004, 0),
        ),
    );
    mesh.push_hatch(
        &[
            c + Vec2::new(75.0, -55.0),
            c + Vec2::new(135.0, -55.0),
            c + Vec2::new(135.0, 10.0),
            c + Vec2::new(75.0, 10.0),
        ],
        &[],
        &HatchStyle::new(HatchPattern::Ansi37, 6.0)
            .with_origin(c)
            .with_line_width(1.0)
            .with_background_fill([26, 56, 46, 225]),
        DrawStyle2D::new(
            [110, 235, 180, 235],
            linear,
            order_to_depth(57, 100),
            PickId::new(4, 900_005, 0),
        ),
    );

    // Smooth analytic-AA Cubic Bézier highway spline + dashed centerline + circular/elliptical arcs.
    mesh.push_cubic_bezier_styled(
        c + Vec2::new(-110.0, 55.0),
        c + Vec2::new(-40.0, 125.0),
        c + Vec2::new(40.0, 15.0),
        c + Vec2::new(130.0, 85.0),
        0.15,
        StrokeStyle2D::solid(4.0)
            .with_cap(LineCap::Round)
            .with_join(LineJoin::Round),
        DrawStyle2D::new(
            [255, 165, 60, 255],
            linear,
            order_to_depth(70, 100),
            PickId::new(4, 900_010, 0),
        ),
    );
    mesh.push_cubic_bezier_styled(
        c + Vec2::new(-110.0, 42.0),
        c + Vec2::new(-40.0, 112.0),
        c + Vec2::new(40.0, 2.0),
        c + Vec2::new(130.0, 72.0),
        0.15,
        StrokeStyle2D::dashed(2.2, DashPattern::DASHED),
        DrawStyle2D::new(
            [115, 240, 255, 255],
            linear,
            order_to_depth(71, 100),
            PickId::new(4, 900_011, 0),
        ),
    );
    mesh.push_circle_styled(
        c + Vec2::new(28.0, -22.0),
        22.0,
        0.1,
        StrokeStyle2D::dashed(2.4, DashPattern::HIDDEN),
        DrawStyle2D::new(
            [255, 235, 110, 255],
            linear,
            order_to_depth(72, 100),
            PickId::new(4, 900_012, 0),
        ),
    );
    mesh.push_elliptical_arc_styled(
        c + Vec2::new(-68.0, 70.0),
        Vec2::new(34.0, 18.0),
        0.35,
        0.0,
        std::f64::consts::PI * 1.4,
        0.1,
        StrokeStyle2D::solid(3.2).with_cap(LineCap::Square),
        DrawStyle2D::new(
            [215, 130, 255, 255],
            linear,
            order_to_depth(73, 100),
            PickId::new(4, 900_013, 0),
        ),
    );
    mesh
}

fn build_pbr_studio() -> PbrScene3DLayer {
    let mut layer = PbrScene3DLayer::new(9);
    layer.set_environment(PbrEnvironment {
        preset: EnvironmentPreset::Studio,
        tone_map: ToneMap::AgX,
        shadows: ShadowConfig::enabled(),
        ..PbrEnvironment::default()
    });

    // Architectural checkerboard studio plinth receiving 3-cascade directional CSM shadows.
    let floor_tex = layer.insert_texture(PbrTexture::checkerboard(
        256,
        12,
        [204, 208, 214, 255],
        [142, 148, 158, 255],
        true,
    ));
    let floor_mat = layer.insert_material(PbrMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        metallic: 0.0,
        roughness: 0.62,
        base_color_tex: Some(floor_tex),
        ..PbrMaterial::default()
    });
    let mut floor = PbrMesh::at_origin(Vec3::ZERO).with_material(floor_mat);
    floor.push_box(
        Vec3::new(-6.5, -5.5, -0.3),
        Vec3::new(6.5, 5.5, 0.0),
        PickId::new(9, 1, 0),
    );
    layer.insert_mesh(floor);

    // 5x5 Metallic-Roughness calibration sphere gallery.
    let mut obj_id = 10u32;
    let row_tints: [[f32; 4]; 5] = [
        [0.95, 0.78, 0.36, 1.0], // gold / brass
        [0.92, 0.45, 0.28, 1.0], // copper / terracotta
        [0.86, 0.88, 0.92, 1.0], // chrome / titanium
        [0.18, 0.56, 0.88, 1.0], // anodized cobalt
        [0.82, 0.16, 0.22, 1.0], // crimson lacquer
    ];
    for (row, &tint) in row_tints.iter().enumerate() {
        let roughness = 0.08 + (row as f32) * 0.21;
        for col in 0..5usize {
            let metallic = (col as f32) / 4.0;
            let mat = layer.insert_material(PbrMaterial {
                base_color: tint,
                metallic,
                roughness,
                ..PbrMaterial::default()
            });
            let cx = (col as f64 - 2.0) * 1.65;
            let cy = (row as f64 - 2.0) * 1.65;
            let mut sphere = PbrMesh::at_origin(Vec3::new(cx, cy, 0.58)).with_material(mat);
            sphere.push_uv_sphere(Vec3::ZERO, 0.56, 20, 32, PickId::new(9, obj_id, 0));
            layer.insert_mesh(sphere);
            obj_id = obj_id.saturating_add(1);
        }
    }

    // Tall brushed-aluminum columns casting crisp CSM shadows across the floor and spheres.
    let col_mat = layer.insert_material(PbrMaterial {
        base_color: [0.84, 0.86, 0.90, 1.0],
        metallic: 0.92,
        roughness: 0.24,
        ..PbrMaterial::default()
    });
    for (i, pos) in [
        Vec3::new(-4.8, -3.6, 0.0),
        Vec3::new(4.8, -3.6, 0.0),
        Vec3::new(0.0, 4.1, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut pillar = PbrMesh::at_origin(pos).with_material(col_mat);
        pillar.push_box(
            Vec3::new(-0.32, -0.32, 0.0),
            Vec3::new(0.32, 0.32, 3.8),
            PickId::new(9, 100 + i as u32, 0),
        );
        layer.insert_mesh(pillar);
    }

    // HDR emissive light strips highlighting AgX shoulder desaturation vs ACES/Linear.
    let warm_emissive = layer.insert_material(PbrMaterial {
        base_color: [0.05, 0.05, 0.05, 1.0],
        metallic: 0.0,
        roughness: 0.3,
        emissive: [4.2, 1.8, 0.35],
        ..PbrMaterial::default()
    });
    let cool_emissive = layer.insert_material(PbrMaterial {
        base_color: [0.05, 0.05, 0.05, 1.0],
        metallic: 0.0,
        roughness: 0.3,
        emissive: [0.45, 2.4, 4.6],
        ..PbrMaterial::default()
    });
    let mut strip_l = PbrMesh::at_origin(Vec3::new(-4.8, 0.0, 0.0)).with_material(warm_emissive);
    strip_l.push_box(
        Vec3::new(-0.14, -2.2, 0.0),
        Vec3::new(0.14, 2.2, 0.32),
        PickId::new(9, 201, 0),
    );
    layer.insert_mesh(strip_l);

    let mut strip_r = PbrMesh::at_origin(Vec3::new(4.8, 0.0, 0.0)).with_material(cool_emissive);
    strip_r.push_box(
        Vec3::new(-0.14, -2.2, 0.0),
        Vec3::new(0.14, 2.2, 0.32),
        PickId::new(9, 202, 0),
    );
    layer.insert_mesh(strip_r);

    layer
}

fn build_lidar_utm() -> (PointCloud3DLayer, Vec3, (f64, f64)) {
    let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let mut cloud = PointCloud::with_capacity(origin, 125_000);
    let mut next_id = 1u32;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;

    let mut push = |local: Vec3, color: [u8; 4], scalar: f32| {
        let wz = origin.z + local.z;
        z_min = z_min.min(wz);
        z_max = z_max.max(wz);
        cloud.push_point_scalar(local, color, scalar, PickId::new(10, next_id, 0));
        next_id = next_id.saturating_add(1);
    };

    // 1) Rolling terraced terrain (280 x 280 = 78,400 LiDAR ground returns).
    for iy in 0..280u32 {
        let fy = (f64::from(iy) / 279.0 - 0.5) * 32.0;
        for ix in 0..280u32 {
            let fx = (f64::from(ix) / 279.0 - 0.5) * 32.0;
            let dist = (fx * fx + fy * fy).sqrt();
            let hill = (fx * 0.22).sin() * (fy * 0.19).cos() * 1.4
                + (dist * 0.28).cos() * 0.65 * (-dist * 0.04).exp();
            let z = if fx.abs() < 6.5 && fy.abs() < 5.5 {
                0.65
            } else {
                hill
            };
            let scalar = ((fx + 16.0) / 32.0 * 65.0 + (z + 2.0) * 6.0).clamp(0.0, 100.0) as f32;
            let col = if fx.abs() < 6.5 && fy.abs() < 5.5 {
                [172, 168, 160, 255] // paved stone plaza
            } else if z > 0.7 {
                [132, 152, 92, 255] // dry ridge grass
            } else if z < -0.5 {
                [74, 112, 128, 255] // valley basin
            } else {
                [92, 146, 86, 255] // hillside meadow
            };
            push(Vec3::new(fx, fy, z), col, scalar);
        }
    }

    // 2) Architectural pavilion scan (walls + pitched roof, ~28,000 returns).
    for ix in 0..100u32 {
        let u = f64::from(ix) / 99.0;
        let x = -5.0 + u * 10.0;
        for iz in 0..40u32 {
            let v = f64::from(iz) / 39.0;
            let z = 0.65 + v * 3.8;
            let sc = (40.0 + v * 50.0) as f32;
            // Front & back facades with window cutouts
            let in_window = (x.abs() < 3.6 && (x.abs() - 1.8).abs() < 0.8) && (z > 1.8 && z < 3.3);
            if !in_window {
                push(Vec3::new(x, -3.5, z), [218, 212, 200, 255], sc);
                push(Vec3::new(x, 3.5, z), [210, 204, 194, 255], sc);
            }
        }
    }
    for iy in 0..70u32 {
        let u = f64::from(iy) / 69.0;
        let y = -3.5 + u * 7.0;
        for iz in 0..40u32 {
            let v = f64::from(iz) / 39.0;
            let z = 0.65 + v * 3.8;
            let sc = (45.0 + v * 45.0) as f32;
            push(Vec3::new(-5.0, y, z), [204, 198, 188, 255], sc);
            push(Vec3::new(5.0, y, z), [204, 198, 188, 255], sc);
        }
    }
    // Pitched terracotta roof
    for ix in 0..110u32 {
        let x = -5.5 + (f64::from(ix) / 109.0) * 11.0;
        for iy in 0..80u32 {
            let y = -4.0 + (f64::from(iy) / 79.0) * 8.0;
            let z = 4.45 + (1.0 - (y.abs() / 4.0).min(1.0)) * 2.1;
            let sc = (68.0 + (z - 4.45) * 14.0).clamp(0.0, 100.0) as f32;
            push(Vec3::new(x, y, z), [186, 94, 68, 255], sc);
        }
    }

    // 3) 4 scanned trees around the plaza (~12,000 canopy + trunk returns).
    for (ti, &(tx, ty, h)) in [
        (-9.5, -7.0, 5.2),
        (9.5, -6.5, 4.6),
        (-9.0, 7.5, 5.8),
        (10.0, 7.2, 4.9),
    ]
    .iter()
    .enumerate()
    {
        for i in 0..2_600u32 {
            let fi = f64::from(i);
            let golden = fi * 2.399_963_229_728_653;
            if i < 400 {
                let z = (fi / 400.0) * (h * 0.55);
                let r = 0.24;
                push(
                    Vec3::new(tx + golden.cos() * r, ty + golden.sin() * r, z),
                    [112, 82, 56, 255],
                    25.0,
                );
            } else {
                let k = (fi - 400.0) / 2_200.0;
                let phi = (1.0 - 2.0 * k).acos();
                let rad = 1.9 + 0.45 * ((fi * 0.13 + ti as f64).sin());
                let lx = rad * phi.sin() * golden.cos();
                let ly = rad * phi.sin() * golden.sin();
                let lz = h * 0.68 + rad * 0.78 * phi.cos();
                let shade = ((lz / (h + 2.0)).clamp(0.3, 1.0) * 185.0) as u8;
                push(
                    Vec3::new(tx + lx, ty + ly, lz),
                    [44, shade.max(70), 48, 255],
                    (75.0 + k * 25.0) as f32,
                );
            }
        }
    }

    let mut layer = PointCloud3DLayer::new(10);
    layer.set_config(PointCloudConfig {
        shape: PointShape::Circle,
        size: PointSizeMode::Pixels(3.5),
        lod_point_budget: Some(250_000),
    });
    layer.set_edl(EdlConfig::enabled());
    let _ = layer.insert(cloud);
    (layer, origin, (z_min, z_max.max(z_min + 0.1)))
}

fn main() {
    println!(
        "iletki-demo controls:\n  Middle/Right drag: Orbit (3D) / Pan (2D), Shift+drag: Pan 3D\n  Scroll: Zoom/Dolly | Left-click: Hybrid GPU+BVH Pick / ViewCube | Shift+Left drag: Marquee select\n  [1] 3D Arch  [2] 2D 500k UTM CAD  [3] 100k 3D Instances  [4] PBR Studio (IBL+CSM+AgX)  [5] LiDAR UTM (EDL+LUT)\n  [E] PBR IBL Preset (4) / LiDAR EDL Toggle (5)\n  [N] CAD Snap  [X] Selection Filter (All/Vertex/Edge/Face/Part/Asm)  [H] VisibleOnly/Through\n  [U] ViewCube  [L] Linear Dimension  [P] Angular Dimension  [B] Spot Coordinate  [Del/Bksp] Clear Annotations\n  [Q] 4-Way Quad-View  [C] Section Clip  [K] Section Caps (Solid/Hatch/Cross)  [A] GTAO\n  [S] VisualStyle (1) / ToneMap (4) / ColorMap (5)  [D] DiagnosticView (1) / CSM Shadows (4) / Splat Style (5)\n  [G] Ghost Selected (WBOIT)  [O] WBOIT Translucency  [M] OnDemand/Continuous  [R] Reset"
    );
    let Ok(event_loop) = EventLoop::new() else {
        eprintln!("failed to create winit event loop");
        return;
    };
    event_loop.set_control_flow(ControlFlow::Wait);
    let bench = match latency::Options::parse() {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}");
            return;
        }
    };
    let mut app = DemoApp { state: None, bench };
    if let Err(err) = event_loop.run_app(&mut app) {
        eprintln!("event loop error: {err}");
    }
}
