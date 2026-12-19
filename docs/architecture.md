# Architecture

iletki is a Cargo workspace of small, strictly layered crates. A crate may depend only on crates
strictly below it, sibling Layer 2 crates never cross-depend on one another, and core/render/kit
layers never pull in a UI or windowing framework. These boundaries are verified automatically on
every CI run by `cargo xtask layers`.

| Layer | Crate | Status | Role |
|---|---|---|---|
| 0 | `iletki-core` | ready | Zero-dependency `f64` math, 2D/3D cameras (split `hi/lo` + camera-relative Reversed-Z), frustums, clip planes, camera rigs (`Cad2DRig`, `OrbitRig`, `FlyRig`), input/command contracts, `DrawPhase`, `OutlineConfig`, `ViewportId`, `UploadBudget`, 64-bit `PickId`, 256 px block-aligned target sizing, opt-in `f64` SAH CPU-BVH (`SceneBvh`), `SpatialQuery` contract, and priority-routed `OperatorStack` + `Blackboard` |
| 1 | `iletki-wgpu` | ready | `ViewportHost` (`OwnedTarget` + `BorrowedPass`, `OnDemand` static-scene cache vs `Continuous`, `DrawPhase` render graph, `PassHook` pipeline stages, JFA selection outlines, 64-bit ID + Reversed-Z picking, headless RGBA readback) and the high-level composable `Viewport` / `ViewportBuilder` / `ViewportPlugin` runtime |
| 1 | `iletki-io` | ready | Zero-dependency, GPU-free CPU loaders for Binary/ASCII STL, OBJ, glTF 2.0 / GLB, and ASPRS LAS 1.0–1.4, plus neutral streaming `MeshSink` / `PointSink` traits for external STEP/IFC/B-Rep tessellators; anchors every import at its `f64` centroid and builds for `wasm32` |
| 2 | `iletki-2d` | ready | High-precision 2D CAD/vector layer kit: split `hi/lo` compact 24-byte lines & fills, analytic SDF anti-aliased strokes with `LineCap`/`LineJoin`/`DashPattern`, adaptive Bézier/arc/ellipse curves, Eberly holed polygon triangulation, parametric CAD hatches, 8×8 spatial tile frustum culling, paged incremental vertex pools (`PagedBuffer`), lazy parallel 64-bit picking, adaptive grids and overlays |
| 2 | `iletki-3d` | ready | 3D scene layer kit: camera-relative Reversed-Z meshes (`Scene3DLayer` implementing `SpatialQuery`) with per-chunk `f64` rigid transforms, palette-indexed colours and configurable lighting, 128-triangle spatial cluster culling + normal cones, static `RenderBundle` caching, multi-threaded preprocessing (`threaded`, on by default in the `iletki` facade), *Shaded with Edges*, GTAO, WBOIT, section caps, GPU two-phase Hi-Z culling, GPU instancing (`InstancedMesh3DLayer`, 100k+ objects in 1 draw call), 6 section clip planes, infinite anti-aliased ground grid and screen-size-invariant transform gizmos |
| 2 | `iletki-kit` | ready | Optional feature-gated first-party plugins (`viewcube`, `snap`, `annotations`): 26-region 3D `ViewCubePlugin`/`ViewCubeLayer`, precision `f64` CAD snapping & hierarchical selection (`CadSnapPlugin`/`CadSnapOverlayLayer`), and crisp SDF 2D/3D text/callouts/dimensioning (`AnnotationPlugin`/`AnnotationLayer`) — zero dependency on `iletki-2d` or `iletki-3d` |
| 2 | `iletki-points` | ready | Optional `f64`-anchored octree point cloud plugin (`PointCloud3DLayer`, `PointCloudPlugin`) for 10M+ LiDAR & scientific datasets: continuous screen-space LOD, portable instanced billboard splats, 1D scientific colormap LUTs (`Viridis`, `Plasma`, `Inferno`, `Turbo`, `Coolwarm`, `Grayscale`, `Custom`), opt-in `PostSceneResolved` Eye-Dome Lighting (EDL), 6 section clip planes, and 64-bit GPU picking |
| 2 | `iletki-pbr` | ready | Optional physically based rendering plugin (`PbrScene3DLayer`, `PbrPlugin`): glTF 2.0 Metallic-Roughness GGX BRDF, normal/emissive/MR textures, procedural HDR IBL (`Studio`, `OutdoorSky`, `Warehouse`, `Custom`), opt-in 3-cascade camera-relative Directional CSM (`PreScene` pass hook), AgX / ACES / Khronos PBR Neutral / Linear tone mapping, 6 section clip planes, and 64-bit GPU picking |
| 3 | `iletki-egui` | ready | Optional thin `egui` / `eframe` adapter (`ViewportPaintCallback`, input & command translation) |
| 3 | `iletki-slint` | ready | Optional Slint adapter using an application-supplied image importer, with viewport sizing and picking in logical coordinates |
| 3 | `iletki-gpui` | ready | GPUI adapter with one asynchronous BGRA readback at a time, logical sizing and 64-bit picking |
| 3 | `iletki` | ready | Top-level facade re-exporting workspace crates behind granular features (`wgpu`, `cad2d`, `cad3d`, `kit-viewcube`, `kit-snap`, `kit-annotations`, `kit`, `points`, `pbr`, `io`, `full`) plus 3-line `io_bridge` helpers and headless visual/benchmark showcase (`examples/showcase.rs`) |
| app | `iletki-demo` | ready | Standalone interactive desktop test app (`winit` + `wgpu`, unpublished) exercising 3D Arch, 4-Way Quad-View, 2D 500k UTM CAD, 100k 3D Instancing, 3D PBR Studio (GGX + IBL + 3-Cascade CSM + AgX), UTM LiDAR Point Cloud (EDL + Colormap LUTs), `iletki-io` STL/OBJ/GLB/LAS import, Section Clips, ViewCube, CAD Snapping, SDF Dimensioning and 64-bit GPU Picking |

## Principles

- **Micro-core + zero-overhead plugin architecture.** Applications needing a minimal viewport opt
  into only the features they use (`cad3d`, `cad2d`, `kit-viewcube`, `kit-snap`, `kit-annotations`,
  `points`, `pbr`, `io`); unused features compile to zero bytes, and disabled plugins incur zero
  VRAM and zero GPU/CPU work. Plugins communicate exclusively through `SpatialQuery` and the typed
  `Blackboard`, never through concrete scene layer types.
- **Shared world, many viewports.** One scene/world holds GPU geometry; N `ViewportHost` instances
  render it from independent cameras (quad views, 2D + 3D side-by-side) with zero duplicated mesh
  memory. Applications wanting 10-line drop-in composition can build a `Viewport` with
  `Viewport::builder(cfg).with_rig(...).with_spatial_scene(...).with_plugin(...)`.
- **Two execution modes.** `OnDemand` caches the static scene in an offscreen MSAA texture so
  pointer movement redraws only lightweight overlays; `Continuous` streams directly at full frame
  rate for games and animation.
- **Large-world precision.** World coordinates stay `f64`. 2D shaders subtract split `hi/lo` `f32`
  pairs; 3D shaders render camera-relative with Reversed-Z (`Depth32Float`, `GreaterEqual`,
  infinite far plane).
- **Defensive input handling.** The core clamps target sizes and filters non-finite camera inputs.
  GPU readback checks device buffer limits. The libraries forbid `unsafe` and deny panicking
  primitives.

The application owns the device, event loop and presentation. `OwnedTarget` exposes resolved
offscreen color and its UV bounds. `BorrowedPass` prepares the same offscreen rendering, then
composites color into the application's pass using its viewport and scissor. The application's depth
attachment affects pipeline compatibility. Viewport scene depth is stored in the offscreen target.

For antialiased live 3D sections, construct the host with `ViewportHost::new_with_adapter`
and use 4× MSAA. Request `wgpu::Features::CLIP_DISTANCES` at device creation when the adapter
advertises it. Built-in 3D layers then cut primitives during rasterization. The alternative
evaluates clipping at each sample and can cost substantially more on dense scenes. OpenGL,
adapters without the capability and the device-only constructor use pixel-rate clipping.
An egui host can pass the adapter and device from its `egui_wgpu::RenderState`.

`OnDemand` refreshes its cached passes when shared layers report new revisions or their membership
changes. Hosts can schedule another frame while `FrameStats::streaming_pending` is set. Native
hosts using `begin_pick_rect` keep checking `PendingPick::try_read` while the request is pending.
WebGPU drives its mapping callbacks automatically.
