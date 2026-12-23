# Changelog

## Unreleased

### Breaking changes

- `iletki_points::PointShape` is now `#[non_exhaustive]` and gains a `Disc` variant. A `match`
  on `PointShape` outside `iletki-points` needs a wildcard arm. Later shapes will not break the
  API again.

### Point clouds

- Add `PointShape::Disc`: an opaque splat that tests every MSAA sample against the exact circle.
  Discs need no blending, so dense clouds render the same in any draw order, and 10M-point clouds
  splat 12-25% faster than `Circle`. Without MSAA the rim is aliased, and OpenGL ES / WebGL2
  (no sample mask) cut it at pixel centers. `Circle` stays the default and renders unchanged.
- Fix point clouds on OpenGL ES and WebGL2: the splat shaders used `noperspective`
  interpolation, which GLSL ES lacks, so they failed to compile there since 0.2.0. A unit test
  now translates every point shader to GLSL ES 3.00 and 3.10.

### Rendering

- `DepthPrepass::Auto`, the default, now uses the depth prepass where it pays off: on Vulkan, in
  `Scene3DLayer` scenes of up to 1024 chunks whose submission order shades many layers that
  nearer chunks then cover. The prepass draws storage-buffer scenes of up to 4096 chunks near to
  far, also with `DepthPrepass::On`. The image does not change. 64 stacked plates submitted far to
  near draw in 0.7 instead of 9.3 ms on an RTX 4050 and in 1.6 instead of 6.3 ms on a Radeon 680M
  (1080p, 4x MSAA); scenes that keep the single pass draw as fast as before. Layers can take part
  through `PrepareCtx::depth_prepass_auto`.
- `PbrScene3DLayer` renders the same image with and without GPU culling where surfaces share a
  depth. Culling changed the order of the draws, so which of two coinciding surfaces showed could
  change from frame to frame (issue #5). Draws now keep one order. In a 5.3M-triangle hospital
  model at 1080p with 4x MSAA, close views draw up to 27% faster and distant views up to 0.7 ms slower,
  because the fixed order no longer draws near clusters first.
- Shorten the first `Scene3DLayer` frame on DX12 where wgpu compiles shaders with FXC (no
  `dxcompiler.dll` beside the application and no `static-dxc`). Three GPU culling shaders took
  most of that time, because their workgroup memory was zeroed although it is always written
  first. Scenes below the GPU culling minimum no longer compile the culling shaders at all.
- Fix 1 px `Scene3DLayer` edges that showed through surfaces in front of them with MSAA on some
  GPUs (seen on a Radeon 680M with RADV). A segment seen almost end-on, shorter than a pixel, now
  takes the depth of its nearer end, where the GPU could extrapolate its depth past that end. This
  also draws such edges in dense, distant views where they were partly missing. It applies where
  edges can be read from storage buffers, in views without clip planes; without MSAA nothing
  changes.
- Cull parts of large `Scene3DLayer` chunks on the GPU: those with more than 65,536 vertices after
  merging, where the device supports GPU culling and they hold 2 million vertices or more
  together. They were drawn whole. Chunks keep their submission order at equal depth. With a
  camera at the model, a 5M-triangle box grid draws in 3.6 instead of 7.0 ms on an RTX 4050 and in
  22.9 instead of 45.2 ms on a Radeon 680M (4x MSAA); a 5.3M-triangle building takes 1.3 instead of
  3.2 ms and 5.6 instead of 7.2 ms. Such a chunk of up to 524,288 vertices keeps the corner order
  of its triangles, which can change the last bit of a colour on some GPUs.
- `ViewportLayer` gains `phase2_tie_query`, `paint_phase2_ties` and `encode_phase2_order`, with
  defaults that do nothing.
- Draw packed `Scene3DLayer` chunks with the exact opacity given to `set_chunk_opacity`. It was
  rounded to steps of 1/30, so 0.45 showed as 0.467, while chunks drawn on their own were exact.
- Fix the colour-frame selection preview behind section planes on Metal (seen on the virtual GPU of
  macOS guests, with MSAA and without `CLIP_DISTANCES`): it could include geometry that a
  section plane had cut away. Cut samples now leave through the sample mask, not `discard`.
- Draw every face on the virtual GPU of macOS guests ("Apple Paravirtual device"). It draws nothing
  for a `base_vertex` of 65,536 or more, so geometry pages stay below that there.
- Index `Scene3DLayer` chunks above 524,288 vertices, which were drawn unindexed. Only vertex
  records that are identical bit for bit are merged, so the image, depth, selection preview and
  picks do not change. The vertices are compacted in place and indexed on worker threads with
  `threaded`, so peak memory drops instead of rising. A 5M-triangle box grid without MSAA draws in
  3.7 instead of 4.8 ms on an RTX 4050 and 14.9 instead of 16.7 ms on a Radeon 680M, with 115 MB
  less peak and GPU memory; the first frame stays within 25 ms of before. Smaller chunks are
  indexed as before. Like the depth prepass, this is verified at runtime on Vulkan (NVIDIA,
  RADV, lavapipe), Mesa OpenGL, DX12 (WARP) and Metal (see `docs/testing.md`).
- Keep the upload order of `InstancedMesh3DLayer` instances under GPU culling. Coinciding surfaces
  of batches with 4096 or more instances could show another instance on every frame, and they
  changed with the side the camera looked from. The last uploaded instance now always shows, as in
  smaller batches. Batches with translucent instances no longer use occlusion culling, which could
  leave out instances behind translucent ones.
- Add `ViewportHost::set_depth_prepass` with `DepthPrepass::{Auto, On, Off}`. `On` draws opaque
  depth in a prepass, then shades each sample once with depth `Equal`; the image, depth, selection
  preview and picks are the same as the single pass, depth ties included. It covers
  `Scene3DLayer` faces, clip planes and section caps included, without custom materials, styles
  or X-ray; other frames, and `Auto` (the default), keep the single pass. The prepass helps where shading
  dominates (a 1M-triangle mesh at 4x MSAA: 19.1 to 12.3 ms on a Radeon 680M) and costs time
  where vertex work dominates (3.6 to 4.5 ms on an RTX 4050), so it stays opt-in.
- `ViewportLayer` gains `depth_prepass_ready`, `paint_depth_prepass` and
  `paint_depth_prepass_phase2`, with defaults that keep existing layers on the single pass.
- Draw the depth prepass of `Scene3DLayer` faces with depth-only shaders that read positions and
  object slots only. Positions use the same arithmetic as the shaded pass, so the image, depth,
  selection preview and picks do not change. The prepass of a 10M-triangle box grid without MSAA
  takes 2.1 instead of 3.8 ms on an RTX 4050 (frame 21% faster); with 4x MSAA and on a Radeon
  680M the time is unchanged.
- A large `Scene3DLayer` chunk whose vertices all carry the same pick id (object and sub id)
  keeps that id in its object uniforms instead of an 8-byte-per-vertex pick stream, and picks
  from positions only. Picks do not change; a 10M-triangle glTF box grid uses 153 MB less GPU
  memory. Chunks with several ids keep their stream.
- A large `Scene3DLayer` chunk whose vertices all have the same colour keeps one 4-byte colour
  instead of a colour per vertex, and its opaque faces draw with pipelines that read that colour
  for every vertex; the image, depth, selection preview and picks do not change. A 5M-triangle
  glTF box grid without MSAA draws in 10.6 instead of 13.9 ms on a Radeon 680M and uses 38 MB less
  GPU memory (76 MB at 10M triangles); on an RTX 4050 the gain is within noise without the depth
  prepass. Materials, translucency, visual styles, section caps and selection outlines draw such
  chunks from a per-vertex stream rebuilt bit for bit on the GPU while they are in use. OpenGL
  keeps per-vertex colours.

## 0.2.1

- Add `iletki-gpui` for GPUI 0.3.0 applications. The adapter delivers asynchronous BGRA
  images, coalesces redraws, discards stale transfers on resize and maps logical points
  to 64-bit GPU picks. It uses CPU readback and keeps UI dependencies outside the renderer.
- Verify frame delivery on padded render targets and include the new adapter in the
  archive consumer and WebAssembly build checks.

## 0.2.0

### New crates and features

- Add `iletki-kit` (`kit`, `kit-viewcube`, `kit-snap`, `kit-annotations` features on `iletki`):
  interactive ViewCube overlay, `f64` CAD object snapping (OSNAP) with single-pass `PickDisk`
  acceleration, and screen-space/world-anchored SDF annotations and dimensioning.
- Add `iletki-points` (`points` feature on `iletki`): `f64`-anchored chunked spatial octree
  `PointCloud3DLayer` with GPU leaf culling, continuous screen-space LOD, 1D scientific colormap
  LUTs, opt-in Eye-Dome Lighting (EDL), and 64-bit GPU point picking.
- Add `iletki-pbr` (`pbr` feature on `iletki`): opt-in Metallic-Roughness Cook-Torrance GGX
  `PbrScene3DLayer` with optional UV/tangent/texture streams, 3-cascade camera-relative
  Directional Cascaded Shadow Maps (CSM), GPU occlusion culling, and 64-bit picking.
- Add `iletki-io` (`io` feature on `iletki`): zero-dependency, GPU-free pure-Rust STL, OBJ,
  glTF 2.0/GLB, and LAS 1.0–1.4 loaders with optional `threaded` parallel decoding.
- Add shared procedural studio IBL and tone mapping in `iletki-wgpu` (`EnvironmentPreset`,
  `ToneMap::{AgX, Aces, PbrNeutral, Linear}`, `TONEMAP_WGSL`, `STUDIO_IBL_WGSL`), shared by both
  `iletki-pbr` and `iletki-3d`.
- Add `iletki-2d` analytic anti-aliased strokes, Bezier curves, dashed styles, holed polygons,
  and CAD hatch fills.

### 3D rendering, visual quality, and scene APIs

- Fix backface culling when a batch contains both closed solids and open shells. With
  culling enabled, closed opaque solids keep their one-sided rendering while open
  shells remain visible from either side.
- Add deduplicated prototype instancing on `Scene3DLayer`: `register_prototype`,
  `insert_instance`, `remove_prototype`, and `prototype_count` share one GPU geometry page across
  thousands of instances with full GPU occlusion culling, wide/hidden edges, sections, picking,
  marquee selection, and shared CPU-BVH support.
- Add opt-in procedural studio IBL and tone mapping on `Scene3DLayer` (`set_studio_ibl` with
  `StudioIblConfig`), disabled by default with zero shader or VRAM cost on the default path.
- Add selectable transparency modes on `Scene3DLayer` (`TransparencyMode::{SortedAlpha, Wboit}`,
  defaulting to depth-sorted alpha blending in `DrawPhase::Transparent` that preserves opaque
  depth for GTAO and section caps; WBOIT remains available via `TransparencyMode::Wboit` or
  `set_oit_enabled(true)`).
- Add full-resolution depth-only GTAO (`GtaoConfig`), GPU stencil section caps with hatch
  patterns (`SectionCapConfig`, `SectionCapColors::FromChunk`), visual styles, ghosting, and
  per-chunk marquee selection preview.
- Add per-chunk rigid transforms: `Scene3DLayer::set_transform` and `transform` take an
  `iletki_core::RigidTransform3` (rotation, then `f64` translation). The GPU rotates positions
  and normals in the vertex stage, so moving or rotating a chunk uploads no vertices. Culling
  (frustum, section, cluster normal cones, GPU culling and Hi-Z), section caps, outlines, GPU
  picking, the CPU BVH and `iletki-kit` snapping all use the rotated placement.
  `SceneBvh::set_transform` and `TriangleBvh::*_transformed` queries are the core equivalents.
- Add optional palette-indexed vertex colours: `Scene3DLayer::insert_palette_indexed` reads
  each vertex colour as a palette index (`palette_index_color`). `set_palette` and
  `set_palette_color` recolour chunks by updating the palette texture only. Translucent
  palette entries route chunks to the translucent path, as vertex alpha does.
- Add configurable lighting: `Scene3DLayer::set_lighting` takes a `SceneLighting` (key, fill,
  sky, ground, headlight and specular terms). `display_space` shades stored sRGB values
  instead of linear light, and `headlight_from_view_axis` lights the headlight and highlight
  from one direction per view, as some CAD viewers do. Under a custom lighting, vertices with a
  zero normal (reference planes, flat fills) are drawn unlit. The default renders bit for bit as
  before.
- Add per-chunk section exemption: `Scene3DLayer::insert_with_options` takes `ChunkOptions`,
  and `ChunkOptions::clipped(false)` keeps a chunk whole on every section path: drawing, styles,
  outlines, transparency, culling, caps, GPU picking, CPU BVH queries and `iletki-kit` snapping.
  `SceneBvh::set_clipped` is the core equivalent.
- Add layer draw order: `ViewportLayer::draw_order` (default `DrawOrder::Normal`) and
  `Scene3DLayer::set_draw_order`. `DrawOrder::Under` layers draw first without writing depth, so
  other layers always cover them; `DrawOrder::Over` layers draw after the scene and its
  post-processing, over every other layer, in the same host and depth buffer. Picking follows
  the same order, in both viewport modes.
- Add wide mesh edges (`EdgeStyle { width_px, antialiased }`) drawn as screen-space quads with
  compact 16-byte edge vertices and discard-free alpha coverage across all render paths including
  GPU culling and sections, plus hidden edges (`HiddenEdgeStyle { color, width_px, dash }`)
  composited via a max-coverage mask pass before visible edges.
- Add silhouette outlines (`SilhouetteConfig`), cached ground shadows (`GroundShadowConfig`),
  and screen-space contact shadows (`ContactShadowConfig`).

### Performance and host architecture

- Add two-phase Hi-Z GPU occlusion culling with multi-draw indirect count, 128-triangle spatial
  cluster normal-cone culling, 4-storage-buffer packed cull bindings (working even on 4-storage
  downlevel devices), and phase-2 / hidden-edge workgroup compaction.
- Add `ViewportHost::recommended_limits` and `ViewportHost::set_pipeline_cache` /
  `ViewportConfig::pipeline_cache` wired across all layer pipelines, plus lazy pipeline
  compilation and optional `threaded` parallel zero-copy geometry packing for sub-second cold
  starts on multi-million-triangle scenes.
- Split scene shading revisions from geometry/camera revisions and isolate per-viewport caches
  so multi-view editors and `OnDemand` redraws avoid redundant uploads, Hi-Z rebuilds, and
  shadow re-renders.
- Accelerate `iletki-core` BVH builds, raycasts, and `PickDisk` queries; unify GPU pick readback
  staging and reuse decode buffers.
- Existing APIs and default rendering remain compatible where preserved; `Scene3DLayer`'s
  default transparency mode is now `TransparencyMode::SortedAlpha` (opt into
  `TransparencyMode::Wboit` or `set_oit_enabled(true)` for weighted blended OIT).

## 0.1.1

- Apply 4× MSAA to live 3D section boundaries on supported adapters. Use
  `ViewportHost::new_with_adapter` to select the available section path.
- Antialias selection outlines and limit outline work to the affected screen region.
- Batch compatible 3D faces and edges, reduce GPU transform uploads, and group visibility
  tests for large scenes. Merge short gaps in heavily fragmented raster section draws.
- Reduce marquee picking work by restricting geometry to the pick region and reusing GPU
  readback buffers. Preserve ordered 64-bit hit IDs and reconstructed positions.
- Pace interactive redraws and marquee previews in the desktop demo. Report CPU encoding
  and total frame time separately, with the startup frame labeled on its own.
- Show selection, shared camera views, and live sections with real STEP and IFC models
  in the project and crate READMEs.

On Mesa 25.2 lavapipe, the sampled section path can quantize a CAD line's cut endpoint
to a whole pixel. Section clipping still removes the line beyond the cut.

## 0.1.0

Initial crates.io release of the viewport libraries and the egui and Slint adapters.
