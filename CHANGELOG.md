# Changelog

## Unreleased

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
- Add chunk-coloured section caps: `Scene3DLayer::set_section_cap_colors` with
  `SectionCapColors::FromChunk { weight }` mixes the cut chunk's face colour (vertex or palette)
  into each cap pixel, so sections are coloured by part. Palette recolouring updates the caps.
- Add wide mesh edges: `Scene3DLayer::set_edge_style` takes an `EdgeStyle { width_px,
  antialiased }`. Edges other than 1 px wide draw as screen-space quads with round ends and
  analytic coverage, pulled from the existing edge buffers, on every render path including GPU
  culling, and are cut by sections. While edges are wide, faces are pushed back by their own
  slope so they never cover an edge's sides. OpenGL and WebGL2 keep 1 px edges.
- Add hidden edges: `EdgeStyle::hidden` takes a `HiddenEdgeStyle { color, width_px, dash }`
  (`EdgeDash` in screen pixels). A second edge pass after the layer's opaque faces draws the
  parts of edges behind them, so every edge pixel is drawn once, visible or hidden; translucent
  faces do not hide edges, and sections cut hidden edges too. With GPU occlusion culling, hidden
  edges are drawn from their own list, culled only by the frustum and sections, after all faces.
- Add silhouette outlines: `Scene3DLayer::set_silhouette` takes a `SilhouetteConfig { width_px,
  color, depth_ratio }`. A pass after the scene is resolved draws an antialiased band of that
  width on the near side of every depth jump of the viewport, around objects against the
  background or against objects behind them. Picks are unchanged.
- Add cached ground shadows: `Scene3DLayer::set_ground_shadow` takes a `GroundShadowConfig { up,
  height, opacity, blur_texels, resolution }`. Visible opaque chunks render top-down into a cached
  `R8Unorm` mask softened by a two-pass separable Gaussian blur and drawn as an unclipped
  alpha-blended quad on `dot(p, up) = height` after opaque geometry. The mask is reused across
  camera orbits, updates automatically when casters change and works on all backends including
  OpenGL and WebGL2. Picks and colour-frame selection previews are unchanged.
- Add screen-space contact shadows: `Scene3DLayer::set_contact_shadows` takes a
  `ContactShadowConfig { strength, max_distance, steps, thickness, bias }`. A `PostSceneResolved`
  pass marches over resolved scene depth toward `SceneLighting::key_direction` and multiplies
  directional contact darkening onto surfaces after ambient occlusion. Background pixels and picks
  are unchanged; backends without sampleable depth (OpenGL, WebGL2) degrade cleanly to a no-op.
- Existing APIs and default rendering are unchanged.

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
