//! High-precision 2D CAD and vector rendering kit for `iletki`.
//!
//! - Split `hi/lo` `f32` vertex precision ([`vertex`]) for jitter-free coordinates up to `10^9`,
//!   with zero-compute analytic SDF anti-aliasing, `Butt`/`Round`/`Square` caps,
//!   `Miter`/`Bevel`/`Round` zero-overlap GPU joins, and screen/world dash patterns.
//! - Adaptive `f64` Bézier and circular/elliptical arc tessellation ([`curve`]).
//! - Zero-dependency `f64` polygon triangulation with arbitrary holes ([`polygon`]).
//! - Parametric CAD hatch patterns (`ANSI31`, `ANSI37`, `Brick`, `Dots`, `Grid`, `Custom`)
//!   analytically clipped to polygons with holes ([`hatch`]).
//! - Paged incremental GPU vertex buffers ([`paged_buffer`]) with `UploadBudget` throttling.
//! - Ready-to-use [`Scene2DLayer`] with cached static geometry, zero-static-redraw dynamic overlays
//!   and 64-bit GPU picking ([`layer`]).
//! - Adaptive grid, crosshair and window/crossing selection box helpers ([`overlay`]).

pub mod curve;
pub mod hatch;
pub mod layer;
pub mod overlay;
pub mod paged_buffer;
pub mod polygon;
pub mod spatial;
pub mod vertex;

pub use curve::{
    MAX_CURVE_SEGMENTS, flatten_arc, flatten_cubic_bezier, flatten_elliptical_arc,
    flatten_quad_bezier, screen_curve_tolerance,
};
pub use hatch::{HatchLineDef, HatchPattern, HatchStyle, generate_hatch_segments};
pub use layer::{Chunk2DHandle, Mesh2D, Scene2DLayer};
pub use overlay::{
    GridStyle, adaptive_grid_step, push_adaptive_grid, push_crosshair, push_selection_box,
};
pub use paged_buffer::{PagedBuffer, SlotHandle};
pub use polygon::{polygon_signed_area, triangulate_polygon};
pub use spatial::TileRange;
pub use vertex::{
    DashPattern, DrawStyle2D, LineCap, LineJoin, StrokeStyle2D, Vertex2D, WideVertex2D,
    order_to_depth, push_wide_segment, to_linear,
};
