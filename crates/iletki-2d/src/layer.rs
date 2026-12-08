//! 2D CAD/vector mesh builders and [`Scene2DLayer`] implementing [`iletki_wgpu::ViewportLayer`].

use crate::curve::{
    flatten_arc, flatten_cubic_bezier, flatten_elliptical_arc, flatten_quad_bezier,
};
use crate::hatch::{HatchStyle, generate_hatch_segments};
use crate::paged_buffer::{PagedBuffer, SlotHandle};
use crate::polygon::triangulate_polygon;
use crate::spatial::{TileRange, bucket_plain, bucket_wide};
use crate::vertex::{
    CAP_SEAMLESS, DrawStyle2D, StrokeStyle2D, Vertex2D, WideVertex2D, push_wide_join_internal,
    push_wide_segment, push_wide_segment_internal,
};
use iletki_core::{DrawPhase, DrawPhaseMask, PickId, Vec2};
use iletki_wgpu::{
    CAMERA_WGSL, DEPTH_FORMAT, LayerRevision, PICK_ID_FORMAT, PaintCtx, PrepareCtx, ViewportLayer,
    wgpu,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CHUNK_ID: AtomicU64 = AtomicU64::new(1);

/// CPU-side batch of compact split-precision 2D primitives ready to upload into a [`Scene2DLayer`].
///
/// Parallel picking ID arrays are allocated lazily only when a primitive is pushed with a non-empty
/// [`PickId`], so drawings that do not need GPU picking incur zero extra RAM/VRAM cost.
#[derive(Debug, Clone, Default)]
pub struct Mesh2D {
    /// 1 px line list (`2` vertices per segment, 24 bytes/vertex).
    pub lines: Vec<Vertex2D>,
    /// Solid fill triangle list (`3` vertices per triangle, 24 bytes/vertex).
    pub triangles: Vec<Vertex2D>,
    /// Screen-space wide line list (`6` vertices per segment, 52 bytes/vertex).
    pub wide: Vec<WideVertex2D>,
    /// Optional parallel 64-bit pick IDs for [`Mesh2D::lines`].
    pub line_pick_ids: Vec<[u32; 2]>,
    /// Optional parallel 64-bit pick IDs for [`Mesh2D::triangles`].
    pub triangle_pick_ids: Vec<[u32; 2]>,
    /// Optional parallel 64-bit pick IDs for [`Mesh2D::wide`].
    pub wide_pick_ids: Vec<[u32; 2]>,
    /// Optional spatial tile ranges for frustum culling of [`Mesh2D::lines`].
    pub line_tiles: Vec<TileRange>,
    /// Optional spatial tile ranges for frustum culling of [`Mesh2D::triangles`].
    pub triangle_tiles: Vec<TileRange>,
    /// Optional spatial tile ranges for frustum culling of [`Mesh2D::wide`].
    pub wide_tiles: Vec<TileRange>,
}

impl Mesh2D {
    /// Returns `true` if all primitive lists are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.triangles.is_empty() && self.wide.is_empty()
    }

    /// Clears all vertices, pick IDs and spatial tiles while keeping allocated capacities.
    pub fn clear(&mut self) {
        self.lines.clear();
        self.triangles.clear();
        self.wide.clear();
        self.line_pick_ids.clear();
        self.triangle_pick_ids.clear();
        self.wide_pick_ids.clear();
        self.line_tiles.clear();
        self.triangle_tiles.clear();
        self.wide_tiles.clear();
    }

    /// Reorders large opaque primitive lists into an `8 × 8` spatial grid (+ global oversized
    /// bucket) so [`Scene2DLayer`] skips off-screen geometry when zoomed into large CAD drawings.
    ///
    /// Safe to call on a background worker thread before handing the mesh to the GPU thread.
    pub fn optimize_spatial(&mut self) {
        self.line_tiles = bucket_plain(&mut self.lines, &mut self.line_pick_ids, 2);
        self.triangle_tiles = bucket_plain(&mut self.triangles, &mut self.triangle_pick_ids, 3);
        self.wide_tiles = bucket_wide(&mut self.wide, &mut self.wide_pick_ids);
    }

    fn record_pick_ids(
        pick_ids: &mut Vec<[u32; 2]>,
        prev_vert_count: usize,
        added: usize,
        pick_id: PickId,
    ) {
        if pick_id.is_none() && pick_ids.is_empty() {
            return;
        }
        if pick_ids.len() < prev_vert_count {
            pick_ids.resize(prev_vert_count, [0, 0]);
        }
        let packed = pick_id.to_rg32u();
        for _ in 0..added {
            pick_ids.push(packed);
        }
    }

    /// Pushes a 1 px world-space line segment.
    pub fn push_line(&mut self, a: Vec2, b: Vec2, style: DrawStyle2D) {
        if !a.is_finite() || !b.is_finite() {
            return;
        }
        let prev = self.lines.len();
        self.lines
            .push(Vertex2D::new(a, style.color, style.linear, style.depth));
        self.lines
            .push(Vertex2D::new(b, style.color, style.linear, style.depth));
        Self::record_pick_ids(&mut self.line_pick_ids, prev, 2, style.pick_id);
    }

    /// Pushes a screen-space wide line segment (`width_pt` logical screen points).
    pub fn push_wide_line(&mut self, a: Vec2, b: Vec2, width_pt: f32, style: DrawStyle2D) {
        let prev = self.wide.len();
        if push_wide_segment(&mut self.wide, a, b, width_pt, style) {
            Self::record_pick_ids(&mut self.wide_pick_ids, prev, 6, style.pick_id);
        }
    }

    /// Pushes a filled triangle.
    pub fn push_triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, style: DrawStyle2D) {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return;
        }
        let prev = self.triangles.len();
        self.triangles
            .push(Vertex2D::new(a, style.color, style.linear, style.depth));
        self.triangles
            .push(Vertex2D::new(b, style.color, style.linear, style.depth));
        self.triangles
            .push(Vertex2D::new(c, style.color, style.linear, style.depth));
        Self::record_pick_ids(&mut self.triangle_pick_ids, prev, 3, style.pick_id);
    }

    /// Pushes an axis-aligned filled rectangle spanning `min..=max`.
    pub fn push_rect_fill(&mut self, min: Vec2, max: Vec2, style: DrawStyle2D) {
        let p00 = min;
        let p10 = Vec2::new(max.x, min.y);
        let p11 = max;
        let p01 = Vec2::new(min.x, max.y);
        self.push_triangle(p00, p10, p11, style);
        self.push_triangle(p00, p11, p01, style);
    }

    /// Pushes a 1 px axis-aligned rectangle outline spanning `min..=max`.
    pub fn push_rect_outline(&mut self, min: Vec2, max: Vec2, style: DrawStyle2D) {
        let p00 = min;
        let p10 = Vec2::new(max.x, min.y);
        let p11 = max;
        let p01 = Vec2::new(min.x, max.y);
        self.push_line(p00, p10, style);
        self.push_line(p10, p11, style);
        self.push_line(p11, p01, style);
        self.push_line(p01, p00, style);
    }

    /// Pushes an analytic-AA styled line segment with configurable width, caps, and dash pattern.
    pub fn push_styled_line(
        &mut self,
        a: Vec2,
        b: Vec2,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let prev = self.wide.len();
        let cap = stroke.cap as u32;
        if push_wide_segment_internal(
            &mut self.wide,
            a,
            b,
            stroke.width_pt,
            cap,
            cap,
            0.0,
            stroke.dash,
            style,
        ) {
            Self::record_pick_ids(&mut self.wide_pick_ids, prev, 6, style.pick_id);
        }
    }

    /// Pushes a 1 px open or closed polyline through `points`.
    pub fn push_polyline(&mut self, points: &[Vec2], closed: bool, style: DrawStyle2D) {
        if points.len() < 2 {
            return;
        }
        for pair in points.windows(2) {
            if let [a, b] = pair {
                self.push_line(*a, *b, style);
            }
        }
        if closed
            && points.len() >= 3
            && let (Some(&last), Some(&first)) = (points.last(), points.first())
        {
            self.push_line(last, first, style);
        }
    }

    /// Pushes an analytic-AA styled polyline with exact caps, zero-overlap GPU joins (`Miter`,
    /// `Bevel`, or `Round`), and continuous arc-length dash cadence across all segments.
    pub fn push_polyline_styled(
        &mut self,
        points: &[Vec2],
        closed: bool,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        if points.len() < 2 || !stroke.width_pt.is_finite() || stroke.width_pt <= 0.0 {
            return;
        }
        // Filter consecutive coincident or non-finite points cleanly.
        let mut pts: Vec<Vec2> = Vec::with_capacity(points.len());
        for &p in points {
            if !p.is_finite() {
                continue;
            }
            if pts
                .last()
                .is_some_and(|prev: &Vec2| (*prev - p).length_squared() <= 1e-20)
            {
                continue;
            }
            pts.push(p);
        }
        if closed
            && pts.len() >= 2
            && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
            && (first - last).length_squared() <= 1e-20
        {
            pts.pop();
        }
        let n = pts.len();
        if n < 2 {
            return;
        }
        let seg_count = if closed && n >= 3 { n } else { n - 1 };
        let open_cap = stroke.cap as u32;

        let mut arc_len = 0.0_f64;
        let mut seg_dirs: Vec<Vec2> = Vec::with_capacity(seg_count);
        let mut seg_end_offsets: Vec<f64> = Vec::with_capacity(seg_count);

        for i in 0..seg_count {
            let (Some(&a), Some(&b)) = (pts.get(i), pts.get((i + 1) % n)) else {
                continue;
            };
            let delta = b - a;
            let len = delta.length();
            if !len.is_finite() || len <= 1e-12 {
                continue;
            }
            let dir = delta / len;
            let start_cap = if !closed && i == 0 {
                open_cap
            } else {
                CAP_SEAMLESS
            };
            let end_cap = if !closed && i + 1 == seg_count {
                open_cap
            } else {
                CAP_SEAMLESS
            };
            let prev = self.wide.len();
            if push_wide_segment_internal(
                &mut self.wide,
                a,
                b,
                stroke.width_pt,
                start_cap,
                end_cap,
                arc_len,
                stroke.dash,
                style,
            ) {
                Self::record_pick_ids(&mut self.wide_pick_ids, prev, 6, style.pick_id);
            }
            arc_len += len;
            seg_dirs.push(dir);
            seg_end_offsets.push(arc_len);
        }

        // Emit zero-overlap analytic-AA GPU joins at interior corners (and wrap corner if closed).
        let join_count = if closed && seg_dirs.len() >= 3 {
            seg_dirs.len()
        } else {
            seg_dirs.len().saturating_sub(1)
        };
        for j in 0..join_count {
            let next_j = (j + 1) % seg_dirs.len();
            let (Some(&d_in), Some(&d_out), Some(&offset), Some(&vertex)) = (
                seg_dirs.get(j),
                seg_dirs.get(next_j),
                seg_end_offsets.get(j),
                pts.get((j + 1) % n),
            ) else {
                continue;
            };
            let prev = self.wide.len();
            if push_wide_join_internal(&mut self.wide, vertex, d_in, d_out, stroke, offset, style) {
                Self::record_pick_ids(&mut self.wide_pick_ids, prev, 6, style.pick_id);
            }
        }
    }

    /// Pushes a 1 px quadratic Bézier curve flattened within `tolerance_world`.
    pub fn push_quad_bezier(
        &mut self,
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_quad_bezier(p0, p1, p2, tolerance_world, &mut pts);
        self.push_polyline(&pts, false, style);
    }

    /// Pushes an analytic-AA styled quadratic Bézier curve flattened within `tolerance_world`.
    pub fn push_quad_bezier_styled(
        &mut self,
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_quad_bezier(p0, p1, p2, tolerance_world, &mut pts);
        self.push_polyline_styled(&pts, false, stroke, style);
    }

    /// Pushes a 1 px cubic Bézier curve flattened within `tolerance_world`.
    pub fn push_cubic_bezier(
        &mut self,
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_cubic_bezier(p0, p1, p2, p3, tolerance_world, &mut pts);
        self.push_polyline(&pts, false, style);
    }

    /// Pushes an analytic-AA styled cubic Bézier curve flattened within `tolerance_world`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cubic_bezier_styled(
        &mut self,
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_cubic_bezier(p0, p1, p2, p3, tolerance_world, &mut pts);
        self.push_polyline_styled(&pts, false, stroke, style);
    }

    /// Pushes a 1 px circular arc flattened within `tolerance_world`.
    pub fn push_arc(
        &mut self,
        center: Vec2,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_arc(
            center,
            radius,
            start_angle,
            sweep_angle,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline(&pts, false, style);
    }

    /// Pushes an analytic-AA styled circular arc flattened within `tolerance_world`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_arc_styled(
        &mut self,
        center: Vec2,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_arc(
            center,
            radius,
            start_angle,
            sweep_angle,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline_styled(&pts, false, stroke, style);
    }

    /// Pushes a 1 px circle outline flattened within `tolerance_world`.
    pub fn push_circle(
        &mut self,
        center: Vec2,
        radius: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_arc(
            center,
            radius,
            0.0,
            std::f64::consts::TAU,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline(&pts, true, style);
    }

    /// Pushes an analytic-AA styled circle outline flattened within `tolerance_world`.
    pub fn push_circle_styled(
        &mut self,
        center: Vec2,
        radius: f64,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_arc(
            center,
            radius,
            0.0,
            std::f64::consts::TAU,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline_styled(&pts, true, stroke, style);
    }

    /// Pushes a filled circle triangulated cleanly from its center within `tolerance_world`.
    pub fn push_circle_fill(
        &mut self,
        center: Vec2,
        radius: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        self.push_ellipse_fill(
            center,
            Vec2::new(radius, radius),
            0.0,
            tolerance_world,
            style,
        );
    }

    /// Pushes a 1 px rotated elliptical arc flattened within `tolerance_world`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_elliptical_arc(
        &mut self,
        center: Vec2,
        radii: Vec2,
        rotation: f64,
        start_angle: f64,
        sweep_angle: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_elliptical_arc(
            center,
            radii,
            rotation,
            start_angle,
            sweep_angle,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline(&pts, false, style);
    }

    /// Pushes an analytic-AA styled rotated elliptical arc flattened within `tolerance_world`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_elliptical_arc_styled(
        &mut self,
        center: Vec2,
        radii: Vec2,
        rotation: f64,
        start_angle: f64,
        sweep_angle: f64,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_elliptical_arc(
            center,
            radii,
            rotation,
            start_angle,
            sweep_angle,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline_styled(&pts, false, stroke, style);
    }

    /// Pushes a 1 px rotated ellipse outline flattened within `tolerance_world`.
    pub fn push_ellipse(
        &mut self,
        center: Vec2,
        radii: Vec2,
        rotation: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_elliptical_arc(
            center,
            radii,
            rotation,
            0.0,
            std::f64::consts::TAU,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline(&pts, true, style);
    }

    /// Pushes an analytic-AA styled rotated ellipse outline flattened within `tolerance_world`.
    pub fn push_ellipse_styled(
        &mut self,
        center: Vec2,
        radii: Vec2,
        rotation: f64,
        tolerance_world: f64,
        stroke: StrokeStyle2D,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_elliptical_arc(
            center,
            radii,
            rotation,
            0.0,
            std::f64::consts::TAU,
            tolerance_world,
            &mut pts,
        );
        self.push_polyline_styled(&pts, true, stroke, style);
    }

    /// Pushes a filled rotated ellipse triangulated cleanly from its center within `tolerance_world`.
    pub fn push_ellipse_fill(
        &mut self,
        center: Vec2,
        radii: Vec2,
        rotation: f64,
        tolerance_world: f64,
        style: DrawStyle2D,
    ) {
        let mut pts = Vec::new();
        flatten_elliptical_arc(
            center,
            radii,
            rotation,
            0.0,
            std::f64::consts::TAU,
            tolerance_world,
            &mut pts,
        );
        for pair in pts.windows(2) {
            if let [a, b] = pair {
                self.push_triangle(center, *a, *b, style);
            }
        }
    }

    /// Pushes a filled 2D polygon defined by `outer` and zero or more `holes`, triangulated in
    /// exact local-anchored `f64` precision.
    pub fn push_polygon_fill(&mut self, outer: &[Vec2], holes: &[&[Vec2]], style: DrawStyle2D) {
        for [a, b, c] in triangulate_polygon(outer, holes) {
            self.push_triangle(a, b, c, style);
        }
    }

    /// Pushes a parametric CAD hatch (`ANSI31`, `ANSI37`, `Brick`, `Dots`, `Grid`, `Custom`)
    /// analytically clipped to `(outer, holes)` in `f64`, with optional solid background fill and
    /// analytic-AA wide or 1 px strokes.
    pub fn push_hatch(
        &mut self,
        outer: &[Vec2],
        holes: &[&[Vec2]],
        hatch: &HatchStyle,
        style: DrawStyle2D,
    ) {
        if let Some(bg) = hatch.background_fill {
            let bg_depth = (style.depth - 1e-4).max(1e-5);
            self.push_polygon_fill(
                outer,
                holes,
                DrawStyle2D::new(bg, style.linear, bg_depth, style.pick_id),
            );
        }
        let segs = generate_hatch_segments(outer, holes, hatch);
        if let Some(width_pt) = hatch.line_width_pt {
            let stroke = StrokeStyle2D::solid(width_pt).with_cap(crate::vertex::LineCap::Butt);
            for (a, b) in segs {
                self.push_styled_line(a, b, stroke, style);
            }
        } else {
            for (a, b) in segs {
                self.push_line(a, b, style);
            }
        }
    }
}

/// Handle to an incrementally managed 2D geometry chunk inside [`Scene2DLayer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Chunk2DHandle(u64);

struct ChunkSlots {
    lines: Option<SlotHandle>,
    triangles: Option<SlotHandle>,
    wide: Option<SlotHandle>,
}

struct Pipelines {
    format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    msaa: u32,
    fill_color: wgpu::RenderPipeline,
    wide_color: wgpu::RenderPipeline,
    line_color: wgpu::RenderPipeline,
    fill_pick: wgpu::RenderPipeline,
    wide_pick: wgpu::RenderPipeline,
    line_pick: wgpu::RenderPipeline,
}

/// High-precision 2D CAD/vector [`ViewportLayer`] with compact 24-byte split `hi/lo` vertices,
/// zero-copy bulk uploads, incremental paged GPU buffers, separate dynamic overlays and optional
/// 64-bit GPU picking.
pub struct Scene2DLayer {
    layer_id: u16,
    revision: LayerRevision,
    chunks: HashMap<Chunk2DHandle, ChunkSlots>,
    pipelines: Option<Pipelines>,
    // Static scene paged pools
    triangles: PagedBuffer<Vertex2D>,
    wide: PagedBuffer<WideVertex2D>,
    lines: PagedBuffer<Vertex2D>,
    // Dynamic overlay pools (redrawn cheaply on top of static cache)
    overlay_triangles: PagedBuffer<Vertex2D>,
    overlay_wide: PagedBuffer<WideVertex2D>,
    overlay_lines: PagedBuffer<Vertex2D>,
    has_overlay: bool,
}

impl std::fmt::Debug for Scene2DLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene2DLayer")
            .field("layer_id", &self.layer_id)
            .field("triangles", &self.triangles)
            .field("wide", &self.wide)
            .field("lines", &self.lines)
            .field("has_overlay", &self.has_overlay)
            .finish()
    }
}

impl Scene2DLayer {
    /// Creates a new empty 2D scene layer with identifier `layer_id`.
    #[must_use]
    pub fn new(layer_id: u16) -> Self {
        Self {
            layer_id,
            revision: LayerRevision::new(),
            chunks: HashMap::new(),
            pipelines: None,
            triangles: PagedBuffer::new("iletki-2d fills", 3),
            wide: PagedBuffer::new("iletki-2d wide", 6),
            lines: PagedBuffer::new("iletki-2d lines", 2),
            overlay_triangles: PagedBuffer::new("iletki-2d overlay fills", 3),
            overlay_wide: PagedBuffer::new("iletki-2d overlay wide", 6),
            overlay_lines: PagedBuffer::new("iletki-2d overlay lines", 2),
            has_overlay: false,
        }
    }

    /// Zero-copy immediate upload of a static 2D scene directly onto `device`/`queue`, reusing
    /// existing GPU page buffers when capacity fits and attaching any spatial tiles computed by
    /// [`Mesh2D::optimize_spatial`].
    ///
    /// Every viewport using this layer refreshes its cached scene on the next frame.
    pub fn upload_static_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &Mesh2D,
    ) {
        self.chunks.clear();
        self.revision.mark_static();
        self.triangles.upload_paired(
            device,
            queue,
            &mesh.triangles,
            &mesh.triangle_tiles,
            &mesh.triangle_pick_ids,
        );
        self.wide.upload_paired(
            device,
            queue,
            &mesh.wide,
            &mesh.wide_tiles,
            &mesh.wide_pick_ids,
        );
        self.lines.upload_paired(
            device,
            queue,
            &mesh.lines,
            &mesh.line_tiles,
            &mesh.line_pick_ids,
        );
    }

    /// Replaces the entire static 2D scene with `mesh` (queued for `UploadBudget`-throttled upload
    /// during `prepare`).
    pub fn set_static_mesh(&mut self, mesh: &Mesh2D) {
        self.chunks.clear();
        self.revision.mark_static();
        self.triangles
            .replace_paired(&mesh.triangles, &mesh.triangle_pick_ids);
        self.wide.replace_paired(&mesh.wide, &mesh.wide_pick_ids);
        self.lines.replace_paired(&mesh.lines, &mesh.line_pick_ids);
    }

    /// Inserts an incremental static geometry chunk and returns its [`Chunk2DHandle`].
    pub fn insert_chunk(&mut self, mesh: &Mesh2D) -> Chunk2DHandle {
        self.revision.mark_static();
        let handle = Chunk2DHandle(NEXT_CHUNK_ID.fetch_add(1, Ordering::Relaxed));
        let slots = ChunkSlots {
            lines: self.lines.insert_paired(&mesh.lines, &mesh.line_pick_ids),
            triangles: self
                .triangles
                .insert_paired(&mesh.triangles, &mesh.triangle_pick_ids),
            wide: self.wide.insert_paired(&mesh.wide, &mesh.wide_pick_ids),
        };
        self.chunks.insert(handle, slots);
        handle
    }

    /// Updates an existing chunk, preserving its handle even if the GPU slots grow.
    /// Handles from removed chunks or another scene are ignored.
    pub fn update_chunk(&mut self, handle: Chunk2DHandle, mesh: &Mesh2D) -> Chunk2DHandle {
        let Some(slots) = self.chunks.get_mut(&handle) else {
            return handle;
        };
        self.revision.mark_static();
        slots.lines = match slots.lines {
            Some(slot) => self
                .lines
                .update_paired(slot, &mesh.lines, &mesh.line_pick_ids),
            None => self.lines.insert_paired(&mesh.lines, &mesh.line_pick_ids),
        };
        slots.triangles = match slots.triangles {
            Some(slot) => {
                self.triangles
                    .update_paired(slot, &mesh.triangles, &mesh.triangle_pick_ids)
            }
            None => self
                .triangles
                .insert_paired(&mesh.triangles, &mesh.triangle_pick_ids),
        };
        slots.wide = match slots.wide {
            Some(slot) => self
                .wide
                .update_paired(slot, &mesh.wide, &mesh.wide_pick_ids),
            None => self.wide.insert_paired(&mesh.wide, &mesh.wide_pick_ids),
        };
        handle
    }

    /// Removes an incremental chunk from the static scene without rebuilding other pages.
    /// Handles from removed chunks or another scene are ignored.
    pub fn remove_chunk(&mut self, handle: Chunk2DHandle) {
        let Some(slots) = self.chunks.remove(&handle) else {
            return;
        };
        self.revision.mark_static();
        if let Some(slot) = slots.lines {
            self.lines.remove(slot);
        }
        if let Some(slot) = slots.triangles {
            self.triangles.remove(slot);
        }
        if let Some(slot) = slots.wide {
            self.wide.remove(slot);
        }
    }

    /// Zero-copy immediate upload of dynamic 2D overlay geometry.
    pub fn upload_overlay(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh2D) {
        self.revision.mark_dynamic();
        self.overlay_triangles
            .upload_direct(device, queue, &mesh.triangles);
        self.overlay_wide.upload_direct(device, queue, &mesh.wide);
        self.overlay_lines.upload_direct(device, queue, &mesh.lines);
        self.has_overlay = !mesh.is_empty();
    }

    /// Replaces the dynamic 2D overlay geometry (crosshair, snaps, selection box, highlights).
    pub fn set_overlay(&mut self, mesh: &Mesh2D) {
        self.revision.mark_dynamic();
        self.overlay_triangles.replace_all(&mesh.triangles);
        self.overlay_wide.replace_all(&mesh.wide);
        self.overlay_lines.replace_all(&mesh.lines);
        self.has_overlay = !mesh.is_empty();
    }

    /// Clears all dynamic overlay geometry.
    pub fn clear_overlay(&mut self) {
        self.revision.mark_dynamic();
        self.overlay_triangles.clear();
        self.overlay_wide.clear();
        self.overlay_lines.clear();
        self.has_overlay = false;
    }

    fn ensure_pipelines<W>(&mut self, ctx: &PrepareCtx<'_, W>) {
        if self.pipelines.as_ref().is_some_and(|p| {
            p.format == ctx.color_format
                && p.depth_format == ctx.depth_format
                && p.msaa == ctx.msaa_samples
        }) {
            return;
        }
        let wgsl = format!("{CAMERA_WGSL}\n{}", include_str!("shaders/cad2d.wgsl"));
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iletki-2d shader"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iletki-2d layout"),
                bind_group_layouts: &[Some(ctx.camera_bind_group_layout)],
                immediate_size: 0,
            });
        let plain_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex2D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x2,
                1 => Float32x2,
                2 => Unorm8x4,
                3 => Float32
            ],
        };
        let wide_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WideVertex2D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x2,
                1 => Float32x2,
                2 => Float32x2,
                3 => Float32x2,
                4 => Float32x2,
                5 => Float32,
                6 => Unorm8x4,
                7 => Float32,
                9 => Float32,
                10 => Float32x2,
                11 => Uint32
            ],
        };
        let pick_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[u32; 2]>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![8 => Uint32x2],
        };

        let make = |label: &str,
                    topology: wgpu::PrimitiveTopology,
                    vs: &str,
                    fs: &str,
                    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                    format: wgpu::TextureFormat,
                    depth_format: wgpu::TextureFormat,
                    blend: Option<wgpu::BlendState>,
                    msaa: u32| {
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: msaa,
                        ..wgpu::MultisampleState::default()
                    },
                    multiview_mask: None,
                    cache: ctx.pipeline_cache(),
                })
        };

        let alpha = Some(wgpu::BlendState::ALPHA_BLENDING);
        let plain_only = [Some(plain_layout.clone())];
        let wide_only = [Some(wide_layout.clone())];
        let plain_and_pick = [Some(plain_layout), Some(pick_layout.clone())];
        let wide_and_pick = [Some(wide_layout), Some(pick_layout)];

        self.pipelines = Some(Pipelines {
            format: ctx.color_format,
            depth_format: ctx.depth_format,
            msaa: ctx.msaa_samples,
            fill_color: make(
                "iletki-2d fill",
                wgpu::PrimitiveTopology::TriangleList,
                "vs_plain",
                "fs_color",
                &plain_only,
                ctx.color_format,
                ctx.depth_format,
                alpha,
                ctx.msaa_samples,
            ),
            wide_color: make(
                "iletki-2d wide",
                wgpu::PrimitiveTopology::TriangleList,
                "vs_wide",
                "fs_wide",
                &wide_only,
                ctx.color_format,
                ctx.depth_format,
                alpha,
                ctx.msaa_samples,
            ),
            line_color: make(
                "iletki-2d line",
                wgpu::PrimitiveTopology::LineList,
                "vs_plain",
                "fs_color",
                &plain_only,
                ctx.color_format,
                ctx.depth_format,
                alpha,
                ctx.msaa_samples,
            ),
            fill_pick: make(
                "iletki-2d fill pick",
                wgpu::PrimitiveTopology::TriangleList,
                "vs_plain_pick",
                "fs_pick",
                &plain_and_pick,
                PICK_ID_FORMAT,
                DEPTH_FORMAT,
                None,
                1,
            ),
            wide_pick: make(
                "iletki-2d wide pick",
                wgpu::PrimitiveTopology::TriangleList,
                "vs_wide_pick",
                "fs_wide_pick",
                &wide_and_pick,
                PICK_ID_FORMAT,
                DEPTH_FORMAT,
                None,
                1,
            ),
            line_pick: make(
                "iletki-2d line pick",
                wgpu::PrimitiveTopology::LineList,
                "vs_plain_pick",
                "fs_pick",
                &plain_and_pick,
                PICK_ID_FORMAT,
                DEPTH_FORMAT,
                None,
                1,
            ),
        });
    }
}

impl<W> ViewportLayer<W> for Scene2DLayer {
    fn id(&self) -> u16 {
        self.layer_id
    }

    fn phases(&self) -> DrawPhaseMask {
        let mut mask = DrawPhaseMask::OPAQUE;
        if self.triangles.has_picks() || self.wide.has_picks() || self.lines.has_picks() {
            mask = mask.union(DrawPhaseMask::PICKING);
        }
        if self.has_overlay {
            mask = mask.union(DrawPhaseMask::OVERLAY);
        }
        mask
    }

    fn revision(&self) -> LayerRevision {
        self.revision
    }

    fn prepare(&mut self, ctx: &mut PrepareCtx<'_, W>) -> bool {
        self.ensure_pipelines(ctx);
        let mut flush = |pool: &mut PagedBuffer<Vertex2D>| {
            pool.flush_with(ctx.device, ctx.queue, &mut ctx.uploads)
        };
        let overlay_triangles = flush(&mut self.overlay_triangles);
        let overlay_lines = flush(&mut self.overlay_lines);
        let outline = self
            .overlay_wide
            .flush_with(ctx.device, ctx.queue, &mut ctx.uploads);
        if overlay_triangles.changed || overlay_lines.changed || outline.changed {
            self.revision.mark_dynamic();
        }

        let triangles = self
            .triangles
            .flush_with(ctx.device, ctx.queue, &mut ctx.uploads);
        let wide = self
            .wide
            .flush_with(ctx.device, ctx.queue, &mut ctx.uploads);
        let lines = self
            .lines
            .flush_with(ctx.device, ctx.queue, &mut ctx.uploads);
        if triangles.changed || wide.changed || lines.changed {
            self.revision.mark_static();
        }
        overlay_triangles.pending
            || overlay_lines.pending
            || outline.pending
            || triangles.pending
            || wide.pending
            || lines.pending
    }

    fn paint(&self, phase: DrawPhase, pass: &mut wgpu::RenderPass<'_>, ctx: &PaintCtx<'_, W>) {
        let Some(p) = &self.pipelines else {
            return;
        };
        let visible = ctx.camera.visible_2d(ctx.logical_size);
        match phase {
            DrawPhase::Opaque => {
                if !self.triangles.is_empty() {
                    pass.set_pipeline(&p.fill_color);
                    self.triangles.draw_culled(pass, visible);
                }
                if !self.wide.is_empty() {
                    pass.set_pipeline(&p.wide_color);
                    self.wide.draw_culled(pass, visible);
                }
                if !self.lines.is_empty() {
                    pass.set_pipeline(&p.line_color);
                    self.lines.draw_culled(pass, visible);
                }
            }
            DrawPhase::Overlay => {
                if !self.overlay_triangles.is_empty() {
                    pass.set_pipeline(&p.fill_color);
                    self.overlay_triangles.draw_all(pass);
                }
                if !self.overlay_wide.is_empty() {
                    pass.set_pipeline(&p.wide_color);
                    self.overlay_wide.draw_all(pass);
                }
                if !self.overlay_lines.is_empty() {
                    pass.set_pipeline(&p.line_color);
                    self.overlay_lines.draw_all(pass);
                }
            }
            DrawPhase::Picking => {
                if self.triangles.has_picks() {
                    pass.set_pipeline(&p.fill_pick);
                    self.triangles.draw_picking(pass);
                }
                if self.wide.has_picks() {
                    pass.set_pipeline(&p.wide_pick);
                    self.wide.draw_picking(pass);
                }
                if self.lines.has_picks() {
                    pass.set_pipeline(&p.line_pick);
                    self.lines.draw_picking(pass);
                }
            }
            _ => {}
        }
    }
}
