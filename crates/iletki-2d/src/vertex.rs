//! Split-precision 2D vertex types, analytic-AA stroke styling (caps, joins, dashes),
//! drawing-order Reversed-Z mapping and sRGB helpers.

use bytemuck::{Pod, Zeroable};
use iletki_core::{PickId, Vec2, split2};

/// Internal cap code stored in `WideVertex2D::caps_flags` for interior polyline seams
/// (watertight hard clip with zero axial alpha fade so adjacent joins have zero seams/overlap).
pub(crate) const CAP_SEAMLESS: u32 = 3;
/// Flag bit marking a [`WideVertex2D`] quad as a GPU corner join (`Bevel`, `Miter`, or `Round`).
pub(crate) const WIDE_FLAG_JOIN: u32 = 1 << 4;
/// Flag bit marking dash/gap lengths as world-space units instead of logical screen points.
pub(crate) const WIDE_FLAG_WORLD_DASH: u32 = 1 << 5;
/// Bit shift for join kind (`0 = Bevel`, `1 = Miter`, `2 = Round`) when [`WIDE_FLAG_JOIN`] is set.
pub(crate) const WIDE_JOIN_SHIFT: u32 = 6;

/// Stroke cap rendered at the open ends of a wide line, polyline, curve, or arc.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LineCap {
    /// Flush cut directly at the endpoint.
    Butt = 0,
    /// Exact analytic-AA semicircle of radius `width / 2` centered at the endpoint.
    #[default]
    Round = 1,
    /// Square extension protruding by `width / 2` past the endpoint.
    Square = 2,
}

/// Stroke join rendered at interior corners of a styled polyline or polygon outline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LineJoin {
    /// Flat chamfer connecting the two outer stroke edges.
    Bevel = 0,
    /// Sharp extended corner falling back cleanly to [`LineJoin::Bevel`] beyond `miter_limit`.
    Miter = 1,
    /// Smooth circular arc connecting the two outer stroke edges with zero overlap.
    #[default]
    Round = 2,
}

/// Repeating dash/gap pattern for wide 2D CAD strokes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum DashPattern {
    /// Continuous solid stroke.
    #[default]
    Solid,
    /// Screen-space dash and gap lengths in logical points (constant visual cadence at all zooms).
    Screen {
        /// Visible dash length in logical points.
        dash_pt: f32,
        /// Invisible gap length in logical points.
        gap_pt: f32,
    },
    /// World-space dash and gap lengths in world units (scales proportionally with camera zoom).
    World {
        /// Visible dash length in world units.
        dash_world: f32,
        /// Invisible gap length in world units.
        gap_world: f32,
    },
}

impl DashPattern {
    /// Standard CAD dashed linetype (`10 pt` dash, `5 pt` gap).
    pub const DASHED: Self = Self::Screen {
        dash_pt: 10.0,
        gap_pt: 5.0,
    };
    /// Standard CAD hidden-line linetype (`6 pt` dash, `3 pt` gap).
    pub const HIDDEN: Self = Self::Screen {
        dash_pt: 6.0,
        gap_pt: 3.0,
    };
    /// Standard CAD dotted linetype (`2 pt` dot, `4 pt` gap).
    pub const DOTTED: Self = Self::Screen {
        dash_pt: 2.0,
        gap_pt: 4.0,
    };
    /// Standard CAD long-dash linetype (`18 pt` dash, `6 pt` gap).
    pub const LONG_DASH: Self = Self::Screen {
        dash_pt: 18.0,
        gap_pt: 6.0,
    };

    pub(crate) fn encode(self) -> ([f32; 2], bool) {
        match self {
            Self::Solid => ([0.0, 0.0], false),
            Self::Screen { dash_pt, gap_pt } => {
                if dash_pt.is_finite() && gap_pt.is_finite() && dash_pt > 0.0 && gap_pt > 0.0 {
                    ([dash_pt, gap_pt], false)
                } else {
                    ([0.0, 0.0], false)
                }
            }
            Self::World {
                dash_world,
                gap_world,
            } => {
                if dash_world.is_finite()
                    && gap_world.is_finite()
                    && dash_world > 0.0
                    && gap_world > 0.0
                {
                    ([dash_world, gap_world], true)
                } else {
                    ([0.0, 0.0], false)
                }
            }
        }
    }
}

/// Complete analytic-AA stroke parameters for wide lines, polylines, curves, and arcs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeStyle2D {
    /// Stroke width in logical screen points (must be finite and `> 0`).
    pub width_pt: f32,
    /// Open endpoint cap style ([`LineCap::Butt`], [`LineCap::Round`], or [`LineCap::Square`]).
    pub cap: LineCap,
    /// Interior corner join style ([`LineJoin::Miter`], [`LineJoin::Bevel`], or [`LineJoin::Round`]).
    pub join: LineJoin,
    /// Maximum `miter_length / half_width` ratio before [`LineJoin::Miter`] falls back to bevel
    /// (default `4.0`, clamped to `1.0..=32.0`).
    pub miter_limit: f32,
    /// Solid or dashed linetype pattern.
    pub dash: DashPattern,
}

impl Default for StrokeStyle2D {
    fn default() -> Self {
        Self {
            width_pt: 2.0,
            cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dash: DashPattern::Solid,
        }
    }
}

impl StrokeStyle2D {
    /// Creates a solid analytic-AA stroke with `width_pt`, round caps, and round joins.
    #[must_use]
    pub const fn solid(width_pt: f32) -> Self {
        Self {
            width_pt,
            cap: LineCap::Round,
            join: LineJoin::Round,
            miter_limit: 4.0,
            dash: DashPattern::Solid,
        }
    }

    /// Creates a dashed analytic-AA stroke with `width_pt`, butt caps, and `dash` pattern.
    #[must_use]
    pub const fn dashed(width_pt: f32, dash: DashPattern) -> Self {
        Self {
            width_pt,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
            miter_limit: 4.0,
            dash,
        }
    }

    /// Builder helper setting [`Self::cap`].
    #[must_use]
    pub const fn with_cap(mut self, cap: LineCap) -> Self {
        self.cap = cap;
        self
    }

    /// Builder helper setting [`Self::join`].
    #[must_use]
    pub const fn with_join(mut self, join: LineJoin) -> Self {
        self.join = join;
        self
    }

    /// Builder helper setting [`Self::miter_limit`].
    #[must_use]
    pub const fn with_miter_limit(mut self, miter_limit: f32) -> Self {
        self.miter_limit = miter_limit;
        self
    }

    /// Builder helper setting [`Self::dash`].
    #[must_use]
    pub const fn with_dash(mut self, dash: DashPattern) -> Self {
        self.dash = dash;
        self
    }

    pub(crate) fn sanitized_miter_limit(self) -> f32 {
        if self.miter_limit.is_finite() {
            self.miter_limit.clamp(1.0, 32.0)
        } else {
            4.0
        }
    }
}

/// A compact 24-byte split-precision 2D vertex for 1 px lines and filled triangles.
///
/// Picking identifiers live in an optional parallel `[u32; 2]` stream so color passes pay zero
/// picking bandwidth overhead.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq)]
pub struct Vertex2D {
    /// High `f32` part of world position.
    pub hi: [f32; 2],
    /// Low `f32` remainder of world position.
    pub lo: [f32; 2],
    /// RGBA color bytes (pre-linearized if targeting an `*Srgb` attachment).
    pub color: [u8; 4],
    /// Reversed-Z depth in `(0.0, 1.0]`: higher values are nearer and stay on top.
    pub depth: f32,
}

impl Vertex2D {
    /// Constructs a split-precision 2D vertex from `f64` world coordinates.
    #[must_use]
    pub fn new(pos: Vec2, color: [u8; 4], linear: bool, depth: f32) -> Self {
        let (hi, lo) = split2(pos);
        Self {
            hi,
            lo,
            color: if linear { to_linear(color) } else { color },
            depth,
        }
    }
}

/// One corner of an analytic-AA screen-space wide line segment or join quad (`6` vertices per
/// primitive, 68 bytes each).
///
/// For segment quads, `(a_hi, a_lo)` and `(b_hi, b_lo)` hold split `hi/lo` endpoints.
/// For GPU join quads (`caps_flags & WIDE_FLAG_JOIN != 0`), `(a_hi, a_lo)` holds the split `hi/lo`
/// corner vertex while `b_hi` and `b_lo` hold incoming/outgoing unit tangent vectors.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, PartialEq)]
pub struct WideVertex2D {
    /// High `f32` part of segment start `a` (or join corner vertex).
    pub a_hi: [f32; 2],
    /// Low `f32` remainder of segment start `a` (or join corner vertex).
    pub a_lo: [f32; 2],
    /// High `f32` part of segment end `b` (or incoming unit tangent for join quads).
    pub b_hi: [f32; 2],
    /// Low `f32` remainder of segment end `b` (or outgoing unit tangent for join quads).
    pub b_lo: [f32; 2],
    /// Corner selector: `x ∈ {0, 1}` selects start/end (or inner/outer for joins), `y ∈ {-1, 1}`
    /// selects lateral side.
    pub corner: [f32; 2],
    /// Stroke width in logical screen points.
    pub width: f32,
    /// RGBA color bytes.
    pub color: [u8; 4],
    /// Reversed-Z depth in `(0.0, 1.0]`.
    pub depth: f32,
    /// Cumulative world-space arc length offset at segment start `a` (or join corner).
    pub dash_offset: f32,
    /// `[dash_len, gap_len]` (in logical points or world units; `[0, 0]` for solid). For miter
    /// joins when solid, `x` stays `0`; miter limit is encoded via `dash_len_gap` or bitfield.
    pub dash_len_gap: [f32; 2],
    /// Packed cap/join/dash flags:
    /// - bits `0..2`: start cap (`0=Butt`, `1=Round`, `2=Square`, `3=Seamless`)
    /// - bits `2..4`: end cap (`0=Butt`, `1=Round`, `2=Square`, `3=Seamless`)
    /// - bit `4`: join quad mode (`WIDE_FLAG_JOIN`)
    /// - bit `5`: world-space dash units (`WIDE_FLAG_WORLD_DASH`)
    /// - bits `6..8`: join kind (`0=Bevel`, `1=Miter`, `2=Round`)
    /// - bits `8..16`: quantized miter limit (`round(miter_limit * 8.0)`, clamped `8..=255`).
    pub caps_flags: u32,
}

impl WideVertex2D {
    /// Returns `true` if this vertex belongs to a GPU corner join quad rather than a segment.
    #[must_use]
    pub const fn is_join(&self) -> bool {
        (self.caps_flags & WIDE_FLAG_JOIN) != 0
    }
}

/// Styling attributes shared by 2D mesh builders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawStyle2D {
    /// RGBA color bytes.
    pub color: [u8; 4],
    /// Convert sRGB color bytes to linear (set `true` when targeting `*Srgb` attachments).
    pub linear: bool,
    /// Reversed-Z depth in `(0.0, 1.0]` (use [`order_to_depth`]; higher draws on top).
    pub depth: f32,
    /// 64-bit picking ID (use [`PickId::NONE`] for non-pickable helpers/overlays).
    pub pick_id: PickId,
}

impl DrawStyle2D {
    /// Creates a new 2D draw style.
    #[must_use]
    pub const fn new(color: [u8; 4], linear: bool, depth: f32, pick_id: PickId) -> Self {
        Self {
            color,
            linear,
            depth,
            pick_id,
        }
    }
}

/// Appends the 6 vertices of an analytic-AA screen-space wide line segment from `a` to `b`
/// with square caps and solid stroke.
///
/// Returns `true` if the segment was valid and 6 vertices were pushed.
pub fn push_wide_segment(
    out: &mut Vec<WideVertex2D>,
    a: Vec2,
    b: Vec2,
    width_pt: f32,
    style: DrawStyle2D,
) -> bool {
    push_wide_segment_internal(
        out,
        a,
        b,
        width_pt,
        LineCap::Square as u32,
        LineCap::Square as u32,
        0.0,
        DashPattern::Solid,
        style,
    )
}

/// Appends the 6 vertices of a styled analytic-AA wide segment from `a` to `b` with configurable
/// start/end caps and dash pattern.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_wide_segment_internal(
    out: &mut Vec<WideVertex2D>,
    a: Vec2,
    b: Vec2,
    width_pt: f32,
    start_cap: u32,
    end_cap: u32,
    dash_offset_world: f64,
    dash: DashPattern,
    style: DrawStyle2D,
) -> bool {
    if !a.is_finite()
        || !b.is_finite()
        || a == b
        || !width_pt.is_finite()
        || width_pt <= 0.0
        || !style.depth.is_finite()
    {
        return false;
    }
    let (a_hi, a_lo) = split2(a);
    let (b_hi, b_lo) = split2(b);
    let color = if style.linear {
        to_linear(style.color)
    } else {
        style.color
    };
    let (dash_len_gap, world_dash) = dash.encode();
    let dash_offset = if world_dash && dash_len_gap[0] > 0.0 && dash_len_gap[1] > 0.0 {
        let period = f64::from(dash_len_gap[0]) + f64::from(dash_len_gap[1]);
        if period > 0.0 && dash_offset_world.is_finite() {
            dash_offset_world.rem_euclid(period) as f32
        } else {
            0.0
        }
    } else if dash_offset_world.is_finite() {
        dash_offset_world as f32
    } else {
        0.0
    };
    let mut caps_flags = (start_cap & 0b11) | ((end_cap & 0b11) << 2);
    if world_dash {
        caps_flags |= WIDE_FLAG_WORLD_DASH;
    }
    for corner in [
        [0.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ] {
        out.push(WideVertex2D {
            a_hi,
            a_lo,
            b_hi,
            b_lo,
            corner,
            width: width_pt,
            color,
            depth: style.depth,
            dash_offset,
            dash_len_gap,
            caps_flags,
        });
    }
    true
}

/// Appends the 6 vertices of a zero-overlap analytic-AA GPU corner join (`Bevel`, `Miter`, or
/// `Round`) at `vertex` between incoming unit tangent `dir_in` and outgoing unit tangent `dir_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_wide_join_internal(
    out: &mut Vec<WideVertex2D>,
    vertex: Vec2,
    dir_in: Vec2,
    dir_out: Vec2,
    stroke: StrokeStyle2D,
    dash_offset_world: f64,
    style: DrawStyle2D,
) -> bool {
    if !vertex.is_finite()
        || !dir_in.is_finite()
        || !dir_out.is_finite()
        || !stroke.width_pt.is_finite()
        || stroke.width_pt <= 0.0
        || !style.depth.is_finite()
    {
        return false;
    }
    let cross = dir_in.x * dir_out.y - dir_in.y * dir_out.x;
    if cross.abs() < 1e-4 {
        return false;
    }
    let (a_hi, a_lo) = split2(vertex);
    let color = if style.linear {
        to_linear(style.color)
    } else {
        style.color
    };
    let (dash_len_gap, world_dash) = stroke.dash.encode();
    let dash_offset = if world_dash && dash_len_gap[0] > 0.0 && dash_len_gap[1] > 0.0 {
        let period = f64::from(dash_len_gap[0]) + f64::from(dash_len_gap[1]);
        if period > 0.0 && dash_offset_world.is_finite() {
            dash_offset_world.rem_euclid(period) as f32
        } else {
            0.0
        }
    } else if dash_offset_world.is_finite() {
        dash_offset_world as f32
    } else {
        0.0
    };
    let miter_q = ((stroke.sanitized_miter_limit() * 8.0).round() as u32).clamp(8, 255);
    let mut caps_flags =
        WIDE_FLAG_JOIN | ((stroke.join as u32) << WIDE_JOIN_SHIFT) | (miter_q << 8);
    if world_dash {
        caps_flags |= WIDE_FLAG_WORLD_DASH;
    }
    let b_hi = [dir_in.x as f32, dir_in.y as f32];
    let b_lo = [dir_out.x as f32, dir_out.y as f32];
    for corner in [
        [0.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ] {
        out.push(WideVertex2D {
            a_hi,
            a_lo,
            b_hi,
            b_lo,
            corner,
            width: stroke.width_pt,
            color,
            depth: style.depth,
            dash_offset,
            dash_len_gap,
            caps_flags,
        });
    }
    true
}

/// Maps a 2D drawing order `order ∈ [0..=max_order]` into Reversed-Z depth `(0.0, 0.99]`.
///
/// Later orders produce larger depth values so `CompareFunction::GreaterEqual` keeps them on top,
/// leaving `0.0` for the cleared background and `(0.99, 1.0]` for highlights and overlays.
#[must_use]
pub fn order_to_depth(order: u32, max_order: u32) -> f32 {
    let denom = f64::from(max_order) + 2.0;
    (((f64::from(order) + 1.0) / denom) * 0.99) as f32
}

/// Converts sRGB `[r, g, b, a]` bytes into linear bytes for `*Srgb` render targets.
#[must_use]
pub fn to_linear([r, g, b, a]: [u8; 4]) -> [u8; 4] {
    let f = |c: u8| {
        let c = f32::from(c) / 255.0;
        let l = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        (l * 255.0).round().clamp(0.0, 255.0) as u8
    };
    [f(r), f(g), f(b), a]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_sizes_are_compact_and_aligned() {
        assert_eq!(std::mem::size_of::<Vertex2D>(), 24);
        assert_eq!(std::mem::size_of::<WideVertex2D>(), 68);
    }

    #[test]
    fn higher_order_maps_to_nearer_reverse_z_depth() {
        let d0 = order_to_depth(0, 100);
        let d50 = order_to_depth(50, 100);
        let d100 = order_to_depth(100, 100);
        assert!(d0 > 0.0);
        assert!(d50 > d0);
        assert!(d100 > d50);
        assert!(d100 <= 0.99);
    }
}
