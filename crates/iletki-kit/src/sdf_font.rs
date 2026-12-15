//! Zero-dependency clean-room analytical SDF technical font atlas and text layout engine.
//!
//! Generates an ISO-style technical CAD vector font (printable ASCII `32..=126` plus engineering
//! symbols `°`, `±`, `⌀`, `Ø`, `µ`, `²`, `³`, `×`, `→`, `⊥`, `∠`) directly from exact 2D line
//! segments and circular arcs into a compact `R8Unorm` single-channel signed distance field
//! (`512×256`, `128 KB`). Callers may also supply their own external SDF/MSDF atlas via
//! [`SdfFontAtlas::from_raw`].

use iletki_core::Vec2;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Metrics for a single glyph stored inside an [`SdfFontAtlas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphMetrics {
    /// Normalized UV rectangle `[u_min, v_min, u_max, v_max]` in the atlas texture.
    pub uv_rect: [f32; 4],
    /// Horizontal cursor advance in em units (relative to `font_size_px`).
    pub advance: f32,
    /// Horizontal bearing offset in em units.
    pub bearing_x: f32,
    /// Quad width in em units.
    pub width: f32,
    /// Quad height in em units.
    pub height: f32,
}

/// Positioned screen-space glyph quad produced by [`SdfFontAtlas::layout_text`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphQuad {
    /// Screen-space rectangle `[x_min, y_min, x_max, y_max]` in logical points (`+Y` down).
    pub rect: [f32; 4],
    /// Atlas UV rectangle `[u_min, v_min, u_max, v_max]`.
    pub uv_rect: [f32; 4],
}

/// Single-channel `R8Unorm` signed distance field font atlas (`>= 0.5` inside, `< 0.5` outside).
#[derive(Debug, Clone)]
pub struct SdfFontAtlas {
    width: u32,
    height: u32,
    spread_px: f32,
    data: Vec<u8>,
    ascii_metrics: [GlyphMetrics; 95],
    extra_glyphs: Vec<(char, GlyphMetrics)>,
    fallback: GlyphMetrics,
}

impl SdfFontAtlas {
    /// Builds the built-in zero-dependency CAD/engineering SDF font atlas (`512×256` `R8Unorm`,
    /// `128 KB`, 95 ASCII + 11 engineering symbols).
    #[must_use]
    pub fn cad_default() -> Self {
        const COLS: u32 = 16;
        const ROWS: u32 = 8;
        const CELL: u32 = 32;
        const W: u32 = COLS * CELL; // 512
        const H: u32 = ROWS * CELL; // 256
        const STROKE_R: f32 = 0.058;
        const SPREAD_NORM: f32 = 0.110;

        let mut data = vec![0u8; (W as usize) * (H as usize)];
        let default_m = GlyphMetrics {
            uv_rect: [0.0; 4],
            advance: 0.62,
            bearing_x: -0.14,
            width: 0.92,
            height: 1.0,
        };
        let mut ascii_metrics = [default_m; 95];
        let mut extra_glyphs = Vec::with_capacity(16);

        let mut rasterize = |slot: u32, ch: char| -> GlyphMetrics {
            let col = slot % COLS;
            let row = slot / COLS;
            let prims = glyph_primitives(ch);
            let x0 = col * CELL;
            let y0 = row * CELL;
            for ly in 0..CELL {
                let gy = (ly as f32 + 0.5) / (CELL as f32);
                let row_off = ((y0 + ly) * W + x0) as usize;
                for lx in 0..CELL {
                    let gx = (lx as f32 + 0.5) / (CELL as f32);
                    let mut d = 1e6_f32;
                    for prim in prims {
                        d = d.min(prim.distance(gx, gy));
                    }
                    let signed = d - STROKE_R;
                    let norm = (0.5 - signed / (2.0 * SPREAD_NORM)).clamp(0.0, 1.0);
                    let byte = (norm * 255.0).round() as u8;
                    if let Some(dst) = data.get_mut(row_off + lx as usize) {
                        *dst = byte;
                    }
                }
            }
            let u0 = (x0 as f32) / (W as f32);
            let v0 = (y0 as f32) / (H as f32);
            let u1 = ((x0 + CELL) as f32) / (W as f32);
            let v1 = ((y0 + CELL) as f32) / (H as f32);
            let advance = glyph_advance(ch);
            GlyphMetrics {
                uv_rect: [u0, v0, u1, v1],
                advance,
                bearing_x: (advance - 0.94) * 0.5,
                width: 0.94,
                height: 0.94,
            }
        };

        for idx in 0..95u32 {
            let ch = char::from((idx + 32) as u8);
            let m = rasterize(idx, ch);
            if let Some(slot) = ascii_metrics.get_mut(idx as usize) {
                *slot = m;
            }
        }
        let extras = ['°', '±', '⌀', 'Ø', 'µ', '²', '³', '×', '→', '⊥', '∠'];
        for (i, &ch) in extras.iter().enumerate() {
            let slot = 95 + (i as u32);
            let m = rasterize(slot, ch);
            extra_glyphs.push((ch, m));
        }

        let fallback = ascii_metrics
            .get((b'?' - 32) as usize)
            .copied()
            .unwrap_or(default_m);

        Self {
            width: W,
            height: H,
            spread_px: SPREAD_NORM * (CELL as f32),
            data,
            ascii_metrics,
            extra_glyphs,
            fallback,
        }
    }

    /// Creates an atlas from caller-supplied raw `R8Unorm` SDF bytes and glyph metrics.
    ///
    /// Returns `None` if dimensions are zero, `spread_px` is non-positive/non-finite, or
    /// `data.len() != width * height`.
    #[must_use]
    pub fn from_raw(
        width: u32,
        height: u32,
        spread_px: f32,
        data: Vec<u8>,
        ascii_metrics: [GlyphMetrics; 95],
        extra_glyphs: Vec<(char, GlyphMetrics)>,
    ) -> Option<Self> {
        let expected = (width as usize).checked_mul(height as usize)?;
        if width == 0
            || height == 0
            || !spread_px.is_finite()
            || spread_px <= 0.0
            || data.len() != expected
        {
            return None;
        }
        let fallback = ascii_metrics
            .get((b'?' - 32) as usize)
            .copied()
            .unwrap_or(GlyphMetrics {
                uv_rect: [0.0; 4],
                advance: 0.6,
                bearing_x: 0.0,
                width: 0.8,
                height: 1.0,
            });
        Some(Self {
            width,
            height,
            spread_px,
            data,
            ascii_metrics,
            extra_glyphs,
            fallback,
        })
    }

    /// Atlas texture width in texels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Atlas texture height in texels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Distance-field spread radius in texels.
    #[must_use]
    pub const fn spread_px(&self) -> f32 {
        self.spread_px
    }

    /// Tightly packed `R8Unorm` SDF texels (`width * height` bytes).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Looks up metrics for character `ch`, falling back to `'?'` for unsupported codepoints.
    #[must_use]
    pub fn glyph(&self, ch: char) -> GlyphMetrics {
        let code = ch as u32;
        if (32..=126).contains(&code)
            && let Some(&m) = self.ascii_metrics.get((code - 32) as usize)
        {
            return m;
        }
        if let Some((_, m)) = self.extra_glyphs.iter().find(|(c, _)| *c == ch) {
            return *m;
        }
        self.fallback
    }

    /// Measures single-line `text` extent `(width, height)` in logical points at `font_size_px`.
    #[must_use]
    pub fn measure_text(&self, text: &str, font_size_px: f32) -> Vec2 {
        if !font_size_px.is_finite() || font_size_px <= 0.0 {
            return Vec2::ZERO;
        }
        let mut width = 0.0_f64;
        for ch in text.chars() {
            width += f64::from(self.glyph(ch).advance * font_size_px);
        }
        Vec2::new(width, f64::from(font_size_px))
    }

    /// Lays out single-line `text` starting at top-left `origin_px` (`+Y` down) into `out`.
    pub fn layout_text(
        &self,
        text: &str,
        origin_px: Vec2,
        font_size_px: f32,
        out: &mut Vec<GlyphQuad>,
    ) {
        if !origin_px.is_finite() || !font_size_px.is_finite() || font_size_px <= 0.0 {
            return;
        }
        let mut cursor_x = origin_px.x as f32;
        let top_y = origin_px.y as f32;
        for ch in text.chars() {
            let m = self.glyph(ch);
            if ch != ' ' {
                let x0 = cursor_x + m.bearing_x * font_size_px;
                let y0 = top_y + (1.0 - m.height) * 0.5 * font_size_px;
                out.push(GlyphQuad {
                    rect: [
                        x0,
                        y0,
                        x0 + m.width * font_size_px,
                        y0 + m.height * font_size_px,
                    ],
                    uv_rect: m.uv_rect,
                });
            }
            cursor_x += m.advance * font_size_px;
        }
    }
}

#[derive(Clone, Copy)]
enum StrokePrim {
    /// Line segment from `(x0, y0)` to `(x1, y1)` in normalized `[0, 1]^2` glyph cell space.
    Seg(f32, f32, f32, f32),
    /// Circular arc centered at `(cx, cy)` with radius `r`, spanning `a0..=a1` radians
    /// (`0` = `+X`, `+π/2` = `+Y` downward).
    Arc(f32, f32, f32, f32, f32),
    /// Solid dot centered at `(cx, cy)` with extra radius `r`.
    Dot(f32, f32, f32),
}

impl StrokePrim {
    #[inline]
    fn distance(self, px: f32, py: f32) -> f32 {
        match self {
            Self::Seg(x0, y0, x1, y1) => {
                let ax = px - x0;
                let ay = py - y0;
                let bx = x1 - x0;
                let by = y1 - y0;
                let denom = bx * bx + by * by;
                let h = if denom > 1e-8 {
                    ((ax * bx + ay * by) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (ax - bx * h).hypot(ay - by * h)
            }
            Self::Arc(cx, cy, r, a0, a1) => {
                let dx = px - cx;
                let dy = py - cy;
                let span = a1 - a0;
                if span >= TAU - 1e-4 {
                    return (dx.hypot(dy) - r).abs();
                }
                let ang = dy.atan2(dx);
                let delta = (ang - a0).rem_euclid(TAU);
                if delta <= span {
                    (dx.hypot(dy) - r).abs()
                } else {
                    let e0x = cx + r * a0.cos();
                    let e0y = cy + r * a0.sin();
                    let e1x = cx + r * a1.cos();
                    let e1y = cy + r * a1.sin();
                    (px - e0x).hypot(py - e0y).min((px - e1x).hypot(py - e1y))
                }
            }
            Self::Dot(cx, cy, r) => ((px - cx).hypot(py - cy) - r).max(0.0),
        }
    }
}

fn glyph_advance(ch: char) -> f32 {
    match ch {
        ' ' => 0.38,
        'i' | 'l' | '!' | '.' | ',' | ':' | ';' | '\'' | '|' => 0.34,
        'I' | 'j' | 't' | 'f' | 'r' | '(' | ')' | '[' | ']' | '1' | '°' | '²' | '³' => 0.46,
        'm' | 'w' | 'M' | 'W' | '@' | '%' | '⌀' | 'Ø' | '→' => 0.72,
        _ => 0.60,
    }
}

use StrokePrim::{Arc, Dot, Seg};

// Normalized glyph box: cap top = 0.16, x-height = 0.38, midline = 0.48, baseline = 0.80,
// descender = 0.92; left = 0.25, center = 0.50, right = 0.75.
#[allow(clippy::too_many_lines)]
fn glyph_primitives(ch: char) -> &'static [StrokePrim] {
    match ch {
        ' ' => &[],
        '!' => &[Seg(0.50, 0.16, 0.50, 0.62), Dot(0.50, 0.78, 0.02)],
        '"' => &[Seg(0.40, 0.16, 0.40, 0.32), Seg(0.60, 0.16, 0.60, 0.32)],
        '#' => &[
            Seg(0.38, 0.18, 0.32, 0.80),
            Seg(0.66, 0.18, 0.60, 0.80),
            Seg(0.24, 0.38, 0.76, 0.38),
            Seg(0.22, 0.60, 0.74, 0.60),
        ],
        '$' => &[
            Seg(0.50, 0.12, 0.50, 0.86),
            Arc(0.50, 0.34, 0.15, PI * 0.5, PI * 1.92),
            Arc(0.50, 0.63, 0.15, -PI * 0.5, PI * 0.92),
        ],
        '%' => &[
            Seg(0.72, 0.18, 0.28, 0.80),
            Arc(0.32, 0.28, 0.10, 0.0, TAU),
            Arc(0.68, 0.70, 0.10, 0.0, TAU),
        ],
        '&' => &[
            Arc(0.46, 0.30, 0.13, 0.0, TAU),
            Arc(0.44, 0.64, 0.16, 0.15, PI * 1.6),
            Seg(0.40, 0.44, 0.74, 0.80),
            Seg(0.72, 0.52, 0.54, 0.76),
        ],
        '\'' => &[Seg(0.50, 0.16, 0.50, 0.32)],
        '(' => &[Arc(0.72, 0.48, 0.34, PI * 0.72, PI * 1.28)],
        ')' => &[Arc(0.28, 0.48, 0.34, -PI * 0.28, PI * 0.28)],
        '*' => &[
            Seg(0.50, 0.28, 0.50, 0.64),
            Seg(0.34, 0.36, 0.66, 0.56),
            Seg(0.66, 0.36, 0.34, 0.56),
        ],
        '+' => &[Seg(0.50, 0.30, 0.50, 0.68), Seg(0.30, 0.49, 0.70, 0.49)],
        ',' => &[Dot(0.50, 0.76, 0.015), Seg(0.50, 0.78, 0.44, 0.88)],
        '-' => &[Seg(0.30, 0.50, 0.70, 0.50)],
        '.' => &[Dot(0.50, 0.78, 0.025)],
        '/' => &[Seg(0.68, 0.16, 0.32, 0.82)],
        '0' => &[
            Arc(0.50, 0.38, 0.22, PI, TAU),
            Arc(0.50, 0.58, 0.22, 0.0, PI),
            Seg(0.28, 0.38, 0.28, 0.58),
            Seg(0.72, 0.38, 0.72, 0.58),
            Seg(0.36, 0.66, 0.64, 0.30),
        ],
        '1' => &[
            Seg(0.38, 0.28, 0.52, 0.16),
            Seg(0.52, 0.16, 0.52, 0.80),
            Seg(0.34, 0.80, 0.68, 0.80),
        ],
        '2' => &[
            Arc(0.50, 0.34, 0.18, PI * 1.05, TAU + 0.18),
            Seg(0.67, 0.38, 0.28, 0.80),
            Seg(0.28, 0.80, 0.72, 0.80),
        ],
        '3' => &[
            Arc(0.49, 0.32, 0.16, PI * 1.15, TAU + FRAC_PI_2),
            Arc(0.49, 0.64, 0.16, -FRAC_PI_2, PI * 0.88),
        ],
        '4' => &[
            Seg(0.62, 0.80, 0.62, 0.16),
            Seg(0.62, 0.16, 0.26, 0.58),
            Seg(0.26, 0.58, 0.74, 0.58),
        ],
        '5' => &[
            Seg(0.68, 0.16, 0.32, 0.16),
            Seg(0.32, 0.16, 0.30, 0.44),
            Seg(0.30, 0.44, 0.50, 0.44),
            Arc(0.50, 0.62, 0.18, -FRAC_PI_2, PI * 0.85),
        ],
        '6' => &[
            Arc(0.50, 0.36, 0.20, PI, PI * 1.85),
            Seg(0.30, 0.36, 0.30, 0.61),
            Arc(0.50, 0.61, 0.19, 0.0, TAU),
        ],
        '7' => &[Seg(0.28, 0.16, 0.72, 0.16), Seg(0.72, 0.16, 0.40, 0.80)],
        '8' => &[
            Arc(0.50, 0.32, 0.16, 0.0, TAU),
            Arc(0.50, 0.63, 0.17, 0.0, TAU),
        ],
        '9' => &[
            Arc(0.50, 0.35, 0.19, 0.0, TAU),
            Seg(0.69, 0.35, 0.69, 0.60),
            Arc(0.49, 0.60, 0.20, 0.0, PI * 0.85),
        ],
        ':' => &[Dot(0.50, 0.38, 0.025), Dot(0.50, 0.74, 0.025)],
        ';' => &[
            Dot(0.50, 0.38, 0.025),
            Dot(0.50, 0.74, 0.015),
            Seg(0.50, 0.76, 0.44, 0.88),
        ],
        '<' => &[Seg(0.68, 0.28, 0.30, 0.50), Seg(0.30, 0.50, 0.68, 0.72)],
        '=' => &[Seg(0.28, 0.40, 0.72, 0.40), Seg(0.28, 0.60, 0.72, 0.60)],
        '>' => &[Seg(0.32, 0.28, 0.70, 0.50), Seg(0.70, 0.50, 0.32, 0.72)],
        '?' => &[
            Arc(0.50, 0.31, 0.15, PI * 1.1, TAU + FRAC_PI_2),
            Seg(0.50, 0.46, 0.50, 0.60),
            Dot(0.50, 0.78, 0.022),
        ],
        '@' => &[
            Arc(0.50, 0.50, 0.14, 0.0, TAU),
            Seg(0.64, 0.36, 0.64, 0.62),
            Arc(0.50, 0.50, 0.28, 0.4, TAU),
        ],
        'A' => &[
            Seg(0.24, 0.80, 0.50, 0.16),
            Seg(0.50, 0.16, 0.76, 0.80),
            Seg(0.34, 0.58, 0.66, 0.58),
        ],
        'B' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.28, 0.16, 0.54, 0.16),
            Seg(0.28, 0.47, 0.54, 0.47),
            Seg(0.28, 0.80, 0.56, 0.80),
            Arc(0.54, 0.315, 0.155, -FRAC_PI_2, FRAC_PI_2),
            Arc(0.56, 0.635, 0.165, -FRAC_PI_2, FRAC_PI_2),
        ],
        'C' => &[
            Arc(0.52, 0.38, 0.22, PI, PI * 1.82),
            Arc(0.52, 0.58, 0.22, PI * 0.18, PI),
            Seg(0.30, 0.38, 0.30, 0.58),
        ],
        'D' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.28, 0.16, 0.48, 0.16),
            Seg(0.28, 0.80, 0.48, 0.80),
            Arc(0.48, 0.40, 0.24, -FRAC_PI_2, 0.0),
            Arc(0.48, 0.56, 0.24, 0.0, FRAC_PI_2),
            Seg(0.72, 0.40, 0.72, 0.56),
        ],
        'E' => &[
            Seg(0.30, 0.16, 0.30, 0.80),
            Seg(0.30, 0.16, 0.72, 0.16),
            Seg(0.30, 0.47, 0.64, 0.47),
            Seg(0.30, 0.80, 0.72, 0.80),
        ],
        'F' => &[
            Seg(0.30, 0.16, 0.30, 0.80),
            Seg(0.30, 0.16, 0.72, 0.16),
            Seg(0.30, 0.48, 0.64, 0.48),
        ],
        'G' => &[
            Arc(0.51, 0.38, 0.22, PI, PI * 1.84),
            Arc(0.51, 0.58, 0.22, 0.0, PI),
            Seg(0.29, 0.38, 0.29, 0.58),
            Seg(0.73, 0.58, 0.73, 0.50),
            Seg(0.54, 0.50, 0.73, 0.50),
        ],
        'H' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.72, 0.16, 0.72, 0.80),
            Seg(0.28, 0.48, 0.72, 0.48),
        ],
        'I' => &[
            Seg(0.38, 0.16, 0.62, 0.16),
            Seg(0.50, 0.16, 0.50, 0.80),
            Seg(0.38, 0.80, 0.62, 0.80),
        ],
        'J' => &[
            Seg(0.38, 0.16, 0.66, 0.16),
            Seg(0.62, 0.16, 0.62, 0.62),
            Arc(0.45, 0.62, 0.17, 0.0, PI * 0.90),
        ],
        'K' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.72, 0.16, 0.28, 0.52),
            Seg(0.42, 0.42, 0.74, 0.80),
        ],
        'L' => &[Seg(0.30, 0.16, 0.30, 0.80), Seg(0.30, 0.80, 0.72, 0.80)],
        'M' => &[
            Seg(0.22, 0.80, 0.22, 0.16),
            Seg(0.22, 0.16, 0.50, 0.56),
            Seg(0.50, 0.56, 0.78, 0.16),
            Seg(0.78, 0.16, 0.78, 0.80),
        ],
        'N' => &[
            Seg(0.28, 0.80, 0.28, 0.16),
            Seg(0.28, 0.16, 0.72, 0.80),
            Seg(0.72, 0.80, 0.72, 0.16),
        ],
        'O' => &[
            Arc(0.50, 0.38, 0.22, PI, TAU),
            Arc(0.50, 0.58, 0.22, 0.0, PI),
            Seg(0.28, 0.38, 0.28, 0.58),
            Seg(0.72, 0.38, 0.72, 0.58),
        ],
        'P' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.28, 0.16, 0.54, 0.16),
            Seg(0.28, 0.50, 0.54, 0.50),
            Arc(0.54, 0.33, 0.17, -FRAC_PI_2, FRAC_PI_2),
        ],
        'Q' => &[
            Arc(0.50, 0.38, 0.22, PI, TAU),
            Arc(0.50, 0.58, 0.22, 0.0, PI),
            Seg(0.28, 0.38, 0.28, 0.58),
            Seg(0.72, 0.38, 0.72, 0.58),
            Seg(0.54, 0.62, 0.76, 0.84),
        ],
        'R' => &[
            Seg(0.28, 0.16, 0.28, 0.80),
            Seg(0.28, 0.16, 0.54, 0.16),
            Seg(0.28, 0.49, 0.54, 0.49),
            Arc(0.54, 0.325, 0.165, -FRAC_PI_2, FRAC_PI_2),
            Seg(0.50, 0.49, 0.73, 0.80),
        ],
        'S' => &[
            Arc(0.50, 0.32, 0.16, FRAC_PI_2, PI * 1.90),
            Arc(0.50, 0.64, 0.16, -FRAC_PI_2, PI * 0.90),
        ],
        'T' => &[Seg(0.24, 0.16, 0.76, 0.16), Seg(0.50, 0.16, 0.50, 0.80)],
        'U' => &[
            Seg(0.28, 0.16, 0.28, 0.58),
            Seg(0.72, 0.16, 0.72, 0.58),
            Arc(0.50, 0.58, 0.22, 0.0, PI),
        ],
        'V' => &[Seg(0.24, 0.16, 0.50, 0.80), Seg(0.50, 0.80, 0.76, 0.16)],
        'W' => &[
            Seg(0.20, 0.16, 0.34, 0.80),
            Seg(0.34, 0.80, 0.50, 0.40),
            Seg(0.50, 0.40, 0.66, 0.80),
            Seg(0.66, 0.80, 0.80, 0.16),
        ],
        'X' => &[Seg(0.26, 0.16, 0.74, 0.80), Seg(0.74, 0.16, 0.26, 0.80)],
        'Y' => &[
            Seg(0.24, 0.16, 0.50, 0.48),
            Seg(0.76, 0.16, 0.50, 0.48),
            Seg(0.50, 0.48, 0.50, 0.80),
        ],
        'Z' => &[
            Seg(0.26, 0.16, 0.74, 0.16),
            Seg(0.74, 0.16, 0.26, 0.80),
            Seg(0.26, 0.80, 0.74, 0.80),
        ],
        '[' => &[
            Seg(0.60, 0.14, 0.42, 0.14),
            Seg(0.42, 0.14, 0.42, 0.84),
            Seg(0.42, 0.84, 0.60, 0.84),
        ],
        '\\' => &[Seg(0.32, 0.16, 0.68, 0.82)],
        ']' => &[
            Seg(0.40, 0.14, 0.58, 0.14),
            Seg(0.58, 0.14, 0.58, 0.84),
            Seg(0.58, 0.84, 0.40, 0.84),
        ],
        '^' => &[Seg(0.30, 0.42, 0.50, 0.18), Seg(0.50, 0.18, 0.70, 0.42)],
        '_' => &[Seg(0.24, 0.86, 0.76, 0.86)],
        '`' => &[Seg(0.44, 0.16, 0.56, 0.28)],
        'a' => &[
            Arc(0.50, 0.66, 0.14, 0.0, TAU),
            Seg(0.64, 0.46, 0.64, 0.80),
            Arc(0.49, 0.46, 0.15, PI * 1.15, TAU),
        ],
        'b' => &[
            Seg(0.30, 0.16, 0.30, 0.80),
            Arc(0.49, 0.60, 0.19, -FRAC_PI_2, FRAC_PI_2),
            Seg(0.30, 0.41, 0.49, 0.41),
            Seg(0.30, 0.79, 0.49, 0.79),
        ],
        'c' => &[Arc(0.52, 0.60, 0.19, PI * 0.22, PI * 1.78)],
        'd' => &[
            Seg(0.70, 0.16, 0.70, 0.80),
            Arc(0.51, 0.60, 0.19, FRAC_PI_2, PI * 1.5),
            Seg(0.51, 0.41, 0.70, 0.41),
            Seg(0.51, 0.79, 0.70, 0.79),
        ],
        'e' => &[
            Seg(0.32, 0.58, 0.69, 0.58),
            Arc(0.50, 0.60, 0.19, PI * 0.24, TAU),
        ],
        'f' => &[
            Arc(0.58, 0.28, 0.12, PI, PI * 1.75),
            Seg(0.46, 0.28, 0.46, 0.80),
            Seg(0.34, 0.44, 0.62, 0.44),
        ],
        'g' => &[
            Arc(0.50, 0.58, 0.17, 0.0, TAU),
            Seg(0.67, 0.41, 0.67, 0.80),
            Arc(0.50, 0.79, 0.17, 0.0, PI * 0.85),
        ],
        'h' => &[
            Seg(0.30, 0.16, 0.30, 0.80),
            Arc(0.49, 0.54, 0.19, PI, TAU),
            Seg(0.68, 0.54, 0.68, 0.80),
        ],
        'i' => &[Dot(0.50, 0.22, 0.022), Seg(0.50, 0.40, 0.50, 0.80)],
        'j' => &[
            Dot(0.54, 0.22, 0.022),
            Seg(0.54, 0.40, 0.54, 0.80),
            Arc(0.42, 0.80, 0.12, 0.0, PI * 0.85),
        ],
        'k' => &[
            Seg(0.30, 0.16, 0.30, 0.80),
            Seg(0.66, 0.40, 0.30, 0.62),
            Seg(0.44, 0.54, 0.68, 0.80),
        ],
        'l' => &[Seg(0.50, 0.16, 0.50, 0.80)],
        'm' => &[
            Seg(0.22, 0.40, 0.22, 0.80),
            Arc(0.36, 0.52, 0.14, PI, TAU),
            Seg(0.50, 0.52, 0.50, 0.80),
            Arc(0.64, 0.52, 0.14, PI, TAU),
            Seg(0.78, 0.52, 0.78, 0.80),
        ],
        'n' => &[
            Seg(0.30, 0.40, 0.30, 0.80),
            Arc(0.49, 0.54, 0.19, PI, TAU),
            Seg(0.68, 0.54, 0.68, 0.80),
        ],
        'o' => &[Arc(0.50, 0.60, 0.19, 0.0, TAU)],
        'p' => &[
            Seg(0.30, 0.40, 0.30, 0.92),
            Arc(0.49, 0.59, 0.19, -FRAC_PI_2, FRAC_PI_2),
            Seg(0.30, 0.40, 0.49, 0.40),
            Seg(0.30, 0.78, 0.49, 0.78),
        ],
        'q' => &[
            Seg(0.70, 0.40, 0.70, 0.92),
            Arc(0.51, 0.59, 0.19, FRAC_PI_2, PI * 1.5),
            Seg(0.51, 0.40, 0.70, 0.40),
            Seg(0.51, 0.78, 0.70, 0.78),
        ],
        'r' => &[
            Seg(0.36, 0.40, 0.36, 0.80),
            Arc(0.52, 0.54, 0.16, PI, PI * 1.78),
        ],
        's' => &[
            Arc(0.50, 0.50, 0.105, FRAC_PI_2, PI * 1.90),
            Arc(0.50, 0.70, 0.105, -FRAC_PI_2, PI * 0.90),
        ],
        't' => &[
            Seg(0.48, 0.22, 0.48, 0.72),
            Arc(0.58, 0.70, 0.10, PI * 0.3, PI),
            Seg(0.34, 0.40, 0.64, 0.40),
        ],
        'u' => &[
            Seg(0.31, 0.40, 0.31, 0.64),
            Arc(0.50, 0.62, 0.19, 0.0, PI),
            Seg(0.69, 0.40, 0.69, 0.80),
        ],
        'v' => &[Seg(0.28, 0.40, 0.50, 0.80), Seg(0.50, 0.80, 0.72, 0.40)],
        'w' => &[
            Seg(0.22, 0.40, 0.34, 0.80),
            Seg(0.34, 0.80, 0.50, 0.52),
            Seg(0.50, 0.52, 0.66, 0.80),
            Seg(0.66, 0.80, 0.78, 0.40),
        ],
        'x' => &[Seg(0.30, 0.40, 0.70, 0.80), Seg(0.70, 0.40, 0.30, 0.80)],
        'y' => &[Seg(0.30, 0.40, 0.50, 0.74), Seg(0.70, 0.40, 0.40, 0.92)],
        'z' => &[
            Seg(0.30, 0.40, 0.70, 0.40),
            Seg(0.70, 0.40, 0.30, 0.80),
            Seg(0.30, 0.80, 0.70, 0.80),
        ],
        '{' => &[
            Arc(0.62, 0.24, 0.12, PI, PI * 1.5),
            Seg(0.50, 0.24, 0.50, 0.42),
            Seg(0.50, 0.42, 0.40, 0.49),
            Seg(0.40, 0.49, 0.50, 0.56),
            Seg(0.50, 0.56, 0.50, 0.74),
            Arc(0.62, 0.74, 0.12, FRAC_PI_2, PI),
        ],
        '|' => &[Seg(0.50, 0.12, 0.50, 0.88)],
        '}' => &[
            Arc(0.38, 0.24, 0.12, -FRAC_PI_2, 0.0),
            Seg(0.50, 0.24, 0.50, 0.42),
            Seg(0.50, 0.42, 0.60, 0.49),
            Seg(0.60, 0.49, 0.50, 0.56),
            Seg(0.50, 0.56, 0.50, 0.74),
            Arc(0.38, 0.74, 0.12, 0.0, FRAC_PI_2),
        ],
        '~' => &[
            Arc(0.38, 0.54, 0.12, PI * 1.05, PI * 1.95),
            Arc(0.62, 0.46, 0.12, 0.05, PI * 0.95),
        ],
        // Engineering symbols
        '°' => &[Arc(0.50, 0.28, 0.11, 0.0, TAU)],
        '±' => &[
            Seg(0.50, 0.24, 0.50, 0.60),
            Seg(0.30, 0.42, 0.70, 0.42),
            Seg(0.30, 0.74, 0.70, 0.74),
        ],
        '⌀' | 'Ø' => &[Arc(0.50, 0.48, 0.22, 0.0, TAU), Seg(0.24, 0.78, 0.76, 0.18)],
        'µ' => &[
            Seg(0.30, 0.40, 0.30, 0.92),
            Arc(0.49, 0.62, 0.19, 0.0, PI),
            Seg(0.68, 0.40, 0.68, 0.80),
        ],
        '²' => &[
            Arc(0.50, 0.24, 0.11, PI * 1.1, TAU + 0.2),
            Seg(0.60, 0.28, 0.38, 0.48),
            Seg(0.38, 0.48, 0.64, 0.48),
        ],
        '³' => &[
            Arc(0.50, 0.22, 0.09, PI * 1.15, TAU + FRAC_PI_2),
            Arc(0.50, 0.40, 0.09, -FRAC_PI_2, PI * 0.88),
        ],
        '×' => &[Seg(0.32, 0.32, 0.68, 0.68), Seg(0.68, 0.32, 0.32, 0.68)],
        '→' => &[
            Seg(0.20, 0.50, 0.78, 0.50),
            Seg(0.58, 0.32, 0.78, 0.50),
            Seg(0.58, 0.68, 0.78, 0.50),
        ],
        '⊥' => &[Seg(0.26, 0.76, 0.74, 0.76), Seg(0.50, 0.22, 0.50, 0.76)],
        '∠' => &[
            Seg(0.72, 0.24, 0.26, 0.76),
            Seg(0.26, 0.76, 0.76, 0.76),
            Arc(0.26, 0.76, 0.26, -0.82, 0.0),
        ],
        _ => glyph_primitives('?'),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cad_default_atlas_builds_valid_sdf_and_layouts_engineering_text() {
        let atlas = SdfFontAtlas::cad_default();
        assert_eq!(atlas.width(), 512);
        assert_eq!(atlas.height(), 256);
        assert_eq!(atlas.data().len(), 512 * 256);
        assert!(atlas.data().iter().any(|&v| v >= 185));
        assert!(atlas.data().iter().any(|&v| v < 30));

        // Verify engineering symbols exist and carry distinct UV rects.
        let deg = atlas.glyph('°');
        let diam = atlas.glyph('⌀');
        let sq = atlas.glyph('²');
        assert_ne!(deg.uv_rect, diam.uv_rect);
        assert_ne!(deg.uv_rect, sq.uv_rect);

        let text = "⌀ 2.50 m / 90.0° / 12.0 m²";
        let size = atlas.measure_text(text, 16.0);
        assert!(size.x > 100.0 && (size.y - 16.0).abs() < 1e-6);

        let mut quads = Vec::new();
        atlas.layout_text(text, Vec2::new(10.0, 20.0), 16.0, &mut quads);
        assert_eq!(quads.len(), text.chars().filter(|&c| c != ' ').count());
    }

    #[test]
    fn from_raw_rejects_invalid_buffers() {
        let atlas = SdfFontAtlas::cad_default();
        assert!(
            SdfFontAtlas::from_raw(0, 16, 4.0, Vec::new(), atlas.ascii_metrics, Vec::new())
                .is_none()
        );
        assert!(
            SdfFontAtlas::from_raw(
                16,
                16,
                f32::NAN,
                vec![0; 256],
                atlas.ascii_metrics,
                Vec::new()
            )
            .is_none()
        );
        assert!(
            SdfFontAtlas::from_raw(16, 16, 4.0, vec![0; 10], atlas.ascii_metrics, Vec::new())
                .is_none()
        );
    }
}
