//! Estimates how much opaque shading a scene wastes on fragments that later chunks cover, to decide
//! when the depth prepass pays off ([`iletki_wgpu::DepthPrepass::Auto`]).
//!
//! The estimate replays the chunks in submission order on a coarse screen grid. It only decides
//! which of two exact paths draws the frame, so an error costs speed, never pixels.

use crate::vertex::Vertex3D;
use iletki_core::{Bounds3, Mat4, Quat, Vec3, Vec4};

/// Scenes with more chunks than this keep the single pass (they are candidates for GPU culling).
pub(crate) const MAX_CHUNKS: usize = 1024;
/// Tiles of the screen grid per axis.
const GRID: usize = 16;
/// Triangles sampled per chunk for its surface area.
const AREA_SAMPLES: usize = 2048;
/// Most tiles the replay visits, so it stays far cheaper than a frame. The chunks after that count as
/// not wasting anything.
const MAX_TILES: usize = 128 * GRID * GRID;
/// Share of its screen rectangle a chunk must cover to count as hiding what lies behind it.
const OCCLUDER_COVER: f64 = 0.6;

/// Surface area of a triangle list projected along each axis, from evenly spaced triangles.
pub(crate) fn projected_areas(vertices: &[Vertex3D]) -> [f32; 3] {
    let triangles = vertices.as_chunks::<3>().0;
    // An odd step does not lock onto the two triangles of a quad.
    let step = (triangles.len() / AREA_SAMPLES).max(1) | 1;
    let mut sum = [0.0_f64; 3];
    let mut sampled = 0_usize;
    for [a, b, c] in triangles.iter().step_by(step) {
        let at = |v: &Vertex3D| {
            let [x, y, z] = v.position;
            Vec3::new(f64::from(x), f64::from(y), f64::from(z))
        };
        let a = at(a);
        let n = (at(b) - a).cross(at(c) - a);
        if n.is_finite() {
            for (sum, n) in sum.iter_mut().zip([n.x, n.y, n.z]) {
                *sum += n.abs() * 0.5;
            }
        }
        sampled += 1;
    }
    let scale = triangles.len() as f64 / sampled.max(1) as f64;
    sum.map(|s| (s * scale) as f32)
}

/// `areas` of a chunk turned by `rotation`, as an upper bound.
pub(crate) fn rotate_areas(areas: [f32; 3], rotation: Quat) -> [f64; 3] {
    let [x, y, z] = areas.map(f64::from);
    if rotation == Quat::IDENTITY {
        return [x, y, z];
    }
    let (x, y, z) = (
        rotation.rotate(Vec3::X) * x,
        rotation.rotate(Vec3::Y) * y,
        rotation.rotate(Vec3::Z) * z,
    );
    [
        x.x.abs() + y.x.abs() + z.x.abs(),
        x.y.abs() + y.y.abs() + z.y.abs(),
        x.z.abs() + y.z.abs() + z.z.abs(),
    ]
}

/// Smallest clip-space `w` in front of the camera.
const MIN_W: f64 = 1.0e-6;

/// Whether a depth prepass over `elements` vertices or indices costs less than shading `wasted_px`
/// hidden fragments. `was_on` is the last answer, which holds until the balance clearly turns.
///
/// Measured on an RTX 4050 and a Radeon 680M at 1920x1080 with 1 and 4 samples: a screen of hidden
/// fragments costs 0.04 to 0.14 ms and a million elements 0.05 to 0.15 ms. The prepass itself costs
/// about 0.1 ms, and pays off from 2.8 hidden screens for a few triangles. The rule asks for
/// more than that, so a scene it is wrong about loses nothing.
fn prepass_pays_off(wasted_px: f64, elements: u64, was_on: bool) -> bool {
    const SCREEN: f64 = 1920.0 * 1080.0;
    let needed = 3.0 + elements as f64 / 250_000.0;
    wasted_px / SCREEN > if was_on { needed * 0.75 } else { needed }
}

/// One chunk on the screen grid.
#[derive(Debug, Clone, Copy)]
struct Cover {
    /// Covered tiles: first and one past the last column, then row.
    tiles: [u8; 4],
    distance: f64,
    /// Share of the rectangle its triangles cover, at most 1.
    density: f64,
}

/// A chunk's world bounds and [`projected_areas`] in world axes.
#[derive(Debug, Clone, Copy)]
struct Item {
    center: Vec3,
    half: Vec3,
    radius: f64,
    areas: [f64; 3],
}

/// The chunks of a scene in submission order.
#[derive(Debug, Default)]
pub(crate) struct Overdraw {
    items: Vec<Item>,
    elements: u64,
    covers: Vec<Cover>,
    /// Tiles of all `covers`.
    tiles: usize,
}

impl Overdraw {
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.elements = 0;
    }

    /// Adds a chunk with world `bounds`, its vertices or indices, and its `areas` from
    /// [`projected_areas`] turned to world axes.
    pub(crate) fn push(&mut self, bounds: Bounds3, elements: u32, areas: [f64; 3]) {
        self.elements += u64::from(elements);
        let half = (bounds.max - bounds.min) * 0.5;
        let radius = half.dot(half).sqrt();
        if !bounds.is_empty() && radius.is_finite() {
            self.items.push(Item {
                center: bounds.min + half,
                half,
                radius,
                areas,
            });
        }
    }

    /// Whether the depth prepass pays off for a view of `pixels` ([`prepass_pays_off`]).
    pub(crate) fn pays_off(
        &mut self,
        camera: Vec3,
        view_proj: Mat4,
        pixels: f64,
        was_on: bool,
    ) -> bool {
        // Most scenes cannot waste enough even if every chunk hid behind the others.
        self.covers.clear();
        self.tiles = 0;
        if self.items.len() < 2
            || !prepass_pays_off(self.items.len() as f64 * pixels, self.elements, was_on)
        {
            return false;
        }
        let axis = |r: Vec4| Vec3::new(r.x, r.y, r.z);
        let rows = [0, 1, 3].map(|r| view_proj.row(r));
        let [x_len, y_len, w_len] = rows.map(|r| axis(r).dot(axis(r)).sqrt());
        let mut bound = 0.0;
        let items = std::mem::take(&mut self.items);
        let near = |item: &Item| {
            let c = item.center - camera;
            let [x, y, w] = rows.map(|r| axis(r).dot(c) + r.w);
            let far = w + item.radius * w_len;
            if far <= 0.0
                || x.abs() > far + item.radius * x_len
                || y.abs() > far + item.radius * y_len
            {
                return 0.0;
            }
            let w = (w - item.radius * w_len).max(MIN_W);
            // Half the size of the sphere in clip space, as a share of the screen.
            (item.radius * x_len / w).min(1.0) * (item.radius * y_len / w).min(1.0)
        };
        for item in &items {
            bound += near(item);
        }
        if prepass_pays_off(bound * pixels, self.elements, was_on) {
            for item in &items {
                if self.tiles >= MAX_TILES {
                    break;
                }
                // Less than a tile.
                if near(item) * (GRID * GRID) as f64 >= 1.0 {
                    self.cover(item, camera, view_proj);
                }
            }
        }
        self.items = items;
        prepass_pays_off(self.wasted_screens() * pixels, self.elements, was_on)
    }

    /// Lists what `item` covers of the screen grid.
    fn cover(&mut self, item: &Item, camera: Vec3, view_proj: Mat4) {
        let center = item.center - camera;
        let (lo, hi) = (center - item.half, center + item.half);
        let corners: [Vec4; 8] = std::array::from_fn(|corner| {
            let pick = |bit: usize, lo: f64, hi: f64| if corner & bit == 0 { lo } else { hi };
            view_proj.mul_vec4(Vec4::new(
                pick(1, lo.x, hi.x),
                pick(2, lo.y, hi.y),
                pick(4, lo.z, hi.z),
                1.0,
            ))
        });
        let mut rect = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut add = |x: f64, y: f64, w: f64| {
            let (x, y) = (x / w, y / w);
            let [x0, y0, x1, y1] = &mut rect;
            (*x0, *y0) = (x0.min(x), y0.min(y));
            (*x1, *y1) = (x1.max(x), y1.max(y));
        };
        for (index, a) in corners.iter().enumerate() {
            if a.w >= MIN_W {
                add(a.x, a.y, a.w);
            }
            // Cut the edges of the box where they pass behind the camera.
            for bit in [1, 2, 4] {
                if index & bit == 0
                    && let Some(b) = corners.get(index | bit)
                    && (a.w < MIN_W) != (b.w < MIN_W)
                {
                    let t = (MIN_W - a.w) / (b.w - a.w);
                    add(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, MIN_W);
                }
            }
        }
        let [x0, y0, x1, y1] = rect;
        let size = (x1 - x0) * (y1 - y0);
        // Silhouette of the box and of the triangles along the view direction: their ratio is the
        // density, whatever the projection.
        let extent = hi - lo;
        let silhouette = center.x.abs() * extent.y * extent.z
            + center.y.abs() * extent.x * extent.z
            + center.z.abs() * extent.x * extent.y;
        let [ax, ay, az] = item.areas;
        let surface = center.x.abs() * ax + center.y.abs() * ay + center.z.abs() * az;
        let density = surface / silhouette;
        if !(size.is_finite() && size > 0.0 && density.is_finite()) {
            return;
        }
        let tile = |ndc: f64| ((ndc * 0.5 + 0.5) * GRID as f64).clamp(0.0, GRID as f64);
        let (tx0, tx1) = (tile(x0).round() as u8, tile(x1).round() as u8);
        let (ty0, ty1) = (tile(y0).round() as u8, tile(y1).round() as u8);
        if tx0 >= tx1 || ty0 >= ty1 {
            // Smaller than a tile, or off screen.
            return;
        }
        self.tiles += usize::from(tx1 - tx0) * usize::from(ty1 - ty0);
        self.covers.push(Cover {
            tiles: [tx0, tx1, ty0, ty1],
            distance: iletki_wgpu::cull::bucket_distance_key(
                Bounds3::from_corners(lo, hi),
                Vec3::ZERO,
            )
            .0,
            density: density.min(1.0),
        });
    }

    /// Screens of fragments that submission order shades and nearer chunks then cover.
    fn wasted_screens(&self) -> f64 {
        let mut front = [[f64::INFINITY; GRID]; GRID];
        let mut drawn = 0.0;
        for cover in &self.covers {
            for front in tiles(&mut front, cover.tiles) {
                if cover.distance <= *front {
                    drawn += cover.density;
                    if cover.density >= OCCLUDER_COVER {
                        *front = cover.distance;
                    }
                }
            }
        }
        let mut needed = 0.0;
        for cover in &self.covers {
            for front in tiles(&mut front, cover.tiles) {
                if cover.distance <= *front {
                    needed += cover.density;
                }
            }
        }
        let screen = (GRID * GRID) as f64;
        (drawn - needed) / screen
    }
}

fn tiles(grid: &mut [[f64; GRID]; GRID], rect: [u8; 4]) -> impl Iterator<Item = &mut f64> {
    let [x0, x1, y0, y1] = rect.map(usize::from);
    grid.iter_mut()
        .take(y1)
        .skip(y0)
        .flat_map(move |row| row.iter_mut().take(x1).skip(x0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use iletki_core::Camera;

    /// Camera-relative sheets facing the camera, at the given distances along its view.
    fn wasted(distances: &[f64], fill: f64) -> f64 {
        let camera = Camera::perspective_3d(Vec3::ZERO, Vec3::Y, Vec3::Z, 0.8, 0.05);
        let size = iletki_core::Vec2::new(800.0, 600.0);
        let view_proj = camera.view_proj_relative(size);
        let mut overdraw = Overdraw::default();
        for &d in distances {
            let c = Vec3::Y * d;
            let half = Vec3::splat(d * 0.1);
            let bounds = Bounds3::from_corners(c - half, c + half);
            let face = (d * 0.2) * (d * 0.2) * fill;
            overdraw.push(bounds, 6, [face; 3]);
        }
        for item in overdraw.items.clone() {
            overdraw.cover(&item, Vec3::ZERO, view_proj);
        }
        overdraw.wasted_screens()
    }

    #[test]
    fn only_far_to_near_submission_wastes_shading() {
        let near_to_far: Vec<f64> = (1..=20).map(|i| 10.0 * 1.5_f64.powi(i)).collect();
        let far_to_near: Vec<f64> = near_to_far.iter().rev().copied().collect();
        assert_eq!(wasted(&near_to_far, 1.0), 0.0);
        let one = wasted(&[20.0, 10.0], 1.0);
        assert!(one > 0.0);
        assert!((wasted(&far_to_near, 1.0) - 19.0 * one).abs() < 1.0e-9);
    }

    #[test]
    fn the_replay_is_bounded() {
        let camera = Camera::perspective_3d(Vec3::ZERO, Vec3::Y, Vec3::Z, 0.8, 0.05);
        let view_proj = camera.view_proj_relative(iletki_core::Vec2::new(800.0, 600.0));
        let mut overdraw = Overdraw::default();
        for i in 0..MAX_CHUNKS {
            let c = Vec3::Y * (2000.0 - i as f64);
            let half = Vec3::new(4000.0, 0.1, 4000.0);
            let face = 8000.0 * 8000.0;
            overdraw.push(
                Bounds3::from_corners(c - half, c + half),
                6,
                [0.0, face, 0.0],
            );
        }
        assert!(overdraw.pays_off(Vec3::ZERO, view_proj, 2.0e6, false));
        assert!(
            overdraw.tiles <= MAX_TILES + GRID * GRID,
            "{}",
            overdraw.tiles
        );
        assert_eq!(overdraw.wasted_screens(), 127.0);
    }

    #[test]
    fn sparse_chunks_hide_nothing() {
        assert_eq!(wasted(&[40.0, 20.0, 10.0], 0.3), 0.0);
    }

    #[test]
    fn hostile_bounds_are_ignored() {
        let mut overdraw = Overdraw::default();
        for bounds in [
            Bounds3::EMPTY,
            Bounds3::from_corners(Vec3::splat(f64::NAN), Vec3::splat(1.0)),
            Bounds3::from_corners(Vec3::splat(-1.0e300), Vec3::splat(1.0e300)),
            Bounds3::from_corners(Vec3::ZERO, Vec3::ZERO),
        ] {
            overdraw.push(bounds, 3, [1.0, f64::NAN, 1.0]);
            overdraw.push(bounds, 3, [0.0; 3]);
        }
        assert!(!overdraw.pays_off(Vec3::ZERO, Mat4::IDENTITY, 1.0e9, true));
    }

    #[test]
    fn areas_of_a_sampled_grid_match_its_size() {
        let v = |x: f32, y: f32| Vertex3D {
            position: [x, y, 0.0],
            ..bytemuck::Zeroable::zeroed()
        };
        let mut mesh = Vec::new();
        for i in 0..100 {
            for j in 0..100 {
                let (x, y) = (i as f32, j as f32);
                mesh.extend([v(x, y), v(x + 1.0, y), v(x + 1.0, y + 1.0)]);
                mesh.extend([v(x, y), v(x + 1.0, y + 1.0), v(x, y + 1.0)]);
            }
        }
        let [x, y, z] = projected_areas(&mesh);
        assert_eq!((x, y), (0.0, 0.0));
        assert!((z - 10_000.0).abs() < 1.0, "{z}");
        assert_eq!(projected_areas(&[]), [0.0; 3]);
    }

    #[test]
    fn the_answer_holds_until_the_balance_clearly_turns() {
        let screen = 1920.0 * 1080.0;
        assert!(!prepass_pays_off(1.6 * screen, 144_000, false));
        assert!(prepass_pays_off(48.0 * screen, 2304, false));
        assert!(!prepass_pays_off(48.0 * screen, 16_000_000, false));
        assert!(!prepass_pays_off(2.8 * screen, 0, false));
        assert!(prepass_pays_off(2.8 * screen, 0, true));
        assert!(!prepass_pays_off(2.0 * screen, 0, true));
    }
}
