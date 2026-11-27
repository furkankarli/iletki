//! Compact `f64`-anchored PBR triangle meshes with normals, tangents, UVs, and 64-bit pick IDs.

use crate::material::PbrMaterialId;
use bytemuck::{Pod, Zeroable};
use iletki_core::{Bounds3, PickId, Vec3};

/// 52-byte PBR mesh vertex with position, normal, tangent (+ handedness), UV, and RGBA8 tint.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct PbrVertex {
    /// Local position relative to [`PbrMesh::origin`].
    pub position: [f32; 3],
    /// Unit surface normal.
    pub normal: [f32; 3],
    /// Tangent vector `(tx, ty, tz, handedness)` where `w` is `+1.0` or `-1.0`.
    pub tangent: [f32; 4],
    /// Texture coordinates `(u, v)`.
    pub uv: [f32; 2],
    /// Per-vertex sRGB RGBA8 tint (`[255, 255, 255, 255]` = untinted).
    pub color: [u8; 4],
}

impl Default for PbrVertex {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [255, 255, 255, 255],
        }
    }
}

impl PbrVertex {
    /// Constructs a PBR vertex with default tangent `[1, 0, 0, 1]` and white vertex color.
    #[must_use]
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv,
            color: [255, 255, 255, 255],
        }
    }
}

/// CPU-side `f64`-anchored PBR triangle mesh.
#[derive(Debug, Clone)]
pub struct PbrMesh {
    /// World-space `f64` origin; vertex positions are relative to `origin`.
    pub origin: Vec3,
    /// Mesh vertex stream.
    pub vertices: Vec<PbrVertex>,
    /// Optional 32-bit triangle index list (empty = unindexed triangle list).
    pub indices: Vec<u32>,
    /// Optional parallel 64-bit pick IDs (`[u32; 2]` per vertex, lazily allocated).
    pub pick_ids: Vec<[u32; 2]>,
    /// Chunk-local bounding box relative to [`PbrMesh::origin`].
    pub local_bounds: Bounds3,
    /// Material assigned to this mesh (`PbrMaterialId::DEFAULT` by default).
    pub material: PbrMaterialId,
    /// Whether this mesh is a watertight closed solid eligible for opt-in hardware backface and
    /// normal-cone culling when no section clip planes are active.
    pub closed_solid: bool,
    /// Per-axis local scale applied around [`PbrMesh::origin`] (default `[1.0, 1.0, 1.0]`).
    /// Negative scale components (mirrored solids) are handled safely during backface culling.
    pub scale: [f32; 3],
}

impl Default for PbrMesh {
    fn default() -> Self {
        Self::at_origin(Vec3::ZERO)
    }
}

impl PbrMesh {
    /// Creates an empty PBR mesh anchored at `origin`.
    #[must_use]
    pub fn at_origin(origin: Vec3) -> Self {
        Self {
            origin: if origin.is_finite() {
                origin
            } else {
                Vec3::ZERO
            },
            vertices: Vec::new(),
            indices: Vec::new(),
            pick_ids: Vec::new(),
            local_bounds: Bounds3::EMPTY,
            material: PbrMaterialId::DEFAULT,
            closed_solid: false,
            scale: [1.0, 1.0, 1.0],
        }
    }

    /// Builder-style helper assigning `material` to this mesh.
    #[must_use]
    pub const fn with_material(mut self, material: PbrMaterialId) -> Self {
        self.material = material;
        self
    }

    /// Builder-style helper marking this mesh as a watertight closed solid eligible for opt-in
    /// backface and normal-cone culling when no section clip planes are active.
    #[must_use]
    pub const fn with_closed_solid(mut self, closed_solid: bool) -> Self {
        self.closed_solid = closed_solid;
        self
    }

    /// Builder-style helper setting non-uniform or mirrored per-axis local scale.
    #[must_use]
    pub fn with_scale(mut self, scale: [f32; 3]) -> Self {
        self.scale = sanitize_scale(scale);
        self
    }

    /// Returns the world-space `f64` bounding box of this mesh (accounting for [`PbrMesh::scale`]).
    #[must_use]
    pub fn world_bounds(&self) -> Bounds3 {
        if self.local_bounds.is_empty() {
            Bounds3::EMPTY
        } else {
            let s = sanitize_scale(self.scale);
            let a = Vec3::new(
                self.local_bounds.min.x * f64::from(s[0]),
                self.local_bounds.min.y * f64::from(s[1]),
                self.local_bounds.min.z * f64::from(s[2]),
            );
            let b = Vec3::new(
                self.local_bounds.max.x * f64::from(s[0]),
                self.local_bounds.max.y * f64::from(s[1]),
                self.local_bounds.max.z * f64::from(s[2]),
            );
            Bounds3::from_corners(self.origin + a, self.origin + b)
        }
    }

    /// Returns `true` if no vertices have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    fn record_pick(&mut self, prev: usize, count: usize, pick_id: PickId) {
        if pick_id.is_none() && self.pick_ids.is_empty() {
            return;
        }
        if self.pick_ids.len() < prev {
            self.pick_ids.resize(prev, [0, 0]);
        }
        let packed = pick_id.to_rg32u();
        for _ in 0..count {
            self.pick_ids.push(packed);
        }
    }

    /// Pushes an indexed vertex and updates [`PbrMesh::local_bounds`].
    pub fn push_vertex(&mut self, vertex: PbrVertex, pick_id: PickId) -> u32 {
        let p = Vec3::new(
            f64::from(vertex.position[0]),
            f64::from(vertex.position[1]),
            f64::from(vertex.position[2]),
        );
        if p.is_finite() {
            self.local_bounds.include(p);
        }
        let prev = self.vertices.len();
        self.vertices.push(vertex);
        self.record_pick(prev, 1, pick_id);
        u32::try_from(prev).unwrap_or(0)
    }

    /// Appends an axis-aligned UV-mapped PBR box spanning `min..=max` with exact normals and
    /// orthonormal tangents.
    pub fn push_box(&mut self, min: Vec3, max: Vec3, pick_id: PickId) {
        let b = Bounds3::from_corners(min, max);
        if b.is_empty() {
            return;
        }
        let p000 = Vec3::new(b.min.x, b.min.y, b.min.z);
        let p100 = Vec3::new(b.max.x, b.min.y, b.min.z);
        let p110 = Vec3::new(b.max.x, b.max.y, b.min.z);
        let p010 = Vec3::new(b.min.x, b.max.y, b.min.z);
        let p001 = Vec3::new(b.min.x, b.min.y, b.max.z);
        let p101 = Vec3::new(b.max.x, b.min.y, b.max.z);
        let p111 = Vec3::new(b.max.x, b.max.y, b.max.z);
        let p011 = Vec3::new(b.min.x, b.max.y, b.max.z);

        let faces: [([Vec3; 4], [f32; 3], [f32; 4]); 6] = [
            (
                [p001, p101, p111, p011],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
            ),
            (
                [p010, p110, p100, p000],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0, 1.0],
            ),
            (
                [p100, p110, p111, p101],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ),
            (
                [p010, p000, p001, p011],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 1.0],
            ),
            (
                [p110, p010, p011, p111],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0, 1.0],
            ),
            (
                [p000, p100, p101, p001],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ),
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

        for (corners, n, t) in faces {
            let base = u32::try_from(self.vertices.len()).unwrap_or(0);
            for (c, uv) in corners.into_iter().zip(uvs) {
                self.push_vertex(
                    PbrVertex {
                        position: c.to_f32(),
                        normal: n,
                        tangent: t,
                        uv,
                        color: [255, 255, 255, 255],
                    },
                    pick_id,
                );
            }
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Appends a smooth, watertight UV sphere centered at `center` with analytic normals and
    /// tangents.
    pub fn push_uv_sphere(
        &mut self,
        center: Vec3,
        radius: f64,
        lat_steps: u32,
        lon_steps: u32,
        pick_id: PickId,
    ) {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let lat = lat_steps.clamp(4, 128);
        let lon = lon_steps.clamp(6, 256);
        let base = u32::try_from(self.vertices.len()).unwrap_or(0);
        let stride = lon + 1;

        for i in 0..=lat {
            let v = f64::from(i) / f64::from(lat);
            let phi = std::f64::consts::PI * v;
            let sp = phi.sin();
            let cp = phi.cos();
            for j in 0..=lon {
                let u = f64::from(j) / f64::from(lon);
                let theta = 2.0 * std::f64::consts::PI * u;
                let st = theta.sin();
                let ct = theta.cos();
                let nx = sp * ct;
                let ny = sp * st;
                let nz = cp;
                let pos = center + Vec3::new(radius * nx, radius * ny, radius * nz);
                let tx = -st;
                let ty = ct;
                self.push_vertex(
                    PbrVertex {
                        position: pos.to_f32(),
                        normal: [nx as f32, ny as f32, nz as f32],
                        tangent: [tx as f32, ty as f32, 0.0, 1.0],
                        uv: [u as f32, v as f32],
                        color: [255, 255, 255, 255],
                    },
                    pick_id,
                );
            }
        }

        for i in 0..lat {
            for j in 0..lon {
                let i00 = base + i * stride + j;
                let i10 = base + (i + 1) * stride + j;
                let i11 = base + (i + 1) * stride + j + 1;
                let i01 = base + i * stride + j + 1;
                if i + 1 < lat {
                    self.indices.extend_from_slice(&[i00, i10, i11]);
                }
                if i > 0 {
                    self.indices.extend_from_slice(&[i00, i11, i01]);
                }
            }
        }
    }

    /// Computes Gram-Schmidt orthonormal vertex tangents from triangle positions and UVs.
    pub fn compute_tangents(&mut self) {
        let count = self.vertices.len();
        if count == 0 {
            return;
        }
        let mut tan1 = vec![Vec3::ZERO; count];
        let mut tan2 = vec![Vec3::ZERO; count];

        let mut accumulate = |i0: usize, i1: usize, i2: usize| {
            let (Some(v0), Some(v1), Some(v2)) = (
                self.vertices.get(i0),
                self.vertices.get(i1),
                self.vertices.get(i2),
            ) else {
                return;
            };
            let p0 = Vec3::new(
                f64::from(v0.position[0]),
                f64::from(v0.position[1]),
                f64::from(v0.position[2]),
            );
            let p1 = Vec3::new(
                f64::from(v1.position[0]),
                f64::from(v1.position[1]),
                f64::from(v1.position[2]),
            );
            let p2 = Vec3::new(
                f64::from(v2.position[0]),
                f64::from(v2.position[1]),
                f64::from(v2.position[2]),
            );
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let du1 = f64::from(v1.uv[0] - v0.uv[0]);
            let dv1 = f64::from(v1.uv[1] - v0.uv[1]);
            let du2 = f64::from(v2.uv[0] - v0.uv[0]);
            let dv2 = f64::from(v2.uv[1] - v0.uv[1]);
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() <= 1e-12 || !det.is_finite() {
                return;
            }
            let r = 1.0 / det;
            let sdir = (e1 * dv2 - e2 * dv1) * r;
            let tdir = (e2 * du1 - e1 * du2) * r;
            for idx in [i0, i1, i2] {
                if let Some(t) = tan1.get_mut(idx) {
                    *t += sdir;
                }
                if let Some(b) = tan2.get_mut(idx) {
                    *b += tdir;
                }
            }
        };

        if !self.indices.is_empty() {
            let (tris, _) = self.indices.as_chunks::<3>();
            for &[a, b, c] in tris {
                accumulate(a as usize, b as usize, c as usize);
            }
        } else {
            let tri_count = count / 3;
            for t in 0..tri_count {
                accumulate(t * 3, t * 3 + 1, t * 3 + 2);
            }
        }

        for (idx, v) in self.vertices.iter_mut().enumerate() {
            let n = Vec3::new(
                f64::from(v.normal[0]),
                f64::from(v.normal[1]),
                f64::from(v.normal[2]),
            )
            .normalized()
            .unwrap_or(Vec3::Z);
            let t = tan1.get(idx).copied().unwrap_or(Vec3::ZERO);
            let b = tan2.get(idx).copied().unwrap_or(Vec3::ZERO);
            let ortho = (t - n * n.dot(t)).normalized().unwrap_or_else(|| {
                let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                ref_axis.cross(n).normalized().unwrap_or(Vec3::X)
            });
            let handed = if n.cross(ortho).dot(b) < 0.0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            let tf = ortho.to_f32();
            v.tangent = [tf[0], tf[1], tf[2], handed];
        }
    }
}

#[inline]
pub(crate) fn sanitize_scale(scale: [f32; 3]) -> [f32; 3] {
    let clean = |v: f32| if v.is_finite() && v != 0.0 { v } else { 1.0 };
    [clean(scale[0]), clean(scale[1]), clean(scale[2])]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbr_vertex_is_52_bytes_and_builders_generate_valid_tangents() {
        assert_eq!(std::mem::size_of::<PbrVertex>(), 52);
        let mut mesh = PbrMesh::at_origin(Vec3::ZERO);
        mesh.push_box(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            PickId::new(1, 1, 0),
        );
        mesh.compute_tangents();
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
        for v in &mesh.vertices {
            let n = Vec3::new(
                f64::from(v.normal[0]),
                f64::from(v.normal[1]),
                f64::from(v.normal[2]),
            );
            let t = Vec3::new(
                f64::from(v.tangent[0]),
                f64::from(v.tangent[1]),
                f64::from(v.tangent[2]),
            );
            assert!(n.dot(t).abs() < 1e-4);
            assert!((t.length() - 1.0).abs() < 1e-4);
        }
    }
}
