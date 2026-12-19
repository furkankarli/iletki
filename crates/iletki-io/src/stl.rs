//! Clean-room Binary & ASCII STL loader with `f64` centroid anchoring.

use crate::types::{ImportedMesh, ImportedScene, IoError, MAX_IMPORT_VERTICES, read_u32_le};
use crate::{par, solid};
use iletki_core::{Bounds3, Vec3};

/// Loads a Binary or ASCII STL byte slice into an `f64`-anchored [`ImportedScene`].
///
/// Automatically disambiguates binary STLs whose 80-byte header happens to start with `"solid "`
/// by validating the exact binary record length `84 + 50 * triangle_count`.
///
/// Triangles with non-finite corners are dropped, and bytes after the declared binary
/// triangles are ignored unless the header starts with `solid` (then the file is read as ASCII).
/// A file with no triangles is an error. See the crate README for the full sanitization table.
pub fn load_stl_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    if bytes.is_empty() {
        return Err(IoError::UnexpectedEof);
    }
    if is_binary_stl(bytes) {
        parse_binary_stl(bytes)
    } else {
        parse_ascii_stl(bytes)
    }
}

fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let Ok(tri_count) = read_u32_le(bytes, 80) else {
        return false;
    };
    let Some(expected) = (tri_count as usize)
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
    else {
        return false;
    };
    if expected == bytes.len() {
        return true;
    }
    !bytes.starts_with(b"solid")
}

fn parse_binary_stl(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    if bytes.len() < 84 {
        return Err(IoError::UnexpectedEof);
    }
    let tri_count = read_u32_le(bytes, 80)? as usize;
    if tri_count == 0 {
        return Err(IoError::InvalidFormat("STL contains no triangles"));
    }
    let vert_count = tri_count
        .checked_mul(3)
        .ok_or(IoError::LimitExceeded("STL vertex count overflow"))?;
    if vert_count > MAX_IMPORT_VERTICES {
        return Err(IoError::LimitExceeded("STL triangle count"));
    }
    let needed = tri_count
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .ok_or(IoError::LimitExceeded("STL byte size overflow"))?;
    if bytes.len() < needed {
        return Err(IoError::UnexpectedEof);
    }

    let records = bytes
        .get(84..needed)
        .ok_or(IoError::UnexpectedEof)?
        .as_chunks::<50>()
        .0;

    // Pass 1: world bounds and finite-triangle counts per chunk (merged in chunk order).
    let chunks: Vec<&[[u8; 50]]> = records.chunks(par::CHUNK).collect();
    let pass1 = par::run(chunks.clone(), |chunk| {
        let mut bounds = Bounds3::EMPTY;
        let mut count = 0usize;
        for rec in chunk {
            if let Some(tri) = binary_tri(rec) {
                for p in tri.corners {
                    bounds.include(p);
                }
                count += 1;
            }
        }
        (bounds, count)
    });
    let mut world_bounds = Bounds3::EMPTY;
    let mut counts = Vec::with_capacity(pass1.len());
    for part in pass1 {
        let (bounds, count) =
            part.ok_or(IoError::InvalidFormat("parallel decode did not complete"))?;
        world_bounds = world_bounds.union(bounds);
        counts.push(count);
    }
    let finite: usize = counts.iter().sum();
    let origin = world_bounds.center().unwrap_or(Vec3::ZERO);

    // Pass 2: each chunk writes its corners at its prefix offset.
    let corners = finite.saturating_mul(3);
    let mut positions = vec![[0.0_f32; 3]; corners];
    let mut normals = vec![[0.0_f32; 3]; corners];
    let mut jobs = Vec::with_capacity(chunks.len());
    let (mut pos_rest, mut norm_rest) = (positions.as_mut_slice(), normals.as_mut_slice());
    for (chunk, count) in chunks.into_iter().zip(counts) {
        let n = count
            .saturating_mul(3)
            .min(pos_rest.len())
            .min(norm_rest.len());
        let (pos, pr) = pos_rest.split_at_mut(n);
        let (norm, nr) = norm_rest.split_at_mut(n);
        pos_rest = pr;
        norm_rest = nr;
        jobs.push((chunk, pos, norm));
    }
    let pass2 = par::run(jobs, |(chunk, pos, norm)| {
        let mut local_bounds = Bounds3::EMPTY;
        let mut out = pos.iter_mut().zip(norm.iter_mut());
        for tri in chunk.iter().filter_map(binary_tri) {
            let nf = tri.normal().to_f32();
            for p in tri.corners {
                let local = p - origin;
                local_bounds.include(local);
                if let Some((dp, dn)) = out.next() {
                    *dp = local.to_f32();
                    *dn = nf;
                }
            }
        }
        local_bounds
    });
    let mut local_bounds = Bounds3::EMPTY;
    for part in pass2 {
        local_bounds = local_bounds
            .union(part.ok_or(IoError::InvalidFormat("parallel decode did not complete"))?);
    }

    let name = bytes
        .get(0..80)
        .and_then(|h| std::str::from_utf8(h).ok())
        .map(|s| {
            s.trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned()
        })
        .unwrap_or_default();

    Ok(scene(name, origin, positions, normals, local_bounds))
}

/// One finite binary STL triangle with its stored facet normal.
struct BinaryTri {
    corners: [Vec3; 3],
    file_normal: Vec3,
}

impl BinaryTri {
    /// Geometric normal, falling back to the stored normal for degenerate triangles.
    fn normal(&self) -> Vec3 {
        let [p0, p1, p2] = self.corners;
        (p1 - p0)
            .cross(p2 - p0)
            .normalized()
            .or_else(|| self.file_normal.normalized())
            .unwrap_or(Vec3::Z)
    }
}

/// Decodes a 50-byte binary STL record; `None` if any corner is not finite.
#[inline]
fn binary_tri(rec: &[u8; 50]) -> Option<BinaryTri> {
    let (floats, _) = rec.as_chunks::<4>();
    let mut v = [0.0_f64; 12];
    for (dst, src) in v.iter_mut().zip(floats) {
        *dst = f64::from(f32::from_le_bytes(*src));
    }
    let [nx, ny, nz, ax, ay, az, bx, by, bz, cx, cy, cz] = v;
    let corners = [
        Vec3::new(ax, ay, az),
        Vec3::new(bx, by, bz),
        Vec3::new(cx, cy, cz),
    ];
    corners.iter().all(|p| p.is_finite()).then_some(BinaryTri {
        corners,
        file_normal: Vec3::new(nx, ny, nz),
    })
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    let text = std::str::from_utf8(bytes).map_err(|_| IoError::InvalidUtf8)?;
    let mut name = String::new();
    let mut world_tris: Vec<([Vec3; 3], Vec3)> = Vec::new();
    let mut world_bounds = Bounds3::EMPTY;
    let mut cur_verts: Vec<Vec3> = Vec::with_capacity(3);
    let mut cur_normal = Vec3::Z;
    let mut saw_solid = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_whitespace();
        let Some(first) = tokens.next() else {
            continue;
        };
        if first.eq_ignore_ascii_case("solid") {
            saw_solid = true;
            if name.is_empty() {
                name = tokens.collect::<Vec<_>>().join(" ");
            }
        } else if first.eq_ignore_ascii_case("facet") {
            cur_verts.clear();
            if tokens
                .next()
                .is_some_and(|t| t.eq_ignore_ascii_case("normal"))
                && let (Some(x), Some(y), Some(z)) = (
                    tokens.next().and_then(|s| s.parse::<f64>().ok()),
                    tokens.next().and_then(|s| s.parse::<f64>().ok()),
                    tokens.next().and_then(|s| s.parse::<f64>().ok()),
                )
            {
                cur_normal = Vec3::new(x, y, z).normalized().unwrap_or(Vec3::Z);
            }
        } else if first.eq_ignore_ascii_case("vertex") {
            if let (Some(x), Some(y), Some(z)) = (
                tokens.next().and_then(|s| s.parse::<f64>().ok()),
                tokens.next().and_then(|s| s.parse::<f64>().ok()),
                tokens.next().and_then(|s| s.parse::<f64>().ok()),
            ) {
                let p = Vec3::new(x, y, z);
                if p.is_finite() {
                    cur_verts.push(p);
                }
            }
        } else if first.eq_ignore_ascii_case("endfacet") && cur_verts.len() >= 3 {
            let Some(&p0) = cur_verts.first() else {
                continue;
            };
            for pair in cur_verts.get(1..).unwrap_or(&[]).windows(2) {
                let [p1, p2] = pair else { continue };
                if world_tris.len().saturating_mul(3) >= MAX_IMPORT_VERTICES {
                    return Err(IoError::LimitExceeded("ASCII STL vertex limit"));
                }
                let n = (*p1 - p0)
                    .cross(*p2 - p0)
                    .normalized()
                    .unwrap_or(cur_normal);
                world_bounds.include(p0);
                world_bounds.include(*p1);
                world_bounds.include(*p2);
                world_tris.push(([p0, *p1, *p2], n));
            }
            cur_verts.clear();
        }
    }

    if !saw_solid && world_tris.is_empty() {
        return Err(IoError::InvalidHeader("expected binary or ASCII STL"));
    }
    if world_tris.is_empty() {
        return Err(IoError::InvalidFormat("STL contains no triangles"));
    }
    Ok(build_scene_from_world_tris(name, &world_tris, world_bounds))
}

fn build_scene_from_world_tris(
    name: String,
    world_tris: &[([Vec3; 3], Vec3)],
    world_bounds: Bounds3,
) -> ImportedScene {
    let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
    let mut positions = Vec::with_capacity(world_tris.len().saturating_mul(3));
    let mut normals = Vec::with_capacity(world_tris.len().saturating_mul(3));
    let mut local_bounds = Bounds3::EMPTY;
    for &(tri, n) in world_tris {
        let nf = n.to_f32();
        for p in tri {
            let local = p - origin;
            local_bounds.include(local);
            positions.push(local.to_f32());
            normals.push(nf);
        }
    }
    scene(name, origin, positions, normals, local_bounds)
}

fn scene(
    name: String,
    origin: Vec3,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    local_bounds: Bounds3,
) -> ImportedScene {
    let mut mesh = ImportedMesh {
        name,
        origin,
        positions,
        normals,
        uvs: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
        local_bounds,
        material_index: None,
        closed_solid: false,
    };
    mesh.closed_solid = solid::is_closed_solid(&mesh.positions, &mesh.indices);
    ImportedScene {
        meshes: vec![mesh],
        materials: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_ascii_and_binary_stl_including_solid_prefixed_binary() {
        let ascii = b"solid unit_tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 2 0\nendloop\nendfacet\nendsolid unit_tri\n";
        let scene = load_stl_bytes(ascii).expect("parse ASCII STL");
        assert_eq!(scene.total_triangles(), 1);
        assert_eq!(scene.meshes[0].name, "unit_tri");

        // Binary STL whose header deliberately begins with "solid " (famous CAD edge case!).
        let mut bin = vec![0u8; 84 + 50];
        bin[..6].copy_from_slice(b"solid ");
        bin[80..84].copy_from_slice(&1u32.to_le_bytes());
        let write_vec = |buf: &mut [u8], off: usize, v: [f32; 3]| {
            buf[off..off + 4].copy_from_slice(&v[0].to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&v[1].to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&v[2].to_le_bytes());
        };
        write_vec(&mut bin, 84, [0.0, 0.0, 1.0]);
        write_vec(&mut bin, 96, [100.0, 200.0, 5.0]);
        write_vec(&mut bin, 108, [102.0, 200.0, 5.0]);
        write_vec(&mut bin, 120, [100.0, 202.0, 5.0]);
        let bin_scene = load_stl_bytes(&bin).expect("parse binary STL");
        assert_eq!(bin_scene.total_triangles(), 1);
        assert!((bin_scene.meshes[0].origin.x - 101.0).abs() < 1e-6);

        // Truncated binary rejected cleanly without panicking.
        assert!(load_stl_bytes(&bin[..100]).is_err());
    }

    #[test]
    fn malformed_stl_inputs_return_errors_without_panicking() {
        let header = |count: u32, body: usize| {
            let mut b = vec![0u8; 84 + body];
            b[80..84].copy_from_slice(&count.to_le_bytes());
            b
        };
        // Zero triangles (binary and ASCII), declared count larger than the data, and a
        // declared count whose byte size overflows on 32-bit targets.
        for (name, bytes) in [
            ("binary zero triangles", header(0, 0)),
            ("declared count exceeds data", header(3, 100)),
            ("huge declared count", header(u32::MAX, 50)),
            (
                "ascii zero facets",
                b"solid empty\nendsolid empty\n".to_vec(),
            ),
            ("not stl", b"hello".to_vec()),
        ] {
            assert!(load_stl_bytes(&bytes).is_err(), "{name} must be rejected");
        }

        // A non-finite triangle is skipped; the finite one survives.
        let mut bin = header(2, 100);
        let put = |b: &mut Vec<u8>, off: usize, v: [f32; 3]| {
            for (k, f) in v.iter().enumerate() {
                b[off + k * 4..off + k * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
        };
        put(&mut bin, 96, [f32::NAN, 0.0, 0.0]);
        put(&mut bin, 146, [0.0, 0.0, 0.0]);
        put(&mut bin, 158, [1.0, 0.0, 0.0]);
        put(&mut bin, 170, [0.0, 1.0, 0.0]);
        let scene = load_stl_bytes(&bin).unwrap();
        assert_eq!(scene.total_triangles(), 1);
        assert!(
            scene.meshes[0]
                .positions
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        );
    }
}
