//! Clean-room Binary & ASCII STL loader with `f64` centroid anchoring.

use crate::types::{
    ImportedMesh, ImportedScene, IoError, MAX_IMPORT_VERTICES, read_f32_le, read_u32_le,
};
use iletki_core::{Bounds3, Vec3};

/// Loads a Binary or ASCII STL byte slice into an `f64`-anchored [`ImportedScene`].
///
/// Automatically disambiguates binary STLs whose 80-byte header happens to start with `"solid "`
/// by validating the exact binary record length `84 + 50 * triangle_count`.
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

    let mut world_tris: Vec<([Vec3; 3], Vec3)> = Vec::with_capacity(tri_count);
    let mut world_bounds = Bounds3::EMPTY;
    for t in 0..tri_count {
        let base = 84 + t * 50;
        let nx = f64::from(read_f32_le(bytes, base)?);
        let ny = f64::from(read_f32_le(bytes, base + 4)?);
        let nz = f64::from(read_f32_le(bytes, base + 8)?);
        let p0 = Vec3::new(
            f64::from(read_f32_le(bytes, base + 12)?),
            f64::from(read_f32_le(bytes, base + 16)?),
            f64::from(read_f32_le(bytes, base + 20)?),
        );
        let p1 = Vec3::new(
            f64::from(read_f32_le(bytes, base + 24)?),
            f64::from(read_f32_le(bytes, base + 28)?),
            f64::from(read_f32_le(bytes, base + 32)?),
        );
        let p2 = Vec3::new(
            f64::from(read_f32_le(bytes, base + 36)?),
            f64::from(read_f32_le(bytes, base + 40)?),
            f64::from(read_f32_le(bytes, base + 44)?),
        );
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        let geom_n = (p1 - p0).cross(p2 - p0).normalized();
        let file_n = Vec3::new(nx, ny, nz).normalized();
        let normal = geom_n.or(file_n).unwrap_or(Vec3::Z);
        world_bounds.include(p0);
        world_bounds.include(p1);
        world_bounds.include(p2);
        world_tris.push(([p0, p1, p2], normal));
    }

    let name = bytes
        .get(0..80)
        .and_then(|h| std::str::from_utf8(h).ok())
        .map(|s| {
            s.trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned()
        })
        .unwrap_or_default();

    Ok(build_scene_from_world_tris(name, &world_tris, world_bounds))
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
    let mesh = ImportedMesh {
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
}
