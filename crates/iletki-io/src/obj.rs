//! Clean-room Wavefront OBJ loader with `f64` vertex precision, UVs, normals, n-gon triangulation,
//! and `o`/`g` object splitting.

use crate::types::{ImportedMaterial, ImportedMesh, ImportedScene, IoError, MAX_IMPORT_VERTICES};
use iletki_core::{Bounds3, Vec3};
use std::collections::HashMap;

/// Loads a Wavefront `.obj` byte slice into an `f64`-anchored [`ImportedScene`].
pub fn load_obj_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    let text = std::str::from_utf8(bytes).map_err(|_| IoError::InvalidUtf8)?;
    let mut all_pos: Vec<Vec3> = Vec::new();
    let mut all_norm: Vec<Vec3> = Vec::new();
    let mut all_uv: Vec<[f32; 2]> = Vec::new();

    type RawObjTri = ([Vec3; 3], [Option<Vec3>; 3], [Option<[f32; 2]>; 3]);

    struct RawGroup {
        name: String,
        material_index: Option<usize>,
        tris: Vec<RawObjTri>,
    }

    let mut groups: Vec<RawGroup> = vec![RawGroup {
        name: String::from("default"),
        material_index: None,
        tris: Vec::new(),
    }];
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut active_mat: Option<usize> = None;
    let mut total_verts = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                if let (Some(x), Some(y), Some(z)) = (
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                ) {
                    let p = Vec3::new(x, y, z);
                    if p.is_finite() {
                        all_pos.push(p);
                    }
                }
            }
            "vn" => {
                if let (Some(x), Some(y), Some(z)) = (
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                    parts.next().and_then(|s| s.parse::<f64>().ok()),
                ) {
                    all_norm.push(Vec3::new(x, y, z).normalized().unwrap_or(Vec3::Z));
                }
            }
            "vt" => {
                if let (Some(u), Some(v)) = (
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                ) && u.is_finite()
                    && v.is_finite()
                {
                    all_uv.push([u, v]);
                }
            }
            "o" | "g" => {
                let name = parts.collect::<Vec<_>>().join(" ");
                let clean = if name.is_empty() {
                    String::from("group")
                } else {
                    name
                };
                if groups.last().is_some_and(|g| g.tris.is_empty()) {
                    if let Some(last) = groups.last_mut() {
                        last.name = clean;
                        last.material_index = active_mat;
                    }
                } else {
                    groups.push(RawGroup {
                        name: clean,
                        material_index: active_mat,
                        tris: Vec::new(),
                    });
                }
            }
            "usemtl" => {
                let name = parts.collect::<Vec<_>>().join(" ");
                let idx = if let Some(&existing) = mat_map.get(&name) {
                    existing
                } else {
                    let id = materials.len();
                    materials.push(ImportedMaterial {
                        name: name.clone(),
                        ..ImportedMaterial::default()
                    });
                    mat_map.insert(name, id);
                    id
                };
                active_mat = Some(idx);
                if let Some(last) = groups.last_mut() {
                    if last.tris.is_empty() {
                        last.material_index = active_mat;
                    } else {
                        let group_name = last.name.clone();
                        groups.push(RawGroup {
                            name: group_name,
                            material_index: active_mat,
                            tris: Vec::new(),
                        });
                    }
                }
            }
            "f" => {
                let mut poly: Vec<(Vec3, Option<Vec3>, Option<[f32; 2]>)> = Vec::new();
                for tok in parts {
                    let Some((vi, vti, vni)) = parse_face_token(tok) else {
                        continue;
                    };
                    let Some(&p) = resolve_obj_index(&all_pos, vi) else {
                        continue;
                    };
                    let uv = vti.and_then(|i| resolve_obj_index(&all_uv, i).copied());
                    let n = vni.and_then(|i| resolve_obj_index(&all_norm, i).copied());
                    poly.push((p, n, uv));
                }
                if poly.len() < 3 {
                    continue;
                }
                let Some(first) = poly.first().copied() else {
                    continue;
                };
                for pair in poly.get(1..).unwrap_or(&[]).windows(2) {
                    let [a, b] = pair else { continue };
                    total_verts = total_verts.saturating_add(3);
                    if total_verts > MAX_IMPORT_VERTICES {
                        return Err(IoError::LimitExceeded("OBJ vertex limit"));
                    }
                    if let Some(group) = groups.last_mut() {
                        group.tris.push((
                            [first.0, a.0, b.0],
                            [first.1, a.1, b.1],
                            [first.2, a.2, b.2],
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    let mut meshes = Vec::new();
    for g in groups {
        if g.tris.is_empty() {
            continue;
        }
        let mut world_bounds = Bounds3::EMPTY;
        let mut any_uv = false;
        for &(ps, _, uvs) in &g.tris {
            for p in ps {
                world_bounds.include(p);
            }
            any_uv |= uvs.iter().any(Option::is_some);
        }
        let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
        let vcount = g.tris.len().saturating_mul(3);
        let mut positions = Vec::with_capacity(vcount);
        let mut normals = Vec::with_capacity(vcount);
        let mut uvs = if any_uv {
            Vec::with_capacity(vcount)
        } else {
            Vec::new()
        };
        let mut local_bounds = Bounds3::EMPTY;
        for &(ps, ns, tcs) in &g.tris {
            let flat_n = (ps[1] - ps[0])
                .cross(ps[2] - ps[0])
                .normalized()
                .unwrap_or(Vec3::Z);
            for k in 0..3 {
                let p = ps.get(k).copied().unwrap_or(Vec3::ZERO);
                let local = p - origin;
                local_bounds.include(local);
                positions.push(local.to_f32());
                let n = ns.get(k).and_then(|o| *o).unwrap_or(flat_n);
                normals.push(n.to_f32());
                if any_uv {
                    uvs.push(tcs.get(k).and_then(|o| *o).unwrap_or([0.0, 0.0]));
                }
            }
        }
        meshes.push(ImportedMesh {
            name: g.name,
            origin,
            positions,
            normals,
            uvs,
            colors: Vec::new(),
            indices: Vec::new(),
            local_bounds,
            material_index: g.material_index,
            closed_solid: false,
        });
    }

    Ok(ImportedScene { meshes, materials })
}

fn parse_face_token(tok: &str) -> Option<(isize, Option<isize>, Option<isize>)> {
    let mut segs = tok.split('/');
    let vi: isize = segs.next()?.parse().ok()?;
    let vti = segs.next().and_then(|s| {
        if s.is_empty() {
            None
        } else {
            s.parse::<isize>().ok()
        }
    });
    let vni = segs.next().and_then(|s| {
        if s.is_empty() {
            None
        } else {
            s.parse::<isize>().ok()
        }
    });
    Some((vi, vti, vni))
}

fn resolve_obj_index<T>(slice: &[T], idx: isize) -> Option<&T> {
    if idx > 0 {
        slice.get((idx - 1) as usize)
    } else if idx < 0 {
        let back = idx.unsigned_abs();
        slice.len().checked_sub(back).and_then(|i| slice.get(i))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_obj_quads_negative_indices_uvs_and_utm_precision() {
        let obj = b"\
# UTM CAD quad
o floor_slab
usemtl concrete
v 661858.0 4491159.0 120.0
v 661860.0 4491159.0 120.0
v 661860.0 4491161.0 120.0
v 661858.0 4491161.0 120.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
f -4/-4 -3/-3 -2/-2 -1/-1
";
        let scene = load_obj_bytes(obj).expect("parse OBJ");
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "concrete");
        let m = &scene.meshes[0];
        assert_eq!(m.name, "floor_slab");
        assert_eq!(m.triangle_count(), 2);
        assert_eq!(m.uvs.len(), 6);
        assert!((m.origin.x - 661_859.0).abs() < 1e-6);
        assert!((m.origin.y - 4_491_160.0).abs() < 1e-6);
        assert!((m.normals[0][2] - 1.0).abs() < 1e-5);
    }
}
