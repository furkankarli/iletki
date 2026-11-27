//! Clean-room Wavefront OBJ loader with `f64` vertex precision, UVs, normals, n-gon triangulation,
//! and `o`/`g` object splitting.
//!
//! ASCII lines are tokenized by a byte scanner with reused buffers (no per-line or per-face
//! allocation). Lines with non-ASCII bytes use `str` whitespace splitting so Unicode whitespace
//! keeps its meaning. Coordinates are still parsed by the standard library, so values are
//! identical to the straightforward implementation.

use crate::types::{ImportedMaterial, ImportedMesh, ImportedScene, IoError, MAX_IMPORT_VERTICES};
use iletki_core::{Bounds3, Vec3};
use std::collections::HashMap;

/// Corner index sentinel for an absent UV or normal.
const NONE: u32 = u32::MAX;
/// Placeholder for an unparsable or non-finite `v` / `vn` statement (keeps OBJ numbering).
const INVALID3: Vec3 = Vec3::new(f64::NAN, f64::NAN, f64::NAN);
/// Placeholder for an unparsable or non-finite `vt` statement (keeps OBJ numbering).
const INVALID2: [f32; 2] = [f32::NAN, f32::NAN];

/// One triangle as resolved corner indices: `[pos; 3]`, `[uv; 3]`, `[normal; 3]`.
#[derive(Clone, Copy)]
struct Tri {
    pos: [u32; 3],
    uv: [u32; 3],
    norm: [u32; 3],
}

struct RawGroup {
    name: String,
    material_index: Option<usize>,
    tris: Vec<Tri>,
}

/// `char::is_whitespace` restricted to ASCII (TAB, LF, VT, FF, CR, SPACE).
#[inline]
const fn is_ws(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
}

/// Splits one line into tokens: the byte scanner for ASCII lines, `str` splitting otherwise.
/// Matches `line.split('#').next().trim().split_whitespace()`.
fn tokenize<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let bytes = line.as_bytes();
    // One scan finds the comment start; only bytes before it need to be ASCII.
    let mut end = bytes.len();
    let mut ascii = true;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'#' {
            end = i;
            break;
        }
        ascii &= b.is_ascii();
    }
    if !ascii {
        let body = line.split('#').next().unwrap_or("").trim();
        out.extend(body.split_whitespace());
        return;
    }
    let mut rest = bytes.get(..end).unwrap_or_default();
    let mut offset = 0usize;
    while let Some(skip) = rest.iter().position(|&b| !is_ws(b)) {
        let after_ws = rest.get(skip..).unwrap_or_default();
        let len = after_ws
            .iter()
            .position(|&b| is_ws(b))
            .unwrap_or(after_ws.len());
        let start = offset + skip;
        // ASCII-only line: every byte offset is a char boundary.
        if let Some(tok) = line.get(start..start + len) {
            out.push(tok);
        }
        offset = start + len;
        rest = after_ws.get(len..).unwrap_or_default();
    }
}

/// `str::parse::<isize>` for ASCII digits with an optional sign, without UTF-8 dispatch.
#[inline]
fn parse_isize(s: &[u8]) -> Option<isize> {
    let (neg, digits) = match s {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, s),
    };
    if digits.is_empty() {
        return None;
    }
    let mut v: isize = 0;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        let digit = isize::from(d - b'0');
        v = v.checked_mul(10)?;
        v = if neg {
            v.checked_sub(digit)?
        } else {
            v.checked_add(digit)?
        };
    }
    Some(v)
}

/// Parses `v`, `v/vt`, `v//vn` or `v/vt/vn` (extra segments ignored, bad optional parts dropped).
fn parse_face_token(tok: &str) -> Option<(isize, Option<isize>, Option<isize>)> {
    let mut segs = tok.as_bytes().split(|&b| b == b'/');
    let vi = parse_isize(segs.next()?)?;
    let mut optional = || segs.next().filter(|s| !s.is_empty()).and_then(parse_isize);
    let vti = optional();
    let vni = optional();
    Some((vi, vti, vni))
}

/// Resolves a 1-based (or negative, relative-to-end) OBJ index against `len` elements.
#[inline]
fn resolve_obj_index(len: usize, idx: isize) -> Option<usize> {
    if idx > 0 {
        let i = idx.unsigned_abs() - 1;
        (i < len).then_some(i)
    } else if idx < 0 {
        len.checked_sub(idx.unsigned_abs())
    } else {
        None
    }
}

#[inline]
fn parse3(t: &[&str]) -> Option<Vec3> {
    match t {
        [x, y, z, ..] => Some(Vec3::new(x.parse().ok()?, y.parse().ok()?, z.parse().ok()?)),
        _ => None,
    }
}

/// Loads a Wavefront `.obj` byte slice into an `f64`-anchored [`ImportedScene`].
///
/// Unparsable or non-finite `v`/`vt`/`vn` statements keep their index; face corners using an
/// invalid vertex are skipped, and invalid UVs or normals count as absent. See the crate README
/// for the full sanitization table.
pub fn load_obj_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    let text = std::str::from_utf8(bytes).map_err(|_| IoError::InvalidUtf8)?;
    // Typical OBJ lines are 20-50 bytes; reserving up front avoids repeated regrowth.
    let mut all_pos: Vec<Vec3> = Vec::with_capacity(bytes.len() / 48);
    let mut all_norm: Vec<Vec3> = Vec::new();
    let mut all_uv: Vec<[f32; 2]> = Vec::new();
    let mut groups: Vec<RawGroup> = vec![RawGroup {
        name: String::from("default"),
        material_index: None,
        tris: Vec::with_capacity(bytes.len() / 48),
    }];
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut active_mat: Option<usize> = None;
    let mut total_verts = 0usize;
    let mut tokens: Vec<&str> = Vec::with_capacity(16);
    let mut poly: Vec<(u32, u32, u32)> = Vec::with_capacity(8);
    let to_u32 = |i: usize| u32::try_from(i).ok().filter(|&v| v != NONE);

    for line in text.split('\n') {
        tokenize(line, &mut tokens);
        let Some((&tag, args)) = tokens.split_first() else {
            continue;
        };
        match tag {
            // Every `v`/`vn`/`vt` statement takes the next index, as the OBJ format numbers them.
            // Unparsable or non-finite entries keep their slot as an invalid placeholder, so later
            // indices still point at the right data; a face corner using one is skipped and a
            // UV or normal using one counts as absent.
            "v" => {
                all_pos.push(parse3(args).filter(|p| p.is_finite()).unwrap_or(INVALID3));
            }
            "vn" => {
                all_norm.push(parse3(args).map_or(INVALID3, |n| n.normalized().unwrap_or(Vec3::Z)));
            }
            "vt" => {
                let uv = match args {
                    [u, v, ..] => match (u.parse::<f32>(), v.parse::<f32>()) {
                        (Ok(u), Ok(v)) if u.is_finite() && v.is_finite() => [u, v],
                        _ => INVALID2,
                    },
                    _ => INVALID2,
                };
                all_uv.push(uv);
            }
            "o" | "g" => {
                let name = args.join(" ");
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
                let name = args.join(" ");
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
                poly.clear();
                for tok in args {
                    let Some((vi, vti, vni)) = parse_face_token(tok) else {
                        continue;
                    };
                    let Some(p) = resolve_obj_index(all_pos.len(), vi)
                        .filter(|&i| all_pos.get(i).is_some_and(|p| p.is_finite()))
                        .and_then(to_u32)
                    else {
                        continue;
                    };
                    let uv = vti
                        .and_then(|i| resolve_obj_index(all_uv.len(), i))
                        .filter(|&i| {
                            all_uv
                                .get(i)
                                .is_some_and(|t| t.iter().all(|c| c.is_finite()))
                        })
                        .and_then(to_u32)
                        .unwrap_or(NONE);
                    let n = vni
                        .and_then(|i| resolve_obj_index(all_norm.len(), i))
                        .filter(|&i| all_norm.get(i).is_some_and(|n| n.is_finite()))
                        .and_then(to_u32)
                        .unwrap_or(NONE);
                    poly.push((p, uv, n));
                }
                if poly.len() < 3 {
                    continue;
                }
                let Some(&(p0, t0, n0)) = poly.first() else {
                    continue;
                };
                for pair in poly.get(1..).unwrap_or(&[]).windows(2) {
                    let [(p1, t1, n1), (p2, t2, n2)] = *pair else {
                        continue;
                    };
                    total_verts = total_verts.saturating_add(3);
                    if total_verts > MAX_IMPORT_VERTICES {
                        return Err(IoError::LimitExceeded("OBJ vertex limit"));
                    }
                    if let Some(group) = groups.last_mut() {
                        group.tris.push(Tri {
                            pos: [p0, p1, p2],
                            uv: [t0, t1, t2],
                            norm: [n0, n1, n2],
                        });
                    }
                }
            }
            _ => {}
        }
    }

    let pos_of = |i: u32| all_pos.get(i as usize).copied().unwrap_or(Vec3::ZERO);
    let mut meshes = Vec::new();
    for g in groups {
        if g.tris.is_empty() {
            continue;
        }
        let mut world_bounds = Bounds3::EMPTY;
        let mut any_uv = false;
        for t in &g.tris {
            for &p in &t.pos {
                world_bounds.include(pos_of(p));
            }
            any_uv |= t.uv.iter().any(|&u| u != NONE);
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
        for t in &g.tris {
            let ps = t.pos.map(pos_of);
            let [a, b, c] = ps;
            let flat_n = (b - a).cross(c - a).normalized().unwrap_or(Vec3::Z);
            for ((p, &ni), &ti) in ps.iter().zip(&t.norm).zip(&t.uv) {
                let local = *p - origin;
                local_bounds.include(local);
                positions.push(local.to_f32());
                let n = all_norm.get(ni as usize).copied().unwrap_or(flat_n);
                normals.push(n.to_f32());
                if any_uv {
                    uvs.push(all_uv.get(ti as usize).copied().unwrap_or([0.0, 0.0]));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Original line-iterator implementation, kept as the bit-exact reference.
    fn reference_load_obj_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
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
                        let Some((vi, vti, vni)) = ref_parse_face_token(tok) else {
                            continue;
                        };
                        let Some(&p) = ref_resolve_obj_index(&all_pos, vi) else {
                            continue;
                        };
                        let uv = vti.and_then(|i| ref_resolve_obj_index(&all_uv, i).copied());
                        let n = vni.and_then(|i| ref_resolve_obj_index(&all_norm, i).copied());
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

    fn ref_parse_face_token(tok: &str) -> Option<(isize, Option<isize>, Option<isize>)> {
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

    fn ref_resolve_obj_index<T>(slice: &[T], idx: isize) -> Option<&T> {
        if idx > 0 {
            slice.get((idx - 1) as usize)
        } else if idx < 0 {
            let back = idx.unsigned_abs();
            slice.len().checked_sub(back).and_then(|i| slice.get(i))
        } else {
            None
        }
    }

    fn assert_same(a: &ImportedScene, b: &ImportedScene) {
        assert_eq!(a.materials.len(), b.materials.len());
        for (x, y) in a.materials.iter().zip(&b.materials) {
            assert_eq!(x.name, y.name);
        }
        assert_eq!(a.meshes.len(), b.meshes.len());
        for (x, y) in a.meshes.iter().zip(&b.meshes) {
            assert_eq!(x.name, y.name);
            assert_eq!(x.material_index, y.material_index);
            assert_eq!(x.origin, y.origin);
            assert_eq!(x.local_bounds, y.local_bounds);
            let bits3 = |v: &[[f32; 3]]| {
                v.iter()
                    .flat_map(|p| p.map(f32::to_bits))
                    .collect::<Vec<_>>()
            };
            let bits2 = |v: &[[f32; 2]]| {
                v.iter()
                    .flat_map(|p| p.map(f32::to_bits))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits3(&x.positions), bits3(&y.positions));
            assert_eq!(bits3(&x.normals), bits3(&y.normals));
            assert_eq!(bits2(&x.uvs), bits2(&y.uvs));
        }
    }

    #[test]
    fn byte_scanner_matches_reference_on_hostile_and_mixed_input() {
        let cases: &[&[u8]] = &[
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
            // CRLF, tabs, VT/FF whitespace, comments, trailing spaces, missing final newline.
            b"v 0 0 0\r\nv\t1 0 0 # c\r\nv 0\x0b1\x0c0\r\nvn 0 0 1\r\nvt 0.5 0.25\r\nf 1/1/1 2//1 3/1\r\n#end\r\nf -1 -2 -3",
            // v//vn, v/vt/vn, negative and out-of-range indices, n-gons, bad tokens.
            b"o a b\nusemtl m1\nv 1 2 3\nv 4 5 6\nv 7 8 10\nv 1 1 1\nvn 1 1 1\nvt 1 0\nf 1//1 2//1 3//1 4//1\nf 1/1/1 2/1/1 9 3/1/1\nf 0 1 2 3\nf -1/-1/-1 -2/-1 -3//-1\nusemtl m2\nf 1/x/1 2/1/y 3\ng\nf 1 2 3 4\ng\nf +1 +2 +3\nf 99999999999999999999 1 2 3\n",
            // Hostile numbers and Unicode whitespace (non-breaking space) in a line.
            // (Non-finite and malformed vertex statements are covered by the numbering test below.)
            b"v 1e308 1e-308 -0\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nf 2 3 4\nv 2\xc2\xa03 4\nv 2 3\xc2\xa04 5\nf 1 2 3\nf -1 -2 -3\n",
            b"",
            b"# only a comment",
            b"f 1 2 3\n",
        ];
        for (i, case) in cases.iter().enumerate() {
            let new = load_obj_bytes(case);
            let old = reference_load_obj_bytes(case);
            match (new, old) {
                (Ok(a), Ok(b)) => assert_same(&a, &b),
                (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "case {i}"),
                (a, b) => panic!("case {i}: {:?} vs {:?}", a.is_ok(), b.is_ok()),
            }
        }
    }

    #[test]
    fn invalid_vertex_statements_keep_obj_numbering() {
        // Statement 2 of each kind is invalid; faces still address entries by file number.
        let obj = b"v 0 0 0\nv nan 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\n\
vt 0.25 0.5\nvt inf 0\nvt 0.75 1\nvn 0 0 1\nvn x\nvn 0 1 0\n\
f 1/1/1 3/3/3 4/1/1\nf 1/2/2 3/3/3 4/1/1\nf 2 3 4 5\n";
        let scene = load_obj_bytes(obj).unwrap();
        let m = &scene.meshes[0];
        let world: Vec<[f64; 3]> = m
            .positions
            .iter()
            .map(|p| [0, 1, 2].map(|k| f64::from(p[k]) + [m.origin.x, m.origin.y, m.origin.z][k]))
            .collect();
        // Face 1 and 2: (0,0,0) (1,0,0) (0,1,0). Face 3 drops invalid vertex 2 -> (1,0,0) (0,1,0) (5,5,5).
        let expected = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
        ];
        assert_eq!(world.len(), expected.len());
        for (got, want) in world.iter().zip(&expected) {
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-6, "{got:?} vs {want:?}");
            }
        }
        // Valid UV 3 is (0.75, 1); invalid UV 2 counts as absent (0, 0). Normal 3 is +Y; the
        // invalid normal 2 falls back to the face normal (+Z).
        assert_eq!(m.uvs[1], [0.75, 1.0]);
        assert_eq!(m.uvs[3], [0.0, 0.0]);
        assert_eq!(m.normals[1], [0.0, 1.0, 0.0]);
        assert_eq!(m.normals[3], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn parse_isize_matches_std() {
        for s in [
            "0",
            "-0",
            "+0",
            "12",
            "-12",
            "+12",
            "",
            "-",
            "+",
            "1a",
            "--1",
            "9223372036854775807",
            "9223372036854775808",
            "-9223372036854775808",
            "-9223372036854775809",
            "007",
            " 1",
        ] {
            assert_eq!(parse_isize(s.as_bytes()), s.parse::<isize>().ok(), "{s:?}");
        }
    }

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
