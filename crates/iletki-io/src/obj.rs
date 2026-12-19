//! Clean-room Wavefront OBJ loader with `f64` vertex precision, UVs, normals, n-gon triangulation,
//! and `o`/`g` object splitting.
//!
//! Large ASCII inputs are split on newline boundaries and parsed in parallel across worker
//! threads (when `feature = "threaded"` is enabled on native targets), then assembled in chunk
//! order so every output bit matches the sequential reference. Non-ASCII chunks fall back to `str`
//! whitespace splitting so Unicode whitespace keeps its meaning. All floating-point coordinates
//! are parsed by the standard library for bit-exact results.

use crate::types::{ImportedMaterial, ImportedMesh, ImportedScene, IoError, MAX_IMPORT_VERTICES};
use crate::{par, solid};
use iletki_core::{Bounds3, Vec3};
use std::collections::HashMap;
use std::ops::Range;

/// Corner index sentinel for an absent UV or normal.
const NONE: u32 = u32::MAX;
/// Placeholder for an unparsable or non-finite `v` / `vn` statement (keeps OBJ numbering).
const INVALID3: Vec3 = Vec3::new(f64::NAN, f64::NAN, f64::NAN);
/// Placeholder for an unparsable or non-finite `vt` statement (keeps OBJ numbering).
const INVALID2: [f32; 2] = [f32::NAN, f32::NAN];
/// Minimum byte length before spawning parallel chunk workers.
const PARALLEL_MIN_BYTES: usize = 128 * 1024;
/// Minimum target chunk size in bytes when splitting across worker threads.
const PARALLEL_MIN_CHUNK_BYTES: usize = 64 * 1024;
/// Triangles per parallel mesh-assembly job.
const ASSEMBLE_TRIS_PER_JOB: usize = 32_768;

/// One triangle as resolved corner indices: `[pos; 3]`, `[uv; 3]`, `[normal; 3]`.
#[derive(Clone, Copy)]
struct Tri {
    pos: [u32; 3],
    uv: [u32; 3],
    norm: [u32; 3],
}

/// Unresolved OBJ face corner indices (`0` = absent or out-of-range).
#[derive(Clone, Copy)]
struct RawCorner {
    vi: i32,
    vti: i32,
    vni: i32,
}

/// Snapshot of chunk-local element counts active starting at `face_idx`.
#[derive(Clone, Copy)]
struct CountSnapshot {
    face_idx: u32,
    v: u32,
    vt: u32,
    vn: u32,
}

enum DirectiveKind {
    Group(String),
    Material(String),
}

struct ChunkDirective {
    face_idx: u32,
    kind: DirectiveKind,
}

struct ResolvedDirective {
    tri_idx: usize,
    kind: DirectiveKind,
}

struct ChunkParsed {
    pos: Vec<Vec3>,
    norm: Vec<Vec3>,
    uv: Vec<[f32; 2]>,
    corners: Vec<RawCorner>,
    face_lens: Vec<u32>,
    snapshots: Vec<CountSnapshot>,
    directives: Vec<ChunkDirective>,
}

struct ChunkResolved {
    tris: Vec<Tri>,
    directives: Vec<ResolvedDirective>,
}

#[derive(Clone, Copy)]
struct ObjPools<'a> {
    pos: &'a [Vec3],
    uv: &'a [[f32; 2]],
    norm: &'a [Vec3],
}

struct EmitJob<'a> {
    tris: &'a [Tri],
    pos_out: &'a mut [[f32; 3]],
    norm_out: &'a mut [[f32; 3]],
    uv_out: Option<&'a mut [[f32; 2]]>,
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

/// Parses `v`, `v/vt`, `v//vn` or `v/vt/vn` directly from bytes (extra segments ignored).
#[inline]
fn parse_face_bytes(tok: &[u8]) -> Option<(isize, Option<isize>, Option<isize>)> {
    let Some(s1) = tok.iter().position(|&b| b == b'/') else {
        return Some((parse_isize(tok)?, None, None));
    };
    let vi = parse_isize(tok.get(..s1)?)?;
    let after1 = tok.get(s1 + 1..)?;
    if let Some(s2) = after1.iter().position(|&b| b == b'/') {
        let vt_slice = after1.get(..s2)?;
        let vti = (!vt_slice.is_empty())
            .then(|| parse_isize(vt_slice))
            .flatten();
        let after2 = after1.get(s2 + 1..)?;
        let vn_slice = match after2.iter().position(|&b| b == b'/') {
            Some(s3) => after2.get(..s3).unwrap_or_default(),
            None => after2,
        };
        let vni = (!vn_slice.is_empty())
            .then(|| parse_isize(vn_slice))
            .flatten();
        Some((vi, vti, vni))
    } else {
        let vti = (!after1.is_empty()).then(|| parse_isize(after1)).flatten();
        Some((vi, vti, None))
    }
}

/// Fits a non-zero OBJ index into `i32` (excluding `i32::MIN`); returns `0` when absent or
/// guaranteed out-of-range for files under 2 GiB.
#[inline]
fn pack_obj_index(idx: Option<isize>) -> i32 {
    let Some(v) = idx else {
        return 0;
    };
    if v == 0 {
        return 0;
    }
    match i32::try_from(v) {
        Ok(n) if n != i32::MIN => n,
        _ => 0,
    }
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

/// Pulls the next ASCII whitespace-delimited token from `line[pos..]` (returns `None` at end).
#[inline]
fn next_ascii_tok<'a>(line: &'a str, bytes: &[u8], pos: &mut usize) -> Option<&'a str> {
    let rest = bytes.get(*pos..)?;
    let skip = rest.iter().position(|&b| !is_ws(b))?;
    let start = *pos + skip;
    let after = bytes.get(start..)?;
    let len = after.iter().position(|&b| is_ws(b)).unwrap_or(after.len());
    *pos = start + len;
    line.get(start..start + len)
}

/// Strips any `#` comment from an ASCII line slice.
#[inline]
fn strip_ascii_comment(line: &str) -> &str {
    match line.as_bytes().iter().position(|&b| b == b'#') {
        Some(i) => line.get(..i).unwrap_or(""),
        None => line,
    }
}

/// Splits `bytes` into `<= max_chunks` newline-delimited chunks (each chunk except possibly the
/// last ends with `b'\n'`, so UTF-8 code points are never split across boundaries).
fn split_newline_chunks(bytes: &[u8], max_chunks: usize) -> Vec<&[u8]> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let count = max_chunks.max(1);
    if count == 1 || bytes.len() < PARALLEL_MIN_BYTES {
        return vec![bytes];
    }
    let target = (bytes.len() / count).max(PARALLEL_MIN_CHUNK_BYTES);
    let mut chunks = Vec::with_capacity(count);
    let mut start = 0usize;
    while start < bytes.len() {
        let approx_end = start.saturating_add(target);
        if approx_end >= bytes.len() {
            if let Some(slice) = bytes.get(start..) {
                chunks.push(slice);
            }
            break;
        }
        let search = bytes.get(approx_end..).unwrap_or_default();
        if let Some(rel_nl) = search.iter().position(|&b| b == b'\n') {
            let end = approx_end + rel_nl + 1;
            if let Some(slice) = bytes.get(start..end) {
                chunks.push(slice);
            }
            start = end;
        } else {
            if let Some(slice) = bytes.get(start..) {
                chunks.push(slice);
            }
            break;
        }
    }
    chunks
}

/// Parses one newline-aligned chunk into local vertex pools, raw face corners, count snapshots,
/// and group/material directives.
fn parse_chunk(chunk_bytes: &[u8]) -> Result<ChunkParsed, IoError> {
    let text = std::str::from_utf8(chunk_bytes).map_err(|_| IoError::InvalidUtf8)?;
    let est = chunk_bytes.len() / 64;
    let mut out = ChunkParsed {
        pos: Vec::with_capacity(est),
        norm: Vec::new(),
        uv: Vec::new(),
        corners: Vec::with_capacity(est.saturating_mul(2)),
        face_lens: Vec::with_capacity(est),
        snapshots: Vec::new(),
        directives: Vec::new(),
    };
    let mut counts_dirty = true;
    let mut tokens: Vec<&str> = Vec::with_capacity(16);

    // Trim one trailing '\n' added by chunk splitting so we never invent a spurious empty line.
    let body = text.strip_suffix('\n').unwrap_or(text);
    if body.is_empty() {
        return Ok(out);
    }

    if text.is_ascii() {
        for raw_line in body.split('\n') {
            let line = strip_ascii_comment(raw_line);
            let bytes = line.as_bytes();
            let mut pos = 0usize;
            let Some(tag) = next_ascii_tok(line, bytes, &mut pos) else {
                continue;
            };
            match tag {
                "v" => {
                    let v = (|| {
                        let sx = next_ascii_tok(line, bytes, &mut pos)?;
                        let sy = next_ascii_tok(line, bytes, &mut pos)?;
                        let sz = next_ascii_tok(line, bytes, &mut pos)?;
                        let p = Vec3::new(sx.parse().ok()?, sy.parse().ok()?, sz.parse().ok()?);
                        p.is_finite().then_some(p)
                    })()
                    .unwrap_or(INVALID3);
                    out.pos.push(v);
                    counts_dirty = true;
                }
                "vn" => {
                    let n = (|| {
                        let sx = next_ascii_tok(line, bytes, &mut pos)?;
                        let sy = next_ascii_tok(line, bytes, &mut pos)?;
                        let sz = next_ascii_tok(line, bytes, &mut pos)?;
                        let v = Vec3::new(sx.parse().ok()?, sy.parse().ok()?, sz.parse().ok()?);
                        Some(v.normalized().unwrap_or(Vec3::Z))
                    })()
                    .unwrap_or(INVALID3);
                    out.norm.push(n);
                    counts_dirty = true;
                }
                "vt" => {
                    let uv = (|| {
                        let su = next_ascii_tok(line, bytes, &mut pos)?;
                        let sv = next_ascii_tok(line, bytes, &mut pos)?;
                        let u: f32 = su.parse().ok()?;
                        let v: f32 = sv.parse().ok()?;
                        (u.is_finite() && v.is_finite()).then_some([u, v])
                    })()
                    .unwrap_or(INVALID2);
                    out.uv.push(uv);
                    counts_dirty = true;
                }
                "f" => {
                    let face_idx = u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX);
                    if counts_dirty {
                        out.snapshots.push(CountSnapshot {
                            face_idx,
                            v: u32::try_from(out.pos.len()).unwrap_or(u32::MAX),
                            vt: u32::try_from(out.uv.len()).unwrap_or(u32::MAX),
                            vn: u32::try_from(out.norm.len()).unwrap_or(u32::MAX),
                        });
                        counts_dirty = false;
                    }
                    let start_c = out.corners.len();
                    while let Some(tok) = next_ascii_tok(line, bytes, &mut pos) {
                        if let Some((vi, vti, vni)) = parse_face_bytes(tok.as_bytes()) {
                            let pvi = pack_obj_index(Some(vi));
                            if pvi != 0 {
                                out.corners.push(RawCorner {
                                    vi: pvi,
                                    vti: pack_obj_index(vti),
                                    vni: pack_obj_index(vni),
                                });
                            }
                        }
                    }
                    let len = out.corners.len().saturating_sub(start_c);
                    if len >= 3 {
                        out.face_lens.push(u32::try_from(len).unwrap_or(0));
                    } else {
                        out.corners.truncate(start_c);
                    }
                }
                "o" | "g" => {
                    tokens.clear();
                    while let Some(tok) = next_ascii_tok(line, bytes, &mut pos) {
                        tokens.push(tok);
                    }
                    let name = if tokens.is_empty() {
                        String::from("group")
                    } else {
                        tokens.join(" ")
                    };
                    out.directives.push(ChunkDirective {
                        face_idx: u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX),
                        kind: DirectiveKind::Group(name),
                    });
                }
                "usemtl" => {
                    tokens.clear();
                    while let Some(tok) = next_ascii_tok(line, bytes, &mut pos) {
                        tokens.push(tok);
                    }
                    out.directives.push(ChunkDirective {
                        face_idx: u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX),
                        kind: DirectiveKind::Material(tokens.join(" ")),
                    });
                }
                _ => {}
            }
        }
    } else {
        for raw_line in body.split('\n') {
            tokenize(raw_line, &mut tokens);
            let Some((&tag, args)) = tokens.split_first() else {
                continue;
            };
            match tag {
                "v" => {
                    out.pos
                        .push(parse3(args).filter(|p| p.is_finite()).unwrap_or(INVALID3));
                    counts_dirty = true;
                }
                "vn" => {
                    out.norm
                        .push(parse3(args).map_or(INVALID3, |n| n.normalized().unwrap_or(Vec3::Z)));
                    counts_dirty = true;
                }
                "vt" => {
                    let uv = match args {
                        [u, v, ..] => match (u.parse::<f32>(), v.parse::<f32>()) {
                            (Ok(u), Ok(v)) if u.is_finite() && v.is_finite() => [u, v],
                            _ => INVALID2,
                        },
                        _ => INVALID2,
                    };
                    out.uv.push(uv);
                    counts_dirty = true;
                }
                "f" => {
                    let face_idx = u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX);
                    if counts_dirty {
                        out.snapshots.push(CountSnapshot {
                            face_idx,
                            v: u32::try_from(out.pos.len()).unwrap_or(u32::MAX),
                            vt: u32::try_from(out.uv.len()).unwrap_or(u32::MAX),
                            vn: u32::try_from(out.norm.len()).unwrap_or(u32::MAX),
                        });
                        counts_dirty = false;
                    }
                    let start_c = out.corners.len();
                    for tok in args {
                        if let Some((vi, vti, vni)) = parse_face_bytes(tok.as_bytes()) {
                            let pvi = pack_obj_index(Some(vi));
                            if pvi != 0 {
                                out.corners.push(RawCorner {
                                    vi: pvi,
                                    vti: pack_obj_index(vti),
                                    vni: pack_obj_index(vni),
                                });
                            }
                        }
                    }
                    let len = out.corners.len().saturating_sub(start_c);
                    if len >= 3 {
                        out.face_lens.push(u32::try_from(len).unwrap_or(0));
                    } else {
                        out.corners.truncate(start_c);
                    }
                }
                "o" | "g" => {
                    let name = args.join(" ");
                    let clean = if name.is_empty() {
                        String::from("group")
                    } else {
                        name
                    };
                    out.directives.push(ChunkDirective {
                        face_idx: u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX),
                        kind: DirectiveKind::Group(clean),
                    });
                }
                "usemtl" => {
                    out.directives.push(ChunkDirective {
                        face_idx: u32::try_from(out.face_lens.len()).unwrap_or(u32::MAX),
                        kind: DirectiveKind::Material(args.join(" ")),
                    });
                }
                _ => {}
            }
        }
    }

    Ok(out)
}

/// Resolves raw face corners in one chunk against the global pools and fan-triangulates polygons.
fn resolve_chunk_faces(
    chunk: ChunkParsed,
    bases: (usize, usize, usize),
    pools: ObjPools<'_>,
) -> Result<ChunkResolved, IoError> {
    let (base_v, base_vt, base_vn) = bases;
    let to_u32 = |i: usize| u32::try_from(i).ok().filter(|&v| v != NONE);
    let mut tris: Vec<Tri> = Vec::with_capacity(chunk.face_lens.len());
    let mut resolved_dirs: Vec<ResolvedDirective> = Vec::with_capacity(chunk.directives.len());
    let mut dir_iter = chunk.directives.into_iter().peekable();
    let mut snap_idx = 0usize;
    let mut cur_v = base_v;
    let mut cur_vt = base_vt;
    let mut cur_vn = base_vn;
    let mut corner_cursor = 0usize;
    let mut poly: Vec<(u32, u32, u32)> = Vec::with_capacity(8);

    for (fi, &flen) in chunk.face_lens.iter().enumerate() {
        let fi_u32 = u32::try_from(fi).unwrap_or(u32::MAX);
        while let Some(d) = dir_iter.peek() {
            if d.face_idx > fi_u32 {
                break;
            }
            if let Some(d) = dir_iter.next() {
                resolved_dirs.push(ResolvedDirective {
                    tri_idx: tris.len(),
                    kind: d.kind,
                });
            }
        }
        while let Some(s) = chunk.snapshots.get(snap_idx) {
            if s.face_idx > fi_u32 {
                break;
            }
            cur_v = base_v.saturating_add(s.v as usize);
            cur_vt = base_vt.saturating_add(s.vt as usize);
            cur_vn = base_vn.saturating_add(s.vn as usize);
            snap_idx += 1;
        }
        let end_c = corner_cursor.saturating_add(flen as usize);
        let slice = chunk.corners.get(corner_cursor..end_c).unwrap_or_default();
        corner_cursor = end_c;

        poly.clear();
        for rc in slice {
            let Some(p) = resolve_obj_index(cur_v, rc.vi as isize)
                .filter(|&i| pools.pos.get(i).is_some_and(|p| p.is_finite()))
                .and_then(to_u32)
            else {
                continue;
            };
            let uv = if rc.vti != 0 {
                resolve_obj_index(cur_vt, rc.vti as isize)
                    .filter(|&i| {
                        pools
                            .uv
                            .get(i)
                            .is_some_and(|t| t.iter().all(|c| c.is_finite()))
                    })
                    .and_then(to_u32)
                    .unwrap_or(NONE)
            } else {
                NONE
            };
            let n = if rc.vni != 0 {
                resolve_obj_index(cur_vn, rc.vni as isize)
                    .filter(|&i| pools.norm.get(i).is_some_and(|n| n.is_finite()))
                    .and_then(to_u32)
                    .unwrap_or(NONE)
            } else {
                NONE
            };
            poly.push((p, uv, n));
        }
        if poly.len() < 3 {
            continue;
        }
        let Some(&(p0, t0, n0)) = poly.first() else {
            continue;
        };
        let added = poly.len().saturating_sub(2);
        if tris.len().saturating_add(added).saturating_mul(3) > MAX_IMPORT_VERTICES {
            return Err(IoError::LimitExceeded("OBJ vertex limit"));
        }
        for pair in poly.get(1..).unwrap_or(&[]).windows(2) {
            let [(p1, t1, n1), (p2, t2, n2)] = *pair else {
                continue;
            };
            tris.push(Tri {
                pos: [p0, p1, p2],
                uv: [t0, t1, t2],
                norm: [n0, n1, n2],
            });
        }
    }
    for d in dir_iter {
        resolved_dirs.push(ResolvedDirective {
            tri_idx: tris.len(),
            kind: d.kind,
        });
    }

    Ok(ChunkResolved {
        tris,
        directives: resolved_dirs,
    })
}

/// Computes `(world_bounds, any_uv)` across a triangle slice.
fn scan_tri_bounds(tris: &[Tri], all_pos: &[Vec3]) -> (Bounds3, bool) {
    let mut bounds = Bounds3::EMPTY;
    let mut any_uv = false;
    for t in tris {
        for &p in &t.pos {
            let v = all_pos.get(p as usize).copied().unwrap_or(Vec3::ZERO);
            bounds.include(v);
        }
        let [u0, u1, u2] = t.uv;
        any_uv |= u0 != NONE || u1 != NONE || u2 != NONE;
    }
    (bounds, any_uv)
}

/// Emits camera-relative `f32` vertex streams for one slice of triangles, returning its local AABB.
fn emit_tri_slice(mut job: EmitJob<'_>, pools: ObjPools<'_>, origin: Vec3) -> Bounds3 {
    let mut local_bounds = Bounds3::EMPTY;
    let pos_of = |i: u32| pools.pos.get(i as usize).copied().unwrap_or(Vec3::ZERO);
    for (ti, t) in job.tris.iter().enumerate() {
        let base = ti.saturating_mul(3);
        let [p0, p1, p2] = t.pos;
        let a = pos_of(p0);
        let b = pos_of(p1);
        let c = pos_of(p2);
        let ps = [a, b, c];
        let [n0, n1, n2] = t.norm;
        let need_flat = n0 == NONE || n1 == NONE || n2 == NONE;
        let flat_n = if need_flat {
            (b - a).cross(c - a).normalized().unwrap_or(Vec3::Z)
        } else {
            Vec3::Z
        };
        if let Some(p_dst) = job.pos_out.get_mut(base..base + 3) {
            for (dst, &p) in p_dst.iter_mut().zip(&ps) {
                let local = p - origin;
                local_bounds.include(local);
                *dst = local.to_f32();
            }
        }
        if let Some(n_dst) = job.norm_out.get_mut(base..base + 3) {
            for (dst, &ni) in n_dst.iter_mut().zip(&t.norm) {
                let n = if ni != NONE {
                    pools.norm.get(ni as usize).copied().unwrap_or(flat_n)
                } else {
                    flat_n
                };
                *dst = n.to_f32();
            }
        }
        if let Some(u_slice) = job.uv_out.as_deref_mut()
            && let Some(u_dst) = u_slice.get_mut(base..base + 3)
        {
            for (dst, &ui) in u_dst.iter_mut().zip(&t.uv) {
                *dst = if ui != NONE {
                    pools.uv.get(ui as usize).copied().unwrap_or([0.0, 0.0])
                } else {
                    [0.0, 0.0]
                };
            }
        }
    }
    local_bounds
}

/// Merges `Bounds3` values cleanly without panicking on empty bounds.
#[inline]
fn merge_bounds(dst: &mut Bounds3, src: Bounds3) {
    if !src.is_empty() {
        dst.include(src.min);
        dst.include(src.max);
    }
}

/// Loads a Wavefront `.obj` byte slice into an `f64`-anchored [`ImportedScene`].
///
/// Unparsable or non-finite `v`/`vt`/`vn` statements keep their index; face corners using an
/// invalid vertex are skipped, and invalid UVs or normals count as absent. See the crate README
/// for the full sanitization table.
pub fn load_obj_bytes(bytes: &[u8]) -> Result<ImportedScene, IoError> {
    if bytes.is_empty() {
        return Ok(ImportedScene {
            meshes: Vec::new(),
            materials: Vec::new(),
        });
    }
    // Split large inputs across newline boundaries (`v` statements take >= 8 bytes, so element
    // counts stay far below i32::MAX for any realistic in-memory OBJ file).
    let worker_count = if par::PARALLEL {
        #[cfg(all(feature = "threaded", not(target_arch = "wasm32")))]
        let threads = par::threads();
        #[cfg(not(all(feature = "threaded", not(target_arch = "wasm32"))))]
        let threads = 1usize;
        threads.saturating_mul(2).max(1)
    } else {
        1
    };

    let raw_chunks = split_newline_chunks(bytes, worker_count);
    let parsed_opts = par::run(raw_chunks, parse_chunk);
    let mut parsed: Vec<ChunkParsed> = Vec::with_capacity(parsed_opts.len());
    for opt in parsed_opts {
        let Some(res) = opt else {
            return Err(IoError::InvalidFormat("OBJ parallel parse aborted"));
        };
        parsed.push(res?);
    }

    // Prefix sums of vertex/UV/normal pools across chunks + contiguous concatenation.
    let total_v: usize = parsed.iter().map(|c| c.pos.len()).sum();
    let total_vn: usize = parsed.iter().map(|c| c.norm.len()).sum();
    let total_vt: usize = parsed.iter().map(|c| c.uv.len()).sum();
    let mut all_pos: Vec<Vec3> = Vec::with_capacity(total_v);
    let mut all_norm: Vec<Vec3> = Vec::with_capacity(total_vn);
    let mut all_uv: Vec<[f32; 2]> = Vec::with_capacity(total_vt);
    let mut bases: Vec<(usize, usize, usize)> = Vec::with_capacity(parsed.len());
    for c in &mut parsed {
        bases.push((all_pos.len(), all_uv.len(), all_norm.len()));
        all_pos.extend_from_slice(&c.pos);
        all_norm.extend_from_slice(&c.norm);
        all_uv.extend_from_slice(&c.uv);
        // Free per-chunk pools early to keep peak RSS low.
        c.pos = Vec::new();
        c.norm = Vec::new();
        c.uv = Vec::new();
    }
    let pools = ObjPools {
        pos: &all_pos,
        uv: &all_uv,
        norm: &all_norm,
    };

    // Resolve face indices and triangulate polygons in parallel across chunks.
    let resolve_jobs: Vec<(ChunkParsed, (usize, usize, usize))> =
        parsed.into_iter().zip(bases).collect();
    let resolved_opts = par::run(resolve_jobs, |(chunk, base)| {
        resolve_chunk_faces(chunk, base, pools)
    });
    let mut resolved: Vec<ChunkResolved> = Vec::with_capacity(resolved_opts.len());
    let mut total_verts = 0usize;
    for opt in resolved_opts {
        let Some(res) = opt else {
            return Err(IoError::InvalidFormat("OBJ parallel resolve aborted"));
        };
        let cr = res?;
        total_verts = total_verts.saturating_add(cr.tris.len().saturating_mul(3));
        if total_verts > MAX_IMPORT_VERTICES {
            return Err(IoError::LimitExceeded("OBJ vertex limit"));
        }
        resolved.push(cr);
    }

    // Replay group (`o`/`g`) and material (`usemtl`) directives in exact file order, referencing
    // non-overlapping `(chunk_idx, tri_range)` slices without copying triangle vectors.
    struct GroupSlices {
        name: String,
        material_index: Option<usize>,
        slices: Vec<(usize, Range<usize>)>,
        tri_count: usize,
    }
    let mut groups: Vec<GroupSlices> = vec![GroupSlices {
        name: String::from("default"),
        material_index: None,
        slices: Vec::new(),
        tri_count: 0,
    }];
    let mut materials: Vec<ImportedMaterial> = Vec::new();
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut active_mat: Option<usize> = None;

    let push_slice = |groups: &mut [GroupSlices], chunk_idx: usize, range: Range<usize>| {
        let len = range.end.saturating_sub(range.start);
        if len == 0 {
            return;
        }
        if let Some(last) = groups.last_mut() {
            last.slices.push((chunk_idx, range));
            last.tri_count = last.tri_count.saturating_add(len);
        }
    };

    for (ci, cr) in resolved.iter_mut().enumerate() {
        let mut tri_cursor = 0usize;
        let directives = std::mem::take(&mut cr.directives);
        for d in directives {
            let end = d.tri_idx.min(cr.tris.len());
            if end > tri_cursor {
                push_slice(&mut groups, ci, tri_cursor..end);
                tri_cursor = end;
            }
            match d.kind {
                DirectiveKind::Group(clean) => {
                    if groups.last().is_some_and(|g| g.tri_count == 0) {
                        if let Some(last) = groups.last_mut() {
                            last.name = clean;
                            last.material_index = active_mat;
                        }
                    } else {
                        groups.push(GroupSlices {
                            name: clean,
                            material_index: active_mat,
                            slices: Vec::new(),
                            tri_count: 0,
                        });
                    }
                }
                DirectiveKind::Material(name) => {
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
                        if last.tri_count == 0 {
                            last.material_index = active_mat;
                        } else {
                            let group_name = last.name.clone();
                            groups.push(GroupSlices {
                                name: group_name,
                                material_index: active_mat,
                                slices: Vec::new(),
                                tri_count: 0,
                            });
                        }
                    }
                }
            }
        }
        if cr.tris.len() > tri_cursor {
            push_slice(&mut groups, ci, tri_cursor..cr.tris.len());
        }
    }

    // Assemble each non-empty group into f64-anchored f32 vertex streams (parallel for large groups).
    let mut meshes = Vec::new();
    for g in groups {
        if g.tri_count == 0 {
            continue;
        }
        let tri_slices: Vec<&[Tri]> = g
            .slices
            .iter()
            .filter_map(|(ci, r)| resolved.get(*ci).and_then(|cr| cr.tris.get(r.clone())))
            .filter(|s| !s.is_empty())
            .collect();

        // 1. World bounds + any_uv scan.
        let (world_bounds, any_uv) = if par::PARALLEL && g.tri_count >= ASSEMBLE_TRIS_PER_JOB {
            let mut bound_jobs: Vec<&[Tri]> = Vec::new();
            for s in &tri_slices {
                for sub in s.chunks(ASSEMBLE_TRIS_PER_JOB) {
                    bound_jobs.push(sub);
                }
            }
            let partial = par::run(bound_jobs, |sub| scan_tri_bounds(sub, &all_pos));
            let mut wb = Bounds3::EMPTY;
            let mut has_uv = false;
            for item in partial.into_iter().flatten() {
                merge_bounds(&mut wb, item.0);
                has_uv |= item.1;
            }
            (wb, has_uv)
        } else {
            let mut wb = Bounds3::EMPTY;
            let mut has_uv = false;
            for s in &tri_slices {
                let (b, u) = scan_tri_bounds(s, &all_pos);
                merge_bounds(&mut wb, b);
                has_uv |= u;
            }
            (wb, has_uv)
        };

        let origin = world_bounds.center().unwrap_or(Vec3::ZERO);
        let vcount = g.tri_count.saturating_mul(3);
        let mut positions: Vec<[f32; 3]> = vec![[0.0; 3]; vcount];
        let mut normals: Vec<[f32; 3]> = vec![[0.0; 3]; vcount];
        let mut uvs: Vec<[f32; 2]> = if any_uv {
            vec![[0.0; 2]; vcount]
        } else {
            Vec::new()
        };

        // 2. Parallel camera-relative vertex emission + local bounds reduction.
        let local_bounds = if par::PARALLEL && g.tri_count >= ASSEMBLE_TRIS_PER_JOB {
            let mut emit_jobs: Vec<EmitJob<'_>> = Vec::new();
            let mut rem_pos = positions.as_mut_slice();
            let mut rem_norm = normals.as_mut_slice();
            let mut rem_uv = if any_uv {
                Some(uvs.as_mut_slice())
            } else {
                None
            };
            for s in &tri_slices {
                for sub in s.chunks(ASSEMBLE_TRIS_PER_JOB) {
                    let nv = sub.len().saturating_mul(3);
                    let (p_head, p_tail) = rem_pos.split_at_mut(nv.min(rem_pos.len()));
                    rem_pos = p_tail;
                    let (n_head, n_tail) = rem_norm.split_at_mut(nv.min(rem_norm.len()));
                    rem_norm = n_tail;
                    let u_head = if let Some(u_rem) = rem_uv.take() {
                        let (uh, ut) = u_rem.split_at_mut(nv.min(u_rem.len()));
                        rem_uv = Some(ut);
                        Some(uh)
                    } else {
                        None
                    };
                    emit_jobs.push(EmitJob {
                        tris: sub,
                        pos_out: p_head,
                        norm_out: n_head,
                        uv_out: u_head,
                    });
                }
            }
            let partial = par::run(emit_jobs, |job| emit_tri_slice(job, pools, origin));
            let mut lb = Bounds3::EMPTY;
            for b in partial.into_iter().flatten() {
                merge_bounds(&mut lb, b);
            }
            lb
        } else {
            let mut lb = Bounds3::EMPTY;
            let mut cursor = 0usize;
            for s in &tri_slices {
                let nv = s.len().saturating_mul(3);
                let end = cursor.saturating_add(nv);
                if let (Some(p_dst), Some(n_dst)) =
                    (positions.get_mut(cursor..end), normals.get_mut(cursor..end))
                {
                    let u_dst = if any_uv {
                        uvs.get_mut(cursor..end)
                    } else {
                        None
                    };
                    let b = emit_tri_slice(
                        EmitJob {
                            tris: s,
                            pos_out: p_dst,
                            norm_out: n_dst,
                            uv_out: u_dst,
                        },
                        pools,
                        origin,
                    );
                    merge_bounds(&mut lb, b);
                }
                cursor = end;
            }
            lb
        };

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

    solid::mark_closed_solids(&mut meshes, |_| true);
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
    fn parallel_multi_chunk_obj_is_bit_exact_with_reference() {
        use std::fmt::Write as _;
        // Large enough (> 256 KiB and > ASSEMBLE_TRIS_PER_JOB) to exercise multi-chunk parallel
        // parsing, cross-chunk negative indices, interleaved v/vt/vn/f, multiple groups/materials,
        // empty-face directives, n-gons, and Unicode whitespace.
        let mut obj = String::with_capacity(2_500_000);
        let group_sizes = [36_000usize, 2_000, 2_000, 2_000]; // group_0 > ASSEMBLE_TRIS_PER_JOB -> parallel assembly
        let mut v_total = 0usize;
        for (g, &tris_per_group) in group_sizes.iter().enumerate() {
            let _ = writeln!(obj, "o group_{g}");
            let _ = writeln!(obj, "usemtl mat_{}", g % 2);
            // Empty-face directive test before real faces:
            let _ = writeln!(obj, "f 99999999 99999998 99999997");
            let base = v_total + 1;
            for i in 0..(tris_per_group + 2) {
                let x = (g as f64) * 100.0 + (i % 120) as f64 * 0.5;
                let y = (i / 120) as f64 * 0.5;
                let z = ((i % 17) as f64) * 0.125;
                let _ = writeln!(obj, "v {x:.4} {y:.4} {z:.4}");
                if i % 3 == 0 {
                    let _ = writeln!(obj, "vt {:.3} {:.3}", (i % 10) as f32 * 0.1, 0.5);
                }
                if i % 5 == 0 {
                    let _ = writeln!(obj, "vn 0.0 0.0 1.0");
                }
                v_total += 1;
            }
            for i in 0..tris_per_group {
                let a = base + i;
                if i % 7 == 0 {
                    // Negative indices referencing cross-chunk / recent vertices + quad fan:
                    let _ = writeln!(obj, "f -4/-1/-1 -3//-1 -2 -1");
                } else if i % 11 == 0 {
                    // Forward-reference invalid corner mixed with valid quad:
                    let _ = writeln!(obj, "f {} {} {} {}", a, a + 1, v_total + 50, a + 2);
                } else {
                    let _ = writeln!(obj, "f {} {} {}", a, a + 1, a + 2);
                }
            }
        }
        // Append a non-ASCII line in the last chunk to test mixed ASCII / non-ASCII chunk handling.
        obj.push_str("v 1\u{00a0}2 3\nf -3 -2 -1\n");
        assert!(obj.len() > PARALLEL_MIN_BYTES * 2);

        let fast = load_obj_bytes(obj.as_bytes()).expect("parallel OBJ load");
        let ref_scene = reference_load_obj_bytes(obj.as_bytes()).expect("reference OBJ load");
        assert_same(&fast, &ref_scene);
    }

    #[test]
    fn invalid_utf8_in_later_chunk_returns_error() {
        let mut bad = vec![b' '; PARALLEL_MIN_BYTES * 2];
        bad[PARALLEL_MIN_BYTES] = b'\n';
        bad[PARALLEL_MIN_BYTES + 100] = 0xFF;
        assert!(matches!(load_obj_bytes(&bad), Err(IoError::InvalidUtf8)));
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
