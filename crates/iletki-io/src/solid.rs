//! Exact closed-solid detection for imported triangle meshes.
//!
//! A mesh qualifies when, after welding corners with bit-identical positions:
//!
//! * every edge joins exactly two triangles that traverse it in opposite directions (a closed,
//!   consistently wound 2-manifold), and
//! * every shell (triangles connected through shared edges) encloses a clearly positive signed
//!   volume, i.e. it is wound counter-clockwise when seen from outside.
//!
//! Seen from outside such shells, every back-facing triangle lies behind a front-facing one, so
//! culling back faces leaves the image unchanged. The test is conservative: any doubt
//! (non-finite positions, open or non-manifold edges, inconsistent winding, inward or flat shells
//! such as cavity walls) reports `false`. A single shell that passes through itself is not
//! detected; tessellations of valid CAD solids never contain one.
//!
//! Fast path: triangles are streamed in file order through a small table of edges keyed by
//! position bits. Whenever no edge is left open, the triangles since the last such point form
//! closed shells on their own; they are checked and the table is cleared. CAD exports write
//! solids (parts, bodies, boxes of a grid) one after another, so the table stays in cache and no
//! global structure is built. Shells closed in different segments may touch each other: each is
//! a closed surface with positive volume by itself, which is all that visibility needs.
//!
//! When one segment grows past [`SEGMENT_LIMIT`] triangles (a single huge shell), the mesh is
//! checked globally instead. Those passes are linear and cache-friendly, and split across
//! threads with the `threaded` feature; the result is identical with and without threads:
//!
//! 1. Weld: a streaming pass resolves repeated corners through a small direct-mapped cache
//!    (exporters write the corners of a face or part close together); the remaining positions
//!    are radix-partitioned by hash into cache-sized buckets, each welded with a local table.
//!    A corner's id is the first vertex with its bits.
//! 2. Edges: half-edges are radix-partitioned by the range of their lower vertex, then grouped
//!    per lower vertex in a cache-resident table; each group must hold every edge exactly once
//!    per direction, which is checked locally.
//! 3. Shells: a union-find over triangles joins the two sides of every edge; the root of a shell
//!    is its lowest triangle, independent of the order of the unions.
//! 4. Volume: signed tetrahedron volumes are summed per shell, relative to a shell corner.

use crate::par;
use crate::types::ImportedMesh;

/// Vertex and triangle ids are `u32`; edge entries keep the top bit for the direction.
const MAX_IDS: usize = 1 << 31;
/// A shell must enclose at least this fraction of its absolute tetrahedral volume sum; rejects
/// flat (zero-volume) shells whose orientation sign is only rounding noise.
const MIN_VOLUME_RATIO: f64 = 1e-6;
/// Triangles per parallel batch of meshes.
const BATCH_TRIANGLES: usize = 1 << 16;
/// Direct-mapped weld cache slots.
const WELD_CACHE: usize = 1 << 12;
/// Target entries per weld bucket (a 32 KiB local table).
const BUCKET_ENTRIES: usize = 1 << 12;
/// Upper bound on weld buckets, keeping the scatter within the TLB reach.
const MAX_BUCKET_BITS: u32 = 8;
/// Triangles one streaming segment may hold before the mesh is checked globally instead.
const SEGMENT_LIMIT: usize = 1 << 15;
/// Maximum vertices per edge partition: lower ends are stored as `u16` offsets into their range.
const MAX_RANGE_BITS: u32 = 16;

/// Marks every mesh accepted by `eligible` whose triangles form closed outward-wound solids.
/// Meshes are tested in parallel (with the `threaded` feature); the result never depends on it.
pub(crate) fn mark_closed_solids(
    meshes: &mut [ImportedMesh],
    eligible: impl Fn(&ImportedMesh) -> bool + Sync,
) {
    let mut small: Vec<&mut ImportedMesh> = Vec::new();
    for mesh in meshes.iter_mut().filter(|m| eligible(m)) {
        if mesh.triangle_count() >= BATCH_TRIANGLES {
            // Large meshes parallelize internally.
            mesh.closed_solid = is_closed_solid(&mesh.positions, &mesh.indices);
        } else {
            small.push(mesh);
        }
    }
    // Group small meshes so the shared job queue is not hit once per tiny part.
    let mut batches: Vec<Vec<&mut ImportedMesh>> = Vec::new();
    let mut batch_tris = 0usize;
    for mesh in small {
        if batches.is_empty() || batch_tris >= BATCH_TRIANGLES {
            batches.push(Vec::new());
            batch_tris = 0;
        }
        batch_tris = batch_tris.saturating_add(mesh.triangle_count());
        if let Some(batch) = batches.last_mut() {
            batch.push(mesh);
        }
    }
    let _ = par::run(batches, |batch| {
        for mesh in batch {
            mesh.closed_solid = is_closed_solid(&mesh.positions, &mesh.indices);
        }
    });
}

/// Returns whether the triangle list (`indices`, or consecutive corner triples of `positions`
/// when `indices` is empty) forms closed, consistently outward-wound (CCW) shells.
pub(crate) fn is_closed_solid(positions: &[[f32; 3]], indices: &[u32]) -> bool {
    closed_solid(positions, indices).unwrap_or(false)
}

/// `None` means "not a closed solid" as well; it lets every check use `?`.
fn closed_solid(positions: &[[f32; 3]], indices: &[u32]) -> Option<bool> {
    let corners = if indices.is_empty() {
        positions.len()
    } else {
        indices.len()
    };
    // A closed shell needs at least a tetrahedron.
    if corners < 12 || corners % 3 != 0 || positions.len() >= MAX_IDS || corners >= MAX_IDS {
        return Some(false);
    }
    if let Some(decided) = Stream::check(positions, indices, corners / 3) {
        return decided.then_some(true);
    }
    let weld = Weld::new(positions)?;
    let tris = welded_triangles(&weld, indices, corners / 3)?;
    if tris.len() < 4 {
        return Some(false);
    }
    let pairs = pair_edges(positions.len(), &tris)?;
    let shells = Shells::new(&tris, &pairs);
    shells.enclose_positive_volume(positions, &tris)
}

/// Welded corner ids of every triangle with three distinct corners (`None` on a bad index).
/// Triangles with welded duplicate corners have no area and cover no pixel, so they are dropped.
fn welded_triangles(weld: &Weld, indices: &[u32], tri_count: usize) -> Option<Vec<[u32; 3]>> {
    let mut tris = Vec::with_capacity(tri_count);
    let mut push = |a: usize, b: usize, c: usize| -> Option<()> {
        let t = [weld.first(a)?, weld.first(b)?, weld.first(c)?];
        if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
            tris.push(t);
        }
        Some(())
    };
    if indices.is_empty() {
        for t in 0..tri_count {
            push(3 * t, 3 * t + 1, 3 * t + 2)?;
        }
    } else {
        for &[a, b, c] in indices.as_chunks::<3>().0 {
            push(a as usize, b as usize, c as usize)?;
        }
    }
    Some(tris)
}

// ---------------------------------------------------------------------------------------------
// Fast path: streaming segments
// ---------------------------------------------------------------------------------------------

/// Triangles per streamed chunk. Fixed, so the result never depends on the thread count.
const STREAM_CHUNK: usize = 1 << 16;
/// A chunk that starts inside a shell sees that shell's edges stay open; once its current
/// segment grows past this many triangles it is handed to the sequential merge instead.
const HEAD_LIMIT: usize = 1 << 11;

/// Direction flags of a segment edge slot (0 = empty slot).
const SEG_UP: u8 = 1;
const SEG_DOWN: u8 = 2;

/// Edge in the streaming table, keyed by the position bits of its ends (`lo < hi`).
#[derive(Clone, Copy)]
struct SegEdge {
    lo: [u32; 3],
    hi: [u32; 3],
    /// Triangle that inserted the edge: global index, and index within its segment.
    created: u32,
    local: u32,
    flags: u8,
}

const EMPTY_EDGE: SegEdge = SegEdge {
    lo: [0; 3],
    hi: [0; 3],
    created: 0,
    local: 0,
    flags: 0,
};

/// A triangle corner: vertex index, position bits and their hash.
type Corner = (u32, [u32; 3], u64);

/// Why streaming stopped early.
enum Stop {
    /// Definitely not a closed solid.
    Fail,
    /// A segment outgrew [`SEGMENT_LIMIT`]: decide with the global passes.
    TooLarge,
}

/// Outcome of inserting one half-edge.
enum Insert {
    Done,
    /// Paired with an edge opened before the current segment (only in a chunk's head).
    BackLink,
}

/// Streaming edge table. In chunk mode, triangles that connect to edges opened before the
/// chunk's first self-contained segment form the chunk's *head*; the merge pass resolves heads
/// and tails in order.
struct Stream<'a> {
    positions: &'a [[f32; 3]],
    indices: &'a [u32],
    slots: Vec<SegEdge>,
    /// Occupied slots of the head (kept until the chunk ends) and of the current segment.
    /// Head entries were all inserted before segment entries, so clearing the segment's slots
    /// never breaks a head entry's probe chain.
    head_used: Vec<u32>,
    seg_used: Vec<u32>,
    /// Corner vertices of the current segment's triangles.
    tris: Vec<[u32; 3]>,
    shells: UnionFind,
    /// Per-shell `(signed, absolute)` volume sums, reused across segments.
    volume: Vec<(f64, f64)>,
    /// Open edges of the current segment.
    open: usize,
    /// First triangle of the current segment, and end of the head.
    seg_start: usize,
    head_end: usize,
    /// Triangles with area in closed segments.
    solid: usize,
}

impl<'a> Stream<'a> {
    fn new(positions: &'a [[f32; 3]], indices: &'a [u32], start: usize, tris: usize) -> Self {
        // About 1.5 edges per triangle; small meshes never need to grow.
        let slots = (tris * 3).clamp(64, 1 << 12).next_power_of_two();
        Self {
            positions,
            indices,
            slots: vec![EMPTY_EDGE; slots],
            head_used: Vec::new(),
            seg_used: Vec::new(),
            tris: Vec::new(),
            shells: UnionFind::new(0),
            volume: Vec::new(),
            open: 0,
            seg_start: start,
            head_end: start,
            solid: 0,
        }
    }

    /// `Some(result)` when decided by streaming; `None` when the global passes must decide.
    fn check(positions: &[[f32; 3]], indices: &[u32], tri_count: usize) -> Option<bool> {
        let chunks: Vec<(usize, usize)> = (0..tri_count)
            .step_by(STREAM_CHUNK)
            .map(|s| (s, (s + STREAM_CHUNK).min(tri_count)))
            .collect();
        let scans = par::run(chunks.clone(), |(s, e)| {
            let mut stream = Stream::new(positions, indices, s, e - s);
            stream
                .scan(s, e, true)
                .map(|()| (stream.head_end, stream.seg_start, stream.solid))
        });
        let mut merge = Stream::new(positions, indices, 0, 0);
        let mut solid = 0_usize;
        for (&(s, e), scan) in chunks.iter().zip(scans) {
            let (head_end, tail_start, middle) = match scan {
                Some(Ok(v)) => v,
                Some(Err(Stop::TooLarge)) => return None,
                Some(Err(Stop::Fail)) | None => return Some(false),
            };
            solid += middle;
            for (a, b) in [(s, head_end), (tail_start.max(head_end), e)] {
                match merge.scan(a, b, false) {
                    Ok(()) => {}
                    Err(Stop::TooLarge) => return None,
                    Err(Stop::Fail) => return Some(false),
                }
            }
        }
        Some(merge.open == 0 && solid + merge.solid >= 4)
    }

    fn corner(&self, i: usize) -> Option<Corner> {
        let v = if self.indices.is_empty() {
            i
        } else {
            *self.indices.get(i)? as usize
        };
        let p = self.positions.get(v)?;
        if !p.iter().all(|c| c.is_finite()) {
            return None;
        }
        let key = weld_key(p);
        Some((v as u32, key, corner_hash(key)))
    }

    /// Streams triangles `start..end`. `chunk` enables the head (see [`HEAD_LIMIT`]).
    fn scan(&mut self, start: usize, end: usize, chunk: bool) -> Result<(), Stop> {
        for t in start..end {
            let (Some(a), Some(b), Some(c)) = (
                self.corner(3 * t),
                self.corner(3 * t + 1),
                self.corner(3 * t + 2),
            ) else {
                return Err(Stop::Fail);
            };
            if a.1 == b.1 || b.1 == c.1 || c.1 == a.1 {
                continue; // no area, covers no pixel
            }
            let local = self.tris.len() as u32;
            self.tris.push([a.0, b.0, c.0]);
            self.shells.parent.push(local);
            let mut back = false;
            for (from, to) in [(a, b), (b, c), (c, a)] {
                back |= matches!(self.insert(from, to, t as u32, local)?, Insert::BackLink);
            }
            if back {
                self.absorb(t + 1);
            } else if self.open == 0 {
                self.close()?;
                self.seg_start = t + 1;
            } else if chunk && self.tris.len() > HEAD_LIMIT {
                self.absorb(t + 1);
            } else if self.tris.len() > SEGMENT_LIMIT {
                return Err(Stop::TooLarge);
            }
            if chunk && self.head_end.saturating_sub(start) > SEGMENT_LIMIT {
                return Err(Stop::TooLarge);
            }
        }
        Ok(())
    }

    /// Records the half-edge `from -> to` of triangle `created` (`local` in its segment).
    /// Fails if that direction is already used (a third face on the edge, or inconsistent
    /// winding).
    fn insert(
        &mut self,
        from: Corner,
        to: Corner,
        created: u32,
        local: u32,
    ) -> Result<Insert, Stop> {
        let ((_, lo, hl), (_, hi, hh), flag) = if from.1 < to.1 {
            (from, to, SEG_UP)
        } else {
            (to, from, SEG_DOWN)
        };
        if (self.head_used.len() + self.seg_used.len()) * 2 >= self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut slot = mix(hl ^ hh.rotate_left(29)) as usize & mask;
        loop {
            let e = self.slots.get_mut(slot).ok_or(Stop::Fail)?;
            if e.flags == 0 {
                *e = SegEdge {
                    lo,
                    hi,
                    created,
                    local,
                    flags: flag,
                };
                self.seg_used.push(slot as u32);
                self.open += 1;
                return Ok(Insert::Done);
            }
            if e.lo == lo && e.hi == hi {
                if e.flags & flag != 0 {
                    return Err(Stop::Fail);
                }
                e.flags |= flag;
                if (e.created as usize) < self.seg_start {
                    return Ok(Insert::BackLink);
                }
                let other = e.local;
                self.open -= 1;
                self.shells.union(local, other);
                return Ok(Insert::Done);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let mut slots = vec![EMPTY_EDGE; self.slots.len() * 2];
        let mask = slots.len() - 1;
        let mut rehash = |used: &[u32]| -> Vec<u32> {
            let mut out = Vec::with_capacity(used.len());
            for &old in used {
                let Some(&e) = self.slots.get(old as usize) else {
                    continue;
                };
                let mut slot =
                    mix(corner_hash(e.lo) ^ corner_hash(e.hi).rotate_left(29)) as usize & mask;
                while slots.get(slot).is_some_and(|s| s.flags != 0) {
                    slot = (slot + 1) & mask;
                }
                if let Some(s) = slots.get_mut(slot) {
                    *s = e;
                    out.push(slot as u32);
                }
            }
            out
        };
        // Head first: keeps head entries ahead of segment entries on every probe chain.
        let head = rehash(&self.head_used);
        let seg = rehash(&self.seg_used);
        self.slots = slots;
        self.head_used = head;
        self.seg_used = seg;
    }

    /// Moves the current segment into the head; a new segment starts at `next`.
    fn absorb(&mut self, next: usize) {
        self.head_used.append(&mut self.seg_used);
        self.tris.clear();
        self.shells.parent.clear();
        self.open = 0;
        self.seg_start = next;
        self.head_end = next;
    }

    /// Checks the volume of every shell of the closed segment and clears it.
    fn close(&mut self) -> Result<(), Stop> {
        let positions = self.positions;
        let point = |v: u32| positions.get(v as usize).map(|p| p.map(f64::from));
        let mut volume = std::mem::take(&mut self.volume);
        volume.clear();
        volume.resize(self.tris.len(), (0.0, 0.0));
        for t in 0..self.tris.len() {
            let root = self.shells.find(t as u32) as usize;
            let (Some(&[a, b, c]), Some(&[r, ..])) = (self.tris.get(t), self.tris.get(root)) else {
                return Err(Stop::Fail);
            };
            let (Some(pr), Some(pa), Some(pb), Some(pc)) = (point(r), point(a), point(b), point(c))
            else {
                return Err(Stop::Fail);
            };
            let det = triple(sub(pa, pr), sub(pb, pr), sub(pc, pr));
            if let Some(acc) = volume.get_mut(root) {
                acc.0 += det;
                acc.1 += det.abs();
            }
        }
        let positive = volume
            .iter()
            .filter(|&&(_, m)| m > 0.0)
            .all(|&(v, m)| v > 0.0 && v >= m * MIN_VOLUME_RATIO);
        self.volume = volume;
        if !positive {
            return Err(Stop::Fail);
        }
        for &slot in &self.seg_used {
            if let Some(e) = self.slots.get_mut(slot as usize) {
                e.flags = 0;
            }
        }
        self.solid += self.tris.len();
        self.seg_used.clear();
        self.tris.clear();
        self.shells.parent.clear();
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// 1. Weld
// ---------------------------------------------------------------------------------------------

/// Position welding: `first(v)` is the first vertex whose position has `v`'s bits.
struct Weld {
    /// `v` itself, an earlier vertex with the same bits, or (for cache hits) a vertex whose own
    /// entry is final: `ids[ids[v]]` is always the first vertex.
    ids: Vec<u32>,
}

/// A position not resolved by the weld cache: its bits and its vertex index.
#[derive(Clone, Copy)]
struct Pending {
    key: [u32; 3],
    vertex: u32,
}

impl Weld {
    /// Returns `None` if any position is not finite.
    fn new(positions: &[[f32; 3]]) -> Option<Self> {
        let n = positions.len();
        let bits = bucket_bits(n / 3);
        // Pass 1 (per chunk): `ids[v]` becomes `v` or an earlier vertex of the same chunk with
        // the same bits; positions missing the cache are collected per bucket.
        let mut ids = vec![0_u32; n];
        let parts = par::chunks_mut(&mut ids, |offset, out| {
            cache_pass(
                positions.get(offset..offset + out.len())?,
                offset,
                out,
                bits,
            )
        });
        let parts: Vec<Vec<Vec<Pending>>> = parts.into_iter().collect::<Option<Option<_>>>()??;

        // Pass 2 (per bucket): link every missed vertex to the first vertex with its bits.
        let links = par::run((0..1_usize << bits).collect(), |b| weld_bucket(&parts, b));
        drop(parts);
        for list in links {
            for [v, first] in list?? {
                *ids.get_mut(v as usize)? = first;
            }
        }
        Some(Self { ids })
    }

    /// First vertex with the bits of vertex `v`.
    #[inline]
    fn first(&self, v: usize) -> Option<u32> {
        self.ids.get(*self.ids.get(v)? as usize).copied()
    }
}

/// Bucket bits giving roughly [`BUCKET_ENTRIES`] cache misses per bucket.
fn bucket_bits(expected: usize) -> u32 {
    let buckets = (expected / BUCKET_ENTRIES).max(1).next_power_of_two();
    buckets.trailing_zeros().min(MAX_BUCKET_BITS)
}

/// Position bits with -0.0 folded into +0.0 (`+ 0.0`), so both zero signs weld together.
#[inline]
fn weld_key(p: &[f32; 3]) -> [u32; 3] {
    p.map(|c| (c + 0.0).to_bits())
}

/// Cheap per-corner hash; edge slots mix two of them once more.
#[inline]
fn corner_hash(key: [u32; 3]) -> u64 {
    (u64::from(key[0]).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::from(key[1]).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
    .rotate_left(23)
        ^ u64::from(key[2]).wrapping_mul(0x1656_67b1_9e37_79f9)
}

#[inline]
fn key_hash(key: [u32; 3]) -> u64 {
    mix((u64::from(key[0]) | (u64::from(key[1]) << 32)) ^ mix(u64::from(key[2])))
}

#[inline]
fn bucket_of(hash: u64, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        (hash >> (64 - bits)) as usize
    }
}

fn cache_pass(
    src: &[[f32; 3]],
    offset: usize,
    out: &mut [u32],
    bits: u32,
) -> Option<Vec<Vec<Pending>>> {
    let mut buckets: Vec<Vec<Pending>> = (0..1_usize << bits).map(|_| Vec::new()).collect();
    let mut cache = vec![
        Pending {
            key: [0; 3],
            vertex: u32::MAX,
        };
        WELD_CACHE
    ];
    for (k, (p, id)) in src.iter().zip(out.iter_mut()).enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return None;
        }
        let key = weld_key(p);
        let hash = key_hash(key);
        let vertex = u32::try_from(offset + k).ok()?;
        let cached = cache.get_mut(hash as usize & (WELD_CACHE - 1))?;
        if cached.vertex != u32::MAX && cached.key == key {
            *id = cached.vertex;
            continue;
        }
        *cached = Pending { key, vertex };
        *id = vertex;
        buckets
            .get_mut(bucket_of(hash, bits))?
            .push(Pending { key, vertex });
    }
    Some(buckets)
}

/// Links each vertex of bucket `b` to the first vertex with the same bits. Chunks are visited in
/// order, so the first entry seen for a key has the lowest vertex index.
fn weld_bucket(parts: &[Vec<Vec<Pending>>], b: usize) -> Option<Vec<[u32; 2]>> {
    let len: usize = parts.iter().map(|p| p.get(b).map_or(0, Vec::len)).sum();
    let cap = table_capacity(len);
    let mask = cap - 1;
    // Slot value: first vertex + 1 (0 = empty), with its key alongside.
    let mut table = vec![(0_u32, [0_u32; 3]); cap];
    let mut links = Vec::new();
    for entry in parts.iter().filter_map(|p| p.get(b)).flatten() {
        let mut slot = key_hash(entry.key) as usize & mask;
        loop {
            let s = table.get_mut(slot)?;
            if s.0 == 0 {
                *s = (entry.vertex.checked_add(1)?, entry.key);
                break;
            }
            if s.1 == entry.key {
                links.push([entry.vertex, s.0 - 1]);
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    Some(links)
}

// ---------------------------------------------------------------------------------------------
// 2. Edges
// ---------------------------------------------------------------------------------------------

/// Direction bit of an edge entry: set when the triangle runs from the higher to the lower end.
const DOWN: u64 = 1 << 32;

/// Half-edges of one lower-vertex range, produced by one triangle chunk.
#[derive(Default)]
struct RangePart {
    /// Lower end, relative to the start of the range.
    lo: Vec<u16>,
    /// `hi << 33 | direction << 32 | triangle`.
    entry: Vec<u64>,
}

/// Checks that every edge occurs exactly once in each direction and returns the triangle pairs
/// that share an edge, per vertex range (`None` if the check fails).
fn pair_edges(vertex_count: usize, tris: &[[u32; 3]]) -> Option<Vec<Vec<[u32; 2]>>> {
    // Small meshes use one range sized to the mesh.
    let range_bits = vertex_count
        .next_power_of_two()
        .trailing_zeros()
        .min(MAX_RANGE_BITS);
    let ranges = (vertex_count >> range_bits) + 1;
    let jobs: Vec<(usize, &[[u32; 3]])> = tris
        .chunks(par::CHUNK)
        .enumerate()
        .map(|(i, c)| (i * par::CHUNK, c))
        .collect();
    // Scatter (per triangle chunk): each half-edge goes to the range of its lower end.
    let parts = par::run(jobs, |(base, chunk)| {
        // Lower ends spread evenly over the ranges in practice; growth handles the rest.
        let expected = chunk.len() * 3 / ranges + 16;
        let mut parts: Vec<RangePart> = (0..ranges)
            .map(|_| RangePart {
                lo: Vec::with_capacity(expected),
                entry: Vec::with_capacity(expected),
            })
            .collect();
        for (k, &[a, b, c]) in chunk.iter().enumerate() {
            let t = u64::from(u32::try_from(base + k).ok()?);
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let (lo, hi, dir) = if from < to {
                    (from, to, 0)
                } else {
                    (to, from, DOWN)
                };
                let part = parts.get_mut((lo >> range_bits) as usize)?;
                part.lo.push((lo & ((1 << range_bits) - 1)) as u16);
                part.entry.push((u64::from(hi) << 33) | dir | t);
            }
        }
        Some(parts)
    });
    let parts: Vec<Vec<RangePart>> = parts.into_iter().collect::<Option<Option<_>>>()??;
    // Check (per vertex range): group by lower end in a cache-resident CSR, then verify.
    let checked = par::run((0..ranges).collect(), |r| {
        check_range(&parts, r, 1 << range_bits)
    });
    checked.into_iter().collect::<Option<Option<Vec<_>>>>()?
}

/// Groups the half-edges of range `r` by lower end. Sorted by `(hi, direction)`, each edge
/// must appear as exactly one up entry followed by one down entry.
fn check_range(parts: &[Vec<RangePart>], r: usize, range_len: usize) -> Option<Vec<[u32; 2]>> {
    let mut offsets = vec![0_u32; range_len + 1];
    let mut total = 0_usize;
    for part in parts.iter().filter_map(|p| p.get(r)) {
        total += part.lo.len();
        for &lo in &part.lo {
            *offsets.get_mut(usize::from(lo) + 1)? += 1;
        }
    }
    let mut sum = 0_u32;
    for o in &mut offsets {
        sum += *o;
        *o = sum;
    }
    let mut cursor = offsets.clone();
    let mut entries = vec![0_u64; total];
    for part in parts.iter().filter_map(|p| p.get(r)) {
        for (&lo, &entry) in part.lo.iter().zip(&part.entry) {
            let at = cursor.get_mut(usize::from(lo))?;
            *entries.get_mut(*at as usize)? = entry;
            *at += 1;
        }
    }
    let mut pairs = Vec::with_capacity(total / 2);
    for w in offsets.windows(2) {
        let list = entries.get_mut(*w.first()? as usize..*w.get(1)? as usize)?;
        if list.len() > 2 {
            list.sort_unstable();
        } else if let [x, y] = list
            && *x > *y
        {
            std::mem::swap(x, y);
        }
        let (twos, rest) = list.as_chunks::<2>();
        if !rest.is_empty() {
            return None;
        }
        for &[up, down] in twos {
            if up >> 33 != down >> 33 || up & DOWN != 0 || down & DOWN == 0 {
                return None;
            }
            pairs.push([up as u32, down as u32]);
        }
    }
    Some(pairs)
}

// ---------------------------------------------------------------------------------------------
// 3. Shells and 4. volume
// ---------------------------------------------------------------------------------------------

/// Dense shell index per triangle, and the reference corner of every shell.
struct Shells {
    of: Vec<u32>,
    reference: Vec<u32>,
}

impl Shells {
    fn new(tris: &[[u32; 3]], pairs: &[Vec<[u32; 2]>]) -> Self {
        let mut uf = UnionFind::new(tris.len());
        for &[a, b] in pairs.iter().flatten() {
            uf.union(a, b);
        }
        // Roots are the lowest triangle of their shell, so they come first in this scan.
        let mut of = Vec::with_capacity(tris.len());
        let mut reference = Vec::new();
        for t in 0..tris.len() as u32 {
            let root = uf.find(t);
            let shell = if root == t {
                reference.push(tris.get(t as usize).map_or(0, |c| c[0]));
                reference.len() as u32 - 1
            } else {
                of.get(root as usize).copied().unwrap_or(0)
            };
            of.push(shell);
        }
        Self { of, reference }
    }

    /// Sums signed volume per shell relative to the shell's reference corner (keeps `f64` sums
    /// accurate far from the origin) and requires every shell to be clearly positive.
    fn enclose_positive_volume(&self, positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Option<bool> {
        let point = |v: u32| positions.get(v as usize).map(|p| p.map(f64::from));
        let refs: Vec<[f64; 3]> = self
            .reference
            .iter()
            .map(|&v| point(v))
            .collect::<Option<_>>()?;
        let jobs: Vec<(usize, &[[u32; 3]])> = tris
            .chunks(par::CHUNK)
            .enumerate()
            .map(|(i, c)| (i * par::CHUNK, c))
            .collect();
        // Per chunk: runs of consecutive triangles in the same shell (shells are contiguous in
        // practice), merged below in chunk order so the sums do not depend on threading.
        let runs = par::run(jobs, |(base, chunk)| {
            let mut runs: Vec<(u32, f64, f64)> = Vec::new();
            for (k, &[a, b, c]) in chunk.iter().enumerate() {
                let shell = *self.of.get(base + k)?;
                let r = *refs.get(shell as usize)?;
                let (pa, pb, pc) = (point(a)?, point(b)?, point(c)?);
                let det = triple(sub(pa, r), sub(pb, r), sub(pc, r));
                match runs.last_mut() {
                    Some(run) if run.0 == shell => {
                        run.1 += det;
                        run.2 += det.abs();
                    }
                    _ => runs.push((shell, det, det.abs())),
                }
            }
            Some(runs)
        });
        let mut volume = vec![(0.0_f64, 0.0_f64); refs.len()];
        for part in runs {
            for (shell, v, m) in part?? {
                let acc = volume.get_mut(shell as usize)?;
                acc.0 += v;
                acc.1 += m;
            }
        }
        Some(
            volume
                .iter()
                .all(|&(v, m)| v > 0.0 && v >= m * MIN_VOLUME_RATIO),
        )
    }
}

/// Union-find with path halving; a root is always the lowest element of its set.
struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        loop {
            let Some(&p) = self.parent.get(x as usize) else {
                return x;
            };
            if p == x {
                return x;
            }
            let gp = self.parent.get(p as usize).copied().unwrap_or(p);
            if let Some(slot) = self.parent.get_mut(x as usize) {
                *slot = gp;
            }
            x = gp;
        }
    }

    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            if let Some(slot) = self.parent.get_mut(hi as usize) {
                *slot = lo;
            }
        }
    }
}

/// Power-of-two table size keeping the load factor at or below one half.
fn table_capacity(entries: usize) -> usize {
    entries.saturating_mul(2).max(16).next_power_of_two()
}

/// 64-bit finalizer (MurmurHash3 `fmix64`): spreads structured float bits over all slot bits.
#[inline]
const fn mix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `a . (b x c)`: six times the signed volume of the tetrahedron (0, a, b, c).
#[inline]
fn triple(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Axis-aligned box with 24 split vertices (per-face normals), outward CCW.
    fn split_box(min: [f32; 3], max: [f32; 3]) -> (Vec<[f32; 3]>, Vec<u32>) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let faces: [[[f32; 3]; 4]; 6] = [
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            [[x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0]],
            [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
            [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]],
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
        ];
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        for quad in faces {
            let base = pos.len() as u32;
            pos.extend_from_slice(&quad);
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        (pos, idx)
    }

    fn append(dst: &mut (Vec<[f32; 3]>, Vec<u32>), src: (Vec<[f32; 3]>, Vec<u32>)) {
        let base = dst.0.len() as u32;
        dst.0.extend(src.0);
        dst.1.extend(src.1.into_iter().map(|i| i + base));
    }

    fn flip(mut m: (Vec<[f32; 3]>, Vec<u32>)) -> (Vec<[f32; 3]>, Vec<u32>) {
        for t in m.1.as_chunks_mut::<3>().0 {
            t.swap(1, 2);
        }
        m
    }

    #[test]
    fn split_vertex_box_is_closed() {
        let (p, i) = split_box([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]);
        assert!(is_closed_solid(&p, &i));
    }

    #[test]
    fn unindexed_box_with_signed_zero_is_closed() {
        let (p, i) = split_box([-0.0, 0.0, -0.0], [1.0, 1.0, 1.0]);
        let mut soup: Vec<[f32; 3]> = i.iter().map(|&v| p[v as usize]).collect();
        // Same corner written with the other zero sign must still weld.
        for c in &mut soup {
            for x in c.iter_mut() {
                if *x == 0.0 {
                    *x = -0.0;
                }
            }
        }
        for x in &mut soup[0] {
            if *x == 0.0 {
                *x = 0.0;
            }
        }
        assert!(is_closed_solid(&soup, &[]));
    }

    #[test]
    fn many_disjoint_boxes_are_closed() {
        let mut m = (Vec::new(), Vec::new());
        for k in 0..50 {
            let o = k as f32 * 3.0;
            append(&mut m, split_box([o, 0.0, 0.0], [o + 1.0, 1.0, 1.0]));
        }
        assert!(is_closed_solid(&m.0, &m.1));
    }

    #[test]
    fn open_box_is_rejected() {
        let (p, mut i) = split_box([0.0; 3], [1.0; 3]);
        i.truncate(i.len() - 6);
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn inward_box_is_rejected() {
        let (p, i) = flip(split_box([0.0; 3], [1.0; 3]));
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn one_inverted_shell_among_many_is_rejected() {
        let mut m = split_box([0.0; 3], [1.0; 3]);
        append(&mut m, split_box([5.0, 0.0, 0.0], [6.0, 1.0, 1.0]));
        append(&mut m, split_box([10.0, 0.0, 0.0], [11.0, 1.0, 1.0]));
        append(&mut m, flip(split_box([20.0, 0.0, 0.0], [20.5, 1.0, 1.0])));
        assert!(!is_closed_solid(&m.0, &m.1));
    }

    #[test]
    fn hollow_solid_with_inward_cavity_is_rejected() {
        let mut m = split_box([0.0; 3], [4.0; 3]);
        append(&mut m, flip(split_box([1.0; 3], [2.0; 3])));
        assert!(!is_closed_solid(&m.0, &m.1));
    }

    #[test]
    fn inconsistent_winding_is_rejected() {
        let (p, mut i) = split_box([0.0; 3], [1.0; 3]);
        i.swap(1, 2);
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn separately_closed_boxes_touching_along_an_edge_are_closed() {
        // Each box closes on its own; touching shells keep every back face hidden.
        let mut m = split_box([0.0; 3], [1.0; 3]);
        append(&mut m, split_box([1.0, 1.0, 0.0], [2.0, 2.0, 1.0]));
        assert!(is_closed_solid(&m.0, &m.1));
    }

    #[test]
    fn non_manifold_edge_within_one_shell_is_rejected() {
        // The same two boxes with interleaved triangles: four faces meet on one edge of a
        // single segment.
        let mut m = split_box([0.0; 3], [1.0; 3]);
        append(&mut m, split_box([1.0, 1.0, 0.0], [2.0, 2.0, 1.0]));
        let (a, b) = m.1.split_at(36);
        let mut idx = Vec::new();
        for (x, y) in a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0) {
            idx.extend_from_slice(x);
            idx.extend_from_slice(y);
        }
        assert!(!is_closed_solid(&m.0, &idx));
    }

    #[test]
    fn flat_double_sided_sheet_is_rejected() {
        let p = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let i = vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2];
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn non_finite_position_is_rejected() {
        let (mut p, i) = split_box([0.0; 3], [1.0; 3]);
        p[5] = [f32::NAN, 0.0, 0.0];
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn degenerate_triangles_are_ignored() {
        let (mut p, mut i) = split_box([0.0; 3], [1.0; 3]);
        let base = p.len() as u32;
        p.extend_from_slice(&[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
        i.extend_from_slice(&[base, base + 1, base + 2]);
        assert!(is_closed_solid(&p, &i));
    }

    #[test]
    fn out_of_range_index_is_rejected() {
        let (p, mut i) = split_box([0.0; 3], [1.0; 3]);
        i[0] = 1000;
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn inverted_shell_touching_at_a_vertex_is_rejected() {
        let mut m = split_box([0.0; 3], [4.0; 3]);
        append(&mut m, flip(split_box([4.0; 3], [5.0; 3])));
        assert!(!is_closed_solid(&m.0, &m.1));
        let mut ok = split_box([0.0; 3], [4.0; 3]);
        append(&mut ok, split_box([4.0; 3], [5.0; 3]));
        assert!(is_closed_solid(&ok.0, &ok.1));
    }

    /// Closed cone with `n` sides: two high-valence poles exercise the sorted adjacency path.
    fn cone(n: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut p = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]];
        for k in 0..n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            p.push([a.cos(), a.sin(), 0.0]);
        }
        let mut i = Vec::new();
        for k in 0..n {
            let (r0, r1) = (2 + k, 2 + (k + 1) % n);
            i.extend_from_slice(&[0, r0, r1, 1, r1, r0]);
        }
        (p, i)
    }

    #[test]
    fn high_valence_cone_is_closed() {
        let (p, i) = cone(1000);
        assert!(is_closed_solid(&p, &i));
        let (p, mut i) = cone(1000);
        i.truncate(i.len() - 3);
        assert!(!is_closed_solid(&p, &i));
        let (p, mut i) = cone(1000);
        i.extend_from_slice(&[0, 2, 3]);
        assert!(!is_closed_solid(&p, &i));
    }

    /// `n` disjoint boxes in a row; box `inverted` (if any) is wound inward.
    fn box_row(n: usize, inverted: Option<usize>) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut m = (Vec::new(), Vec::new());
        for k in 0..n {
            let o = k as f32 * 2.0;
            let b = split_box([o, 0.0, 0.0], [o + 1.0, 1.0, 1.0]);
            append(&mut m, if inverted == Some(k) { flip(b) } else { b });
        }
        m
    }

    #[test]
    fn shells_straddling_stream_chunks_are_closed() {
        // 12 triangles per box: chunk boundaries (multiples of 2^16) fall inside boxes.
        let n = 3 * STREAM_CHUNK / 12 + 7;
        let (p, i) = box_row(n, None);
        assert!(is_closed_solid(&p, &i));
        let soup: Vec<[f32; 3]> = i.iter().map(|&v| p[v as usize]).collect();
        assert!(is_closed_solid(&soup, &[]));
    }

    #[test]
    fn inverted_shell_in_a_later_chunk_is_rejected() {
        let n = 2 * STREAM_CHUNK / 12 + 100;
        // The box straddling the first chunk boundary, and one inside the second chunk.
        for bad in [STREAM_CHUNK / 12, STREAM_CHUNK / 12 + 2000] {
            let (p, i) = box_row(n, Some(bad));
            assert!(!is_closed_solid(&p, &i), "inverted box {bad}");
        }
    }

    #[test]
    fn open_shell_at_a_chunk_boundary_is_rejected() {
        let n = 2 * STREAM_CHUNK / 12 + 100;
        let (p, mut i) = box_row(n, None);
        // Drop one triangle of the box that straddles the first boundary.
        let t = STREAM_CHUNK / 12 * 12 + 1;
        i.drain(3 * t..3 * t + 3);
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn single_huge_shell_uses_the_global_check() {
        // One cone shell of 2 * 40_000 triangles exceeds `SEGMENT_LIMIT`.
        let (p, i) = cone(40_000);
        const { assert!(2 * 40_000 > SEGMENT_LIMIT) };
        assert!(is_closed_solid(&p, &i));
        let (p, mut i) = flip(cone(40_000));
        assert!(!is_closed_solid(&p, &i));
        i.truncate(i.len() - 3);
        assert!(!is_closed_solid(&p, &i));
    }

    #[test]
    fn global_check_agrees_on_small_meshes() {
        let cases = [
            (split_box([0.0; 3], [1.0; 3]), true),
            (flip(split_box([0.0; 3], [1.0; 3])), false),
            (box_row(20, None), true),
            (box_row(20, Some(7)), false),
            (cone(100), true),
        ];
        for ((p, i), expected) in cases {
            let corners = i.len();
            let weld = Weld::new(&p).unwrap();
            let tris = welded_triangles(&weld, &i, corners / 3).unwrap();
            let global = pair_edges(p.len(), &tris)
                .and_then(|pairs| Shells::new(&tris, &pairs).enclose_positive_volume(&p, &tris))
                .unwrap_or(false);
            assert_eq!(global, expected);
            assert_eq!(is_closed_solid(&p, &i), expected);
        }
    }

    #[test]
    fn mark_respects_eligibility() {
        let (p, i) = split_box([0.0; 3], [1.0; 3]);
        let mesh = ImportedMesh {
            positions: p,
            indices: i,
            ..ImportedMesh::default()
        };
        let mut meshes = vec![mesh.clone(), mesh];
        mark_closed_solids(&mut meshes, |_| false);
        assert!(meshes.iter().all(|m| !m.closed_solid));
        mark_closed_solids(&mut meshes, |m| m.material_index.is_none());
        assert!(meshes.iter().all(|m| m.closed_solid));
    }
}
