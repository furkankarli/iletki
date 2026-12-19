#!/usr/bin/env python3
"""Deterministic datasets and camera paths for the cross-library comparison.

Every library loads the same files, the way its users would:
  * 3D meshes: glTF 2.0 binary (GLB), indexed, per-face normals, one material per mesh.
  * Point clouds: LAS 1.2, point format 2 (XYZ + RGB), georeferenced offset.
  * 2D CAD lines: ``.seg2`` = b"ILSEG2\\0\\0", u64 count, then count x (x0, y0, x1, y1) f64 LE,
    absolute georeferenced coordinates (no format in common use carries plain f64 segments
    without a parser cost that would dominate; DXF fixtures come with the real-data suite).

Camera paths are written as text, one pose per frame of a period (frame i uses pose i % period):
  ``persp ex ey ez tx ty tz ux uy uz fovy_deg near far``
  ``ortho cx cy half_height``

Usage: datasets.py [--out DIR] [--only id1,id2]   (needs numpy)
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGIN_2D = (661_858.0, 4_491_159.0)
LAS_OFFSET = (661_858.0, 4_491_159.0, 100.0)
LAS_SCALE = 0.001


# ---------------------------------------------------------------------------------------------
# GLB writer
# ---------------------------------------------------------------------------------------------
class GlbBuilder:
    def __init__(self):
        self.chunks = []
        self.size = 0
        self.views = []
        self.accessors = []
        self.meshes = []
        self.nodes = []
        self.materials = []

    def _view(self, data: bytes, target: int) -> int:
        pad = (-self.size) % 4
        if pad:
            self.chunks.append(b"\0" * pad)
            self.size += pad
        self.views.append(
            {
                "buffer": 0,
                "byteOffset": self.size,
                "byteLength": len(data),
                "target": target,
            }
        )
        self.chunks.append(data)
        self.size += len(data)
        return len(self.views) - 1

    def material(self, rgba) -> int:
        self.materials.append(
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(rgba),
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                }
            }
        )
        return len(self.materials) - 1

    def mesh(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        indices: np.ndarray,
        material: int,
    ) -> int:
        positions = np.ascontiguousarray(positions, dtype="<f4")
        normals = np.ascontiguousarray(normals, dtype="<f4")
        indices = np.ascontiguousarray(indices, dtype="<u4")
        pv = self._view(positions.tobytes(), 34962)
        nv = self._view(normals.tobytes(), 34962)
        iv = self._view(indices.tobytes(), 34963)
        base = len(self.accessors)
        self.accessors.append(
            {
                "bufferView": pv,
                "componentType": 5126,
                "count": int(positions.shape[0]),
                "type": "VEC3",
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist(),
            }
        )
        self.accessors.append(
            {
                "bufferView": nv,
                "componentType": 5126,
                "count": int(normals.shape[0]),
                "type": "VEC3",
            }
        )
        self.accessors.append(
            {
                "bufferView": iv,
                "componentType": 5125,
                "count": int(indices.size),
                "type": "SCALAR",
            }
        )
        self.meshes.append(
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": base, "NORMAL": base + 1},
                        "indices": base + 2,
                        "mode": 4,
                        "material": material,
                    }
                ]
            }
        )
        return len(self.meshes) - 1

    def node(self, mesh: int, translation=None, name=None):
        n = {"mesh": mesh}
        if translation is not None:
            n["translation"] = [float(v) for v in translation]
        if name:
            n["name"] = name
        self.nodes.append(n)

    def write(self, path: Path):
        doc = {
            "asset": {"version": "2.0", "generator": "iletki compare datasets.py"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.views,
            "buffers": [{"byteLength": self.size}],
        }
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * ((-len(js)) % 4)
        binpad = (-self.size) % 4
        total = 12 + 8 + len(js) + 8 + self.size + binpad
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", self.size + binpad, 0x004E4942))
            f.writelines(self.chunks)
            f.write(b"\0" * binpad)
        os.replace(tmp, path)


# Unit box: 6 faces x 4 corners, outward per-face normals, CCW from outside.
_FACES = [
    ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
    ((0, 0, -1), [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)]),
    ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
    ((-1, 0, 0), [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]),
    ((0, 1, 0), [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)]),
    ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
]


def _subdivided_box(n: int):
    """Box in [-1, 1]^3 with each face split into n x n quads. Returns (pos, nrm, idx)."""
    pos, nrm, idx = [], [], []
    for normal, (a, b, c, d) in _FACES:
        a, b, d = np.array(a, float), np.array(b, float), np.array(d, float)
        u, v = b - a, d - a
        base = len(pos)
        for j in range(n + 1):
            for i in range(n + 1):
                pos.append(a + u * (i / n) + v * (j / n))
                nrm.append(normal)
        for j in range(n):
            for i in range(n):
                p0 = base + j * (n + 1) + i
                p1, p2, p3 = p0 + 1, p0 + n + 2, p0 + n + 1
                idx += [p0, p1, p2, p0, p2, p3]
    return np.array(pos, "f8"), np.array(nrm, "f4"), np.array(idx, "u4")


# ---------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------
def box_grid_dims(triangles: int):
    boxes = max(1, (triangles + 11) // 12)
    side = max(1, math.ceil(round(boxes ** (1.0 / 3.0), 9)))
    return boxes, side


def make_box_grid(path: Path, triangles: int):
    boxes, side = box_grid_dims(triangles)
    spacing, half_size = 2.0, 0.65
    half = (side - 1) * spacing * 0.5
    i = np.arange(boxes, dtype=np.int64)
    centers = np.stack(
        [
            (i % side) * spacing - half,
            ((i // side) % side) * spacing - half,
            (i // (side * side)) * spacing - half,
        ],
        axis=1,
    )
    bpos, bnrm, bidx = _subdivided_box(1)  # 24 verts, 36 indices
    pos = (centers[:, None, :] + bpos[None, :, :] * half_size).reshape(-1, 3)
    nrm = np.broadcast_to(bnrm, (boxes, 24, 3)).reshape(-1, 3)
    idx = (bidx[None, :] + (i[:, None] * 24)).reshape(-1)
    g = GlbBuilder()
    mat = g.material((0.38, 0.55, 0.72, 1.0))
    g.node(g.mesh(pos, nrm, idx, mat), name="box_grid")
    g.write(path)
    return {"boxes": boxes, "triangles": boxes * 12, "bound_half": half + half_size}


def make_box_assembly(path: Path, parts: int):
    side = max(1, math.ceil(round(parts ** (1.0 / 3.0), 9)))
    spacing = 3.0
    half = (side - 1) * spacing * 0.5
    bpos, bnrm, bidx = _subdivided_box(2)  # 54 verts, 48 triangles
    g = GlbBuilder()
    palette = [
        (0.30 + 0.04 * k, 0.45 + 0.025 * ((k * 7) % 16), 0.70 - 0.02 * k, 1.0)
        for k in range(16)
    ]
    mats = [g.material(c) for c in palette]
    golden = 0.6180339887498949
    for p in range(parts):
        ext = np.array(
            [
                0.5 + 0.6 * ((p * golden) % 1.0),
                0.5 + 0.6 * ((p * golden * 2.0) % 1.0),
                0.5 + 0.6 * ((p * golden * 3.0) % 1.0),
            ]
        )
        center = (
            (p % side) * spacing - half,
            ((p // side) % side) * spacing - half,
            (p // (side * side)) * spacing - half,
        )
        g.node(
            g.mesh(bpos * ext, bnrm, bidx, mats[p % 16]),
            translation=center,
            name=f"part_{p:05d}",
        )
    g.write(path)
    return {"parts": parts, "triangles": parts * 48, "bound_half": half + 1.1}


def point_grid_side(count: int) -> int:
    return max(1, math.ceil(math.sqrt(count)))


def make_point_grid(path: Path, count: int):
    side = point_grid_side(count)
    step = 0.05
    i = np.arange(count, dtype=np.int64)
    x = (i % side) * step
    y = (i // side) * step
    z = 2.0 * np.sin(x * 0.15) * np.cos(y * 0.11) + 0.3 * np.sin(x * 1.3 + y * 0.7)
    t = np.clip((z + 2.3) / 4.6, 0.0, 1.0)
    r = (40 + 200 * t).astype(np.uint16) * 257
    gch = (120 + 100 * np.sin(t * math.pi)).astype(np.uint16) * 257
    b = (230 - 180 * t).astype(np.uint16) * 257
    extent = side * step
    gx = x + LAS_OFFSET[0] - extent * 0.5
    gy = y + LAS_OFFSET[1] - extent * 0.5
    gz = z + LAS_OFFSET[2]
    rec = np.zeros(
        count,
        dtype=[
            ("x", "<i4"),
            ("y", "<i4"),
            ("z", "<i4"),
            ("i", "<u2"),
            ("ret", "u1"),
            ("cls", "u1"),
            ("ang", "i1"),
            ("ud", "u1"),
            ("src", "<u2"),
            ("r", "<u2"),
            ("g", "<u2"),
            ("b", "<u2"),
        ],
    )
    rec["x"] = np.round((gx - LAS_OFFSET[0]) / LAS_SCALE).astype(np.int32)
    rec["y"] = np.round((gy - LAS_OFFSET[1]) / LAS_SCALE).astype(np.int32)
    rec["z"] = np.round((gz - LAS_OFFSET[2]) / LAS_SCALE).astype(np.int32)
    rec["ret"] = 0b0000_1001  # return 1 of 1
    rec["cls"] = 2
    rec["r"], rec["g"], rec["b"] = r, gch, b
    hdr = bytearray(227)
    hdr[0:4] = b"LASF"
    hdr[24], hdr[25] = 1, 2
    hdr[26:58] = b"iletki compare".ljust(32, b"\0")
    hdr[58:90] = b"datasets.py".ljust(32, b"\0")
    struct.pack_into("<HH", hdr, 90, 1, 2026)
    struct.pack_into("<HIIBHI", hdr, 94, 227, 227, 0, 2, 26, count)
    struct.pack_into("<5I", hdr, 111, count, 0, 0, 0, 0)
    struct.pack_into("<3d", hdr, 131, LAS_SCALE, LAS_SCALE, LAS_SCALE)
    struct.pack_into("<3d", hdr, 155, *LAS_OFFSET)
    qx = rec["x"] * LAS_SCALE + LAS_OFFSET[0]
    qy = rec["y"] * LAS_SCALE + LAS_OFFSET[1]
    qz = rec["z"] * LAS_SCALE + LAS_OFFSET[2]
    struct.pack_into(
        "<6d", hdr, 179, qx.max(), qx.min(), qy.max(), qy.min(), qz.max(), qz.min()
    )
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(hdr)
        rec.tofile(f)
    os.replace(tmp, path)
    return {
        "points": count,
        "extent": extent,
        "center": [LAS_OFFSET[0], LAS_OFFSET[1], LAS_OFFSET[2]],
    }


def line_grid_dims(count: int):
    cols = max(1, math.ceil(math.sqrt(count * 2.0)))
    rows = max(1, -(-count // cols))
    return cols, rows


def make_line_grid(path: Path, count: int):
    cols, rows = line_grid_dims(count)
    i = np.arange(count, dtype=np.int64)
    bx = (i % cols) * 2.0 + ORIGIN_2D[0]
    by = (i // cols) * 1.0 + ORIGIN_2D[1]
    even = (i % 2) == 0
    seg = np.empty((count, 4), dtype="<f8")
    seg[:, 0], seg[:, 1] = bx, by
    seg[:, 2] = np.where(even, bx + 1.8, bx)
    seg[:, 3] = np.where(even, by, by + 0.9)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(b"ILSEG2\0\0")
        f.write(struct.pack("<Q", count))
        seg.tofile(f)
    os.replace(tmp, path)
    return {"segments": count, "cols": cols, "rows": rows}


# ---------------------------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------------------------
def orbit_poses(center, radius, period):
    out = []
    near = max(radius * 0.002, 0.05)
    far = radius * 2000.0
    for f in range(period):
        a = f * math.tau / period
        eye = (
            center[0] + radius * math.sin(a),
            center[1] - radius * math.cos(a),
            center[2] + radius * 0.45,
        )
        out.append(
            "persp "
            + " ".join(
                repr(float(v)) for v in (*eye, *center, 0.0, 0.0, 1.0, 50.0, near, far)
            )
        )
    return out


def pan_zoom_poses(cols, rows, height_px, period):
    out = []
    w, h = cols * 2.0, rows * 1.0
    for f in range(period):
        a = (f % period) / period * math.tau
        cx = ORIGIN_2D[0] + w * 0.5 + math.sin(a) * w * 0.10
        cy = ORIGIN_2D[1] + h * 0.5 + math.cos(a) * h * 0.12
        zoom = 2.0 + 0.55 * math.sin(a * 2.0 + 0.4)  # pixels per world unit
        out.append(f"ortho {cx!r} {cy!r} {0.5 * height_px / zoom!r}")
    return out


def build(spec, out: Path, only=None):
    out.mkdir(parents=True, exist_ok=True)
    height = spec["render"]["height"]
    index = {}
    for sc in spec["scenarios"]:
        sid, ds, cam = sc["id"], sc["dataset"], sc["camera"]
        if only and sid not in only:
            continue
        kind = ds["kind"]
        if kind == "line_grid":
            data = out / f"line_grid_{ds['count']}.seg2"
            meta = {"segments": ds["count"]}
            cols, rows = line_grid_dims(ds["count"])
            if not data.exists():
                meta = make_line_grid(data, ds["count"])
            poses = pan_zoom_poses(cols, rows, height, cam["period"])
        elif kind == "box_grid":
            data = out / f"box_grid_{ds['triangles']}.glb"
            boxes, side = box_grid_dims(ds["triangles"])
            bound_half = (side - 1) * 2.0 * 0.5 + 0.65
            meta = {"boxes": boxes, "triangles": boxes * 12}
            if not data.exists():
                meta = make_box_grid(data, ds["triangles"])
            poses = orbit_poses((0.0, 0.0, 0.0), bound_half * 2.4 + 6.0, cam["period"])
        elif kind == "box_assembly":
            data = out / f"box_assembly_{ds['parts']}.glb"
            side = max(1, math.ceil(round(ds["parts"] ** (1.0 / 3.0), 9)))
            bound_half = (side - 1) * 3.0 * 0.5 + 1.1
            meta = {"parts": ds["parts"], "triangles": ds["parts"] * 48}
            if not data.exists():
                meta = make_box_assembly(data, ds["parts"])
            poses = orbit_poses((0.0, 0.0, 0.0), bound_half * 2.4 + 6.0, cam["period"])
        elif kind == "point_grid":
            data = out / f"point_grid_{ds['count']}.las"
            extent = point_grid_side(ds["count"]) * 0.05
            meta = {"points": ds["count"]}
            if not data.exists():
                meta = make_point_grid(data, ds["count"])
            poses = orbit_poses(LAS_OFFSET, extent * 0.9, cam["period"])
        else:
            raise SystemExit(f"unknown dataset kind {kind}")
        cam_path = out / f"{sid}.cam"
        cam_path.write_text("# iletki compare camera v1\n" + "\n".join(poses) + "\n")
        index[sid] = {"dataset": str(data), "cameras": str(cam_path), **meta}
        print(
            f"[datasets] {sid}: {data.name} ({data.stat().st_size / 2**20:.1f} MiB)",
            flush=True,
        )
    return index


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="out/compare/datasets")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    spec = json.loads((HERE / "workloads.json").read_text())
    only = {s for s in args.only.split(",") if s}
    index = build(spec, Path(args.out), only or None)
    json.dump(index, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
