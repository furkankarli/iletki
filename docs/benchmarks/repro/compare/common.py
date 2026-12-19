"""Shared helpers for Python competitor adapters: job file, cameras, datasets, CSV rows.

The job file is ``key=value`` lines written by ``run.py``. CSV rows have the columns
``library,version,renderer,scenario,run,phase,frame,ms,extra`` (see README.md).
"""

import struct
import time

import numpy as np


class Job(dict):
    @classmethod
    def load(cls, path):
        job = cls()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    job[k.strip()] = v.strip()
        return job

    def int(self, key):
        return int(self[key])

    def rgba(self, key):
        return tuple(int(x) for x in self[key].split(","))


def load_cameras(path):
    """Returns a list of ``("persp", eye, target, up, fovy_deg, near, far)`` or
    ``("ortho", cx, cy, half_height)`` tuples."""
    poses = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            v = [float(x) for x in parts[1:]]
            if parts[0] == "persp":
                poses.append(("persp", v[0:3], v[3:6], v[6:9], v[9], v[10], v[11]))
            elif parts[0] == "ortho":
                poses.append(("ortho", v[0], v[1], v[2]))
            else:
                raise ValueError(f"bad camera line: {line!r}")
    if not poses:
        raise ValueError("camera file has no poses")
    return poses


def read_seg2(path):
    """Returns an (N, 4) float64 array of absolute segment coordinates."""
    with open(path, "rb") as f:
        if f.read(8) != b"ILSEG2\0\0":
            raise ValueError("not a seg2 file")
        (count,) = struct.unpack("<Q", f.read(8))
        seg = np.fromfile(f, dtype="<f8", count=count * 4)
    if seg.size != count * 4:
        raise ValueError("seg2 truncated")
    return seg.reshape(count, 4)


LAS_FORMAT_2 = np.dtype(
    [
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
    ]
)


def read_las_format2(path):
    """Minimal LAS 1.2 point format 2 reader. Returns (xyz float64 (N,3), rgb uint8 (N,3))."""
    with open(path, "rb") as f:
        hdr = f.read(227)
        if hdr[0:4] != b"LASF":
            raise ValueError("not a LAS file")
        (offset,) = struct.unpack_from("<I", hdr, 96)
        fmt = hdr[104]
        (rec_len,) = struct.unpack_from("<H", hdr, 105)
        (count,) = struct.unpack_from("<I", hdr, 107)
        scale = struct.unpack_from("<3d", hdr, 131)
        origin = struct.unpack_from("<3d", hdr, 155)
        if fmt != 2 or rec_len != LAS_FORMAT_2.itemsize:
            raise ValueError(f"unsupported LAS point format {fmt}/{rec_len}")
        f.seek(offset)
        rec = np.fromfile(f, dtype=LAS_FORMAT_2, count=count)
    xyz = np.empty((count, 3), dtype=np.float64)
    for axis, name in enumerate("xyz"):
        xyz[:, axis] = rec[name] * scale[axis] + origin[axis]
    rgb = np.stack([rec["r"] >> 8, rec["g"] >> 8, rec["b"] >> 8], axis=1).astype(
        np.uint8
    )
    return xyz, rgb


class Rows:
    def __init__(self, path, library, version, renderer, job):
        self.path = path
        renderer = renderer.replace('"', "'")
        self.prefix = f'{library},{version},"{renderer}",{job["scenario"]},{job["run"]}'
        self.buf = []

    def row(self, phase, frame, ms, extra=""):
        self.buf.append(f"{self.prefix},{phase},{frame},{ms:.6f},{extra}\n")

    def flush(self):
        with open(self.path, "a") as f:
            f.writelines(self.buf)
        self.buf.clear()


def now():
    return time.perf_counter()


def ms_since(t0):
    return (time.perf_counter() - t0) * 1000.0
