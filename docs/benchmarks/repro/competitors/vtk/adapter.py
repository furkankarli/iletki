#!/usr/bin/env python3
"""VTK adapter of the cross-library comparison (OpenGL, offscreen render window).

Uses VTK's best-performing standard paths:
  * 3D: vtkGLTFReader -> vtkCompositePolyDataMapper (one batched mapper for every part),
    backface culling when the workload allows it.
  * 2D: vtkPolyData lines with float64 points (VTK's shift/scale handles georeferenced
    coordinates), lighting off.
  * Points: vtkPolyData vertices, float64 points, 3 px points rendered as spheres (round).

GPU selection is done by the orchestrator through the GL vendor environment variables; the
adapter prints the renderer string so the run can be checked.

Usage: adapter.py <job.txt>
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "compare"))

import numpy as np
import vtk
from common import Job, Rows, load_cameras, ms_since, now, read_las_format2, read_seg2
from vtk.util import numpy_support


def apply_camera(ren, pose, height):
    cam = ren.GetActiveCamera()
    if pose[0] == "ortho":
        _, cx, cy, half_h = pose
        cam.ParallelProjectionOn()
        cam.SetPosition(cx, cy, 10.0)
        cam.SetFocalPoint(cx, cy, 0.0)
        cam.SetViewUp(0.0, 1.0, 0.0)
        cam.SetParallelScale(half_h)
        cam.SetClippingRange(0.01, 1000.0)
    else:
        _, eye, target, up, fovy, near, far = pose
        cam.ParallelProjectionOff()
        cam.SetPosition(*eye)
        cam.SetFocalPoint(*target)
        cam.SetViewUp(*up)
        cam.SetViewAngle(fovy)
        cam.SetClippingRange(near, far)


def double_points(xyz):
    pts = vtk.vtkPoints()
    pts.SetDataTypeToDouble()
    pts.SetData(
        numpy_support.numpy_to_vtk(
            np.ascontiguousarray(xyz, dtype=np.float64), deep=True
        )
    )
    return pts


def cells(n_cells, per_cell):
    offsets = np.arange(0, n_cells * per_cell + 1, per_cell, dtype=np.int64)
    conn = np.arange(n_cells * per_cell, dtype=np.int64)
    arr = vtk.vtkCellArray()
    arr.SetData(
        numpy_support.numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True),
    )
    return arr


def build_actor(job):
    suite = job["suite"]
    path = job["dataset"]
    if suite == "2d":
        seg = read_seg2(path)
        xyz = np.zeros((seg.shape[0] * 2, 3))
        xyz[0::2, 0], xyz[0::2, 1] = seg[:, 0], seg[:, 1]
        xyz[1::2, 0], xyz[1::2, 1] = seg[:, 2], seg[:, 3]
        poly = vtk.vtkPolyData()
        poly.SetPoints(double_points(xyz))
        poly.SetLines(cells(seg.shape[0], 2))
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        r, g, b, _ = job.rgba("style.line_rgba8")
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.SetColor(r / 255.0, g / 255.0, b / 255.0)
        prop.SetLineWidth(float(job.get("style.line_width_px", "1")))
        return actor, f"segments={seg.shape[0]}"
    if suite == "3d":
        reader = vtk.vtkGLTFReader()
        reader.SetFileName(path)
        reader.Update()
        data = reader.GetOutput()
        mapper_cls = (
            getattr(vtk, "vtkCompositePolyDataMapper", None)
            or vtk.vtkCompositePolyDataMapper2
        )
        mapper = mapper_cls()
        mapper.SetInputDataObject(data)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.38, 0.55, 0.72)
        prop.SetAmbient(0.25)
        prop.SetDiffuse(0.75)
        if job.get("style.backface_culling") == "true":
            prop.BackfaceCullingOn()
        it = data.NewIterator()
        it.InitTraversal()
        blocks, tris = 0, 0
        while not it.IsDoneWithTraversal():
            ds = it.GetCurrentDataObject()
            blocks += 1
            tris += ds.GetNumberOfPolys() if hasattr(ds, "GetNumberOfPolys") else 0
            it.GoToNextItem()
        return actor, f"blocks={blocks};triangles={tris}"
    if suite == "points":
        xyz, rgb = read_las_format2(path)
        poly = vtk.vtkPolyData()
        poly.SetPoints(double_points(xyz))
        poly.SetVerts(cells(xyz.shape[0], 1))
        colors = numpy_support.numpy_to_vtk(
            rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR
        )
        colors.SetName("rgb")
        poly.GetPointData().SetScalars(colors)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetColorModeToDirectScalars()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetPointSize(float(job.get("style.point_size_px", "3")))
        if job.get("style.point_shape") == "round":
            prop.RenderPointsAsSpheresOn()
        prop.LightingOff()
        return actor, f"points={xyz.shape[0]}"
    raise SystemExit(f"unknown suite {suite}")


def main():
    job = Job.load(sys.argv[1])
    width, height, msaa = job.int("width"), job.int("height"), job.int("msaa")
    poses = load_cameras(job["cameras"])
    bg = job.rgba("background_rgba8")

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(width, height)
    rw.SetMultiSamples(msaa)
    rw.SetSwapBuffers(0)
    ren = vtk.vtkRenderer()
    ren.SetBackground(bg[0] / 255.0, bg[1] / 255.0, bg[2] / 255.0)
    rw.AddRenderer(ren)
    rw.Render()
    rw.WaitForCompletion()
    caps = rw.ReportCapabilities()
    renderer = " ".join(
        line.split(":", 1)[1].strip()
        for line in caps.splitlines()
        if "OpenGL renderer string" in line or "OpenGL version string" in line
    )
    print("RENDERER:", renderer, flush=True)
    rows = Rows(
        job["out_csv"],
        "vtk",
        vtk.vtkVersion.GetVTKVersion(),
        renderer or "unknown",
        job,
    )

    t0 = now()
    actor, info = build_actor(job)
    ren.AddActor(actor)
    load_ms = ms_since(t0)
    apply_camera(ren, poses[0], height)
    rw.Render()
    rw.WaitForCompletion()
    ttfp = ms_since(t0)
    rows.row("load", -1, load_ms, info)
    rows.row("ttfp", -1, ttfp, info)

    warmup, frames = job.int("warmup"), job.int("frames")
    for i in range(warmup):
        apply_camera(ren, poses[i % len(poses)], height)
        rw.Render()
        rw.WaitForCompletion()
    for i in range(frames):
        apply_camera(ren, poses[(warmup + i) % len(poses)], height)
        t = now()
        rw.Render()
        cpu = ms_since(t)
        rw.WaitForCompletion()
        rows.row("frame", i, ms_since(t), f"cpu_ms={cpu:.6f}")
    rows.flush()

    # OpenGL has no explicit frames-in-flight control; the driver queues as it sees fit.
    tp = job.int("throughput_frames")
    t = now()
    for i in range(tp):
        apply_camera(ren, poses[i % len(poses)], height)
        rw.Render()
    rw.WaitForCompletion()
    total = ms_since(t)
    rows.row(
        "throughput",
        -1,
        total / max(tp, 1),
        f"frames={tp};in_flight=driver;total_ms={total:.3f}",
    )
    rows.flush()

    apply_camera(ren, poses[job.int("screenshot_frame") % len(poses)], height)
    rw.Render()
    rw.WaitForCompletion()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.ReadFrontBufferOff()  # SwapBuffers is off: the frame lives in the back buffer.
    w2i.ShouldRerenderOff()
    w2i.Update()
    writer = vtk.vtkPNGWriter()
    shot = job["shot"] + ".png"
    writer.SetFileName(shot)
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()
    print(
        f"[vtk {job['scenario']}] ttfp={ttfp:.1f}ms load={load_ms:.1f}ms shot={shot}",
        flush=True,
    )
    rw.Finalize()


if __name__ == "__main__":
    main()
