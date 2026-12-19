# Cross-library viewport comparison

Reproducible comparison of iletki against other embeddable CAD / engineering / scientific
viewport libraries. Each library loads **the same files** through its own public loader, renders
**the same camera path** at the same resolution and MSAA, and every result is backed by a
screenshot that must pass an automatic visual check before it is reported.

```sh
docs/benchmarks/repro/compare.sh --gpu "RTX 4050"                 # full protocol, all libraries
docs/benchmarks/repro/compare.sh --gpu "Radeon" --profile quick   # smoke test
docs/benchmarks/repro/compare.sh --gpu "RTX 4050" --libs iletki,vtk --only 3d_assembly_10k
```

The result directory (`out/compare/<time>-<gpu>/`) contains `summary.md`, `raw.csv`,
`manifest.json` (revision, toolchain, OS, CPU governor, packages, renderer strings, dataset
SHA-256), `validation.json`, `montage.png`, `shots/` and per-job `logs/`.

## Requirements

| Library | Needs | Notes |
|---|---|---|
| iletki | Rust toolchain (`cargo`) | Built from this checkout: `--example compare_bench`, features `cad2d,cad3d,points,io`, no `profiling`. |
| VTK | Python 3 + `vtk` (e.g. `pip install vtk==9.5.2`) | OpenGL through EGL; the device index is probed by renderer name. |
| Open CASCADE | `DRAWEXE` (OCCT DRAW harness, e.g. Fedora `opencascade-draw`) | GLX/WGL; 3D suite only. On hybrid laptops GLX follows the display server's GPU, so the other GPU may be unavailable. |
| Harness | Python 3, `numpy`, `Pillow` | Dataset generation, validation and summary. |

A library whose requirements are missing, or that cannot create a context on the requested GPU,
is skipped and the reason is written to `manifest.json` and `summary.md`.

## What is measured

All adapters share these boundaries:

- **TTFP** (time to first pixel): the clock starts before the file is read and stops when the
  first frame has completed on the GPU. It covers parse, scene build, upload and first draw.
  The GPU context and the viewport/window exist before the clock starts, as in a running
  application. The dataset is pre-read into the OS page cache before every job.
- **Latency**: for each frame, set the camera pose, render, and wait until the GPU has finished.
  p50 is the median of per-run medians; p95/p99 pool all frames of all runs.
- **Throughput**: frames are submitted back to back, two in flight for wgpu, and as deep as the
  driver queues for OpenGL, with one wait at the end. The result is the average frame time.
- **Screenshot**: pose `screenshot_frame` of the camera path, written to `shots/`.

Protocol (`workloads.json`): `full` = 120 warm-up + 1000 measured frames + 1000 throughput
frames, 5 runs; `quick` = 20 + 120 + 120, 2 runs. Library order alternates every run, and all
libraries run one scenario before the next scenario starts, so thermal drift is shared.

Vsync is disabled for OpenGL (`__GL_SYNC_TO_VBLANK=0`, `vblank_mode=0`); all rendering is
off-screen, so presentation is not part of any number.

## Visual validation

Shading models differ between libraries, so `validate.py` compares coverage, meaning the pixels
that differ from the background. Its checks are:

- The image is not uniform. This catches empty renders and wrong-buffer readbacks.
- The coverage mask overlaps iletki's with IoU >= 0.80.
- Covered area is within 10 percentage points of iletki's.

A failed check marks the row **invalid** and suppresses its ratios. `montage.png` shows all
screenshots side by side.

## Datasets and cameras (`datasets.py`)

Datasets are generated deterministically (no randomness) into `out/compare/datasets/`. SHA-256
values are recorded in each manifest.

| Kind | File | Content |
|---|---|---|
| `box_grid` | GLB | One indexed mesh of axis-aligned boxes (24 vertices / 12 triangles per box), one material. |
| `box_assembly` | GLB | N separate parts, one mesh and node each (54 vertices / 48 triangles), node translations, 16 materials. Models a CAD assembly. |
| `point_grid` | LAS 1.2, format 2 | Height-field surface with RGB, 0.05 m spacing, georeferenced offset (UTM-like). |
| `line_grid` | `.seg2` | Alternating horizontal/vertical CAD segments at georeferenced coordinates, stored as f64. |

`.seg2` is `b"ILSEG2\0\0"`, a little-endian `u64` count, then `count x (x0, y0, x1, y1)` as
`f64`. Camera files hold one pose per line, and frame `i` uses pose `i % period`:
`persp ex ey ez tx ty tz ux uy uz fovy_deg near far` or `ortho cx cy half_height`.

## Adapter contract

An adapter receives a job file of `key=value` lines and appends CSV rows to `out_csv` with the
columns `library,version,renderer,scenario,run,phase,frame,ms,extra`. The phases are `load`,
`ttfp`, `frame` and `throughput`. Each adapter must:

1. Print `RENDERER: <GPU renderer string>`. The orchestrator rejects runs on another GPU.
2. Create its context and view before starting the TTFP clock.
3. Use the library's recommended public path for the data type. Note any non-default setting in
   the adapter's header comment.
4. Write `<shot>.png` (or `.ppm`) of the screenshot pose.

Job keys: `scenario suite run dataset cameras width height msaa warmup frames
throughput_frames frames_in_flight screenshot_frame background_rgba8 out_csv shot style.*`.

The iletki adapter also reads an optional `style.iletki_point_shape` (`circle`, `disc`, `square`)
to compare its splat styles on one machine. Published comparisons use the default `circle`.

Competitor adapters live in `docs/benchmarks/repro/competitors/<name>/`. See
[`../competitors/README.md`](../competitors/README.md).
