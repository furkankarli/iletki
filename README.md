# iletki

A framework-agnostic `wgpu` viewport library for 2D and 3D CAD, GIS, and editors. Add cameras,
scene rendering, and GPU picking to a Rust application while keeping control of its window,
event loop, and GPU device.

Run the interactive desktop demo from a checkout.

```sh
cargo run --release --locked -p iletki-demo
```

![Top, perspective, front, and right views of the same STEP parts, with an orange selection outline and transform gizmo](docs/images/quad-view.webp)

## Real model demos

| STEP orbit and selection | Live IFC section |
| --- | --- |
| ![The camera orbits two STEP parts, then an outline and transform gizmo mark the selected part](docs/images/step-selection.gif) | ![A moving horizontal section opens the West Riverside Hospital IFC model and reveals its interior](docs/images/ifc-section.gif) |

The STEP captures use the NIST CTC-02 and CTC-04 parts, tessellated, recolored, and spaced
for inspection. [NIST model source](https://www.nist.gov/ctl/smart-connected-systems-division/smart-connected-manufacturing-systems-group/mbe-pmi-0)

The IFC clip shows the main building from Wawan Solihin's West Riverside Hospital
architecture and structure models, hosted by the University of Auckland OpenIFC Model
Repository. The models were tessellated, framed around the main building, and sectioned
in iletki. [Model source](https://huggingface.co/datasets/sylvainHellin/ifc-bench/tree/ebacaf2de71cedd7226897497fcdf8b143c5b66f/projects/west_riverside_hospital) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Why iletki?

- **Embed a viewport in your renderer.** Use a resolved offscreen `TextureView` or composite it
  into your own `wgpu::RenderPass`. An optional adapter supplies an `egui_wgpu` paint callback.
- **Keep local detail in large worlds.** World coordinates and cameras use `f64`. The 2D renderer
  uses split coordinates, and the 3D renderer uses camera-relative transforms and Reversed-Z.
- **Reuse work between frames.** `OnDemand` caches static geometry so a crosshair or hover
  overlay can update on its own. Choose `Continuous` for live simulation and animation.
- **Build an editor around a shared scene.** Give multiple viewports independent cameras and
  use 64-bit GPU picking, selection outlines, section planes, and transform gizmos.

## Benchmarks

Synchronized offscreen frame latency on an NVIDIA GeForce RTX 4050 Laptop GPU with Vulkan,
at 4× MSAA. Three release runs contributed samples to each workload.

| Workload | Frames | p50 | p95 |
| --- | ---: | ---: | ---: |
| Pan and zoom across 500,000 2D segments at 1024×768 | 180 | 0.31 ms | 0.47 ms |
| Update the crosshair in the same scene with zero static redraws | 90 | 0.10 ms | 0.13 ms |
| Orbit 100,000 instanced boxes (1.2 million triangles) at 800×600 | 180 | 1.47 ms | 1.67 ms |

[Benchmark commands, measurement scope, and raw CSV data](docs/benchmarks.md)

## Quick start

```rust
use iletki::{
    Camera, Mesh3D, PickId, Scene3DLayer, StandardView, Vec3,
    ViewportConfig, ViewportHost, ViewportLayer, Bounds3,
};

// 1. Create a viewport sharing your existing wgpu::Device
let mut host = ViewportHost::new(&device, ViewportConfig::default())?;

// 2. Build a 3D scene anchored at f64 world coordinates
let mut scene = Scene3DLayer::new(1);
let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
mesh.push_box_with_edges(
    Vec3::splat(-1.0),
    Vec3::splat(1.0),
    [70, 185, 235, 255],
    [12, 16, 24, 110],
    PickId::new(1, 42, 0),
    true,
);
let id = scene.insert(mesh);
scene.set_selected(id, true); // Enables Jump-Flood selection outline

// 3. Frame a standard CAD isometric view
let bounds = Bounds3::from_corners(Vec3::splat(-1.0), Vec3::splat(1.0));
let (cam, _pivot) = Camera::standard_view_3d(
    StandardView::Isometric,
    bounds,
    host.logical_size(),
    1.2,
    true,
);
*host.camera_mut() = cam;

// 4. Render to a zero-copy TextureView (or use prepare_for_pass / paint_into_pass)
let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene];
let frame = host.render_to_texture(&device, &queue, &mut encoder, &(), &mut layers);
```

For native asynchronous picking in an event-driven UI, submit the frame, call `begin_pick_rect`, and schedule checks with `PendingPick::try_read` until the result is ready. WebGPU drives its mapping callbacks asynchronously. See the [`ViewportHost` API](crates/iletki-wgpu/src/host.rs).

The [standalone egui example](examples/egui) shows how to render a viewport through an
`egui_wgpu` callback and pick an object. It uses registry dependencies. From a checkout, the
package verification command below runs it against locally built archives.

The [Slint desktop example](examples/slint) uses the `iletki-slint` adapter to display a shared
`wgpu 30` texture and demonstrate panning, zooming, resizing, and picking.

The [GPUI adapter](crates/iletki-gpui) delivers BGRA images asynchronously for GPUI 0.3.0
and maps logical points to 64-bit GPU picks. It copies pixels through CPU memory on redraw.

## Which crate should I use?

| Crate | Use it when |
| --- | --- |
| [`iletki`](crates/iletki) | You want the usual starting point. The default features include the GPU host and both scene layers. Choose `cad2d` or `cad3d` with default features disabled to use a single scene layer. |
| [`iletki-core`](crates/iletki-core) | You need `f64` math, cameras, navigation, or viewport input types without runtime dependencies. |
| [`iletki-wgpu`](crates/iletki-wgpu) | You have your own rendering layers and need a viewport host with render targets, caching, compositing, and picking. |
| [`iletki-2d`](crates/iletki-2d) | You need split-precision lines and fills, spatial culling, grids, or overlays for 2D drawings. |
| [`iletki-3d`](crates/iletki-3d) | You need 3D meshes, instancing, selection outlines, section planes, or transform gizmos. |
| [`iletki-egui`](crates/iletki-egui) | You use `egui` or `eframe` and want a paint callback and input translation for your viewport. |
| [`iletki-slint`](crates/iletki-slint) | You use Slint and want GPU texture import, image cropping, DPI handling, and picking. |
| [`iletki-gpui`](crates/iletki-gpui) | You use GPUI and need on-demand images, resizing and asynchronous picking. |

The workspace also contains the unpublished `iletki-demo` desktop app and `xtask` development tool.
See the [architecture guide](docs/architecture.md) for crate layering and renderer integration.
See the [changelog](CHANGELOG.md) for release changes.

## Development and CI

```sh
# Headless visual showcase (writes PNGs and timing CSVs to target/showcase)
cargo run --release --locked -p iletki --example showcase

# Full quality gate (fmt, clippy, tests, docs, cargo-deny, wasm32)
rustup target add wasm32-unknown-unknown
cargo install --locked cargo-deny
cargo xtask ci
```

Run `python3 .github/scripts/package-smoke.py` with Python 3.12 or later to build all
publishable archives, verify their license files, and run the standalone egui example as a
consumer of those archives. The test consumer also compiles the packaged Slint and GPUI adapters.
The example needs a working `wgpu` adapter.

## Platform tests

The [CI workflow](.github/workflows/ci.yml) checks rendered pixels and 64-bit picking on
Linux/Vulkan (Mesa lavapipe), Linux/OpenGL (Mesa llvmpipe), Windows/DX12, macOS/Metal,
and Chrome/WebGPU. Each job requires its named backend. These headless tests cover
offscreen rendering, live section clipping, selection outlines, MRT selection previews,
and 64-bit picking. CI also runs the standalone egui example (compositing into an egui
render pass) and the standalone Slint example (`--smoke`).

## Troubleshooting

### Random `SIGSEGV` in parallel GPU tests on Linux (Vulkan loader)

**Symptom:** `cargo test` (or any program that creates Vulkan instances on several threads at
once) occasionally crashes with `SIGSEGV`. A native backtrace stops in `libvulkan.so.1`:

```text
#0 loader_get_icd_and_device
#1 terminator_SetDebugUtilsObjectNameEXT
#2 SetDebugUtilsObjectNameEXT
```

Another thread is usually inside `vkEnumeratePhysicalDevices` or `vkCreateInstance` at the
same moment.

**Cause:** a cross-thread use-after-free in the Khronos Vulkan loader, not in iletki, wgpu or
the GPU driver. One thread's instance setup frees loader bookkeeping while another thread looks
up a device through the process-wide instance list. Upstream fixed it in
[KhronosGroup/Vulkan-Loader#1866](https://github.com/KhronosGroup/Vulkan-Loader/pull/1866)
(see also [#2018](https://github.com/KhronosGroup/Vulkan-Loader/issues/2018)). The fix first
shipped in Vulkan SDK **1.4.350**.

- **Without the fix:** loaders older than 1.4.350. The crash was reproduced with Fedora 44
  `vulkan-loader-1.4.341`. Older loaders, such as Ubuntu 24.04 `libvulkan1 1.3.275`, also predate
  the fix, but the crash has not been reproduced on them.
- **Fixed:** 1.4.350 and later.

Measured on Fedora 44 with 100 runs of the `iletki-3d` scene3d tests at the default parallelism:

| Loader | Runs that crashed |
|---|---|
| 1.4.341 | 46/100 |
| 1.4.363 | 0/100 |

A standalone `ash` program shows the same split (10/10 vs 0/10).

**Fix:** use a loader of 1.4.350 or newer. Update the distribution package when it is
available, or point the dynamic linker at a newer `libvulkan.so.1` for the test run:

```sh
LD_LIBRARY_PATH=/path/to/vulkan-loader-1.4.363/lib64 cargo test --workspace --all-features
```

Check which loader a process loads with `LD_DEBUG=libs ... 2>&1 | grep libvulkan`.

iletki does not enforce a loader version at runtime. Applications that create Vulkan devices on
one thread at a time are not affected.

Fixed loaders serialize concurrent instance creation behind a global lock. Parallel tests
therefore stay correct but can run slower while other threads are creating instances.

## Support iletki

If iletki helps your project, you can support its development through [GitHub Sponsors](https://github.com/sponsors/furkankarli).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
