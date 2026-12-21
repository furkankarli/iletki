# Testing iletki

Run `cargo xtask ci` from the workspace root. The native suite runs with all features.
Cargo continues to the other test binaries after a failure and returns a failing status.
The Linux CI jobs also exercise the minimal facade, the serial CPU code and Mesa OpenGL.

## Runtime coverage of recent rendering changes

The tests in `crates/iletki-3d/tests/depth_prepass.rs` compare every color pixel, depth
sample, selection preview and pick of the depth prepass (`DepthPrepass::On`), of the
bit-exact indexing of chunks above 524,288 vertices, and of large chunks that keep one pick id
or one colour against the single-pass, per-vertex rendering. With profiling they also check that
the depth-only, single pick id and single-colour paths really draw (OpenGL keeps per-vertex
colours). OpenGL cannot sample multisampled depth, so there the depth is read through depth
tests, resolved per sample; a self-check compares that readout with sampling where both exist.

CI runs them on Vulkan (lavapipe), Mesa OpenGL, DX12 (WARP) and Metal. The slowest of them run
in their own jobs on software adapters (`vulkan-slow`, `opengl-slow`, `dx12-large-chunks`);
`ILETKI_CI_SKIP_TESTS` (space separated test names) keeps them out of `cargo xtask ci` there.
Locally they have also run on NVIDIA and RADV.

On Metal, the section plane and cap comparisons fail: the single pass does not repeat its own
selection preview at exact coplanar depth ties on the per-sample `discard` path (a few samples,
never sample 0). The tests report this ("Off again differs from Off") and stay enabled.

```sh
WGPU_BACKEND=dx12 ILETKI_EXPECT_BACKEND=dx12 \
  cargo test --locked -p iletki-3d --all-features --test depth_prepass
```

## Reproduce a rendering failure

Set both backend variables. `WGPU_BACKEND` selects the backend for wgpu.
`ILETKI_EXPECT_BACKEND` makes missing or mismatched adapters fail the test.
Without an expected backend, GPU tests can return early on a machine with no adapter.
Some tests also require optional features such as timestamps. An unsupported feature
can cause an early return that Rust reports as a pass. Check the adapter and the
feature requirements before interpreting a local result.

Run the clustered sphere and mixed solid tests on Linux with Mesa lavapipe.

```sh
export VK_DRIVER_FILES="$(find /usr/share/vulkan/icd.d -name 'lvp_icd*.json' -print -quit)"
test -n "$VK_DRIVER_FILES" || exit 1
WGPU_BACKEND=vulkan ILETKI_EXPECT_BACKEND=vulkan ILETKI_REQUIRE_GPU_CULL=1 \
  cargo test --locked -p iletki-3d --all-features --test scene3d -- \
  clustered_gpu_culling an_open_shell --nocapture
```

The Vulkan CI job sets `ILETKI_REQUIRE_GPU_CULL`. With profiling enabled this requires
pipeline statistics so the sphere test can verify a reduction in vertex work.
It also requires compute support for the edge compaction test.
Leave this variable unset when exercising fallback paths.

```sh
WGPU_BACKEND=gl ILETKI_EXPECT_BACKEND=gl LIBGL_ALWAYS_SOFTWARE=1 \
  cargo test --locked --workspace --all-features --no-fail-fast -- --test-threads=1
```

On Windows, reproduce a profiling crash with `WGPU_BACKEND` and
`ILETKI_EXPECT_BACKEND` set to `dx12`. Run the profiling binary first in parallel,
then serially to identify the last test started. Record the adapter, driver and
process exit code. A successful serial rerun leaves a parallel failure unresolved.

```sh
cargo test --locked -p iletki-3d --all-features --test profiling_spans -- --nocapture
cargo test --locked -p iletki-3d --all-features --test profiling_spans -- --test-threads=1 --nocapture
```

## What the comparisons establish

- **Visibility.** At the silhouette of a two-sided sphere, a back face can win a
  depth test and shade a sample differently. The perspective test builds the
  expected surface independently from triangle winding in double precision. It
  compares every RGBA byte, checks coverage against the two-sided draw and
  verifies the full set of pick IDs. On supported devices it also compares
  GPU and fallback submissions with the same face mode.
- **Batching.** A camera inside a closed box sees a separate open sheet through
  the box when backface culling is on. The regression checks the entire image
  after toggling culling and reclassifying the box, including repeated geometry.
- **GPU commands.** The edge scan test reads back indirect arguments before any
  draw. A serial filter predicts bucket counts, instance order and every draw
  slot across word, workgroup and block boundaries.
- **Precision.** Camera tests use analytic distances and rays. Picking checks
  exact ID bits. Pixel probes use known geometry with sample centers away from
  boundaries. For numerical assertions, state the units and derive the error
  bound from the representation or operation being tested.

## CPU checks

```sh
cargo test --locked --no-default-features -p iletki-core -p iletki-io -p iletki
PROPTEST_CASES=2048 cargo test --locked -p iletki-core --all-features --test properties
```

When a generated case fails, save the minimized input and turn it into a deterministic
regression. For a rendering failure, keep the original camera and dimensions, then
vary one setting at a time. Check that a deliberately broken implementation fails
the test before relying on a new reference image.
