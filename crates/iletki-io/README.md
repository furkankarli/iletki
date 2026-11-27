# iletki-io

Zero-dependency, GPU-free, `wasm32`-ready CPU loaders and streaming adapters for `iletki`:

- **STL** (`load_stl_bytes`): Binary & ASCII STL with automatic binary-header disambiguation and `f64` centroid anchoring.
- **OBJ** (`load_obj_bytes`): Wavefront OBJ with `f64` vertex parsing, normals, UVs, n-gon triangulation, and `o`/`g` part splitting.
- **glTF 2.0 / GLB** (`load_glb_bytes`, `load_gltf_bytes`): Clean-room JSON + binary GLB parser with `f64` node hierarchy transforms, PBR metallic-roughness materials, UVs, normals, vertex colors, and `u8`/`u16`/`u32` indices.
- **LAS 1.0–1.4** (`load_las_bytes`): LiDAR point clouds with exact `f64` scale/offset precision, RGB, intensity, and classification (formats `0, 1, 2, 3, 6, 7, 8`).
- **Neutral Streaming Sinks** (`MeshSink`, `PointSink`): Zero-copy hooks for external STEP / IFC / B-Rep tessellators.

The optional `threaded` feature decodes and transforms large glTF/GLB and binary STL imports on
scoped worker threads (native only; a no-op on `wasm32`). Results are identical to the
single-threaded path.
