# iletki-io

Zero-dependency, GPU-free, `wasm32`-ready CPU loaders and streaming adapters for `iletki`:

- **STL** (`load_stl_bytes`): Binary & ASCII STL with automatic binary-header disambiguation and `f64` centroid anchoring.
- **OBJ** (`load_obj_bytes`): Wavefront OBJ with `f64` vertex parsing, normals, UVs, n-gon triangulation, and `o`/`g` part splitting.
- **glTF 2.0 / GLB** (`load_glb_bytes`, `load_gltf_bytes`): Clean-room JSON + binary GLB parser with `f64` node hierarchy transforms, PBR metallic-roughness materials, UVs, normals, vertex colors, and `u8`/`u16`/`u32` indices.
- **LAS 1.0–1.4** (`load_las_bytes`): LiDAR point clouds with exact `f64` scale/offset precision, RGB, intensity, and classification (formats `0, 1, 2, 3, 6, 7, 8`).
- **Neutral Streaming Sinks** (`MeshSink`, `PointSink`): Zero-copy hooks for external STEP / IFC / B-Rep tessellators.

The STL, OBJ and glTF loaders mark each mesh that is an exact closed solid
(`ImportedMesh::closed_solid`): after welding bit-identical corners, every edge joins two
triangles with opposite winding and every shell encloses a positive volume. Such meshes become
eligible for back-face culling once the application enables it on the scene; glTF meshes with a
`doubleSided` material are never marked. Clear the flag before inserting a mesh to opt out.

The `threaded` feature (enabled by default through the `iletki` facade) decodes and transforms large glTF/GLB and binary STL imports,
and runs the closed-solid test, on scoped worker threads (native only; a no-op on `wasm32`).
Results are identical to the single-threaded path.

## Invalid input and sanitization

Structural damage is an error. Every loader returns `IoError` and never panics for:

- truncated or short data;
- size or count overflow;
- invalid glTF `byteStride` or misaligned accessors;
- glTF indices outside the vertex range;
- STL files with no triangles.

Some damage is repaired instead of rejected, so a file with a few bad values still loads. That
repair changes geometry without reporting it:

| Format | Input | Behavior |
|---|---|---|
| glTF / GLB | Non-finite vertex position (after the node transform) | Excluded from the bounds and the centroid, but the vertex stays in the mesh at the **world origin**. Far from the origin (for example UTM coordinates) this draws a long spike. |
| glTF / GLB | Non-finite or zero normal | Replaced by `+Z`. |
| OBJ | Unparsable or non-finite `v` / `vt` / `vn` | Keeps its index, so later indices stay correct. Face corners that use an invalid `v` are skipped and the face is triangulated from the rest. An invalid `vt` or `vn` counts as absent: UV `(0, 0)` and the flat face normal. |
| Binary STL | Triangle with a non-finite corner | Triangle dropped. |
| ASCII STL | Non-finite or unparsable `vertex` | Vertex dropped from its facet. A facet left with fewer than 3 vertices is dropped, and one with more is triangulated from the rest. |
| Binary STL | More bytes than `84 + 50 × count` | Extra bytes ignored. Exception: if the 80-byte header starts with `solid`, the size mismatch makes the file look like ASCII STL, and it then fails (usually with `InvalidUtf8`). |
| LAS | Non-finite world coordinate (only possible with a non-finite scale or offset) | Point dropped. |
