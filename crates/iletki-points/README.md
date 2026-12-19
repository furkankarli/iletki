# iletki-points

Opt-in 3D point cloud and scientific scalar visualization layer for `iletki`:

- `f64`-anchored chunked spatial octree (`PointCloud3DLayer`) with frustum culling, 6 section clip planes, and continuous screen-space LOD subsampling.
- Portable instanced billboard splats across Vulkan, Metal, DX12, WebGPU and OpenGL/WebGL2, in logical pixel or world-meter sizes: analytic anti-aliased circles (default), squares, or opaque discs (`PointShape::Disc`). Discs test every MSAA sample against the exact circle, so dense clouds render without blending, independent of draw order.
- Built-in 1D scientific colormap LUTs (`Viridis`, `Plasma`, `Inferno`, `Turbo`, `Coolwarm`, `Grayscale`, `Custom`) for scalar fields (FEA/CFD/LiDAR intensity) and `f64` world elevation.
- Opt-in Eye-Dome Lighting (`EdlConfig`, zero VRAM/GPU cost when disabled) and 64-bit GPU point picking.
