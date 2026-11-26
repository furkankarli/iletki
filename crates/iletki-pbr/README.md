# iletki-pbr

Opt-in physically based rendering (PBR) plugin crate for `iletki`:

- `f64`-anchored camera-relative Reversed-Z Metallic-Roughness Cook-Torrance GGX shading (`PbrScene3DLayer` + `PbrPlugin`).
- Optional UV/tangent streams and RGBA8 textures (base color, metallic-roughness, tangent-space normal, occlusion, emissive) with zero tax on `iletki-3d` CAD layers.
- Studio / Outdoor Sky / Warehouse / Custom procedural HDR Environment IBL with Karis split-sum specular approximation.
- Opt-in 3-cascade camera-relative Directional Cascaded Shadow Maps (`PreScene` pass hook, 0 B shadow atlas VRAM when disabled) with 3×3 PCF filtering.
- Clean-room AgX, ACES Filmic, Khronos PBR Neutral, and Linear tone mapping, 6 section clip planes, and 64-bit GPU picking across Vulkan, Metal, DX12, WebGPU, and OpenGL/WebGL2.
