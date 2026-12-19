# Competitor adapters

Each directory holds one adapter for the cross-library comparison
([`../compare/README.md`](../compare/README.md)). Competitors are chosen per feature from
embeddable viewport / visualization libraries for CAD, engineering and scientific data. Game
engines are out of scope.

| Adapter | Library | Tested version | License | Suites | Path used |
|---|---|---|---|---|---|
| `vtk/` | [VTK](https://vtk.org) | 9.5.2 | BSD-3-Clause | 2d, 3d, points | `vtkGLTFReader` + `vtkCompositePolyDataMapper`; float64 points; `RenderPointsAsSpheres` |
| `occt/` | [Open CASCADE Technology](https://dev.opencascade.org) | 7.9.3 | LGPL-2.1 with exception | 3d | XDE `ReadGltf` into a meter document, `XDisplay` shaded, V3d off-screen view |

Planned, in priority order: VulkanSceneGraph (3D), Rerun `re_renderer` (points, lines),
pygfx (lines, points, meshes), Vello (2D fills and strokes), Open3D (meshes, points). Web
libraries (Potree, dxf-viewer, xeokit, That Open Fragments) will be added as a separate
browser tier.

Licensing: adapters only call a library that the user installs. No competitor code is vendored
into this repository.

## Notes per adapter

- **VTK.** The `vtkWindowToImageFilter` must read the back buffer (`ReadFrontBufferOff`) when
  buffer swapping is disabled. Reading the front buffer returns a black image.
- **OCCT.**
  - XDE documents default to millimeters and glTF uses meters. Reading into a default
    document scales the model by 1000, which puts the camera inside the model.
  - OCCT colors are linear RGB.
  - Fedora ships no unversioned `libTK*.so` names. `run.py` creates a private symlink
    directory for `pload`.
