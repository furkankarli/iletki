# iletki-gpui

Display an iletki viewport in [GPUI](https://gpui.rs/) 0.3.0. The adapter depends only on
`iletki-core` and `iletki-wgpu`. Your application owns the window, GPU device and scene.

## Integration

In a GPUI 0.3.0 project with `gpui_platform`, add the viewport and frame container.

```sh
cargo add iletki iletki-gpui
cargo add image@0.25 --no-default-features
```

Create the viewport with a device and queue from `iletki::gpu::wgpu`. Use
`Bgra8Unorm` for display-encoded bytes or `Bgra8UnormSrgb` for linear shader output.
Use an opaque background. GPUI's renderer can use a different graphics API or wgpu version.

```rust
let viewport = iletki_gpui::GpuiViewport::new_with_adapter(
    &device, &queue, &adapter,
    iletki::ViewportConfig {
        color_format: iletki::gpu::wgpu::TextureFormat::Bgra8Unorm,
        ..Default::default()
    },
)?;
```

Call a fallible helper from the view's `Render::render` method. Store the last
complete image in an `Option<Arc<gpui::RenderImage>>`. For a full-window viewport
use the window size. For a panel pass its own logical dimensions.

```rust
let size = window.viewport_size();
let logical = iletki::Vec2::new(
    f64::from(f32::from(size.width)),
    f64::from(f32::from(size.height)),
);
self.viewport.resize(logical, window.scale_factor())?;
let frame = self.viewport.update(&(), &mut [&mut self.scene])?;
if let Some(next) = frame.image {
    // GPUI 0.3 reads the image::Frame container as BGRA. Keep the bytes in that order.
    let buffer = image::RgbaImage::from_raw(next.width, next.height, next.pixels)
        .ok_or_else(|| std::io::Error::other("invalid viewport image"))?;
    let image = std::sync::Arc::new(gpui::RenderImage::new([image::Frame::new(buffer)]));
    if let Some(old) = self.image.replace(image) {
        window.drop_image(old)?;
    }
}
if frame.needs_redraw {
    window.request_animation_frame();
}
```

Display the retained image with `gpui::img` and `ObjectFit::Fill`. Subtract the element's
logical origin from pointer positions before calling `begin_pick`. Poll the returned
`PendingPick::try_read` on subsequent frames, including when the image is idle.

Camera edits through `host_mut` request an update. After changing scene data, call
`request_redraw`. In both cases notify the GPUI view with `cx.notify()`.

## Transfer cost

This integration copies active pixels from the GPU into a CPU buffer and back through
GPUI's image atlas. It uses one asynchronous transfer at a time and reuses the staging
buffer at a stable size. Row padding counts towards the 256 MiB transfer limit.
In on-demand mode an unchanged view retains its previous image without another copy.
An image can lag input by a frame or more. Picking uses the latest camera and scene.

[Source and examples](https://github.com/furkankarli/iletki)
