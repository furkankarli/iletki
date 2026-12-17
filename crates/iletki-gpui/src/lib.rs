//! Present iletki in GPUI through tightly packed BGRA images.
//!
//! The application owns the GPU device and the GPUI image cache. Call
//! [`GpuiViewport::update`] on redraw and schedule another frame while
//! [`GpuiFrame::needs_redraw`] is true.

use iletki_core::{Vec2, ViewportMode};
use iletki_wgpu::{PendingPick, ViewportConfig, ViewportError, ViewportHost, ViewportLayer, wgpu};
use std::sync::{Arc, OnceLock};

/// A display-sized, top-to-bottom BGRA8 image with no GPU row or target padding.
#[derive(Debug)]
pub struct BgraImage {
    /// Active physical width.
    pub width: u32,
    /// Active physical height.
    pub height: u32,
    /// Bytes for the single frame of a GPUI `RenderImage`.
    pub pixels: Vec<u8>,
}

/// Result of advancing the viewport by one UI frame.
#[derive(Debug, Default)]
pub struct GpuiFrame {
    /// Replace the previous GPUI image only when a new one is available.
    pub image: Option<BgraImage>,
    /// Request another GPUI frame for a pending transfer, streaming or continuous drawing.
    pub needs_redraw: bool,
}

#[derive(Debug)]
struct Transfer {
    buffer: wgpu::Buffer,
    ready: Arc<OnceLock<bool>>,
    size: [u32; 2],
    stride: u32,
    obsolete: bool,
}

/// A viewport with one asynchronous GPU download in flight. Repeated redraw requests
/// during a download coalesce into a single render of the latest scene.
#[derive(Debug)]
pub struct GpuiViewport {
    host: ViewportHost,
    device: wgpu::Device,
    queue: wgpu::Queue,
    logical: Vec2,
    scale: f32,
    dirty: bool,
    pending: Option<Transfer>,
    spare: Option<wgpu::Buffer>,
}

impl GpuiViewport {
    /// Creates a viewport for a GPUI image. Prefer `Bgra8UnormSrgb` to avoid channel conversion.
    /// Use an opaque clear color for a self-contained viewport.
    ///
    /// # Errors
    ///
    /// Rejects non-8-bit output and unsupported GPU configurations.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: ViewportConfig,
    ) -> Result<Self, ViewportError> {
        Self::create(device, queue, None, config)
    }

    /// Like [`Self::new`], with adapter capability detection for antialiased 3D sections.
    ///
    /// # Errors
    ///
    /// Returns the same configuration errors as [`Self::new`].
    pub fn new_with_adapter(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: &wgpu::Adapter,
        config: ViewportConfig,
    ) -> Result<Self, ViewportError> {
        Self::create(device, queue, Some(adapter), config)
    }

    fn create(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter: Option<&wgpu::Adapter>,
        config: ViewportConfig,
    ) -> Result<Self, ViewportError> {
        use wgpu::TextureFormat::*;
        if !matches!(
            config.color_format,
            Rgba8Unorm | Rgba8UnormSrgb | Bgra8Unorm | Bgra8UnormSrgb
        ) {
            return Err(ViewportError::UnsupportedColorFormat(config.color_format));
        }
        let [w, h] = config.initial_px;
        if w != 0 && h != 0 {
            check_size(device, config.initial_px)?;
        }
        let host = match adapter {
            Some(adapter) => ViewportHost::new_with_adapter(device, adapter, config)?,
            None => ViewportHost::new(device, config)?,
        };
        let scale = if config.dpi_scale.is_finite() && config.dpi_scale > 0.0 {
            config.dpi_scale
        } else {
            1.0
        };
        Ok(Self {
            host,
            device: device.clone(),
            queue: queue.clone(),
            logical: if w == 0 || h == 0 {
                Vec2::ZERO
            } else {
                Vec2::new(f64::from(w), f64::from(h)) / f64::from(scale)
            },
            scale,
            dirty: true,
            pending: None,
            spare: None,
        })
    }

    /// Returns the underlying viewport for camera and size queries.
    #[must_use]
    pub const fn host(&self) -> &ViewportHost {
        &self.host
    }

    /// Schedules a new image and exposes the host for camera and input changes.
    /// Always use [`Self::resize`] to change dimensions.
    pub fn host_mut(&mut self) -> &mut ViewportHost {
        self.request_redraw();
        &mut self.host
    }

    /// Call after changing a layer or the application world, then notify GPUI.
    pub fn request_redraw(&mut self) {
        self.dirty = true;
    }

    /// Sets the image bounds in GPUI logical pixels and the window scale factor.
    /// Invalid or empty bounds suspend rendering and picking until restored.
    ///
    /// # Errors
    ///
    /// Rejects oversized transfers before allocating textures. The previous size is retained.
    pub fn resize(&mut self, logical: Vec2, scale: f32) -> Result<(), ViewportError> {
        let (logical, scale) = if logical.is_finite()
            && logical.x > 0.0
            && logical.y > 0.0
            && scale.is_finite()
            && scale > 0.0
        {
            (logical, scale)
        } else {
            (Vec2::ZERO, 1.0)
        };
        if self.logical == logical && self.scale.to_bits() == scale.to_bits() {
            return Ok(());
        }
        if logical != Vec2::ZERO {
            let physical =
                [logical.x, logical.y].map(|v| (v * f64::from(scale)).round().max(1.0) as u32);
            check_size(&self.device, physical)?;
            self.host.resize(&self.device, physical, scale);
            self.request_redraw();
        }
        self.logical = logical;
        self.scale = scale;
        if let Some(pending) = &mut self.pending {
            pending.obsolete = true;
        }
        Ok(())
    }

    /// Starts a 64-bit GPU pick at an image-local logical point, or returns `None` outside.
    /// Drive the request with [`PendingPick::try_read`] independently of image delivery.
    ///
    /// # Errors
    ///
    /// Returns a [`ViewportError`] if the GPU pick cannot be submitted.
    pub fn begin_pick<W>(
        &mut self,
        world: &W,
        layers: &mut [&mut dyn ViewportLayer<W>],
        point: Vec2,
    ) -> Result<Option<PendingPick>, ViewportError> {
        let [w, h] = self.host.size().active_px;
        let Some((x, y)) = texel(point.x, self.logical.x, w).zip(texel(point.y, self.logical.y, h))
        else {
            return Ok(None);
        };
        self.host
            .begin_pick_rect(&self.device, &self.queue, world, layers, [x, y, 1, 1])
            .map(Some)
    }

    /// Polls the GPU without waiting. Presents completed images and submits at most
    /// one new frame. In on-demand mode idle updates do no GPU work.
    ///
    /// # Errors
    ///
    /// Returns a [`ViewportError`] if the transfer exceeds size limits or mapping fails.
    pub fn update<W>(
        &mut self,
        world: &W,
        layers: &mut [&mut dyn ViewportLayer<W>],
    ) -> Result<GpuiFrame, ViewportError> {
        let image = self.take_ready()?;
        if self.logical == Vec2::ZERO {
            return Ok(GpuiFrame::default());
        }
        if self.pending.is_none() && (self.dirty || self.host.mode() == ViewportMode::Continuous) {
            self.submit(world, layers)?;
        }
        Ok(GpuiFrame {
            image,
            needs_redraw: self.pending.is_some() || self.dirty,
        })
    }
}

fn texel(position: f64, extent: f64, pixels: u32) -> Option<u32> {
    if !(0.0..extent).contains(&position) || pixels == 0 {
        return None;
    }
    Some(((position / extent * f64::from(pixels)) as u32).min(pixels - 1))
}

fn check_size(device: &wgpu::Device, size: [u32; 2]) -> Result<(), ViewportError> {
    let limits = device.limits();
    let active = size.map(|side| side.min(limits.max_texture_dimension_2d));
    layout(active, limits.max_buffer_size).map(|_| ())
}

fn layout([width, height]: [u32; 2], limit: u64) -> Result<(u32, u64), ViewportError> {
    if width == 0 || height == 0 {
        return Err(ViewportError::ZeroSize);
    }
    let stride = width
        .checked_mul(4)
        .and_then(|row| row.checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
        .ok_or(ViewportError::RegionTooLarge)?;
    let bytes = u64::from(stride) * u64::from(height);
    if bytes > limit.min(256 * 1024 * 1024) {
        return Err(ViewportError::RegionTooLarge);
    }
    Ok((stride, bytes))
}

impl GpuiViewport {
    fn submit<W>(
        &mut self,
        world: &W,
        layers: &mut [&mut dyn ViewportLayer<W>],
    ) -> Result<(), ViewportError> {
        let size = self.host.size().active_px;
        let [width, height] = size;
        let (stride, bytes) = layout(size, self.device.limits().max_buffer_size)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let frame =
            self.host
                .render_to_texture(&self.device, &self.queue, &mut encoder, world, layers);
        self.dirty = frame.stats.streaming_pending;
        if !self.dirty {
            let buffer = self
                .spare
                .take()
                .filter(|buf| buf.size() == bytes)
                .unwrap_or_else(|| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("iletki GPUI frame"),
                        size: bytes,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                });
            encoder.copy_texture_to_buffer(
                frame.texture_view.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            let ready = Arc::new(OnceLock::new());
            let completion = Arc::clone(&ready);
            encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
                let _ = completion.set(result.is_ok());
            });
            self.pending = Some(Transfer {
                buffer,
                ready,
                size,
                stride,
                obsolete: false,
            });
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    fn take_ready(&mut self) -> Result<Option<BgraImage>, ViewportError> {
        let Some(transfer) = self.pending.as_ref() else {
            return Ok(None);
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|_| ViewportError::BufferMapFailed)?;
        let Some(&success) = transfer.ready.get() else {
            return Ok(None);
        };
        let transfer = self.pending.take().ok_or(ViewportError::BufferMapFailed)?;
        if !success {
            return Err(ViewportError::BufferMapFailed);
        }
        let image = if transfer.obsolete {
            None
        } else {
            let [width, height] = transfer.size;
            let mapped = transfer
                .buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|_| ViewportError::BufferMapFailed)?;
            // The checked layout bounds the image to 256 MiB including row alignment.
            let row_bytes = width as usize * 4;
            let mut pixels = Vec::with_capacity(row_bytes * height as usize);
            for row in mapped.chunks_exact(transfer.stride as usize) {
                pixels
                    .extend_from_slice(row.get(..row_bytes).ok_or(ViewportError::BufferMapFailed)?);
            }
            if matches!(
                self.host.config().color_format,
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
            ) {
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    pixel.swap(0, 2);
                }
            }
            Some(BgraImage {
                width,
                height,
                pixels,
            })
        };
        transfer.buffer.unmap();
        self.spare = Some(transfer.buffer);
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_bounds_include_padding_and_reject_oversized_images() {
        assert_eq!(layout([65, 2], 1024), Ok((512, 1024)));
        assert_eq!(layout([65, 2], 1023), Err(ViewportError::RegionTooLarge));
        assert_eq!(layout([64, 1], 256), Ok((256, 256)));
        assert_eq!(layout([0, 1], 256), Err(ViewportError::ZeroSize));
        for size in [[u32::MAX, 1], [1, u32::MAX], [8192, 8193]] {
            assert_eq!(layout(size, u64::MAX), Err(ViewportError::RegionTooLarge));
        }
    }

    #[test]
    fn fractional_widget_coordinates_cover_the_active_image_exactly() {
        for pixels in [1, 93, 257, 1024] {
            for x in 0..pixels {
                let point = (f64::from(x) + 0.5) * 203.75 / f64::from(pixels);
                assert_eq!(texel(point, 203.75, pixels), Some(x));
            }
        }
        for x in [-0.01, 203.75, f64::NAN, f64::INFINITY] {
            assert_eq!(texel(x, 203.75, 256), None);
        }
        assert_eq!(texel(0., 0., 256), None);
        assert_eq!(texel(0., 10., 0), None);
    }
}
