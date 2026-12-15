//! Backend-verified flat provoking-vertex detection for `iletki-3d` and `iletki-pbr`.
//!
//! Vulkan, DX12, Metal, and WebGPU core guarantee the first triangle vertex as the provoking
//! corner for `@interpolate(flat)`. Native OpenGL and WebGL2 require `@interpolate(flat, either)`
//! and may deliver either the first or last corner; on native OpenGL this module runs a
//! one-triangle GPU self-test to verify the active provoking corner before enabling flat indexing.

/// Which corner of each triangle supplies `@interpolate(flat)` attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvokingCorner {
    /// First triangle vertex (WGSL default on Vulkan, DX12, Metal and WebGPU core).
    First,
    /// Last triangle vertex (OpenGL / GLES / WebGL2 default with `@interpolate(flat, either)`).
    Last,
}

/// Verified backend capability for flat provoking-vertex delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatSupport {
    /// Active provoking corner used by the graphics backend.
    pub corner: ProvokingCorner,
    /// Whether WGSL `@interpolate(flat)` must be rewritten to `@interpolate(flat, either)`.
    pub use_either: bool,
}

/// Detects flat interpolation support and the active provoking corner for `device`.
///
/// On native OpenGL backends where `naga` requires `@interpolate(flat, either)`, this renders a
/// one-triangle self-test with distinct corner colors and returns `None` if the observed
/// provoking corner cannot be verified.
#[must_use]
pub fn detect_flat_support(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<FlatSupport> {
    detect_flat_support_with_cache(device, queue, None)
}

/// Same as [`detect_flat_support`], passing an optional [`wgpu::PipelineCache`] when compiling the
/// OpenGL provoking-corner self-test pipeline.
#[must_use]
pub fn detect_flat_support_with_cache(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cache: Option<&wgpu::PipelineCache>,
) -> Option<FlatSupport> {
    match device.adapter_info().backend {
        wgpu::Backend::Vulkan
        | wgpu::Backend::Dx12
        | wgpu::Backend::Metal
        | wgpu::Backend::BrowserWebGpu => Some(FlatSupport {
            corner: ProvokingCorner::First,
            use_either: false,
        }),
        wgpu::Backend::Gl => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                detect_gl_provoking_corner(device, queue, cache).map(|corner| FlatSupport {
                    corner,
                    use_either: true,
                })
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = (queue, cache);
                // OpenGL ES 3.0 / WebGL2 fixes the provoking vertex to the last corner.
                Some(FlatSupport {
                    corner: ProvokingCorner::Last,
                    use_either: true,
                })
            }
        }
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_gl_provoking_corner(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cache: Option<&wgpu::PipelineCache>,
) -> Option<ProvokingCorner> {
    const SELF_TEST_WGSL: &str = r#"
struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat, either) col: vec4<f32>,
};
@vertex
fn vs(@builtin(vertex_index) idx: u32) -> Out {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var c = array<vec4<f32>, 3>(
        vec4<f32>(1.0, 0.0, 0.0, 1.0),
        vec4<f32>(0.0, 1.0, 0.0, 1.0),
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
    );
    return Out(vec4<f32>(p[idx], 0.5, 1.0), c[idx]);
}
@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return in.col;
}
"#;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iletki-wgpu provoking self-test"),
        source: wgpu::ShaderSource::Wgsl(SELF_TEST_WGSL.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iletki-wgpu provoking self-test pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache,
    });
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iletki-wgpu provoking self-test target"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iletki-wgpu provoking self-test readback"),
        size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iletki-wgpu provoking self-test encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iletki-wgpu provoking self-test pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                rows_per_image: Some(4),
            },
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    let submission = queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .ok()?;
    rx.recv().ok()?.ok()?;
    let mapped = readback.slice(..).get_mapped_range().ok()?;
    let px = [
        *mapped.first()?,
        *mapped.get(1)?,
        *mapped.get(2)?,
        *mapped.get(3)?,
    ];
    drop(mapped);
    readback.unmap();
    if px[0] > 200 && px[1] < 20 && px[2] < 20 {
        Some(ProvokingCorner::First)
    } else if px[2] > 200 && px[0] < 20 && px[1] < 20 {
        Some(ProvokingCorner::Last)
    } else {
        None
    }
}

/// Adapts WGSL `@interpolate(flat)` attributes for backends requiring `either` (OpenGL/WebGL2).
#[must_use]
pub fn adapt_flat_sampling(wgsl: &str, use_either: bool) -> String {
    if use_either {
        wgsl.replace("@interpolate(flat)", "@interpolate(flat, either)")
    } else {
        wgsl.to_owned()
    }
}
