#![allow(clippy::all, unused)]
use iletki_3d::*;
use iletki_core::{Camera, PickId, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
mod support;
const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 128;
fn device_with(wanted: wgpu::Features) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = support::adapter(wgpu::PowerPreference::LowPower)?;
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("iletki-3d paged gpu cull test device"),
            required_features: adapter.features() & wanted,
            ..wgpu::DeviceDescriptor::default()
        },
    );
    Some((adapter, device, queue))
}

fn make_large_box_field(
    layer_id: u16,
    count: u32,
    uniform_color: bool,
    uniform_pick: bool,
) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    let side = (f64::from(count).sqrt().ceil() as u32).max(1);
    for i in 0..count {
        let gx = f64::from(i % side);
        let gy = f64::from(i / side);
        let min = Vec3::new(gx * 0.08 - 4.0, gy * 0.08 - 4.0, f64::from(i % 5) * -0.06);
        let max = min + Vec3::new(0.055, 0.055, 0.35);
        let color = if uniform_color {
            [110, 165, 220, 255]
        } else {
            [(i * 37 % 256) as u8, (i * 91 % 256) as u8, 160, 255]
        };
        let pick = if uniform_pick {
            PickId::new(layer_id, 42, 0)
        } else {
            PickId::new(layer_id, i + 10, 0)
        };
        m.push_box(min, max, color, pick, !uniform_pick && i.is_multiple_of(3));
    }
    m.set_closed_solid(true);
    m
}

fn render_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layer: &mut Scene3DLayer,
) -> RgbaImage {
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        let mut layers: [&mut dyn ViewportLayer<()>; 1] = [layer];
        host.render_to_texture(device, queue, &mut enc, &(), &mut layers);
        queue.submit([enc.finish()]);
    }
    host.readback_rgba_blocking(device, queue).unwrap()
}

fn diff_count(a: &RgbaImage, b: &RgbaImage) -> usize {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0)
        .filter(|(x, y)| x != y)
        .count()
}


#[test]
fn zz_raw_base_vertex() {
    let Some((adapter, device, queue)) = device_with(wgpu::Features::empty()) else { return };
    println!("RAW adapter {:?}", adapter.get_info().name);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into()) });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor::default());
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2] })] },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
        primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None });
    const VERTS: usize = 300_000; const INDICES: usize = 600_000;
    let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
    for wide in [false, true] { for base in [0usize, 40_000, 65_532, 65_535, 65_536, 70_000, 131_072, 270_000] { for first in [0usize, 3, 65_536, 400_002] {
        let mut v = vec![[5.0f32, 5.0]; VERTS]; v[base] = [-1.0, -1.0]; v[base + 1] = [3.0, -1.0]; v[base + 2] = [-1.0, 3.0];
        let vb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (VERTS * 8) as u64, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        queue.write_buffer(&vb, 0, bytemuck::cast_slice(&v));
        let ib = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (INDICES * 4) as u64, usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        if wide { let mut i = vec![9u32; INDICES]; i[first..first + 3].copy_from_slice(&[0, 1, 2]); queue.write_buffer(&ib, 0, bytemuck::cast_slice(&i)); }
        else { let mut i = vec![9u16; INDICES]; i[first..first + 3].copy_from_slice(&[0, 1, 2]); queue.write_buffer(&ib, 0, bytemuck::cast_slice(&i)); }
        let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        { let view = tex.create_view(&Default::default());
          let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() });
          pass.set_pipeline(&pipeline); pass.set_vertex_buffer(0, vb.slice(..)); pass.set_index_buffer(ib.slice(..), if wide { wgpu::IndexFormat::Uint32 } else { wgpu::IndexFormat::Uint16 });
          pass.draw_indexed(first as u32..first as u32 + 3, base as i32, 0..1); }
        enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None } }, wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 });
        queue.submit([enc.finish()]);
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {}); device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let ok = read.slice(..).get_mapped_range().unwrap()[0] == 255;
        if !ok || first == 0 { println!("RAW {} base {base} first {first}: {}", if wide { "u32" } else { "u16" }, if ok { "drawn" } else { "MISSING" }); }
    } } }
}

/// Many small chunks share indexed pages whose vertices pass 65,535.
#[test]
fn zz_small_chunk_pages() {
    let Some((adapter, device, queue)) = device_with(wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES) else { return };
    for chunks in [2u32, 6, 12] {
        let shot = |packed: bool, indexed: bool| {
            let mut h = ViewportHost::new_with_adapter(&device, &adapter, ViewportConfig { initial_px: [PX, PX], upload_budget: iletki_core::UploadBudget::UNLIMITED, ..ViewportConfig::default() }).unwrap();
            let mut l = Scene3DLayer::new(1); l.set_profile_batch_geometry(packed); l.set_profile_indexed_geometry(indexed);
            for k in 0..chunks { let mut m = make_large_box_field(1, 1_200, false, false); m.origin = ORIGIN + Vec3::new(f64::from(k % 4) * 3.0, f64::from(k / 4) * 3.0, 0.0); l.insert(m); }
            *h.camera_mut() = Camera::perspective_3d(ORIGIN + Vec3::new(1.0, -7.0, 16.0), ORIGIN + Vec3::new(1.0, 0.0, 0.0), Vec3::Z, 45.0_f64.to_radians(), 0.1);
            render_frame(&device, &queue, &mut h, &mut l)
        };
        let direct = shot(false, true);
        println!("SMALL chunks {chunks}: packed indexed {} px, packed unindexed {} px of {}", diff_count(&direct, &shot(true, true)), diff_count(&direct, &shot(true, false)), PX * PX);
    }
}
