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
fn zz_metal_diagnosis() {
    let wanted = wgpu::Features::DEPTH32FLOAT_STENCIL8 | wgpu::Features::CLIP_DISTANCES | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let Some((adapter, device, queue)) = device_with(wanted) else { return };
    let info = adapter.get_info();
    println!("DIAG adapter {:?} {:?} features {:?}", info.name, info.driver_info, device.features());
    let l = device.limits();
    println!("DIAG limits storage/stage {} buffer {}", l.max_storage_buffers_per_shader_stage, l.max_buffer_size);
    for (boxes, uniform) in [(1_500u32, true), (1_900, true), (1_900, false), (11_500, true)] { for edges in [true, false] { for msaa in [1u32, 4] {
        // Each configuration renders every pose, then every pose again in the same host.
        let shots = |packed: bool, indexed: bool, storage: bool| {
            let mut h = ViewportHost::new_with_adapter(&device, &adapter, ViewportConfig { initial_px: [PX, PX], msaa_samples: msaa, upload_budget: iletki_core::UploadBudget::UNLIMITED, ..ViewportConfig::default() }).unwrap();
            let mut l = Scene3DLayer::new(1);
            l.set_profile_batch_geometry(packed); l.set_profile_indexed_geometry(indexed); l.set_profile_storage_transforms(storage);
            let mut m = make_large_box_field(1, boxes, uniform, uniform); if !edges { m.edges.clear(); } l.insert(m);
            (0..8).map(|p| { let a = f64::from(p % 4) * 1.3; *h.camera_mut() = Camera::perspective_3d(ORIGIN + Vec3::new(6.0 * a.cos(), 6.0 * a.sin(), 6.5), ORIGIN + Vec3::new(0.2, 0.2, -0.1), Vec3::Z, 45.0_f64.to_radians(), 0.1); render_frame(&device, &queue, &mut h, &mut l) }).collect::<Vec<_>>()
        };
        let v = [("DU", shots(false, false, true)), ("DU2", shots(false, false, true)), ("DI", shots(false, true, true)), ("PI", shots(true, true, true)), ("PI2", shots(true, true, true)), ("PU", shots(true, false, true)), ("PInoS", shots(true, true, false))];
        for (name, a) in &v {
            let row: Vec<_> = v.iter().map(|(_, b)| a[..4].iter().zip(&b[..4]).map(|(a, b)| diff_count(a, b)).sum::<usize>()).collect();
            let again: usize = (0..4).map(|p| diff_count(&a[p], &a[p + 4])).sum();
            println!("DIAG boxes {boxes} uniform {uniform} edges {edges} msaa {msaa} {name:5} vs all {row:?} own repeat {again}");
        }
        let (a, b) = (&v[0].1[0], &v[3].1[0]);
        let first: Vec<_> = a.pixels.chunks(4).zip(b.pixels.chunks(4)).enumerate().filter(|(_, (x, y))| x != y).take(6).map(|(i, (x, y))| (i as u32 % PX, i as u32 / PX, x[..3].to_vec(), y[..3].to_vec())).collect();
        println!("DIAG   DU/PI pose 0 {first:?}");
    } } }
}
