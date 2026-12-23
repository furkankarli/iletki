//! GPU culling of [`InstancedMesh3DLayer`] keeps the upload order, so coinciding surfaces show the
//! same instance on every frame, with and without culling.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(clippy::expect_used, clippy::indexing_slicing)]

use iletki_3d::{Instance3D, InstancedMesh3DLayer, Mesh3D};
use iletki_core::{Camera, PickId, UploadBudget, Vec3};
use iletki_wgpu::{RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
#[path = "support/image.rs"]
mod image;
mod support;
use image::assert_same_image;

const SIZE: u32 = 160;
/// Below this many instances a layer draws without GPU culling.
const UNCULLED_MAX: usize = 4095;

struct Gpu {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    fn open() -> Option<Self> {
        let adapter = support::adapter(wgpu::PowerPreference::None)?;
        let limits = adapter.limits();
        let (device, queue) = support::device(
            &adapter,
            &wgpu::DeviceDescriptor {
                required_limits: limits,
                ..Default::default()
            },
        );
        Some(Self {
            adapter,
            device,
            queue,
        })
    }

    fn host(&self, msaa_samples: u32) -> ViewportHost {
        ViewportHost::new_with_adapter(
            &self.device,
            &self.adapter,
            ViewportConfig {
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                msaa_samples,
                upload_budget: UploadBudget::UNLIMITED,
                initial_px: [SIZE; 2],
                ..Default::default()
            },
        )
        .expect("host")
    }

    fn render(
        &self,
        host: &mut ViewportHost,
        layers: &mut [&mut dyn ViewportLayer<()>],
        eye: Vec3,
    ) -> RgbaImage {
        *host.camera_mut() =
            Camera::perspective_3d(eye, eye - Vec3::Z, Vec3::Y, 45f64.to_radians(), 0.1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        host.render_to_texture(&self.device, &self.queue, &mut encoder, &(), layers);
        self.queue.submit([encoder.finish()]);
        host.readback_rgba_blocking(&self.device, &self.queue)
            .expect("readback")
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    occlusion: bool,
    closed: bool,
    mirrored: bool,
    alpha: u8,
    msaa: u32,
    /// Overlapping sheets of 4096 pieces.
    sheets: u32,
    /// Pieces of different thickness, so their centers differ in depth where their tops meet.
    thick: bool,
}

/// Sheets of overlapping pieces whose tops share one depth, and a wall that hides some of
/// them. The wall comes in the middle of the upload. Mirrored pieces share a depth of their own:
/// closed solids draw them after the others.
fn instances(case: Case) -> Vec<Instance3D> {
    let mut list: Vec<Instance3D> = (0..case.sheets * 4096)
        .map(|i| {
            let shift = (i / 4096) as f32 * 0.03 % 0.1;
            let x = (i % 64) as f32 * 0.1 - 3.2 + shift;
            let y = ((i / 64) % 64) as f32 * 0.1 - 3.2 + shift;
            let mirrored = case.mirrored && i % 3 == 0;
            let (sign, z) = if mirrored { (-1.0, 0.01) } else { (1.0, 0.0) };
            let color = [
                (i * 97 % 251) as u8,
                (i * 31 % 241) as u8,
                (i * 57 % 239) as u8,
                case.alpha,
            ];
            let thickness = if case.thick {
                (i % 5) as f32 * 10.0 + 1.0
            } else {
                1.0
            };
            let scale = [sign, 1.0, thickness];
            Instance3D::new([x, y, z], scale, color, PickId::new(1, i + 1, 0))
        })
        .collect();
    list.insert(
        6000,
        Instance3D::new(
            [0.0, 0.0, 4.0],
            [18.0, 18.0, 1.0],
            [90, 90, 90, case.alpha],
            PickId::new(1, 100_000, 0),
        ),
    );
    list
}

fn layer(case: Case, list: Vec<Instance3D>) -> InstancedMesh3DLayer {
    let mut proto = Mesh3D::at_origin(Vec3::ZERO);
    let r = 0.06;
    if case.mirrored {
        // Without GPU culling, mixed batches also draw back faces. A flat square has none.
        let corner = |x, y| Vec3::new(x, y, 0.0);
        let (a, c) = (corner(-r, -r), corner(r, r));
        proto.push_triangle(a, corner(r, -r), c, [255; 4], PickId::NONE);
        proto.push_triangle(a, c, corner(-r, r), [255; 4], PickId::NONE);
    } else {
        let (min, max) = (Vec3::new(-r, -r, -r), Vec3::new(r, r, 0.0));
        proto.push_box(min, max, [255; 4], PickId::NONE, false);
    }
    let mut layer = InstancedMesh3DLayer::new(1, Vec3::ZERO, proto);
    layer.set_closed_solid(case.closed);
    layer.set_occlusion_culling(case.occlusion);
    layer.set_instances(list);
    layer
}

/// The same draws in layers that are too small for GPU culling.
fn unculled(case: Case) -> Vec<InstancedMesh3DLayer> {
    instances(case)
        .chunks(UNCULLED_MAX)
        .map(|chunk| layer(case, chunk.to_vec()))
        .collect()
}

fn check(gpu: &Gpu, case: Case) {
    let eyes = [
        Vec3::new(-1.6, 0.1, 9.0),
        Vec3::new(1.6, 0.1, 9.0),
        Vec3::new(0.0, 0.1, 9.0),
    ];
    let mut reference_layers = unculled(case);
    let mut reference: Vec<&mut dyn ViewportLayer<()>> = reference_layers
        .iter_mut()
        .map(|l| l as &mut dyn ViewportLayer<()>)
        .collect();
    let mut host = gpu.host(case.msaa);
    let area = [SIZE / 4, SIZE / 4, SIZE / 2, SIZE / 2];
    let expected: Vec<_> = eyes
        .iter()
        .map(|&eye| {
            let image = gpu.render(&mut host, &mut reference, eye);
            let mut picks = host
                .pick_rect_blocking(&gpu.device, &gpu.queue, &(), &mut reference, area)
                .expect("pick");
            picks.sort_by_key(|hit| hit.id.object);
            (image, picks)
        })
        .collect();

    let mut culled = layer(case, instances(case));
    let mut host = gpu.host(case.msaa);
    // Every camera follows itself and both other cameras.
    for (step, view) in [0, 1, 2, 2, 0, 2, 1, 1, 0, 0, 1, 2].into_iter().enumerate() {
        let image = gpu.render(&mut host, &mut [&mut culled], eyes[view]);
        assert_same_image(
            &expected[view].0,
            &image,
            &format!("{}: step {step}, camera {view}", case.name),
        );
        let mut picks = host
            .pick_rect_blocking(&gpu.device, &gpu.queue, &(), &mut [&mut culled], area)
            .expect("pick");
        picks.sort_by_key(|hit| hit.id.object);
        assert_eq!(expected[view].1, picks, "{}: step {step}", case.name);
    }
}

#[test]
fn culled_instances_keep_their_upload_order() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let base = Case {
        name: "tiles",
        occlusion: false,
        closed: false,
        mirrored: false,
        alpha: 255,
        msaa: 1,
        sheets: 3,
        thick: false,
    };
    // Ranking the instances of more than 32,768 takes several workgroups.
    let many = 9;
    for case in [
        base,
        Case {
            name: "tiles, many",
            sheets: many,
            ..base
        },
        Case {
            name: "tiles, mirrored solids, MSAA",
            closed: true,
            mirrored: true,
            msaa: 4,
            ..base
        },
        Case {
            name: "different thickness",
            thick: true,
            ..base
        },
        Case {
            name: "different thickness, occlusion, solids, MSAA",
            occlusion: true,
            closed: true,
            msaa: 4,
            thick: true,
            ..base
        },
        Case {
            name: "tiles, translucent",
            alpha: 120,
            ..base
        },
        Case {
            name: "occlusion, many",
            occlusion: true,
            sheets: many,
            ..base
        },
        Case {
            name: "occlusion, solids, MSAA",
            occlusion: true,
            closed: true,
            msaa: 4,
            ..base
        },
        Case {
            name: "occlusion, mirrored solids",
            occlusion: true,
            closed: true,
            mirrored: true,
            ..base
        },
        Case {
            name: "occlusion, translucent",
            occlusion: true,
            alpha: 120,
            ..base
        },
    ] {
        check(&gpu, case);
    }
}
