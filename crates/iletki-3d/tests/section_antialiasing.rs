//! GPU checks for live 3D section boundaries against pre-clipped geometry.

#![cfg(not(target_arch = "wasm32"))]

use iletki_3d::{Instance3D, InstancedMesh3DLayer, Mesh3D, Scene3DLayer};
use iletki_core::{Camera, PickId, Plane, Vec3, ViewportMode};
use iletki_wgpu::{
    FrameStats, RgbaImage, ViewportConfig, ViewportError, ViewportHost, ViewportLayer, wgpu,
};
#[path = "support/image.rs"]
mod image;
mod support;
use image::assert_same_image;

const SIZE: u32 = 128;
const COLOR: [u8; 4] = [0, 255, 0, 255];
const PICK_ID: PickId = PickId::new(1, 99, 7);

fn adapter() -> Option<wgpu::Adapter> {
    support::adapter(wgpu::PowerPreference::None)
}

fn open_device(
    shared: Option<&wgpu::Adapter>,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = match shared {
        Some(a) => a.clone(),
        None => adapter()?,
    };
    let (device, queue) = support::device(&adapter, desc);
    Some((adapter, device, queue))
}

fn device_features(adapter: &wgpu::Adapter) -> impl Iterator<Item = wgpu::Features> {
    let raster = adapter.features() & wgpu::Features::CLIP_DISTANCES;
    let test_raster = adapter.get_info().backend != wgpu::Backend::Gl && !raster.is_empty();
    std::iter::once(wgpu::Features::empty()).chain(test_raster.then_some(raster))
}

fn config(samples: u32, mode: ViewportMode) -> ViewportConfig {
    ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        initial_px: [SIZE; 2],
        msaa_samples: samples,
        mode,
        ..Default::default()
    }
}

fn submit_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layer: &mut dyn ViewportLayer<()>,
) -> FrameStats {
    let mut encoder = device.create_command_encoder(&Default::default());
    let frame = host.render_to_texture(device, queue, &mut encoder, &(), &mut [layer]);
    queue.submit([encoder.finish()]);
    frame.stats
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layer: &mut dyn ViewportLayer<()>,
    camera: Camera,
) -> Result<RgbaImage, ViewportError> {
    *host.camera_mut() = camera;
    // The budgeted fixtures need at most two uploads (prototype and instances).
    // Each frame admits at least one, even if it consumes the entire time budget.
    if submit_frame(device, queue, host, layer).streaming_pending {
        let next = submit_frame(device, queue, host, layer);
        assert!(
            !next.streaming_pending,
            "section upload still pending after two frames: {next:?}"
        );
    }
    host.readback_rgba_blocking(device, queue)
}

#[cfg(feature = "profiling")]
#[test]
fn packed_live_cut_matches_direct_faces_edges_selection_and_pick() {
    let Some(probe) = adapter() else { return };
    let is_gl = probe.get_info().backend == wgpu::Backend::Gl;
    let dynamic_limit = wgpu::Limits::default().max_dynamic_uniform_buffers_per_pipeline_layout;
    let combos: Vec<_> = device_features(&probe)
        .flat_map(|features| [(features, dynamic_limit), (features, 0)])
        .collect();
    let shared_adapter = (!is_gl).then_some(probe);
    for (features, limit) in combos {
        let Some((adapter, device, queue)) = open_device(
            shared_adapter.as_ref(),
            &wgpu::DeviceDescriptor {
                required_features: features,
                required_limits: wgpu::Limits {
                    max_dynamic_uniform_buffers_per_pipeline_layout: limit,
                    ..Default::default()
                },
                ..Default::default()
            },
        ) else {
            return;
        };
        let mut settings = config(4, ViewportMode::OnDemand);
        settings.upload_budget = iletki_core::UploadBudget::UNLIMITED;
        let mut host = ViewportHost::new_with_adapter(&device, &adapter, settings).unwrap();
        let mut scene = Scene3DLayer::new(1);
        let mut camera = head_on_camera();
        camera.set_clip_planes(&[Plane::from_normal_point(
            Vec3::new(1.0, 0.4, 0.15),
            Vec3::new(0.06, 0.0, 0.0),
        )
        .unwrap()]);
        let mut selection_updates = Vec::new();
        let mut motion = None;
        let mut replaced = None;
        let mut hidden = None;
        let mut removed = None;
        for i in (0..7).chain((0..282).map(|index| 7 + index * 37 % 282)) {
            // Put a fully clipped chunk between two visible packed ranges, then
            // put hidden and removed chunks in separate gaps on the same page.
            let x = if matches!(i, 0 | 2 | 3 | 5 | 6) {
                1.8
            } else {
                (f64::from(i / 17) - 8.0) * 0.45
            };
            let z = (f64::from(i % 17) - 8.0) * 0.45;
            let mut mesh = Mesh3D::at_origin(Vec3::new(x, 0.0, z));
            mesh.push_box_with_edges(
                Vec3::new(-0.19, -0.15, -0.19),
                Vec3::new(0.19, 0.15, 0.19),
                [70, 200, 130, 255],
                [20, 30, 30, 150],
                PickId::new(1, i + 1, 0),
                true,
            );
            if i == 1 {
                // Exceed the small-object cutoff so this clipped chunk forms a staged gap.
                mesh.push_box_with_edges(
                    Vec3::new(-0.1, -0.1, -0.1),
                    Vec3::new(0.1, 0.1, 0.1),
                    [185, 70, 175, 255],
                    [20, 30, 30, 150],
                    PickId::new(1, i + 1, 0),
                    true,
                );
            }
            if i == 80 {
                mesh.pick_ids.clear();
            }
            if i == 81 {
                mesh.pick_ids.fill([0, 0]);
            }
            if i == 246 {
                // A caller can supply bounds that predate an edit to the public vertex list.
                mesh.local_bounds = iletki_core::Bounds3::from_corners(
                    Vec3::new(-3.4, -0.15, -0.19),
                    Vec3::new(-3.2, 0.15, 0.19),
                );
            }
            let chunk = scene.insert(mesh);
            if i == 3 {
                hidden = Some(chunk);
            }
            if i == 4 {
                motion = Some(chunk);
            }
            if i == 5 {
                removed = Some(chunk);
            }
            if i == 39 {
                replaced = Some(chunk);
            }
            if i % 11 != 0 {
                scene.set_selected(chunk, true);
            }
            if (100..109).contains(&i) {
                selection_updates.push(chunk);
            }
        }
        render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        for id in selection_updates {
            scene.set_selected(id, false);
        }
        render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        scene.set_visible(hidden.unwrap(), false);
        scene.set_origin(motion.unwrap(), Vec3::new(2.25, -0.35, -1.8));
        scene.remove(replaced.unwrap());
        let mut moved_mesh = Mesh3D::at_origin(Vec3::new(2.25, -0.35, 1.8));
        moved_mesh.push_box_with_edges(
            Vec3::new(-0.19, -0.15, -0.19),
            Vec3::new(0.19, 0.15, 0.19),
            [185, 70, 175, 255],
            [20, 30, 30, 150],
            PickId::new(1, 290, 0),
            true,
        );
        scene.insert(moved_mesh);
        scene.remove(removed.unwrap());
        let mut large = Mesh3D::at_origin(Vec3::new(0.0, -1.2, 0.0));
        for (sub, x) in [(1, 1.0), (2, -2.0), (3, 8.0), (4, 2.5)] {
            // Each block has the same visibility, and the chunk straddles both cut and view.
            for _ in 0..512 {
                large.push_triangle(
                    Vec3::new(x, 0.0, -0.5),
                    Vec3::new(x + 0.4, 0.0, -0.5),
                    Vec3::new(x, 0.0, 0.2),
                    COLOR,
                    PickId::new(1, 291, sub),
                );
            }
        }
        scene.insert(large);
        iletki_wgpu::profiling::begin(&device);
        let image = render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        let capture = iletki_wgpu::profiling::finish(&device, &queue).unwrap();
        assert!(capture.counters.iter().any(|&(label, value)| {
            label == "scene.range_culled_triangles"
                && value
                    == 512 * (1 + usize::from(features.contains(wgpu::Features::CLIP_DISTANCES)))
        }));
        if features.contains(wgpu::Features::CLIP_DISTANCES) {
            for counter in [
                "scene.section_bridged_triangles",
                "scene.section_bridged_edge_vertices",
                "scene.section_deferred_chunks",
            ] {
                assert!(
                    capture
                        .counters
                        .iter()
                        .any(|&(label, value)| label == counter && value > 0),
                    "fixture did not exercise {counter} with dynamic uniform limit {limit}"
                );
            }
        }
        let area = [0, 0, SIZE, SIZE];
        let packed = host
            .pick_rect_blocking(&device, &queue, &(), &mut [&mut scene], area)
            .unwrap();
        scene.set_profile_section_bridging(false);
        let unbridged = render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        assert_same_image(
            &unbridged,
            &image,
            &format!("bridged section differs with {features:?} and dynamic uniform limit {limit}"),
        );
        scene.set_profile_section_bridging(true);
        scene.set_profile_section_groups(false);
        let per_chunk = render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        assert_same_image(
            &per_chunk,
            &image,
            &format!("grouped section differs with {features:?} and dynamic uniform limit {limit}"),
        );
        scene.set_profile_section_culling(false);
        let unculled = render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        assert_same_image(
            &unculled,
            &image,
            &format!("culled section differs with {features:?} and dynamic uniform limit {limit}"),
        );
        scene.set_profile_section_culling(true);
        scene.set_profile_section_groups(true);
        scene.set_profile_batch_geometry(false);
        let direct = render(&device, &queue, &mut host, &mut scene, camera).unwrap();
        assert_same_image(
            &direct,
            &image,
            &format!("packed section differs with {features:?} and dynamic uniform limit {limit}"),
        );
        let picks = host
            .pick_rect_blocking(&device, &queue, &(), &mut [&mut scene], area)
            .unwrap();
        assert!(!packed.is_empty());
        assert!(packed.iter().any(|hit| hit.id == PickId::new(1, 291, 4)));
        assert_eq!(
            packed
                .iter()
                .map(|hit| (hit.id, hit.depth.to_bits(), hit.world_pos))
                .collect::<Vec<_>>(),
            picks
                .iter()
                .map(|hit| (hit.id, hit.depth.to_bits(), hit.world_pos))
                .collect::<Vec<_>>()
        );
    }
}

fn clip_triangle(triangle: [Vec3; 3], plane: Plane) -> Vec<Vec3> {
    let mut clipped = Vec::new();
    for (a, b) in triangle
        .iter()
        .copied()
        .zip(triangle.iter().copied().cycle().skip(1))
    {
        let da = plane.normal.dot(a) + plane.d + 1e-4;
        let db = plane.normal.dot(b) + plane.d + 1e-4;
        if (da >= 0.0) != (db >= 0.0) {
            clipped.push(a + (b - a) * (da / (da - db)));
        }
        if db >= 0.0 {
            clipped.push(b);
        }
    }
    clipped
}

fn inclined_quad(plane: Option<Plane>) -> Option<Scene3DLayer> {
    let normal = Vec3::new(1.0, -1.0, 0.8).normalized()?;
    let u = normal.cross(Vec3::Z).normalized()? * 2.1;
    let v = normal.cross(u).normalized()? * 2.0;
    let [a, b, c, d] = [-u - v, u - v, u + v, -u + v];
    let mut mesh = Mesh3D::at_origin(Vec3::ZERO);
    for triangle in [[a, b, c], [a, c, d]] {
        let polygon =
            plane.map_or_else(|| triangle.to_vec(), |plane| clip_triangle(triangle, plane));
        if let [first, rest @ ..] = polygon.as_slice() {
            for (&next, &last) in rest.iter().zip(rest.iter().skip(1)) {
                mesh.push_triangle(*first, next, last, COLOR, PICK_ID);
            }
        }
    }
    let mut layer = Scene3DLayer::new(PICK_ID.layer);
    layer.insert(mesh);
    Some(layer)
}

fn green(image: &RgbaImage, x: u32, y: u32) -> u8 {
    image.pixel(x, y).map_or(0, |[_, green, _, _]| green)
}

fn assert_reference(
    uncut: &RgbaImage,
    pixel: &RgbaImage,
    active: &RgbaImage,
    reference: &RgbaImage,
) {
    let mut count = 0;
    let mut active_error = 0.0;
    let mut pixel_error = 0.0;
    for y in 2..SIZE - 2 {
        for x in 2..SIZE - 2 {
            let full = green(uncut, x, y);
            if full < 64
                || (y - 2..=y + 2).any(|row| {
                    (x - 2..=x + 2).any(|col| green(uncut, col, row).abs_diff(full) > 12)
                })
            {
                continue;
            }
            let coverage = |image| f64::from(green(image, x, y)) / f64::from(full);
            let expected = coverage(reference);
            if !(0.10..=0.90).contains(&expected) {
                continue;
            }
            count += 1;
            active_error += (coverage(active) - expected).abs();
            pixel_error += (coverage(pixel) - expected).abs();
        }
    }
    assert!(count > 10, "fixture only has {count} partial cut pixels");
    assert!(
        active_error / f64::from(count) < 0.035 && active_error < pixel_error * 0.25,
        "cut coverage error {active_error:.2} versus {pixel_error:.2} for {count} pixels"
    );
}

fn head_on_camera() -> Camera {
    Camera::ortho_3d(
        Vec3::new(0.0, -8.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        8.0,
        0.05,
        100.0,
    )
}

#[test]
fn section_coverage_matches_geometry_in_four_views() {
    let Some(probe) = adapter() else { return };
    let info = probe.get_info();
    let caps = probe.get_downlevel_capabilities();
    let sampled = caps
        .flags
        .contains(wgpu::DownlevelFlags::MULTISAMPLED_SHADING);
    let plane =
        Plane::from_normal_point(Vec3::new(0.54, 0.73, 0.42), Vec3::new(0.1, -0.13, 0.16)).unwrap();
    let cameras = [
        Camera::perspective_3d(Vec3::new(4.5, -5.7, 3.7), Vec3::ZERO, Vec3::Z, 0.75, 0.05),
        Camera::ortho_3d(
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::ZERO,
            Vec3::Y,
            5.5,
            0.05,
            100.0,
        ),
        head_on_camera(),
        Camera::ortho_3d(
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::Z,
            5.5,
            0.05,
            100.0,
        ),
    ];

    let is_gl = info.backend == wgpu::Backend::Gl;
    let feature_sets: Vec<_> = device_features(&probe).collect();
    let shared_adapter = (!is_gl).then_some(probe);

    for features in feature_sets {
        let Some((adapter, device, queue)) = open_device(
            shared_adapter.as_ref(),
            &wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            },
        ) else {
            return;
        };
        let antialiased = info.backend != wgpu::Backend::Gl && (sampled || !features.is_empty());
        let mut stock = inclined_quad(None).unwrap();
        let mut reference = inclined_quad(Some(plane)).unwrap();
        for mode in [ViewportMode::OnDemand, ViewportMode::Continuous] {
            let mut pixel = ViewportHost::new(&device, config(4, mode)).unwrap();
            let mut active =
                ViewportHost::new_with_adapter(&device, &adapter, config(4, mode)).unwrap();
            for view in &cameras {
                let uncut = render(&device, &queue, &mut active, &mut stock, view.clone()).unwrap();
                let expected =
                    render(&device, &queue, &mut pixel, &mut reference, view.clone()).unwrap();
                let mut cut = view.clone();
                cut.set_clip_planes(&[plane]);
                let aa = render(&device, &queue, &mut active, &mut stock, cut.clone()).unwrap();
                let base = render(&device, &queue, &mut pixel, &mut stock, cut).unwrap();
                if antialiased {
                    assert_reference(&uncut, &base, &aa, &expected);
                } else {
                    assert_same_image(&base, &aa, "aa vs base");
                }
                let restored =
                    render(&device, &queue, &mut active, &mut stock, view.clone()).unwrap();
                assert_same_image(&uncut, &restored, "clip toggle left stale pixels");
            }
        }
        let mut pixel = ViewportHost::new(&device, config(1, ViewportMode::OnDemand)).unwrap();
        let mut active =
            ViewportHost::new_with_adapter(&device, &adapter, config(1, ViewportMode::OnDemand))
                .unwrap();
        let mut cut = head_on_camera();
        cut.set_clip_planes(&[plane]);
        assert_eq!(
            render(&device, &queue, &mut active, &mut stock, cut.clone())
                .unwrap()
                .pixels,
            render(&device, &queue, &mut pixel, &mut stock, cut)
                .unwrap()
                .pixels,
        );
    }
}

fn instanced_quad() -> InstancedMesh3DLayer {
    let mut proto = Mesh3D::at_origin(Vec3::ZERO);
    proto.push_quad(
        Vec3::new(-3.0, 0.0, -3.0),
        Vec3::new(3.0, 0.0, -3.0),
        Vec3::new(3.0, 0.0, 3.0),
        Vec3::new(-3.0, 0.0, 3.0),
        COLOR,
        PICK_ID,
    );
    let mut instances = InstancedMesh3DLayer::new(PICK_ID.layer, Vec3::ZERO, proto);
    instances.set_instances(vec![Instance3D::new([0.0; 3], [1.0; 3], COLOR, PICK_ID)]);
    instances
}

fn section_camera(offset: f64) -> Camera {
    let mut camera = head_on_camera();
    camera.set_clip_planes(&[Plane {
        normal: Vec3::X,
        d: -offset,
    }]);
    camera
}

#[test]
fn deferred_section_instance_matches_single_frame_upload() {
    fn slow_clock_ms() -> f64 {
        use std::sync::atomic::{AtomicU32, Ordering};
        static TICKS: AtomicU32 = AtomicU32::new(0);
        // Charge 5 ms per upload against the default 4 ms budget.
        5.0 * f64::from(TICKS.fetch_add(1, Ordering::Relaxed))
    }

    let Some(adapter) = adapter() else { return };
    let (device, queue) = support::device(&adapter, &Default::default());
    let settings = config(4, ViewportMode::OnDemand);
    let camera = section_camera(4.0 / f64::from(SIZE));
    let mut host = ViewportHost::new_with_adapter(&device, &adapter, settings).unwrap();
    *host.camera_mut() = camera.clone();
    host.set_upload_clock(Some(slow_clock_ms));
    let mut instances = instanced_quad();

    let first = submit_frame(&device, &queue, &mut host, &mut instances);
    assert!(first.streaming_pending);
    assert_eq!(instances.instance_count(), 0);

    // The upload itself must invalidate the on-demand cache, without a camera edit.
    let second = submit_frame(&device, &queue, &mut host, &mut instances);
    assert!(
        !second.streaming_pending && second.static_rebuilt,
        "{second:?}"
    );
    assert_eq!(instances.instance_count(), 1);
    let actual = host.readback_rgba_blocking(&device, &queue).unwrap();
    assert_eq!(green(&actual, SIZE / 4, SIZE / 2), 0);
    assert!(green(&actual, 3 * SIZE / 4, SIZE / 2) > 0);

    let mut reference = ViewportHost::new_with_adapter(&device, &adapter, settings).unwrap();
    *reference.camera_mut() = camera.clone();
    reference.set_upload_clock(Some(|| 0.0));
    let single = submit_frame(&device, &queue, &mut reference, &mut instanced_quad());
    assert!(!single.streaming_pending);
    let expected = reference.readback_rgba_blocking(&device, &queue).unwrap();
    assert_same_image(&expected, &actual, "deferred section instance");

    // Exercise the readback helper under the same delay even on fast adapters.
    let mut delayed = ViewportHost::new_with_adapter(&device, &adapter, settings).unwrap();
    delayed.set_upload_clock(Some(slow_clock_ms));
    let image = render(&device, &queue, &mut delayed, &mut instanced_quad(), camera).unwrap();
    assert_same_image(&expected, &image, "section readback before upload finished");
}

#[test]
fn section_clips_cad_lines_and_instances() {
    let Some(probe) = adapter() else { return };
    if probe.get_info().backend == wgpu::Backend::Gl {
        return;
    }
    let sampled = probe
        .get_downlevel_capabilities()
        .flags
        .contains(wgpu::DownlevelFlags::MULTISAMPLED_SHADING);
    let feature_sets: Vec<_> = device_features(&probe).collect();
    for features in feature_sets {
        if !sampled && features.is_empty() {
            continue;
        }
        let Some((adapter, device, queue)) = open_device(
            Some(&probe),
            &wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            },
        ) else {
            return;
        };
        let mut host =
            ViewportHost::new_with_adapter(&device, &adapter, config(4, ViewportMode::OnDemand))
                .unwrap();
        let mid = SIZE / 2;
        let pixel_width = 8.0 / f64::from(SIZE);
        let offset = 0.5 * pixel_width;
        let mut camera = section_camera(offset);
        let mut instances = instanced_quad();
        let image = render(&device, &queue, &mut host, &mut instances, camera.clone()).unwrap();
        let [left, partial, full] = [mid - 1, mid, mid + 1].map(|x| green(&image, x, mid));
        assert!(
            left == 0 && partial > 8 && partial.saturating_add(8) < full,
            "{left}, {partial}, {full}"
        );
        assert!(
            host.pick_rect_blocking(
                &device,
                &queue,
                &(),
                &mut [&mut instances],
                [mid - 1, mid, 1, 1]
            )
            .unwrap()
            .is_empty()
        );
        let hits = host
            .pick_rect_blocking(
                &device,
                &queue,
                &(),
                &mut [&mut instances],
                [mid + 1, mid, 1, 1],
            )
            .unwrap();
        assert!(matches!(hits.as_slice(), [hit] if hit.id == PICK_ID));

        let mut edge = Mesh3D::at_origin(Vec3::ZERO);
        edge.push_edge_line(
            Vec3::new(-3.0, 0.0, -offset),
            Vec3::new(3.0, 0.0, -offset),
            COLOR,
        );
        let mut scene = Scene3DLayer::new(PICK_ID.layer);
        scene.insert(edge);
        let image = render(&device, &queue, &mut host, &mut scene, camera.clone()).unwrap();
        let green_column = |image: &RgbaImage, x| {
            (mid - 1..=mid + 1)
                .map(|y| u16::from(green(image, x, y)))
                .sum::<u16>()
        };
        let left = green_column(&image, mid - 1);
        let full = green_column(&image, mid + 1);
        assert!(left == 0 && full > 0, "{features:?}: {left}, {full}");
        if features.is_empty() {
            // Default line rasterization can round coverage near the endpoint. Move the
            // plane several pixels to test clipping clear of the endpoint sample pattern.
            let boundary = green_column(&image, mid);
            assert!(boundary <= full, "sampled line: {boundary}, {full}");
            let shifted =
                Plane::from_normal_point(Vec3::X, Vec3::new(offset + 4.0 * pixel_width, 0.0, 0.0))
                    .unwrap();
            camera.set_clip_planes(&[shifted]);
            let image = render(&device, &queue, &mut host, &mut scene, camera).unwrap();
            assert_eq!(green_column(&image, mid), 0);
            assert_eq!(green_column(&image, mid + 6), full);
        } else {
            // Hardware applies the backend's own line endpoint rules to the clipped segment.
            let mut clipped_edge = Mesh3D::at_origin(Vec3::ZERO);
            clipped_edge.push_edge_line(
                Vec3::new(offset - 1e-4, 0.0, -offset),
                Vec3::new(3.0, 0.0, -offset),
                COLOR,
            );
            let mut reference = Scene3DLayer::new(PICK_ID.layer);
            reference.insert(clipped_edge);
            let reference =
                render(&device, &queue, &mut host, &mut reference, head_on_camera()).unwrap();
            for x in mid - 1..=mid + 1 {
                assert_eq!(green_column(&image, x), green_column(&reference, x));
            }
        }
    }
}
