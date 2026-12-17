//! End-to-end GPU integration tests for `iletki-kit` plugins (`ViewCubePlugin`, `CadSnapPlugin`,
//! `AnnotationPlugin`), `Viewport::builder` composition, CAD snapping and selection, and the
//! ViewCube and SDF 2D/3D annotations at UTM coordinates.

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "viewcube",
    feature = "snap",
    feature = "annotations"
))]

use iletki_3d::{Mesh3D, Scene3DLayer, triangle_bvh_from_mesh3d};
use iletki_core::{
    Bounds3, Camera, Modifiers, OrbitRig, PickId, Plane, PointerButton, SpatialQuery, UploadBudget,
    Vec2, Vec3, ViewportInput, ViewportMode,
};
use iletki_kit::{
    Annotation, AnnotationLayer, AnnotationPlugin, CadSnapPlugin, MeasureMode, SelectionFilter,
    SelectionLevel, SelectionMask, SelectionPolicy, SnapConfig, SnapKind, SnapMask, SnapState,
    ViewCubeConfig, ViewCubeLayer, ViewCubePlugin, ViewCubeRegion, refine_gpu_pick, select_scene,
    snap_scene, viewcube_rect,
};
use iletki_wgpu::{Viewport, ViewportConfig, ViewportHost, ViewportLayer, wgpu};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

#[track_caller]
fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut boxed: Pin<Box<F>> = Box::pin(fut);
    let start = std::time::Instant::now();
    loop {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "GPU operation timed out"
        );
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn headless_adapter() -> Option<wgpu::Adapter> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }));
    if let Some(expected) = std::env::var_os("ILETKI_EXPECT_BACKEND") {
        assert!(
            adapter.is_ok(),
            "required {expected:?} adapter: {:?}",
            adapter.as_ref().err()
        );
        if let Ok(adapter) = &adapter {
            let info = adapter.get_info();
            assert_eq!(
                info.backend.to_str(),
                expected,
                "unexpected adapter: {info:?}"
            );
        }
    }
    adapter.ok()
}

#[allow(clippy::expect_used)]
fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = headless_adapter()?;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-kit headless test device"),
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

fn count_lit_in_rect(img: &iletki_wgpu::RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> usize {
    let mut lit = 0usize;
    for y in y0..y1.min(img.height) {
        for x in x0..x1.min(img.width) {
            if let Some(px) = img.pixel(x, y)
                && (px[0] > 40 || px[1] > 40 || px[2] > 40)
            {
                lit += 1;
            }
        }
    }
    lit
}

#[test]
fn viewport_builder_composes_scene_viewcube_snap_and_annotations_end_to_end() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let vp_u32 = [320u32, 240u32];
    let vp_size = Vec2::new(f64::from(vp_u32[0]), f64::from(vp_u32[1]));
    let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);

    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(true);
    let mut box_mesh = Mesh3D::at_origin(origin);
    box_mesh.push_box_with_edges(
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 2.0),
        [150, 165, 180, 255],
        [20, 25, 35, 255],
        PickId::new(1, 1, 0),
        true,
    );
    scene.insert(box_mesh);

    let initial_cam = Camera::perspective_3d(
        origin + Vec3::new(5.0, -7.0, 5.5),
        origin + Vec3::new(0.0, 0.0, 1.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    let vc_cfg = ViewCubeConfig {
        size_px: 92.0,
        margin_px: 10.0,
        ..ViewCubeConfig::default()
    };

    // Composable 10-line Viewport setup!
    let mut viewport = Viewport::<()>::builder(ViewportConfig {
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        msaa_samples: 4,
        clear_color: [0.05, 0.06, 0.08, 1.0],
        mode: ViewportMode::OnDemand,
        initial_px: vp_u32,
        upload_budget: UploadBudget::UNLIMITED,
        ..ViewportConfig::default()
    })
    .with_camera(initial_cam.clone())
    .with_rig(OrbitRig::new(origin + Vec3::Z, Vec3::Z))
    .with_spatial_scene("scene", scene)
    .with_plugin(ViewCubePlugin::with_config(vc_cfg))
    .with_plugin(CadSnapPlugin::default())
    .with_plugin(AnnotationPlugin::default())
    .build(&device)
    .expect("Viewport::builder build");

    let render = |vp: &mut Viewport<()>| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let stats = vp.render_to_texture(&device, &queue, &mut enc, &()).stats;
        queue.submit(std::iter::once(enc.finish()));
        let img = vp
            .readback_rgba_blocking(&device, &queue)
            .expect("readback");
        (img, stats)
    };

    // Frame 1: builds static cache + renders scene and ViewCube cleanly.
    let (img_base, stats_base) = render(&mut viewport);
    assert!(stats_base.static_rebuilt);
    let vc_rect = viewcube_rect(vc_cfg, vp_size).expect("viewcube rect");
    let vc_lit = count_lit_in_rect(
        &img_base,
        vc_rect.min.x as u32,
        vc_rect.min.y as u32,
        vc_rect.max.x as u32,
        vc_rect.max.y as u32,
    );
    assert!(
        vc_lit > 350,
        "ViewCubePlugin must render visibly (vc_lit={vc_lit})"
    );

    // Frame 2: hovering a cube corner triggers CadSnapPlugin -> publishes SnapState to Blackboard,
    // renders OSNAP glyph, and keeps OnDemand static cache 100% clean (0 static rebuilds)!
    let corner_a = origin + Vec3::new(1.0, -1.0, 2.0);
    let corner_a_px = initial_cam
        .world_to_screen_3d(corner_a, vp_size)
        .expect("project corner A");
    let move_a = viewport.on_input(&ViewportInput::PointerMove {
        pos: corner_a_px + Vec2::new(2.0, -1.0),
        delta: Vec2::ZERO,
        modifiers: Modifiers::default(),
    });
    assert!(
        !move_a.is_consumed(),
        "hover snap must be Observed, not Consumed"
    );
    let snap_state = viewport
        .blackboard()
        .get::<SnapState>()
        .copied()
        .expect("CadSnapPlugin must publish SnapState to Blackboard");
    let snapped_a = snap_state.hovered.expect("endpoint snap must hit corner A");
    assert_eq!(snapped_a.kind, SnapKind::Endpoint);
    assert!(snapped_a.position.approx_eq(corner_a, 1e-6));

    let (img_snap, stats_snap) = render(&mut viewport);
    assert!(
        !stats_snap.static_rebuilt,
        "hovering CAD snap in OnDemand mode must NOT rebuild static scene cache"
    );
    assert_ne!(
        img_base.pixels, img_snap.pixels,
        "CadSnapOverlayLayer must draw visible SDF OSNAP glyph over the corner"
    );

    // Frame 3: activate interactive Linear Dimension tool on AnnotationPlugin, click corner A ->
    // hover corner B -> click corner B: snaps automatically through Blackboard and commits exact 2.00 m dim!
    viewport
        .plugin_mut::<AnnotationPlugin>()
        .expect("AnnotationPlugin")
        .set_mode(MeasureMode::Linear { start: None });

    let corner_b = origin + Vec3::new(-1.0, -1.0, 2.0);
    let corner_b_px = initial_cam
        .world_to_screen_3d(corner_b, vp_size)
        .expect("project corner B");

    // Click A
    let down_a = viewport.on_input(&ViewportInput::PointerDown {
        pos: corner_a_px,
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });
    assert!(down_a.is_consumed());
    viewport.on_input(&ViewportInput::PointerUp {
        pos: corner_a_px,
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });

    // Hover B -> rubber-band preview active; click B -> committed!
    viewport.on_input(&ViewportInput::PointerMove {
        pos: corner_b_px + Vec2::new(1.5, 1.0),
        delta: Vec2::ZERO,
        modifiers: Modifiers::default(),
    });
    viewport.on_input(&ViewportInput::PointerDown {
        pos: corner_b_px + Vec2::new(1.5, 1.0),
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });
    viewport.on_input(&ViewportInput::PointerUp {
        pos: corner_b_px + Vec2::new(1.5, 1.0),
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });
    let ann_plugin = viewport
        .plugin_mut::<AnnotationPlugin>()
        .expect("AnnotationPlugin");
    assert!(ann_plugin.take_last_placed().is_some());
    assert_eq!(ann_plugin.layer().len(), 1);
    ann_plugin.set_mode(MeasureMode::Off);

    let (img_dim, stats_dim) = render(&mut viewport);
    assert!(
        !stats_dim.static_rebuilt,
        "committing SDF dimension in OnDemand mode must NOT rebuild static scene cache"
    );
    assert_ne!(img_snap.pixels, img_dim.pixels);

    // Frame 4: hover & click ViewCube center -> ViewCubePlugin consumes input at PRIORITY_HUD_WIDGET,
    // starts CameraTransition, and tick() smoothly animates the camera!
    let vc_center = (vc_rect.min + vc_rect.max) * 0.5;
    let vc_hover = viewport.on_input(&ViewportInput::PointerMove {
        pos: vc_center,
        delta: Vec2::ZERO,
        modifiers: Modifiers::default(),
    });
    assert!(
        vc_hover.is_consumed(),
        "ViewCube hover must consume PointerMove so CAD snap does not bleed through"
    );
    let vc_down = viewport.on_input(&ViewportInput::PointerDown {
        pos: vc_center,
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });
    assert!(vc_down.is_consumed());
    viewport.on_input(&ViewportInput::PointerUp {
        pos: vc_center,
        button: PointerButton::Primary,
        modifiers: Modifiers::default(),
    });
    assert!(
        viewport
            .plugin_mut::<ViewCubePlugin>()
            .expect("ViewCubePlugin")
            .take_last_clicked()
            .is_some()
    );
    assert!(viewport.is_transitioning());
    assert!(viewport.tick(0.5));
    assert_ne!(*viewport.camera(), initial_cam);
}

#[test]
fn cad_snapping_hierarchical_selection_and_gpu_pick_refinement_at_utm() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let vp_u32 = [256u32, 256u32];
    let vp = Vec2::new(f64::from(vp_u32[0]), f64::from(vp_u32[1]));

    let mut scene = Scene3DLayer::new(1);
    scene.set_cpu_bvh_enabled(true);

    let mut mesh_a = Mesh3D::at_origin(origin);
    mesh_a.push_box(
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 2.0),
        [180, 195, 215, 255],
        PickId::new(1, 10, 0),
        true,
    );
    let chunk_a = scene.insert(mesh_a);

    let mut mesh_b = Mesh3D::at_origin(origin + Vec3::new(0.0, 4.0, 0.0));
    mesh_b.push_box(
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 2.0),
        [210, 170, 140, 255],
        PickId::new(1, 20, 0),
        true,
    );
    let shared_blas = std::sync::Arc::new(triangle_bvh_from_mesh3d(&mesh_b));
    let chunk_b = scene.insert(mesh_b);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            initial_px: vp_u32,
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .expect("viewport host creation");

    let cam = Camera::perspective_3d(
        origin + Vec3::new(0.0, -5.5, 4.2),
        origin + Vec3::new(0.0, 0.0, 1.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    *host.camera_mut() = cam.clone();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    host.render_to_texture(&device, &queue, &mut enc, &(), &mut [&mut scene]);
    queue.submit(std::iter::once(enc.finish()));

    // 1. Real GPU pick matches SpatialQuery raycast.
    let top_center = origin + Vec3::new(0.0, 0.0, 2.0);
    let top_px = cam.world_to_screen_3d(top_center, vp).expect("project top");
    let gpu_hits = host
        .pick_rect_blocking(
            &device,
            &queue,
            &(),
            &mut [&mut scene],
            [top_px.x as u32, top_px.y as u32, 1, 1],
        )
        .expect("gpu pick");
    let gpu_top = gpu_hits
        .into_iter()
        .find(|h| !h.id.is_none())
        .expect("top face GPU pick hit");

    let sq_hit = SpatialQuery::raycast_screen(&mut scene, &cam, top_px, vp)
        .expect("SpatialQuery screen raycast hit");
    assert_eq!(sq_hit.pick_id, gpu_top.id);
    assert!(sq_hit.point.approx_eq(top_center, 1e-6));

    // 2. Edge-less chunk_a resolves Endpoint / Midpoint / Center snaps cleanly via derived edges.
    let corner = origin + Vec3::new(1.0, -1.0, 2.0);
    let corner_px = cam.world_to_screen_3d(corner, vp).expect("project corner");
    let bvh = scene.cpu_bvh_mut().expect("cpu_bvh enabled");
    let snap_ep = snap_scene(
        bvh,
        &cam,
        corner_px + Vec2::new(2.0, -1.5),
        vp,
        SnapConfig::default(),
    )
    .expect("endpoint snap on edge-less chunk");
    assert_eq!(snap_ep.kind, SnapKind::Endpoint);
    assert!(snap_ep.position.approx_eq(corner, 1e-6));

    let mid = origin + Vec3::new(0.0, -1.0, 2.0);
    let mid_px = cam.world_to_screen_3d(mid, vp).expect("project mid");
    let snap_mid = snap_scene(
        bvh,
        &cam,
        mid_px + Vec2::new(1.5, 1.0),
        vp,
        SnapConfig::default(),
    )
    .expect("midpoint snap");
    assert_eq!(snap_mid.kind, SnapKind::Midpoint);
    assert!(snap_mid.position.approx_eq(mid, 1e-6));

    let snap_ctr =
        snap_scene(bvh, &cam, top_px, vp, SnapConfig::default()).expect("face center snap");
    assert_eq!(snap_ctr.kind, SnapKind::Center);
    assert!(snap_ctr.position.approx_eq(top_center, 1e-6));

    // 3. Hybrid GPU + CPU refinement upgrades GPU face pick near corner to exact Vertex.
    let refined = refine_gpu_pick(
        bvh,
        &cam,
        corner_px + Vec2::new(2.0, -1.5),
        vp,
        gpu_top,
        SelectionFilter::default(),
    )
    .expect("refined GPU pick");
    assert_eq!(refined.level, SelectionLevel::Vertex);
    assert!(refined.world_pos.approx_eq(corner, 1e-6));

    // 4. Through-selection pierces both parts front-to-back.
    let level_cam = Camera::perspective_3d(
        origin + Vec3::new(0.0, -5.0, 1.0),
        origin + Vec3::new(0.0, 0.0, 1.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    let center_px = Vec2::new(vp.x * 0.5, vp.y * 0.5);
    let through = select_scene(
        bvh,
        &level_cam,
        center_px,
        vp,
        SelectionFilter {
            mask: SelectionMask::PART,
            policy: SelectionPolicy::Through,
            ..SelectionFilter::default()
        },
    );
    assert_eq!(through.len(), 2, "Through-select must pierce both parts");
    assert_eq!(through[0].pick_id, PickId::new(1, 10, 0));
    assert_eq!(through[1].pick_id, PickId::new(1, 20, 0));

    // 5. Section clip plane slices geometry and creates exact Intersection snap on the cut edge.
    let mut clipped_cam = cam.clone();
    let clip =
        Plane::from_normal_point(-Vec3::X, origin + Vec3::new(0.25, 0.0, 0.0)).expect("clip plane");
    clipped_cam.set_clip_planes(&[clip]);
    let cut_pt = origin + Vec3::new(0.25, -1.0, 2.0);
    let cut_px = clipped_cam
        .world_to_screen_3d(cut_pt, vp)
        .expect("project cut");
    let cut_snap = snap_scene(
        bvh,
        &clipped_cam,
        cut_px,
        vp,
        SnapConfig {
            mask: SnapMask::INTERSECTION,
            ..SnapConfig::default()
        },
    )
    .expect("section plane intersection snap");
    assert_eq!(cut_snap.kind, SnapKind::Intersection);
    assert!(cut_snap.position.approx_eq(cut_pt, 1e-6));

    // 6. Chunk mutations stay synchronized with SceneBvh.
    scene.set_visible(chunk_a, false);
    assert!(scene.set_chunk_bvh(chunk_b, shared_blas));
    let hit_b = scene
        .raycast_screen(&level_cam, center_px, vp)
        .expect("hiding chunk_a must expose chunk_b");
    assert_eq!(hit_b.chunk_id, chunk_b);
}

#[test]
fn viewcube_and_sdf_annotations_render_cleanly_at_utm_and_2d() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let vp_u32 = [320u32, 240u32];
    let vp = Vec2::new(f64::from(vp_u32[0]), f64::from(vp_u32[1]));
    let origin = Vec3::new(661_858.0, 4_491_159.0, 120.0);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.05, 0.06, 0.08, 1.0],
            initial_px: vp_u32,
            upload_budget: UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .expect("viewport host");

    let cam = Camera::perspective_3d(
        origin + Vec3::new(5.0, -7.0, 5.5),
        origin + Vec3::new(0.0, 0.0, 1.0),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.05,
    );
    *host.camera_mut() = cam.clone();

    let mut scene = Scene3DLayer::new(1);
    let mut box_mesh = Mesh3D::at_origin(origin);
    box_mesh.push_box_with_edges(
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 2.0),
        [150, 165, 180, 255],
        [20, 25, 35, 255],
        PickId::new(1, 1, 0),
        true,
    );
    scene.insert(box_mesh);

    let vc_cfg = ViewCubeConfig {
        size_px: 96.0,
        margin_px: 10.0,
        ..ViewCubeConfig::default()
    };
    let mut viewcube = ViewCubeLayer::new(2, vc_cfg);
    let mut annotations = AnnotationLayer::new(3);
    assert!(annotations.is_empty());

    let render_img = |host: &mut ViewportHost,
                      scene: &mut Scene3DLayer,
                      vc: &mut ViewCubeLayer,
                      ann: &mut AnnotationLayer| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut layers: [&mut dyn ViewportLayer<()>; 3] = [scene, vc, ann];
        host.render_to_texture(&device, &queue, &mut enc, &(), &mut layers);
        queue.submit(std::iter::once(enc.finish()));
        host.readback_rgba_blocking(&device, &queue)
            .expect("readback")
    };

    let img_base = render_img(&mut host, &mut scene, &mut viewcube, &mut annotations);
    let vc_rect = viewcube_rect(vc_cfg, vp).expect("viewcube rect");
    let vc_lit = count_lit_in_rect(
        &img_base,
        vc_rect.min.x as u32,
        vc_rect.min.y as u32,
        vc_rect.max.x as u32,
        vc_rect.max.y as u32,
    );
    assert!(
        vc_lit > 400,
        "ViewCube must render visibly (vc_lit={vc_lit})"
    );

    let vc_center = (vc_rect.min + vc_rect.max) * 0.5;
    assert!(viewcube.on_pointer_move(&cam, vc_center, vp).is_some());
    viewcube.set_hovered(Some(ViewCubeRegion::TOP));
    let img_hover = render_img(&mut host, &mut scene, &mut viewcube, &mut annotations);
    assert_ne!(img_base.pixels, img_hover.pixels);

    let bounds = Bounds3::from_corners(origin - Vec3::splat(2.0), origin + Vec3::splat(2.0));
    let (mut tr, pivot, region) = viewcube
        .transition_for_click(&cam, bounds, vc_center, vp)
        .expect("ViewCube click transition");
    assert!(pivot.approx_eq(origin, 1e-6));
    assert!(!region.label().is_empty());
    let mut anim_cam = cam.clone();
    assert!(tr.tick(0.5, &mut anim_cam));

    let id_dim = annotations.insert(Annotation::linear_dimension(
        origin + Vec3::new(-1.0, -1.0, 2.0),
        origin + Vec3::new(1.0, -1.0, 2.0),
        Vec3::new(0.0, 0.0, 0.5),
    ));
    annotations.insert(Annotation::angular_dimension(
        origin + Vec3::new(-1.0, -1.0, 0.0),
        origin + Vec3::new(1.0, -1.0, 0.0),
        origin + Vec3::new(-1.0, -1.0, 2.0),
        0.75,
    ));
    annotations.insert(Annotation::callout(
        origin + Vec3::new(1.0, 1.0, 2.0),
        "ROOF",
        Vec2::new(26.0, -20.0),
    ));
    annotations.insert(Annotation::spot_coordinate(origin, Vec2::new(-40.0, 24.0)));

    let img_ann = render_img(&mut host, &mut scene, &mut viewcube, &mut annotations);
    let diff_px = img_hover
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(img_ann.pixels.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        diff_px > 250,
        "SDF annotations must render over 3D scene (diff_px={diff_px})"
    );

    assert!(annotations.remove(id_dim));
    annotations.clear();
    viewcube.set_visible(false);
    let img_clean = render_img(&mut host, &mut scene, &mut viewcube, &mut annotations);
    assert_eq!(
        count_lit_in_rect(
            &img_clean,
            vc_rect.min.x as u32,
            vc_rect.min.y as u32,
            vc_rect.max.x as u32,
            vc_rect.max.y as u32,
        ),
        0,
        "hidden ViewCube must draw zero pixels"
    );

    // 2D Ortho2D SDF text annotation at UTM coordinates!
    *host.camera_mut() = Camera::ortho_2d(Vec2::new(origin.x, origin.y), 25.0);
    annotations.insert(Annotation::label(origin, "2D UTM 12.50 m"));
    let img_2d = render_img(&mut host, &mut scene, &mut viewcube, &mut annotations);
    let lit_2d = count_lit_in_rect(&img_2d, 0, 0, vp_u32[0], vp_u32[1]);
    assert!(
        lit_2d > 40,
        "2D Ortho2D SDF text annotation must render visibly (lit_2d={lit_2d})"
    );
}
