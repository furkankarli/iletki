//! End-to-end GPU round-trip integration tests for `iletki-io` and `iletki::io_bridge`:
//! - Binary & ASCII STL -> `insert_imported_scene_3d` -> `Scene3DLayer` render + 64-bit GPU pick
//! - UTM `f64` OBJ -> `insert_imported_scene_3d` -> `Scene3DLayer` render + 64-bit GPU pick at 661 km
//! - GLB 2.0 with PBR material & UVs -> `insert_imported_scene_pbr` -> `PbrScene3DLayer` render + pick
//! - ASPRS LAS 1.2 RGB at UTM 661 km -> `insert_imported_point_cloud` -> `PointCloud3DLayer` render + pick
//! - Neutral `MeshSink` & `PointSink` streaming contracts (`stream_las_bytes`)

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "io",
    feature = "cad3d",
    feature = "pbr",
    feature = "points"
))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use iletki::gpu::wgpu;
use iletki::{
    Camera, MeshSink, PbrEnvironment, PbrScene3DLayer, PickId, PointCloud3DLayer, PointCloudConfig,
    PointShape, PointSink, PointSizeMode, RgbaImage, Scene3DLayer, ToneMap, UploadBudget, Vec3,
    ViewportConfig, ViewportHost, ViewportLayer, insert_imported_point_cloud,
    insert_imported_scene_3d, insert_imported_scene_pbr, load_glb_bytes, load_las_bytes,
    load_obj_bytes, load_stl_bytes, stream_las_bytes,
};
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
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..wgpu::RequestAdapterOptions::default()
        }))
    });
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
    let required_features = adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
    Some(
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("iletki-io roundtrip test device"),
            required_features,
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("headless GPU device"),
    )
}

fn make_binary_stl_quad() -> Vec<u8> {
    let mut out = vec![0u8; 80];
    out.extend_from_slice(&2u32.to_le_bytes());
    let push_tri = |buf: &mut Vec<u8>, n: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        for v in [n, a, b, c] {
            for f in v {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u16.to_le_bytes());
    };
    push_tri(
        &mut out,
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
    );
    push_tri(
        &mut out,
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    );
    out
}

fn make_glb_textured_quad() -> Vec<u8> {
    let positions: [[f32; 3]; 4] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let normals: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
    let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

    let mut bin = Vec::new();
    let pos_offset = bin.len();
    for p in positions {
        for f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let norm_offset = bin.len();
    for n in normals {
        for f in n {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let uv_offset = bin.len();
    for uv in uvs {
        for f in uv {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let json_str = format!(
        r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [{{ "nodes": [0] }}],
  "nodes": [{{ "name": "BrassPlate", "mesh": 0, "translation": [0.0, 0.0, 0.0], "scale": [1.5, 1.5, 1.0] }}],
  "materials": [{{
    "name": "PolishedBrass",
    "pbrMetallicRoughness": {{
      "baseColorFactor": [0.92, 0.68, 0.24, 1.0],
      "metallicFactor": 0.85,
      "roughnessFactor": 0.25
    }}
  }}],
  "meshes": [{{
    "name": "Quad",
    "primitives": [{{
      "attributes": {{ "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }},
      "indices": 3,
      "material": 0
    }}]
  }}],
  "buffers": [{{ "byteLength": {bin_len} }}],
  "bufferViews": [
    {{ "buffer": 0, "byteOffset": {pos_offset}, "byteLength": 48 }},
    {{ "buffer": 0, "byteOffset": {norm_offset}, "byteLength": 48 }},
    {{ "buffer": 0, "byteOffset": {uv_offset}, "byteLength": 32 }},
    {{ "buffer": 0, "byteOffset": {idx_offset}, "byteLength": 12 }}
  ],
  "accessors": [
    {{ "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" }},
    {{ "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" }},
    {{ "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" }},
    {{ "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }}
  ]
}}"#,
        bin_len = bin.len(),
    );
    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn make_utm_las_grid(origin: Vec3, nx: usize, ny: usize) -> Vec<u8> {
    let point_count = (nx * ny) as u32;
    let header_size = 227u16;
    let offset_to_points = u32::from(header_size);
    let record_len = 26u16; // LAS Format 2: XYZ + intensity + flags + RGB (6 bytes)

    let mut buf = vec![0u8; header_size as usize];
    buf[0..4].copy_from_slice(b"LASF");
    buf[24] = 1; // major
    buf[25] = 2; // minor
    buf[94..96].copy_from_slice(&header_size.to_le_bytes());
    buf[96..100].copy_from_slice(&offset_to_points.to_le_bytes());
    buf[104] = 2; // Point Data Record Format 2
    buf[105..107].copy_from_slice(&record_len.to_le_bytes());
    buf[107..111].copy_from_slice(&point_count.to_le_bytes());

    let scale = 0.001_f64;
    buf[131..139].copy_from_slice(&scale.to_le_bytes());
    buf[139..147].copy_from_slice(&scale.to_le_bytes());
    buf[147..155].copy_from_slice(&scale.to_le_bytes());
    buf[155..163].copy_from_slice(&origin.x.to_le_bytes());
    buf[163..171].copy_from_slice(&origin.y.to_le_bytes());
    buf[171..179].copy_from_slice(&origin.z.to_le_bytes());
    buf[179..187].copy_from_slice(&(origin.x + 1.5).to_le_bytes());
    buf[187..195].copy_from_slice(&(origin.x - 1.5).to_le_bytes());
    buf[195..203].copy_from_slice(&(origin.y + 1.5).to_le_bytes());
    buf[203..211].copy_from_slice(&(origin.y - 1.5).to_le_bytes());
    buf[211..219].copy_from_slice(&origin.z.to_le_bytes());
    buf[219..227].copy_from_slice(&origin.z.to_le_bytes());

    for iy in 0..ny {
        for ix in 0..nx {
            let fx = ix as f64 / (nx - 1) as f64;
            let fy = iy as f64 / (ny - 1) as f64;
            let lx = (fx - 0.5) * 3.0;
            let ly = (fy - 0.5) * 3.0;
            let lz = 0.0;
            let xi = (lx / scale).round() as i32;
            let yi = (ly / scale).round() as i32;
            let zi = (lz / scale).round() as i32;
            let mut rec = [0u8; 26];
            rec[0..4].copy_from_slice(&xi.to_le_bytes());
            rec[4..8].copy_from_slice(&yi.to_le_bytes());
            rec[8..12].copy_from_slice(&zi.to_le_bytes());
            let intensity: u16 = 40_000;
            rec[12..14].copy_from_slice(&intensity.to_le_bytes());
            // Vivid green RGB (16-bit per channel)
            rec[20..22].copy_from_slice(&4_000u16.to_le_bytes());
            rec[22..24].copy_from_slice(&62_000u16.to_le_bytes());
            rec[24..26].copy_from_slice(&12_000u16.to_le_bytes());
            buf.extend_from_slice(&rec);
        }
    }
    buf
}

fn render_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layers: &mut [&mut dyn ViewportLayer<()>],
) -> RgbaImage {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    host.render_to_texture(device, queue, &mut enc, &(), layers);
    queue.submit([enc.finish()]);
    host.readback_rgba_blocking(device, queue)
        .expect("readback succeeds")
}

#[test]
fn stl_obj_glb_roundtrip_into_scene3d_and_pbr_with_gpu_pick() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    // 1) Binary STL -> Scene3DLayer render + 64-bit GPU pick
    let stl_scene = load_stl_bytes(&make_binary_stl_quad()).expect("binary STL loads");
    assert_eq!(stl_scene.meshes.len(), 1);
    let mut scene3d = Scene3DLayer::new(4);
    let stl_ids = insert_imported_scene_3d(&mut scene3d, &stl_scene, 4);
    assert_eq!(stl_ids.len(), 1);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.05, 0.05, 0.08, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .expect("host");
    let cam = Camera::perspective_3d(
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        45.0_f64.to_radians(),
        0.1,
    );
    *host.camera_mut() = cam.clone();
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut scene3d];
    let img = render_rgba(&device, &queue, &mut host, &mut layers);
    let center = img.pixel(64, 64).expect("center pixel");
    assert!(
        center[0] > 40 && center[1] > 40 && center[2] > 40,
        "STL quad center should be shaded, got {center:?}"
    );
    let stl_hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [60, 60, 8, 8])
        .expect("STL pick succeeds");
    assert!(
        stl_hits.iter().any(|h| h.id == PickId::new(4, 1, 0)),
        "STL pick must hit PickId(4, 1, 0), got {stl_hits:?}"
    );

    // 2) UTM 661 km OBJ -> Scene3DLayer render + 64-bit GPU pick with f64 centroid anchoring
    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let obj_src = format!(
        "o UtmPad\n\
         v {:.3} {:.3} {:.3}\n\
         v {:.3} {:.3} {:.3}\n\
         v {:.3} {:.3} {:.3}\n\
         v {:.3} {:.3} {:.3}\n\
         f 1 2 3 4\n",
        utm.x - 1.5,
        utm.y - 1.5,
        utm.z,
        utm.x + 1.5,
        utm.y - 1.5,
        utm.z,
        utm.x + 1.5,
        utm.y + 1.5,
        utm.z,
        utm.x - 1.5,
        utm.y + 1.5,
        utm.z,
    );
    let obj_scene = load_obj_bytes(obj_src.as_bytes()).expect("UTM OBJ loads");
    assert_eq!(obj_scene.meshes.len(), 1);
    assert!((obj_scene.meshes[0].origin - utm).length() < 1e-3);

    let mut utm_scene3d = Scene3DLayer::new(5);
    let obj_ids = insert_imported_scene_3d(&mut utm_scene3d, &obj_scene, 5);
    assert_eq!(obj_ids.len(), 1);
    *host.camera_mut() = Camera::perspective_3d(
        utm + Vec3::new(0.0, 0.0, 5.0),
        utm,
        Vec3::Y,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut utm_layers: [&mut dyn ViewportLayer<()>; 1] = [&mut utm_scene3d];
    let utm_hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut utm_layers, [60, 60, 8, 8])
        .expect("UTM OBJ pick succeeds");
    let utm_hit = utm_hits
        .into_iter()
        .find(|h| h.id == PickId::new(5, 1, 0))
        .expect("UTM OBJ pick must hit PickId(5, 1, 0)");
    let world_hit = utm_hit.world_pos.expect("UTM OBJ world hit");
    assert!(
        (world_hit - utm).length() < 0.25,
        "UTM OBJ hit drift too large: {world_hit:?} vs {utm:?}"
    );

    // 3) GLB 2.0 -> PbrScene3DLayer render + 64-bit GPU pick
    let glb_scene = load_glb_bytes(&make_glb_textured_quad()).expect("GLB loads");
    assert_eq!(glb_scene.meshes.len(), 1);
    assert_eq!(glb_scene.materials.len(), 1);

    let mut pbr_layer = PbrScene3DLayer::new(6);
    pbr_layer.set_environment(PbrEnvironment {
        tone_map: ToneMap::AgX,
        ..PbrEnvironment::default()
    });
    let pbr_ids = insert_imported_scene_pbr(&mut pbr_layer, &glb_scene, 6);
    assert_eq!(pbr_ids.len(), 1);

    *host.camera_mut() = cam;
    let mut pbr_layers: [&mut dyn ViewportLayer<()>; 1] = [&mut pbr_layer];
    let pbr_img = render_rgba(&device, &queue, &mut host, &mut pbr_layers);
    let pbr_center = pbr_img.pixel(64, 64).expect("PBR center pixel");
    assert!(
        pbr_center[0] > pbr_center[2] + 15,
        "Brass GLB PBR center should be warm (R > B), got {pbr_center:?}"
    );
    let pbr_hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut pbr_layers, [60, 60, 8, 8])
        .expect("GLB PBR pick succeeds");
    assert!(
        pbr_hits.iter().any(|h| h.id == PickId::new(6, 1, 0)),
        "GLB PBR pick must hit PickId(6, 1, 0), got {pbr_hits:?}"
    );
}

#[test]
fn las_roundtrip_into_point_cloud_layer_with_utm_precision_and_gpu_pick() {
    let Some((device, queue)) = create_headless_device() else {
        return;
    };

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let las_bytes = make_utm_las_grid(utm, 24, 24);
    let imported = load_las_bytes(&las_bytes).expect("UTM LAS loads");
    assert_eq!(imported.points.len(), 576);
    assert!((imported.origin - utm).length() < 1e-2);

    let mut pc_layer = PointCloud3DLayer::new(9);
    pc_layer.set_config(PointCloudConfig {
        shape: PointShape::Circle,
        size: PointSizeMode::Pixels(10.0),
        lod_point_budget: None,
    });
    let _cloud_id = insert_imported_point_cloud(&mut pc_layer, &imported, Some(9));
    assert_eq!(pc_layer.point_count(), 576);

    let mut host = ViewportHost::new(
        &device,
        ViewportConfig {
            color_format: wgpu::TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            clear_color: [0.02, 0.02, 0.04, 1.0],
            upload_budget: UploadBudget::UNLIMITED,
            initial_px: [128, 128],
            ..ViewportConfig::default()
        },
    )
    .expect("host");
    *host.camera_mut() = Camera::perspective_3d(
        utm + Vec3::new(0.0, 0.0, 5.0),
        utm,
        Vec3::Y,
        45.0_f64.to_radians(),
        0.1,
    );
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [&mut pc_layer];
    let img = render_rgba(&device, &queue, &mut host, &mut layers);
    let center = img.pixel(64, 64).expect("LAS center pixel");
    assert!(
        center[1] > 140 && center[1] > center[0] + 50,
        "LAS RGB green points should dominate center pixel, got {center:?}"
    );
    let hits = host
        .pick_rect_blocking(&device, &queue, &(), &mut layers, [60, 60, 8, 8])
        .expect("UTM LAS pick succeeds");
    let hit = hits
        .into_iter()
        .find(|h| h.id.layer == 9 && h.id.object > 0)
        .expect("UTM LAS pick must hit layer 9");
    let world = hit.world_pos.expect("LAS pick world point");
    assert!(
        (world - utm).length() < 0.5,
        "LAS UTM pick drift too large: {world:?} vs {utm:?}"
    );
}

#[test]
fn custom_mesh_sink_and_point_sink_streaming_contracts() {
    struct CountingMeshSink {
        parts: usize,
        tris: usize,
        edges: usize,
    }
    impl MeshSink for CountingMeshSink {
        fn begin_part(&mut self, _name: &str, _origin: Vec3, _material_index: Option<usize>) {
            self.parts += 1;
        }
        fn push_triangle(&mut self, _positions: [Vec3; 3], _normals: [Vec3; 3], _color: [u8; 4]) {
            self.tris += 1;
        }
        fn push_edge(&mut self, _a: Vec3, _b: Vec3, _color: [u8; 4]) {
            self.edges += 1;
        }
    }

    struct CountingPointSink {
        sum: Vec3,
        count: usize,
    }
    impl PointSink for CountingPointSink {
        fn push_point(
            &mut self,
            world_pos: Vec3,
            _color: [u8; 4],
            _scalar: f32,
            _classification: u8,
        ) {
            self.sum += world_pos;
            self.count += 1;
        }
    }

    let mut msink = CountingMeshSink {
        parts: 0,
        tris: 0,
        edges: 0,
    };
    msink.begin_part("BRepSolid", Vec3::ZERO, Some(0));
    msink.push_triangle(
        [Vec3::ZERO, Vec3::X, Vec3::Y],
        [Vec3::Z, Vec3::Z, Vec3::Z],
        [200, 200, 200, 255],
    );
    msink.push_edge(Vec3::ZERO, Vec3::X, [20, 20, 20, 255]);
    msink.end_part();
    assert_eq!(msink.parts, 1);
    assert_eq!(msink.tris, 1);
    assert_eq!(msink.edges, 1);

    let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
    let las = make_utm_las_grid(utm, 8, 8);
    let mut psink = CountingPointSink {
        sum: Vec3::ZERO,
        count: 0,
    };
    let streamed = stream_las_bytes(&las, &mut psink).expect("LAS streams into PointSink");
    assert_eq!(streamed, 64);
    assert_eq!(psink.count, 64);
    let avg = psink.sum * (1.0 / psink.count as f64);
    assert!((avg - utm).length() < 1e-2);
}

#[test]
fn binary_imports_reject_every_truncated_prefix_and_overstated_counts() {
    // Use the same valid fixtures as the rendering tests. Every prefix is shorter
    // than the payload promised by its header, including partial final records.
    let mut stl = make_binary_stl_quad();
    let mut glb = make_glb_textured_quad();
    let mut las = make_utm_las_grid(Vec3::new(661_858.125, 4_491_159.875, 120.0), 3, 2);
    assert!(load_stl_bytes(&stl).is_ok());
    assert!(load_glb_bytes(&glb).is_ok());
    assert_eq!(load_las_bytes(&las).unwrap().points.len(), 6);
    for n in 0..stl.len() {
        assert!(
            load_stl_bytes(&stl[..n]).is_err(),
            "accepted STL prefix {n}"
        );
    }
    for n in 0..glb.len() {
        assert!(
            load_glb_bytes(&glb[..n]).is_err(),
            "accepted GLB prefix {n}"
        );
    }
    for n in 0..las.len() {
        assert!(
            load_las_bytes(&las[..n]).is_err(),
            "accepted LAS prefix {n}"
        );
    }
    stl[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
    glb[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    las[107..111].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(load_stl_bytes(&stl).is_err());
    assert!(load_glb_bytes(&glb).is_err());
    assert!(load_las_bytes(&las).is_err());
}
