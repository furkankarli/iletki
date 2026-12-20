//! Headless GPU tests for `ViewportHost::set_depth_prepass`: with or without a depth prepass, a
//! frame renders the same color, depth samples, selection preview and picks, including exact
//! depth ties, mixed layers, materials, translucency, camera motion and GPU culling. With
//! `profiling`, chunks too large for the full deduplication table also render the same indexed
//! and unindexed, with and without the prepass.

#![cfg(not(target_arch = "wasm32"))]
// Test helpers outside `#[test]` functions may panic on setup failure.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic
)]

use iletki_3d::{
    ChunkOptions, EdgeStyle, Grid3DConfig, HiddenEdgeStyle, InfiniteGrid3DLayer, Material3D,
    Mesh3D, Scene3DLayer, SectionCapConfig, TransparencyMode, VisualStyle,
};
use iletki_core::{Camera, DrawPhase, DrawPhaseMask, PickId, Plane, Vec3, ViewportMode};
use iletki_wgpu::{
    DepthPrepass, DrawOrder, PaintCtx, PassHookCtx, PassHookMask, PassHookStage, PrepareCtx,
    RgbaImage, ViewportConfig, ViewportHost, ViewportLayer, wgpu,
};
mod support;

const ORIGIN: Vec3 = Vec3::new(661_858.0, 4_491_159.0, 120.0);
const PX: u32 = 96;

/// Stencil section caps and hardware clip distances (antialiased sections) where supported.
const BASE: wgpu::Features =
    wgpu::Features::DEPTH32FLOAT_STENCIL8.union(wgpu::Features::CLIP_DISTANCES);

/// A device with the `wanted` features the adapter supports.
fn device_with(wanted: wgpu::Features) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = support::adapter(wgpu::PowerPreference::LowPower)?;
    let (device, queue) = support::device(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("iletki-3d depth prepass test device"),
            required_features: adapter.features() & wanted,
            ..wgpu::DeviceDescriptor::default()
        },
    );
    Some((adapter, device, queue))
}

/// Copies every depth sample of the scene into a readback buffer after the scene resolves.
#[derive(Default)]
struct DepthProbe {
    pipeline: Option<([u32; 3], wgpu::BindGroupLayout, wgpu::ComputePipeline)>,
    readback: Option<(wgpu::Buffer, wgpu::Buffer)>,
}

impl DepthProbe {
    /// The depth bits of every sample, row by row.
    fn read(&self, device: &wgpu::Device) -> Vec<u32> {
        let (_, readback) = self.readback.as_ref().expect("depth probe ran");
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bits = slice
            .get_mapped_range()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        readback.unmap();
        bits
    }
}

impl<W> ViewportLayer<W> for DepthProbe {
    fn id(&self) -> u16 {
        999
    }

    fn phases(&self) -> DrawPhaseMask {
        DrawPhaseMask::NONE
    }

    fn prepare(&mut self, _ctx: &mut PrepareCtx<'_, W>) -> bool {
        false
    }

    fn pass_hooks(&self, _viewport_id: iletki_core::ViewportId) -> PassHookMask {
        PassHookMask::POST_SCENE_RESOLVED
    }

    fn encode_pass_hook(
        &mut self,
        stage: PassHookStage,
        encoder: &mut wgpu::CommandEncoder,
        ctx: &PassHookCtx<'_, W>,
    ) {
        if stage != PassHookStage::PostSceneResolved {
            return;
        }
        let depth = ctx.depth_sample_view.expect("sampleable scene depth");
        let [w, h] = ctx.active_px;
        let samples = ctx.msaa_samples;
        let key = [w, h, samples];
        if self.pipeline.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let multisampled = samples > 1;
            let texture = if multisampled {
                "texture_depth_multisampled_2d"
            } else {
                "texture_depth_2d"
            };
            // `textureLoad`'s last argument is the sample index (multisampled) or mip level 0.
            let source = format!(
                "@group(0) @binding(0) var depth: {texture};
                 @group(0) @binding(1) var<storage, read_write> out: array<u32>;
                 @compute @workgroup_size(8, 8)
                 fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
                     if (id.x >= {w}u || id.y >= {h}u) {{ return; }}
                     for (var s = 0u; s < {samples}u; s++) {{
                         let index = (id.y * {w}u + id.x) * {samples}u + s;
                         let sample = select(0, i32(s), {multisampled});
                         out[index] = bitcast<u32>(textureLoad(depth, vec2<i32>(id.xy), sample));
                     }}
                 }}"
            );
            let module = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("depth probe"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let layout = ctx
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("depth probe"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("depth probe"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let pipeline = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("depth probe"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let size = u64::from(w * h * samples * 4);
            let buffer = |usage, label| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.readback = Some((
                buffer(
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    "depth probe samples",
                ),
                buffer(
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    "depth probe readback",
                ),
            ));
            self.pipeline = Some((key, layout, pipeline));
        }
        let (Some((_, layout, pipeline)), Some((samples_buf, readback))) =
            (&self.pipeline, &self.readback)
        else {
            return;
        };
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("depth probe"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: samples_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(samples_buf, 0, readback, 0, samples_buf.size());
    }

    fn paint(&self, _phase: DrawPhase, _pass: &mut wgpu::RenderPass<'_>, _ctx: &PaintCtx<'_, W>) {}
}

/// Everything a frame shows to the user or the application.
#[derive(Debug, PartialEq)]
struct Frame {
    color: Vec<u8>,
    depth: Vec<u32>,
    preview: Option<Vec<u32>>,
    picks: Vec<Vec<u64>>,
}

#[derive(Clone, Copy)]
struct Setup {
    mode: ViewportMode,
    msaa: u32,
}

const SETUPS: [Setup; 4] = [
    Setup {
        mode: ViewportMode::OnDemand,
        msaa: 4,
    },
    Setup {
        mode: ViewportMode::Continuous,
        msaa: 4,
    },
    Setup {
        mode: ViewportMode::OnDemand,
        msaa: 1,
    },
    Setup {
        mode: ViewportMode::Continuous,
        msaa: 1,
    },
];

fn camera(eye: Vec3, target: Vec3) -> Camera {
    Camera::perspective_3d(
        ORIGIN + eye,
        ORIGIN + target,
        Vec3::Z,
        50.0_f64.to_radians(),
        0.05,
    )
}

/// Poses around the models, so a moving camera crosses every depth relation.
fn poses() -> Vec<Camera> {
    vec![
        camera(Vec3::new(0.0, -0.01, 12.0), Vec3::ZERO),
        camera(Vec3::new(7.0, -6.0, 5.0), Vec3::new(0.0, 0.0, -0.5)),
        camera(Vec3::new(-6.5, 3.0, 2.0), Vec3::new(0.3, 0.0, 0.0)),
        camera(Vec3::new(0.5, 8.0, -3.0), Vec3::new(0.0, 0.0, -1.0)),
    ]
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layers: &mut [&mut dyn ViewportLayer<()>],
) {
    for _ in 0..3 {
        let mut enc = device.create_command_encoder(&Default::default());
        host.render_to_texture(device, queue, &mut enc, &(), layers);
        queue.submit([enc.finish()]);
    }
}

/// Renders every pose with `prepass` and returns the frames and whether the prepass ran.
fn capture(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    setup: Setup,
    prepass: DepthPrepass,
    clip: &[Plane],
    layers: &mut [&mut dyn ViewportLayer<()>],
) -> (Vec<Frame>, bool, bool) {
    let mut host = ViewportHost::new_with_adapter(
        device,
        adapter,
        ViewportConfig {
            initial_px: [PX, PX],
            msaa_samples: setup.msaa,
            mode: setup.mode,
            upload_budget: iletki_core::UploadBudget::UNLIMITED,
            ..ViewportConfig::default()
        },
    )
    .unwrap();
    host.set_depth_prepass(prepass);
    let mut frames = Vec::new();
    let mut active = true;
    let mut gpu_cull = true;
    for pose in poses() {
        *host.camera_mut() = pose;
        host.camera_mut().set_clip_planes(clip);
        render(device, queue, &mut host, layers);
        active &= host.depth_prepass_active();
        gpu_cull &= layers.iter().any(|l| l.uses_gpu_culling(host.id()));
        let color: RgbaImage = host.readback_rgba_blocking(device, queue).unwrap();

        // Styles without a selection preview (Technical) yield `None` on both sides.
        let preview = host.supports_color_frame_selection(device).then(|| {
            host.set_color_frame_selection_rect(Some([PX / 4, PX / 4, PX / 2, PX / 2]));
            let mut enc = device.create_command_encoder(&Default::default());
            host.render_to_texture(device, queue, &mut enc, &(), layers);
            queue.submit([enc.finish()]);
            active &= host.depth_prepass_active();
            let slots = host
                .take_color_frame_selection_preview(device)
                .map(|mut pending| {
                    support::wait(std::future::poll_fn(|_| pending.try_read())).unwrap()
                });
            host.set_color_frame_selection_rect(None);
            slots
        });
        let preview = preview.flatten();

        let picks = [
            [PX / 2, PX / 2, 1, 1],
            [PX / 3, PX / 2, 9, 5],
            [0, 0, PX, PX],
        ]
        .into_iter()
        .map(|rect| {
            let mut ids: Vec<u64> = host
                .pick_rect_blocking(device, queue, &(), layers, rect)
                .unwrap()
                .iter()
                .map(|hit| hit.id.to_u64())
                .collect();
            ids.sort_unstable();
            ids
        })
        .collect();

        let mut probe = DepthProbe::default();
        let mut probed: Vec<&mut dyn ViewportLayer<()>> = Vec::new();
        for layer in layers.iter_mut() {
            probed.push(&mut **layer);
        }
        probed.push(&mut probe);
        host.mark_dirty(iletki_core::DirtyFlags::STATIC_SCENE);
        render(device, queue, &mut host, &mut probed);
        active &= host.depth_prepass_active();
        let depth = probe.read(device);

        frames.push(Frame {
            color: color.pixels,
            depth,
            preview,
            picks,
        });
    }
    (frames, active, gpu_cull)
}

/// Asserts that `On` and `Auto` render exactly what `Off` renders, and whether `On` used the
/// prepass on every frame.
fn assert_exact(
    case: &str,
    features: wgpu::Features,
    expect_prepass: bool,
    expect_gpu_cull: bool,
    clip: &[Plane],
    make: &dyn Fn() -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(features) else {
        return;
    };
    for setup in SETUPS {
        let run = |prepass| {
            let mut owned = make();
            let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                owned.iter_mut().map(|l| &mut **l as _).collect();
            capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers)
        };
        let (off, off_active, off_cull) = run(DepthPrepass::Off);
        let (auto, auto_active, _) = run(DepthPrepass::Auto);
        let (on, on_active, on_cull) = run(DepthPrepass::On);
        let label = format!("{case} {:?} msaa={}", setup.mode, setup.msaa);
        assert_eq!(
            (off_cull, on_cull),
            (expect_gpu_cull, expect_gpu_cull),
            "{label}: GPU culling"
        );
        assert!(
            !off_active && !auto_active,
            "{label}: Off and Auto draw a single pass"
        );
        assert_eq!(on_active, expect_prepass, "{label}: prepass active");
        assert!(
            off.iter().any(|f| f
                .color
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[..] != off[0].color[..4])),
            "{label}: the scene is visible"
        );
        for (pose, ((off, auto), on)) in off.iter().zip(&auto).zip(&on).enumerate() {
            for (name, other) in [("Auto", auto), ("On", on)] {
                let color_px = off
                    .color
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(other.color.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    color_px, 0,
                    "{label} pose {pose}: {name} color pixels differ"
                );
                let depth_samples = off
                    .depth
                    .iter()
                    .zip(&other.depth)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    depth_samples, 0,
                    "{label} pose {pose}: {name} depth samples differ"
                );
                assert_eq!(
                    off.preview, other.preview,
                    "{label} pose {pose}: {name} preview"
                );
                assert_eq!(off.picks, other.picks, "{label} pose {pose}: {name} picks");
            }
        }
    }
}

fn quad(m: &mut Mesh3D, z: f64, half: f64, color: [u8; 4], pick: PickId) {
    let v = |x: f64, y: f64| Vec3::new(x, y, z);
    m.push_triangle(v(-half, -half), v(half, -half), v(half, half), color, pick);
    m.push_triangle(v(-half, -half), v(half, half), v(-half, half), color, pick);
}

/// Boxes, coplanar quads and coincident boxes in several chunks: many exact depth ties.
fn tie_layer(id: u16, shift: f64, edges: bool) -> Scene3DLayer {
    let mut layer = Scene3DLayer::new(id);
    let colors = [
        [220, 60, 40, 255],
        [40, 180, 90, 255],
        [50, 90, 230, 255],
        [230, 200, 40, 255],
    ];
    for (i, color) in colors.into_iter().enumerate() {
        let i = i as u32;
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(shift, 0.0, 0.0));
        // The same box in every chunk: every face ties with the other chunks' faces.
        m.push_box(
            Vec3::new(-1.2, -1.2, -1.5),
            Vec3::new(1.2, 1.2, 0.0),
            color,
            PickId::new(id, 10 + i, 0),
            edges,
        );
        m.set_closed_solid(i.is_multiple_of(2));
        // Coplanar quads on top of the box and at the floor, overlapping each other.
        quad(
            &mut m,
            0.0,
            1.6 - f64::from(i) * 0.3,
            color,
            PickId::new(id, 20 + i, 0),
        );
        quad(&mut m, -2.0, 3.0, color, PickId::new(id, 30 + i, 0));
        layer.insert(m);
    }
    let mut far = Mesh3D::at_origin(ORIGIN + Vec3::new(shift, 0.5, 0.0));
    far.push_box(
        Vec3::new(-0.6, -0.6, -3.0),
        Vec3::new(0.6, 0.6, 1.2),
        [140, 60, 200, 255],
        PickId::new(id, 40, 0),
        edges,
    );
    layer.insert(far);
    layer
}

#[test]
fn exact_depth_ties_render_the_same_with_and_without_prepass() {
    assert_exact("ties", BASE, true, false, &[], &|| {
        vec![Box::new(tie_layer(1, 0.0, true))]
    });
}

#[test]
fn mixed_layers_render_the_same_with_and_without_prepass() {
    // Two meshes layers that tie with each other, a grid and backface culling.
    assert_exact("mixed", BASE, true, false, &[], &|| {
        let mut culled = tie_layer(2, 0.3, false);
        culled.set_backface_culling(true);
        vec![
            Box::new(tie_layer(1, 0.0, true)),
            Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            Box::new(culled),
        ]
    });
    // An `Under` layer has no prepass yet: the whole frame draws a single pass.
    assert_exact("mixed under", BASE, false, false, &[], &|| {
        let mut under = tie_layer(2, 0.3, false);
        under.set_draw_order(DrawOrder::Under);
        vec![Box::new(tie_layer(1, 0.0, true)), Box::new(under)]
    });
}

#[test]
fn materials_and_translucency_render_the_same_with_and_without_prepass() {
    let translucent = |mode| {
        let mut layer = tie_layer(1, 0.0, true);
        let mut glass = Mesh3D::at_origin(ORIGIN);
        glass.push_box(
            Vec3::new(-2.0, -0.4, -1.0),
            Vec3::new(2.0, 0.4, 0.8),
            [90, 200, 230, 120],
            PickId::new(1, 50, 0),
            true,
        );
        layer.insert(glass);
        layer.set_transparency_mode(mode);
        layer
    };
    // Translucent chunks draw after opaque depth in both modes.
    assert_exact("sorted alpha", BASE, true, false, &[], &|| {
        vec![Box::new(translucent(TransparencyMode::SortedAlpha))]
    });
    assert_exact("oit", BASE, true, false, &[], &|| {
        vec![Box::new(translucent(TransparencyMode::Wboit))]
    });
    // Custom materials have no prepass yet.
    assert_exact("materials", BASE, false, false, &[], &|| {
        let mut layer = tie_layer(1, 0.0, true);
        let mut m = Mesh3D::at_origin(ORIGIN);
        m.push_box(
            Vec3::new(-0.5, -2.0, -1.0),
            Vec3::new(0.5, 2.0, 0.5),
            [255, 255, 255, 255],
            PickId::new(1, 60, 0),
            true,
        );
        let chunk = layer.insert(m);
        let material = layer.insert_material(Material3D {
            base_color_factor: [0.9, 0.4, 0.1, 1.0],
            roughness: 0.3,
            metallic: 0.8,
            ..Material3D::default()
        });
        layer.set_chunk_material(chunk, material);
        vec![Box::new(layer)]
    });
}

#[test]
fn edge_styles_render_the_same_with_and_without_prepass() {
    assert_exact("wide hidden edges", BASE, true, false, &[], &|| {
        let mut layer = tie_layer(1, 0.0, true);
        layer.set_edge_style(
            EdgeStyle::new(2.5).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
        );
        vec![Box::new(layer)]
    });
}

/// The tie scene plus a chunk sections never cut, under one layer of clip planes.
fn section_layer() -> Scene3DLayer {
    let mut layer = tie_layer(1, 0.0, true);
    let mut exempt = Mesh3D::at_origin(ORIGIN + Vec3::new(0.4, -0.3, 0.0));
    exempt.push_box(
        Vec3::new(-0.5, -0.5, -1.0),
        Vec3::new(0.5, 0.5, 0.9),
        [30, 200, 210, 255],
        PickId::new(1, 50, 0),
        true,
    );
    layer.insert_with_options(exempt, ChunkOptions::new().clipped(false));
    layer
}

#[test]
fn section_planes_render_the_same_with_and_without_prepass() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let oblique = plane(Vec3::new(1.0, 0.2, 0.0), Vec3::new(0.3, 0.0, 0.0));
    // Two opposing planes cut a slab; the third one cuts across it.
    let slab = [
        plane(Vec3::new(0.0, 1.0, 0.1), Vec3::new(0.0, -0.7, 0.0)),
        plane(Vec3::new(0.0, -1.0, -0.1), Vec3::new(0.0, 0.6, 0.0)),
        plane(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.0, 0.0, -0.4)),
    ];
    // Hardware clip distances where supported; without them, antialiased sections discard per
    // sample, and single-sampled targets discard per pixel.
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        for (case, planes) in [
            ("one plane", std::slice::from_ref(&oblique)),
            ("slab", &slab[..2]),
            ("three planes", &slab[..]),
        ] {
            assert_exact(
                &format!("sections, {path}, {case}"),
                features,
                true,
                false,
                planes,
                &|| vec![Box::new(section_layer())],
            );
        }
    }
    // Mixed: sections across two layers with backface culling, edges and the grid on top.
    assert_exact(
        "sections, mixed layers",
        BASE,
        true,
        false,
        &slab[..2],
        &|| {
            let mut back = tie_layer(2, 0.6, false);
            back.set_backface_culling(true);
            vec![
                Box::new(section_layer()),
                Box::new(back),
                Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            ]
        },
    );
}

#[test]
fn gpu_culled_scenes_render_the_same_with_and_without_prepass() {
    let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    // GPU culling needs indirect draw counts; other devices check the CPU-culled fallback.
    let gpu_cull = support::adapter(wgpu::PowerPreference::LowPower)
        .is_some_and(|adapter| adapter.features().contains(features));
    // GPU culling also skips objects the planes cut away entirely.
    let section = [Plane::from_normal_point(Vec3::new(0.7, 1.0, 0.0), ORIGIN).unwrap()];
    for (case, planes) in [("gpu cull", &[][..]), ("gpu cull, sections", &section[..])] {
        assert_exact(case, features | BASE, true, gpu_cull, planes, &packed_boxes);
    }
}

#[test]
fn section_caps_render_the_same_with_and_without_prepass() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let slab = [
        plane(Vec3::new(0.0, 1.0, 0.1), Vec3::new(0.0, -0.7, 0.0)),
        plane(Vec3::new(0.0, -1.0, -0.1), Vec3::new(0.0, 0.6, 0.0)),
        plane(Vec3::new(-0.3, 0.0, 1.0), Vec3::new(0.0, 0.0, -0.4)),
    ];
    let patterns = [
        ("solid", SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0])),
        (
            "hatch",
            SectionCapConfig::hatch([0.8, 0.3, 0.2, 1.0], [0.1, 0.1, 0.1, 1.0], 0.15),
        ),
        (
            "cross hatch",
            SectionCapConfig::cross_hatch([0.2, 0.5, 0.8, 1.0], [0.9, 0.9, 0.9, 1.0], 0.1),
        ),
    ];
    let capped = |caps: SectionCapConfig| {
        let mut layer = section_layer();
        layer.set_section_caps(caps);
        layer
    };
    for (_, caps) in patterns {
        assert_caps_draw(&slab[..1], caps, &|caps| vec![Box::new(capped(caps))]);
    }
    // Caps draw after the opaque passes, with clip distances or per-sample discard on the faces.
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        for (case, planes) in [("one plane", &slab[..1]), ("three planes", &slab[..])] {
            for (pattern, caps) in patterns {
                assert_exact(
                    &format!("caps, {path}, {case}, {pattern}"),
                    features,
                    true,
                    false,
                    planes,
                    &|| vec![Box::new(capped(caps))],
                );
            }
        }
    }
    // Mixed: capped and uncapped layers, wide edges, a translucent chunk and the grid, which
    // depth-test against the cap depth.
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    for mode in [TransparencyMode::SortedAlpha, TransparencyMode::Wboit] {
        let mixed = |caps| -> Vec<Box<dyn ViewportLayer<()>>> {
            let mut layer = capped(caps);
            layer.set_edge_style(
                EdgeStyle::new(2.5).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
            );
            let mut glass = Mesh3D::at_origin(ORIGIN);
            glass.push_box(
                Vec3::new(-2.0, -0.4, -1.0),
                Vec3::new(2.0, 0.4, 0.8),
                [90, 200, 230, 120],
                PickId::new(1, 60, 0),
                true,
            );
            layer.insert(glass);
            layer.set_transparency_mode(mode);
            let mut back = tie_layer(2, 0.6, false);
            back.set_backface_culling(true);
            vec![
                Box::new(layer),
                Box::new(back),
                Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
            ]
        };
        assert_caps_draw(&slab[..2], solid, &mixed);
        assert_exact(
            &format!("caps, mixed, {mode:?}"),
            BASE,
            true,
            false,
            &slab[..2],
            &|| mixed(solid),
        );
    }
    // Caps on a GPU-culled scene.
    let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let gpu_cull = support::adapter(wgpu::PowerPreference::LowPower)
        .is_some_and(|adapter| adapter.features().contains(features));
    let cut = [plane(Vec3::new(0.7, 1.0, 0.0), Vec3::new(0.0, 0.0, 0.0))];
    let culled = |caps| {
        let mut layers = packed_boxes();
        let mut capped = Scene3DLayer::new(2);
        capped.set_section_caps(caps);
        let mut m = Mesh3D::at_origin(ORIGIN);
        m.push_box(
            Vec3::new(-1.0, -1.0, -1.2),
            Vec3::new(1.0, 1.0, 0.3),
            [200, 120, 60, 255],
            PickId::new(2, 10, 0),
            true,
        );
        m.set_closed_solid(true);
        capped.insert(m);
        layers.push(Box::new(capped));
        layers
    };
    assert_caps_draw(&cut, solid, &culled);
    assert_exact(
        "caps, gpu cull",
        features | BASE,
        true,
        gpu_cull,
        &cut,
        &|| culled(solid),
    );
}

/// Asserts that enabled `caps` change the image: a cap config that is not enabled would
/// otherwise compare two uncapped frames.
fn assert_caps_draw(
    clip: &[Plane],
    caps: SectionCapConfig,
    make: &dyn Fn(SectionCapConfig) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    let run = |config| {
        let mut owned = make(config);
        let mut layers: Vec<&mut dyn ViewportLayer<()>> =
            owned.iter_mut().map(|l| &mut **l as _).collect();
        capture(
            &adapter,
            &device,
            &queue,
            SETUPS[0],
            DepthPrepass::Off,
            clip,
            &mut layers,
        )
        .0
    };
    let (capped, plain) = (run(caps), run(SectionCapConfig::default()));
    assert!(caps.enabled && !SectionCapConfig::default().enabled);
    assert!(
        capped.iter().zip(&plain).any(|(a, b)| a.color != b.color),
        "section caps change the image"
    );
}

/// More packed boxes than the GPU culling threshold, many hidden behind a wall.
fn packed_boxes() -> Vec<Box<dyn ViewportLayer<()>>> {
    let mut layer = Scene3DLayer::new(1);
    for i in 0..1_200u32 {
        let mut m = Mesh3D::at_origin(
            ORIGIN
                + Vec3::new(
                    f64::from(i % 30) * 0.2 - 3.0,
                    f64::from(i / 30) * 0.2 - 4.0,
                    f64::from(i % 7) * -0.3,
                ),
        );
        m.push_box(
            Vec3::new(-0.08, -0.08, -0.2),
            Vec3::new(0.08, 0.08, 0.2),
            [(i * 37 % 256) as u8, (i * 91 % 256) as u8, 160, 255],
            PickId::new(1, i + 10, 0),
            i.is_multiple_of(3),
        );
        m.set_closed_solid(true);
        layer.insert(m);
    }
    let mut wall = Mesh3D::at_origin(ORIGIN);
    quad(
        &mut wall,
        0.5,
        1.5,
        [230, 230, 230, 255],
        PickId::new(1, 5, 0),
    );
    layer.insert(wall);
    vec![Box::new(layer)]
}

/// 14,600 boxes with edges in one chunk: 525,600 face vertices, past the bound above which
/// chunks are indexed by the local exact indexer.
#[cfg(feature = "profiling")]
fn large_box_chunk(layer_id: u16, alpha: u8) -> Mesh3D {
    let mut m = Mesh3D::at_origin(ORIGIN);
    for i in 0..14_600u32 {
        let (x, y) = (f64::from(i % 121), f64::from(i / 121));
        let min = Vec3::new(x * 0.06 - 3.6, y * 0.06 - 3.6, f64::from(i % 5) * -0.05);
        m.push_box_with_edges(
            min,
            min + Vec3::new(0.045, 0.045, 0.3),
            [(i * 37 % 256) as u8, (i * 91 % 256) as u8, 160, alpha],
            [20, 24, 30, 255],
            PickId::new(layer_id, i + 100, 0),
            i.is_multiple_of(3),
        );
    }
    m
}

/// A smooth `n` x `n` quad height field spanning `half` around `center`, whose rows share
/// vertices further apart than adjacent triangles.
#[cfg(feature = "profiling")]
fn height_field(layer_id: u16, n: u32, center: Vec3, half: f64) -> Mesh3D {
    let at = |i: u32, j: u32| {
        let (x, y) = (
            (f64::from(i) / f64::from(n) * 2.0 - 1.0) * half + center.x,
            (f64::from(j) / f64::from(n) * 2.0 - 1.0) * half + center.y,
        );
        let z = 0.3 * (x * 2.0).sin() * (y * 1.5).cos() + center.z;
        let (dx, dy) = (
            0.6 * (x * 2.0).cos() * (y * 1.5).cos(),
            -0.45 * (x * 2.0).sin() * (y * 1.5).sin(),
        );
        let len = (dx * dx + dy * dy + 1.0).sqrt();
        let normal = [(-dx / len) as f32, (-dy / len) as f32, (1.0 / len) as f32];
        iletki_3d::Vertex3D::new(
            [x as f32, y as f32, z as f32],
            normal,
            [180, (j * 7 % 200) as u8 + 40, 90, 255],
        )
    };
    let mut m = Mesh3D::at_origin(ORIGIN);
    for j in 0..n {
        let pick = PickId::new(layer_id, 20_000 + j, 0).to_rg32u();
        for i in 0..n {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            m.vertices.extend_from_slice(&[a, b, c, a, c, d]);
        }
        m.pick_ids.resize(m.vertices.len(), pick);
    }
    let reach = Vec3::new(half, half, 0.4);
    m.local_bounds = iletki_core::Bounds3::from_corners(center - reach, center + reach);
    m
}

/// A 300 x 300 quad height field in one chunk: 540,000 vertices.
#[cfg(feature = "profiling")]
fn large_height_field(layer_id: u16) -> Mesh3D {
    height_field(layer_id, 300, Vec3::new(0.0, 0.0, -0.8), 3.0)
}

/// Asserts that scenes made by `make(indexed)` render with large chunks indexed exactly what
/// they render unindexed, without and with the depth prepass, and that indexing ran.
#[cfg(feature = "profiling")]
fn assert_indexing_exact(
    case: &str,
    features: wgpu::Features,
    clip: &[Plane],
    make: &dyn Fn(bool) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(features) else {
        return;
    };
    for indexed in [false, true] {
        let mut owned = make(indexed);
        let mut layers: Vec<&mut dyn ViewportLayer<()>> =
            owned.iter_mut().map(|l| &mut **l as _).collect();
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [PX, PX],
                upload_budget: iletki_core::UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = poses()[0].clone();
        iletki_wgpu::profiling::begin(&device);
        render(&device, &queue, &mut host, &mut layers);
        let counters = iletki_wgpu::profiling::finish(&device, &queue)
            .unwrap()
            .counters;
        let count = |name| {
            counters
                .iter()
                .filter(|(n, _)| *n == name)
                .map(|&(_, v)| v)
                .max()
                .unwrap_or(0)
        };
        let (input, stored) = (
            count("scene.uploaded_input_vertices"),
            count("scene.uploaded_stored_vertices"),
        );
        assert!(input > 524_288, "{case}: a large chunk uploads");
        assert_eq!(
            count("scene.uploaded_smooth_indexed_chunks") > 0,
            indexed,
            "{case}: indexed={indexed} smooth indexed chunks"
        );
        assert_eq!(
            stored < input,
            indexed,
            "{case}: indexed={indexed} stores fewer vertices"
        );
    }
    for setup in SETUPS {
        let run = |indexed, prepass| {
            let mut owned = make(indexed);
            let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                owned.iter_mut().map(|l| &mut **l as _).collect();
            capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers)
        };
        let label = format!("{case} {:?} msaa={}", setup.mode, setup.msaa);
        let (reference, _, ref_cull) = run(false, DepthPrepass::Off);
        for prepass in [DepthPrepass::Off, DepthPrepass::On] {
            let (frames, _, cull) = run(true, prepass);
            assert_eq!(cull, ref_cull, "{label} {prepass:?}: GPU culling");
            for (pose, (a, b)) in reference.iter().zip(&frames).enumerate() {
                let color_px = a
                    .color
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.color.as_chunks::<4>().0)
                    .filter(|(x, y)| x != y)
                    .count();
                assert_eq!(
                    color_px, 0,
                    "{label} {prepass:?} pose {pose}: color pixels differ"
                );
                let depth = a.depth.iter().zip(&b.depth).filter(|(x, y)| x != y).count();
                assert_eq!(
                    depth, 0,
                    "{label} {prepass:?} pose {pose}: depth samples differ"
                );
                assert_eq!(
                    a.preview, b.preview,
                    "{label} {prepass:?} pose {pose}: preview"
                );
                assert_eq!(a.picks, b.picks, "{label} {prepass:?} pose {pose}: picks");
            }
        }
    }
}

/// Large translucent and opaque chunks with hidden edges and backface culling, small indexed
/// chunks, the grid and a GPU-culled layer. The first layer's four pending chunks upload as one
/// batch, on worker threads with `threaded`.
#[cfg(feature = "profiling")]
fn mixed_large(indexed: bool, mode: TransparencyMode) -> Vec<Box<dyn ViewportLayer<()>>> {
    let mut layer = Scene3DLayer::new(2);
    layer.set_profile_indexed_geometry(indexed);
    layer.set_transparency_mode(mode);
    layer.set_edge_style(
        EdgeStyle::new(2.0).hidden(Some(HiddenEdgeStyle::new([200, 200, 220, 140]))),
    );
    layer.insert(large_box_chunk(2, 150));
    layer.insert(large_height_field(2));
    // Small smooth patches keep exact-record indexing, which leaves vertex order alone.
    for k in 0..2u32 {
        let center = Vec3::new(f64::from(k) * 1.2 - 0.6, 1.6, 0.7);
        layer.insert(height_field(2, 12, center, 0.4));
    }
    // Small boxes take flat provoking-vertex indexing in both runs: the switch above would also
    // turn it off, and its rotated vertex order may move depth by an ULP on software rasterizers.
    let mut boxes = Scene3DLayer::new(4);
    for k in 0..4u32 {
        let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(f64::from(k) - 1.5, 1.0, 0.6));
        m.push_box(
            Vec3::new(-0.3, -0.3, -0.3),
            Vec3::new(0.3, 0.3, 0.3),
            [230, 90, 60, 255],
            PickId::new(4, 40_000 + k, 0),
            true,
        );
        boxes.insert(m);
    }
    let mut back = Scene3DLayer::new(3);
    back.set_profile_indexed_geometry(indexed);
    back.set_backface_culling(true);
    back.insert(large_box_chunk(3, 255));
    let mut layers: Vec<Box<dyn ViewportLayer<()>>> = vec![
        Box::new(layer),
        Box::new(boxes),
        Box::new(back),
        Box::new(InfiniteGrid3DLayer::new(7, Grid3DConfig::default())),
    ];
    layers.extend(packed_boxes());
    layers
}

#[cfg(feature = "profiling")]
#[test]
fn large_chunks_render_the_same_indexed_and_unindexed() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    // Two pending chunks upload one by one, compacted in place.
    let pair = |indexed: bool, caps: SectionCapConfig, bvh: bool| {
        let mut layer = Scene3DLayer::new(1);
        layer.set_profile_indexed_geometry(indexed);
        // A CPU BVH shares each mesh, so indexing copies instead of compacting.
        layer.set_cpu_bvh_enabled(bvh);
        layer.set_section_caps(caps);
        let mut boxes = large_box_chunk(1, 255);
        boxes.set_closed_solid(true);
        layer.insert(boxes);
        layer.insert(large_height_field(1));
        vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
    };
    assert_indexing_exact("large chunks", BASE, &[], &|i| {
        pair(i, SectionCapConfig::default(), false)
    });
    assert_indexing_exact("large chunks, cpu bvh", BASE, &[], &|i| {
        pair(i, SectionCapConfig::default(), true)
    });
    for (path, features) in [
        ("clip distances", BASE),
        ("sample discard", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ] {
        assert_indexing_exact(
            &format!("large chunks, section, {path}"),
            features,
            &cut,
            &|i| pair(i, SectionCapConfig::default(), false),
        );
    }
    assert_indexing_exact("large chunks, caps", BASE, &cut, &|i| pair(i, solid, false));

    // Batched uploads in mixed scenes.
    for mode in [TransparencyMode::SortedAlpha, TransparencyMode::Wboit] {
        let mixed = |indexed: bool| mixed_large(indexed, mode);
        let features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | BASE;
        assert_indexing_exact(
            &format!("large chunks, mixed, {mode:?}"),
            features,
            &[],
            &mixed,
        );
        assert_indexing_exact(
            &format!("large chunks, mixed, {mode:?}, section"),
            features,
            &cut,
            &mixed,
        );
    }
}

/// A direct chunk of `boxes` boxes (576k vertices for 16k boxes, indexed; fewer stay unindexed)
/// with one `pick` id per row of `row` boxes (`row == 0`: one id for the chunk) and one colour.
/// With `twin`, a zero-area triangle on an existing corner carries another colour, and another
/// pick id with `twin_pick`: it never rasterizes, but the chunk then keeps those streams.
fn direct_grid(
    boxes: u32,
    pick: PickId,
    row: u32,
    color: [u8; 4],
    (twin, twin_pick): (bool, bool),
    clipped: bool,
) -> (Mesh3D, ChunkOptions) {
    let mut m = Mesh3D::at_origin(ORIGIN);
    for i in 0..boxes {
        let (x, y) = (f64::from(i % 128), f64::from(i / 128));
        let min = Vec3::new(x * 0.05 - 3.2, y * 0.05 - 3.2, f64::from(i % 7) * -0.04);
        let start = m.vertices.len();
        m.push_box(min, min + Vec3::new(0.04, 0.04, 0.25), color, pick, true);
        // `push_box` gives every face its own sub id; keep one id per box or chunk instead.
        let id = i.checked_div(row).map_or(pick, |r| {
            PickId::new(pick.layer, pick.object, u16::try_from(r).unwrap())
        });
        m.pick_ids[start..].fill(id.to_rg32u());
    }
    if twin {
        let p = Vec3::new(-3.2, -3.2, 0.0);
        m.push_triangle(
            p,
            p,
            p,
            [1, 2, 3, 255],
            if twin_pick {
                PickId::new(pick.layer, 999_999, 99)
            } else {
                pick
            },
        );
    }
    (m, ChunkOptions::new().clipped(clipped))
}

/// Asserts that the scenes `make(false)` and `make(true)` render the same color, depth samples,
/// selection preview and picks in every setup, without and with the depth prepass.
fn assert_same_frames(
    case: &str,
    clip: &[Plane],
    make: &dyn Fn(bool) -> Vec<Box<dyn ViewportLayer<()>>>,
) {
    let Some((adapter, device, queue)) = device_with(BASE) else {
        return;
    };
    for setup in SETUPS {
        for prepass in [DepthPrepass::Off, DepthPrepass::On] {
            let run = |twin| {
                let mut owned = make(twin);
                let mut layers: Vec<&mut dyn ViewportLayer<()>> =
                    owned.iter_mut().map(|l| &mut **l as _).collect();
                capture(&adapter, &device, &queue, setup, prepass, clip, &mut layers).0
            };
            let (single, streams) = (run(false), run(true));
            let label = format!("{case} {:?} msaa={} {prepass:?}", setup.mode, setup.msaa);
            assert!(
                single.iter().any(|f| f.picks.iter().any(|p| !p.is_empty())),
                "{label}: the chunks are picked"
            );
            for (pose, (a, b)) in single.iter().zip(&streams).enumerate() {
                assert!(
                    a.color == b.color,
                    "{label} pose {pose}: color pixels differ"
                );
                assert!(
                    a.depth == b.depth,
                    "{label} pose {pose}: depth samples differ"
                );
                assert_eq!(a.preview, b.preview, "{label} pose {pose}: preview");
                assert_eq!(a.picks, b.picks, "{label} pose {pose}: picks");
            }
        }
    }
}

#[test]
fn direct_chunks_with_one_pick_id_pick_like_their_streams() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    // One id with a sub id (indexed and unindexed), one id per row, and a chunk sections never
    // cut; the twin of each keeps its pick stream.
    let make = |twin: bool| {
        let twin = (twin, true);
        let mut layer = Scene3DLayer::new(1);
        let chunks = [
            direct_grid(
                16_384,
                PickId::new(1, 900, 7),
                0,
                [200, 120, 60, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 901, 0),
                0,
                [60, 160, 220, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 902, 0),
                128,
                [90, 200, 90, 255],
                twin,
                true,
            ),
            direct_grid(
                8_192,
                PickId::new(1, 903, 3),
                0,
                [220, 220, 90, 255],
                twin,
                false,
            ),
        ];
        for (k, (mut mesh, options)) in chunks.into_iter().enumerate() {
            mesh.origin = ORIGIN + Vec3::new(0.0, 0.0, -0.3 * k as f64);
            layer.insert_with_options(mesh, options);
        }
        vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
    };
    assert_same_frames("one pick id", &[], &make);
    assert_same_frames("one pick id, section", &cut, &make);
}

/// Scene variants that draw single-colour chunks with the uniform-colour pipelines, and ones
/// that draw them with the rebuilt per-vertex stream (materials, translucency, styles, section
/// caps, a selected chunk).
#[test]
fn direct_chunks_with_one_colour_render_like_their_streams() {
    let plane = |n: Vec3, p: Vec3| Plane::from_normal_point(n, ORIGIN + p).unwrap();
    let cut = [plane(Vec3::new(1.0, 0.35, 0.2), Vec3::new(0.2, 0.0, 0.0))];
    let solid = SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]);
    for variant in [
        "plain",
        "section",
        "caps",
        "material",
        "translucent",
        "technical",
        "selected",
    ] {
        let make = |twin: bool| {
            let twin = (twin, false);
            let mut layer = Scene3DLayer::new(1);
            layer.set_backface_culling(true);
            let chunks = [
                direct_grid(
                    16_384,
                    PickId::new(1, 900, 7),
                    0,
                    [200, 120, 60, 255],
                    twin,
                    true,
                ),
                direct_grid(
                    8_192,
                    PickId::new(1, 901, 0),
                    128,
                    [60, 160, 220, 255],
                    twin,
                    true,
                ),
                direct_grid(
                    8_192,
                    PickId::new(1, 903, 3),
                    0,
                    [220, 220, 90, 255],
                    twin,
                    false,
                ),
            ];
            let mut ids = Vec::new();
            for (k, (mut mesh, options)) in chunks.into_iter().enumerate() {
                mesh.origin = ORIGIN + Vec3::new(0.0, 0.0, -0.3 * k as f64);
                ids.push(layer.insert_with_options(mesh, options));
            }
            match variant {
                "caps" => layer.set_section_caps(solid),
                "material" => {
                    let m = layer.insert_material(Material3D {
                        metallic: 0.7,
                        roughness: 0.25,
                        ..Material3D::DEFAULT
                    });
                    layer.set_chunk_material(ids[0], m);
                }
                "translucent" => layer.set_chunk_opacity(ids[1], 0.4),
                "technical" => layer.set_visual_style(VisualStyle::Technical),
                "selected" => layer.set_selected(ids[0], true),
                _ => {}
            }
            vec![Box::new(layer) as Box<dyn ViewportLayer<()>>]
        };
        let clip: &[Plane] = if matches!(variant, "section" | "caps") {
            &cut
        } else {
            &[]
        };
        assert_same_frames(&format!("one colour, {variant}"), clip, &make);
    }
}
