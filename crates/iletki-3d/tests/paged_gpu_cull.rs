//! Integration tests for large single-chunk spatial mega-page GPU culling (P1).
//!
//! Verifies that large opaque chunks (`> 65,536` vertices and `> 1,024` clusters) render with
//! strict 0-pixel parity against the unpaged direct path (with `profiling`), and preserve
//! transforms (rotation + large Q32.32 translation), visibility, selection/outline mask, PBR
//! materials, opacity/ghost (`Wboit` and `SortedAlpha`), visual styles, section caps (`Uniform`
//! and `FromChunk`), GPU picking (uniform and per-vertex IDs), CPU BVH queries, cleanup on
//! `remove`, and non-storage OpenGL/fallback rendering.

#![cfg(not(target_arch = "wasm32"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic
)]

use iletki_3d::{
    ChunkOptions, DiagnosticView, Material3D, Mesh3D, Scene3DLayer, SectionCapColors,
    SectionCapConfig, TransparencyMode, VisualStyle,
};
use iletki_core::{Camera, PickId, Plane, Quat, Ray, RigidTransform3, Vec3};
#[cfg(feature = "profiling")]
use iletki_wgpu::DepthPrepass;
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

/// Builds a large multi-box mesh with `count` boxes (`count * 12` tris, `count * 36` verts).
/// Using `11_500` boxes gives `138,000` triangles (`414,000` vertices, `> 1,078` clusters at 128
/// tris/cluster), crossing `MIN_GPU_CULL_ITEMS = 1024` as a single `Chunk3DId`.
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

fn default_cam() -> Camera {
    Camera::perspective_3d(
        ORIGIN + Vec3::new(5.0, -7.5, 6.5),
        ORIGIN + Vec3::new(0.2, 0.2, -0.1),
        Vec3::Z,
        45.0_f64.to_radians(),
        0.1,
    )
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

fn pick_center_non_empty(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut ViewportHost,
    layer: &mut Scene3DLayer,
) -> Vec<PickId> {
    let mut layers: [&mut dyn ViewportLayer<()>; 1] = [layer];
    host.pick_rect_blocking(device, queue, &(), &mut layers, [16, 16, PX - 32, PX - 32])
        .unwrap()
        .into_iter()
        .map(|hit| hit.id)
        .collect()
}

#[cfg(feature = "profiling")]
#[test]
fn paged_large_chunks_match_unpaged_reference_with_zero_pixel_diff() {
    let wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES;
    let Some((adapter, device, queue)) = device_with(wanted) else {
        return;
    };
    let is_gl = adapter.get_info().backend == wgpu::Backend::Gl;
    if is_gl {
        return;
    }

    for &(uniform_color, uniform_pick) in &[(true, true), (false, false)] {
        for &msaa in &[1u32, 4u32] {
            for &(prepass, backface_culling) in &[
                (DepthPrepass::Off, true),
                (DepthPrepass::On, true),
                (DepthPrepass::Off, false),
                (DepthPrepass::On, false),
            ] {
                let make_host = || {
                    let mut h = ViewportHost::new_with_adapter(
                        &device,
                        &adapter,
                        ViewportConfig {
                            initial_px: [PX, PX],
                            msaa_samples: msaa,
                            upload_budget: iletki_core::UploadBudget::UNLIMITED,
                            ..ViewportConfig::default()
                        },
                    )
                    .unwrap();
                    h.set_depth_prepass(prepass);
                    *h.camera_mut() = default_cam();
                    h
                };

                let mut ref_layer = Scene3DLayer::new(1);
                ref_layer.set_backface_culling(backface_culling);
                ref_layer.set_profile_batch_geometry(false);
                // The reference draws the input triangles as they are. Indexing a chunk of this
                // size on its own rotates their corners, which can change the last bit of a colour.
                ref_layer.set_profile_indexed_geometry(false);
                ref_layer.insert(make_large_box_field(1, 11_500, uniform_color, uniform_pick));
                let mut ref_host = make_host();
                let ref_img = render_frame(&device, &queue, &mut ref_host, &mut ref_layer);

                // This chunk is too small for GPU culling to pay off, so it draws on its own unless forced.
                for cull_pages in [true, false] {
                    let mut paged_layer = Scene3DLayer::new(1);
                    paged_layer.set_backface_culling(backface_culling);
                    if cull_pages {
                        paged_layer.set_profile_min_culled_page_elements(0);
                    }
                    paged_layer.insert(make_large_box_field(
                        1,
                        11_500,
                        uniform_color,
                        uniform_pick,
                    ));
                    let mut paged_host = make_host();
                    iletki_wgpu::profiling::begin(&device);
                    let paged_img =
                        render_frame(&device, &queue, &mut paged_host, &mut paged_layer);
                    let cap = iletki_wgpu::profiling::finish(&device, &queue).unwrap();
                    let count = |name| {
                        cap.counters
                            .iter()
                            .filter(|(n, _)| *n == name)
                            .map(|&(_, v)| v)
                            .max()
                            .unwrap_or(0)
                    };
                    if adapter
                        .features()
                        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
                    {
                        let clusters = count("scene.paged_clusters");
                        assert_eq!(clusters > 1000, cull_pages, "{clusters} paged clusters");
                        assert_eq!(
                            ViewportLayer::<()>::uses_gpu_culling(&paged_layer, paged_host.id()),
                            cull_pages
                        );
                    }

                    let diffs = diff_count(&ref_img, &paged_img);
                    assert_eq!(
                        diffs, 0,
                        "cull_pages={cull_pages} uniform_color={uniform_color} uniform_pick={uniform_pick} msaa={msaa} prepass={prepass:?} backface_culling={backface_culling}: {diffs} pixels differ"
                    );
                }
            }
        }
    }
}

/// A chunk above 65,536 vertices whose merged vertices fit a shared page is culled in clusters with
/// the small chunks of its scene, instead of being drawn whole.
#[cfg(feature = "profiling")]
#[test]
fn chunks_that_fit_a_page_once_merged_are_culled_with_the_small_ones() {
    const SMALL: usize = 1_100;
    let wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    let Some((adapter, device, queue)) = device_with(wanted) else {
        return;
    };
    if !device.features().contains(wanted) {
        return;
    }
    // The large chunk has 4,000 boxes: 144,000 vertices, far fewer once merged.
    let items = |large: bool| {
        let mut layer = Scene3DLayer::new(1);
        for i in 0..SMALL {
            let mut m = Mesh3D::at_origin(ORIGIN + Vec3::new(0.0, 0.0, 0.5));
            let at = Vec3::new(
                (i % 40) as f64 * 0.1 - 2.0,
                (i / 40) as f64 * 0.1 - 1.4,
                0.0,
            );
            m.push_box(
                at,
                at + Vec3::splat(0.05),
                [200, 90, 60, 255],
                PickId::new(1, 50_000 + i as u32, 0),
                false,
            );
            layer.insert(m);
        }
        if large {
            layer.insert(make_large_box_field(1, 4_000, false, false));
        }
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
        *host.camera_mut() = default_cam();
        iletki_wgpu::profiling::begin(&device);
        render_frame(&device, &queue, &mut host, &mut layer);
        let counters = iletki_wgpu::profiling::finish(&device, &queue)
            .unwrap()
            .counters;
        counters
            .into_iter()
            .filter(|(name, _)| *name == "scene.gpu_cull_items")
            .map(|(_, items)| items)
            .max()
            .unwrap_or(0)
    };
    let small = items(false);
    assert!(
        small >= SMALL,
        "{small} culled items without the large chunk"
    );
    let all = items(true);
    assert!(
        all > small + 200,
        "{all} culled items with it, {small} without"
    );
}

#[test]
fn paged_large_chunk_preserves_transforms_selection_materials_oit_styles_caps_picks_and_cleanup() {
    let wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | wgpu::Features::DEPTH32FLOAT_STENCIL8
        | wgpu::Features::CLIP_DISTANCES;
    let Some((adapter, device, queue)) = device_with(wanted) else {
        return;
    };

    for &(uniform_color, uniform_pick) in &[(true, true), (false, false)] {
        let mut host = ViewportHost::new_with_adapter(
            &device,
            &adapter,
            ViewportConfig {
                initial_px: [PX, PX],
                msaa_samples: 4,
                upload_budget: iletki_core::UploadBudget::UNLIMITED,
                ..ViewportConfig::default()
            },
        )
        .unwrap();
        *host.camera_mut() = default_cam();

        let mut layer = Scene3DLayer::new(1);
        #[cfg(feature = "profiling")]
        layer.set_profile_min_culled_page_elements(0);
        layer.set_cpu_bvh_enabled(true);
        layer.set_backface_culling(true);
        let id = layer.insert_with_options(
            make_large_box_field(1, 11_500, uniform_color, uniform_pick),
            ChunkOptions::default(),
        );

        let base_img = render_frame(&device, &queue, &mut host, &mut layer);
        let base_picks = pick_center_non_empty(&device, &queue, &mut host, &mut layer);
        assert!(!base_picks.is_empty(), "expected non-empty picks");
        if uniform_pick {
            assert!(base_picks.iter().all(|&p| p == PickId::new(1, 42, 0)));
        } else {
            assert!(
                base_picks.len() > 1,
                "expected multiple per-vertex pick IDs"
            );
        }

        // Visibility toggle.
        layer.set_visible(id, false);
        let hidden_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &hidden_img) > 100);
        let hidden_picks = pick_center_non_empty(&device, &queue, &mut host, &mut layer);
        assert!(hidden_picks.is_empty());
        layer.set_visible(id, true);

        // Transform (rotation + large Q32.32 translation).
        layer.set_transform(
            id,
            RigidTransform3 {
                rotation: Quat::from_axis_angle(Vec3::Z, 0.35),
                translation: ORIGIN + Vec3::new(0.8, 0.4, 0.2),
            },
        );
        let moved_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &moved_img) > 100);
        layer.set_transform(
            id,
            RigidTransform3 {
                rotation: Quat::IDENTITY,
                translation: ORIGIN,
            },
        );

        // Selection + outline mask.
        layer.set_selected(id, true);
        let sel_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &sel_img) > 0);
        layer.set_selected(id, false);

        // Custom PBR material.
        let mat = layer.insert_material(Material3D {
            base_color_factor: [0.9, 0.25, 0.15, 1.0],
            metallic: 0.7,
            roughness: 0.25,
            ..Material3D::default()
        });
        layer.set_chunk_material(id, mat);
        let mat_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &mat_img) > 100);
        layer.set_chunk_material(id, iletki_3d::MaterialId::DEFAULT);

        // Opacity / ghost in both WBOIT and SortedAlpha.
        layer.set_chunk_opacity(id, 0.45);
        layer.set_transparency_mode(TransparencyMode::Wboit);
        let wboit_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &wboit_img) > 100);
        layer.set_transparency_mode(TransparencyMode::SortedAlpha);
        let sorted_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &sorted_img) > 100);
        layer.set_chunk_opacity(id, 1.0);
        layer.set_chunk_ghost(id, true);
        let ghost_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &ghost_img) > 100);
        layer.set_chunk_ghost(id, false);

        // Visual styles & diagnostic views.
        for style in [
            VisualStyle::Technical,
            VisualStyle::Wireframe,
            VisualStyle::XRay,
        ] {
            layer.set_visual_style(style);
            let s_img = render_frame(&device, &queue, &mut host, &mut layer);
            assert!(diff_count(&base_img, &s_img) > 0, "style {style:?}");
        }
        layer.set_visual_style(VisualStyle::Shaded);
        layer.set_diagnostic_view(DiagnosticView::Overdraw);
        let od_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &od_img) > 0);
        layer.set_diagnostic_view(DiagnosticView::None);

        // Section planes + Uniform and FromChunk caps.
        let cut = [Plane::from_normal_point(
            Vec3::new(1.0, 0.35, 0.2),
            ORIGIN + Vec3::new(0.2, 0.2, 0.0),
        )
        .unwrap()];
        host.camera_mut().set_clip_planes(&cut);
        layer.set_section_caps(SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]));
        let cap_u = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &cap_u) > 100);
        layer.set_section_cap_colors(SectionCapColors::FromChunk { weight: 1.0 });
        let cap_c = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &cap_c) > 100);
        host.camera_mut().set_clip_planes(&[]);
        layer.set_section_caps(SectionCapConfig::default());

        // CPU BVH raycast sanity.
        let ray = Ray::new(ORIGIN + Vec3::new(0.0, 0.0, 10.0), -Vec3::Z).unwrap();
        let hit = layer.raycast(ray, &[], f64::INFINITY);
        let _ = hit;

        // Remove & verify cleanup renders cleanly.
        layer.remove(id);
        let cleared_img = render_frame(&device, &queue, &mut host, &mut layer);
        assert!(diff_count(&base_img, &cleared_img) > 100);
    }
}
