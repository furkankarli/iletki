//! Limit-pushing headless benchmark for `iletki` at 1920x1080 with 4x MSAA.
//!
//! Suites: `scale3d`, `ultra3d`, `instancing`, `cad2d`, `lidar`, `pbr` (GPU), `cpu_io`,
//! `bvh17k`, `bvh17k-serial` (CPU), and `all` (every GPU suite).
//!
//! ```text
//! cargo run --release --locked -p iletki --features full,profiling,threaded \
//!     --example extreme_bench -- <suite>
//! ```
//!
//! Real-model suites read fixtures from `ILETKI_BENCH_FIXTURES` (default:
//! `out/hospital-viewport-benchmark`): `hospital.glb` and `hospital-opaque.iltmesh`. Suites
//! skip a missing fixture and say so. Every GPU line reports wall-clock p50/p95/p99/max after
//! warm-up and the CPU encode+submit p50. Use `docs/benchmarks/repro/extreme-bench.sh` for pinned,
//! repeated runs that record adapter, driver, revision and fixture hashes.
//!
//! Environment toggles: `PROFILE_PASSES=<n>` (median GPU pass timings of `n` extra frames after
//! each measured orbit, `1` when not a number; keep these runs apart from timing runs),
//! `DUMP_FRAMES=1` (frame samples),
//! `BENCH_WARMUP` / `BENCH_FRAMES` (warm-up and measured frames per orbit, default 15 / 60),
//! `INST_HIZ=1` (instanced occlusion culling), `POINTS_GPU_CULL=0` (CPU point-leaf culling),
//! `LIDAR_CASES=20M_pts,5M_pts` (subset of LiDAR cases).

#![allow(clippy::print_stdout, clippy::print_stderr)]

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod assembly_fixture;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use iletki::gpu::wgpu;
    use iletki::{
        Bounds3, Camera, ColorMap, ColorMode, DashPattern, DirtyFlags, DrawStyle2D, EdlConfig,
        ElevationAxis, EnvironmentPreset, HatchPattern, HatchStyle, Instance3D,
        InstancedMesh3DLayer, LineCap, LineJoin, Mesh2D, Mesh3D, PbrEnvironment, PbrMaterial,
        PbrMesh, PbrScene3DLayer, PickId, PointCloud, PointCloud3DLayer, PointCloudConfig,
        PointShape, PointSink, PointSizeMode, Scene2DLayer, Scene3DLayer, SelectionFilter,
        SelectionMask, SelectionPolicy, ShadowConfig, SnapConfig, SnapMask, StrokeStyle2D, ToneMap,
        UploadBudget, Vec2, Vec3, Vertex3D, ViewportConfig, ViewportHost, ViewportLayer,
        ViewportMode, insert_imported_scene_pbr, load_glb_bytes, load_las_bytes, load_obj_bytes,
        load_stl_bytes, order_to_depth, select_scene, snap_scene, stream_las_bytes,
    };
    use std::future::Future;
    use std::path::PathBuf;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use std::time::Instant;

    type Error = Box<dyn std::error::Error>;

    const WIDTH: u32 = 1920;
    const HEIGHT: u32 = 1080;
    /// Ray length used by every raycast query. Finite on purpose: older builds reject
    /// `f64::INFINITY`, and a shared finite limit keeps hit counts comparable across versions.
    const RAY_MAX_T: f64 = 1.0e9;

    /// Reads a frame count from `name`, falling back to `default` (`0` is not allowed).
    fn env_count(name: &str, default: usize) -> usize {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(default)
    }

    /// Warm-up frames per orbit (`BENCH_WARMUP`, default 15).
    fn warmup() -> usize {
        env_count("BENCH_WARMUP", 15)
    }

    /// Measured frames per orbit (`BENCH_FRAMES`, default 60).
    fn frames() -> usize {
        env_count("BENCH_FRAMES", 60)
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(result) => return result,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    fn fixture(name: &str) -> PathBuf {
        std::env::var_os("ILETKI_BENCH_FIXTURES")
            .map_or_else(
                || PathBuf::from("out/hospital-viewport-benchmark"),
                PathBuf::from,
            )
            .join(name)
    }

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    /// Median, minimum and maximum milliseconds of `runs` timed calls after `warmup` untimed ones.
    fn repeat_ms<T>(
        warmup: usize,
        runs: usize,
        mut f: impl FnMut() -> Result<T, Error>,
    ) -> Result<(T, f64, f64, f64), Error> {
        for _ in 0..warmup {
            std::hint::black_box(f()?);
        }
        let mut times = Vec::with_capacity(runs);
        let mut last = None;
        for _ in 0..runs.max(1) {
            let t0 = Instant::now();
            let out = f()?;
            times.push(ms(t0));
            last = Some(std::hint::black_box(out));
        }
        let s = stats(&mut times);
        let min = times.first().copied().unwrap_or(0.0);
        let out = last.ok_or("no timed run")?;
        Ok((out, s.p50, min, s.max))
    }

    fn us(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e6
    }

    /// Order statistics of one sample set.
    #[derive(Clone, Copy, Default)]
    struct Stats {
        p50: f64,
        p95: f64,
        p99: f64,
        max: f64,
        mean: f64,
    }

    fn stats(samples: &mut [f64]) -> Stats {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        if n == 0 {
            return Stats::default();
        }
        let at = |p: usize| samples.get((n - 1) * p / 100).copied().unwrap_or(0.0);
        Stats {
            p50: at(50),
            p95: at(95),
            p99: at(99),
            max: samples.last().copied().unwrap_or(0.0),
            mean: samples.iter().sum::<f64>() / n as f64,
        }
    }

    /// Wall-clock and CPU encode+submit statistics of an orbit run.
    struct Orbit {
        wall: Stats,
        cpu: Stats,
    }

    impl Orbit {
        fn fps(&self) -> f64 {
            1000.0 / self.wall.p50.max(1e-6)
        }

        fn line(&self) -> String {
            format!(
                "wall p50={:6.2}ms p95={:6.2}ms p99={:6.2}ms max={:6.2}ms ({:6.1} FPS) cpu_p50={:5.3}ms",
                self.wall.p50,
                self.wall.p95,
                self.wall.p99,
                self.wall.max,
                self.fps(),
                self.cpu.p50
            )
        }
    }

    struct Gpu {
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        name: String,
    }

    impl Gpu {
        fn new() -> Result<Self, Error> {
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))?;
            let info = adapter.get_info();
            let name = format!(
                "{} ({:?}, driver={} {})",
                info.name, info.backend, info.driver, info.driver_info
            );
            let mut wanted = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                | wgpu::Features::INDIRECT_FIRST_INSTANCE
                | wgpu::Features::CLIP_DISTANCES
                | wgpu::Features::DEPTH32FLOAT_STENCIL8;
            if std::env::var_os("PROFILE_PASSES").is_some() {
                wanted |= wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY;
            }
            let mut limits = adapter.limits();
            limits.max_buffer_size = limits.max_buffer_size.min(2_147_483_648);
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("extreme_bench"),
                required_features: adapter.features() & wanted,
                required_limits: limits,
                ..Default::default()
            }))?;
            Ok(Self {
                adapter,
                device,
                queue,
                name,
            })
        }

        fn vram_mb(&self) -> f64 {
            self.device
                .generate_allocator_report()
                .map_or(0.0, |r| r.total_allocated_bytes as f64 / (1024.0 * 1024.0))
        }

        fn wait(&self, idx: wgpu::SubmissionIndex) {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            });
        }

        fn frame(&self, host: &mut ViewportHost, layers: &mut [&mut dyn ViewportLayer<()>]) {
            let mut enc = self.device.create_command_encoder(&Default::default());
            host.render_to_texture(&self.device, &self.queue, &mut enc, &(), layers);
            self.wait(self.queue.submit([enc.finish()]));
        }

        fn make_host(&self, mode: ViewportMode) -> Result<ViewportHost, Error> {
            Ok(ViewportHost::new_with_adapter(
                &self.device,
                &self.adapter,
                ViewportConfig {
                    color_format: wgpu::TextureFormat::Rgba8Unorm,
                    msaa_samples: 4,
                    mode,
                    initial_px: [WIDTH, HEIGHT],
                    upload_budget: UploadBudget::UNLIMITED,
                    clear_color: [0.07, 0.08, 0.10, 1.0],
                    ..ViewportConfig::default()
                },
            )?)
        }

        fn header(&self, title: &str) {
            println!("\n================ {title} ================");
            println!("GPU: {} | {WIDTH}x{HEIGHT} 4x MSAA", self.name);
        }

        fn orbit<F: Fn(usize) -> Camera>(
            &self,
            host: &mut ViewportHost,
            layers: &mut [&mut dyn ViewportLayer<()>],
            cam_fn: F,
            warmup: usize,
            frames: usize,
        ) -> Orbit {
            for i in 0..warmup {
                *host.camera_mut() = cam_fn(i);
                self.frame(host, layers);
            }
            let mut wall = Vec::with_capacity(frames);
            let mut cpu = Vec::with_capacity(frames);
            for i in 0..frames {
                *host.camera_mut() = cam_fn(warmup + i);
                let t0 = Instant::now();
                let mut enc = self.device.create_command_encoder(&Default::default());
                host.render_to_texture(&self.device, &self.queue, &mut enc, &(), layers);
                let sub = self.queue.submit([enc.finish()]);
                cpu.push(ms(t0));
                self.wait(sub);
                wall.push(ms(t0));
            }
            if std::env::var_os("DUMP_FRAMES").is_some() {
                let min_v = wall.iter().copied().fold(f64::INFINITY, f64::min);
                let max_v = wall.iter().copied().fold(0.0_f64, f64::max);
                let s: Vec<String> = wall
                    .iter()
                    .enumerate()
                    .step_by(3)
                    .map(|(i, v)| format!("f{i}:{v:.2}"))
                    .collect();
                println!("  [FRAMES min={min_v:.2} max={max_v:.2}] {}", s.join(" "));
            }
            let out = Orbit {
                wall: stats(&mut wall),
                cpu: stats(&mut cpu),
            };
            self.profile(host, layers, &cam_fn, warmup + frames);
            out
        }

        /// With `PROFILE_PASSES` set, captures that many more frames of the orbit, continuing
        /// from `first`, and prints the median time of each GPU pass and CPU scope. The capture
        /// frames are never part of the timing statistics.
        fn profile<F: Fn(usize) -> Camera>(
            &self,
            host: &mut ViewportHost,
            layers: &mut [&mut dyn ViewportLayer<()>],
            cam_fn: &F,
            first: usize,
        ) {
            let Some(count) = std::env::var("PROFILE_PASSES")
                .ok()
                .map(|raw| raw.parse::<usize>().unwrap_or(1).max(1))
            else {
                return;
            };
            let mut gpu: Vec<(&'static str, Vec<f64>)> = Vec::new();
            let mut cpu: Vec<(&'static str, Vec<f64>)> = Vec::new();
            let mut counters = Vec::new();
            for i in 0..count {
                *host.camera_mut() = cam_fn(first + i);
                iletki::gpu::profiling::begin(&self.device);
                self.frame(host, layers);
                let Ok(cap) = iletki::gpu::profiling::finish(&self.device, &self.queue) else {
                    continue;
                };
                for (into, timings) in [(&mut gpu, cap.gpu), (&mut cpu, cap.cpu)] {
                    for (label, time) in timings {
                        let time = time.as_secs_f64() * 1e3;
                        match into.iter_mut().find(|(seen, _)| *seen == label) {
                            Some((_, samples)) => samples.push(time),
                            None => into.push((label, vec![time])),
                        }
                    }
                }
                counters = cap.counters;
            }
            let medians = |rows: Vec<(&'static str, Vec<f64>)>| {
                rows.into_iter()
                    .map(|(label, mut samples)| format!("{label}={:.3}ms", stats(&mut samples).p50))
                    .collect::<Vec<_>>()
                    .join(" | ")
            };
            println!("  [PROFILE GPU median of {count}] {}", medians(gpu));
            println!("  [PROFILE CPU median of {count}] {}", medians(cpu));
            if !counters.is_empty() {
                let c: Vec<String> = counters.iter().map(|(n, v)| format!("{n}={v}")).collect();
                println!("  [PROFILE CNT last frame] {}", c.join(" | "));
            }
        }
    }

    fn orbit_cam(
        radius: f64,
        height: f64,
        target: Vec3,
        period: usize,
        near: f64,
    ) -> impl Fn(usize) -> Camera {
        move |frame: usize| {
            let a = (frame % period) as f64 * std::f64::consts::TAU / period as f64;
            Camera::perspective_3d(
                target + Vec3::new(radius * a.sin(), -radius * a.cos(), height),
                target,
                Vec3::Z,
                50.0_f64.to_radians(),
                near,
            )
        }
    }

    /// Closed watertight UV sphere with `2 * lat * lon - 2 * lon` triangles.
    fn closed_sphere(radius: f32, lat: u32, lon: u32, color: [u8; 4]) -> Mesh3D {
        let mut mesh = Mesh3D::at_origin(Vec3::ZERO).with_closed_solid(true);
        let stride = lon + 1;
        let mut ring: Vec<Vertex3D> = Vec::with_capacity(((lat + 1) * stride) as usize);
        for i in 0..=lat {
            let (sp, cp) = (std::f32::consts::PI * i as f32 / lat as f32).sin_cos();
            for j in 0..=lon {
                let (st, ct) = (std::f32::consts::TAU * j as f32 / lon as f32).sin_cos();
                let n = [sp * ct, sp * st, cp];
                ring.push(Vertex3D::new(
                    [radius * n[0], radius * n[1], radius * n[2]],
                    n,
                    color,
                ));
            }
        }
        let mut tri = |a: u32, b: u32, c: u32| {
            if let (Some(&va), Some(&vb), Some(&vc)) = (
                ring.get(a as usize),
                ring.get(b as usize),
                ring.get(c as usize),
            ) {
                mesh.vertices.extend_from_slice(&[va, vb, vc]);
            }
        };
        for i in 0..lat {
            for j in 0..lon {
                let (a, b) = (i * stride + j, (i + 1) * stride + j);
                let (c, d) = (b + 1, a + 1);
                if i > 0 {
                    tri(a, b, c);
                }
                if i + 1 < lat {
                    tri(a, c, d);
                }
            }
        }
        let r = f64::from(radius);
        mesh.local_bounds = Bounds3::from_corners(Vec3::new(-r, -r, -r), Vec3::new(r, r, r));
        mesh
    }

    fn sphere_grid(proto: &Mesh3D, part_count: usize, spacing: f64) -> (Scene3DLayer, f64) {
        let side = (part_count as f64).cbrt().ceil() as usize;
        let half = (side as f64 - 1.0) * spacing * 0.5;
        let mut scene = Scene3DLayer::new(1);
        scene.set_backface_culling(true);
        for idx in 0..part_count {
            let mut m = proto.clone();
            m.origin = Vec3::new(
                (idx % side) as f64 * spacing - half,
                ((idx / side) % side) as f64 * spacing - half,
                (idx / (side * side)) as f64 * spacing - half,
            );
            let _ = scene.insert(m);
        }
        (scene, half)
    }

    fn run_scale3d(gpu: &Gpu, ultra: bool) -> Result<(), Error> {
        gpu.header(if ultra {
            "SUITE 8: ULTRA 80M-100M TRIANGLE WALL TEST"
        } else {
            "SUITE 1: 3D SCALE CEILING (CLUSTERS + NORMAL CONES + RENDERBUNDLE)"
        });
        let (lat, lon) = (40u32, 42u32);
        let tris_per_part = (lat * lon * 2 - 2 * lon) as usize;
        let proto = closed_sphere(0.92, lat, lon, [175, 195, 220, 255]);
        let cases: &[(&str, usize, bool)] = if ultra {
            &[
                ("80M_tris", 80_000_000, false),
                ("100M_tris", 100_000_000, false),
            ]
        } else {
            &[
                ("5M_tris", 5_000_000, true),
                ("10M_tris", 10_000_000, false),
                ("20M_tris", 20_000_000, false),
                ("30M_tris", 30_000_000, false),
            ]
        };
        for &(label, target, both_cull) in cases {
            let part_count = target.div_ceil(tris_per_part);
            let tris = part_count * tris_per_part;
            let t_gen = Instant::now();
            let (mut scene, half) = sphere_grid(&proto, part_count, 2.6);
            let gen_ms = ms(t_gen);
            let mut host = gpu.make_host(ViewportMode::Continuous)?;
            let radius = half * 2.4 + 6.0;
            let cam_fn = orbit_cam(radius, radius * 0.45, Vec3::ZERO, 60, 0.2);

            let t_up = Instant::now();
            *host.camera_mut() = cam_fn(0);
            gpu.frame(&mut host, &mut [&mut scene]);
            let upload_ms = ms(t_up);
            let vram = gpu.vram_mb();
            let o = gpu.orbit(&mut host, &mut [&mut scene], &cam_fn, warmup(), frames());
            println!(
                "[{label:9}] parts={part_count:5} tris={:.2}M | gen={gen_ms:6.0}ms upload={upload_ms:6.0}ms | VRAM={vram:6.1}MB ({:4.1} B/tri) | BF=ON  {}",
                tris as f64 / 1e6,
                vram * 1024.0 * 1024.0 / tris as f64,
                o.line()
            );
            if both_cull {
                scene.set_backface_culling(false);
                let off = gpu.orbit(&mut host, &mut [&mut scene], &cam_fn, warmup(), frames());
                println!(
                    "[{label:9}] same scene BF=OFF | {} | BF speedup={:.2}x",
                    off.line(),
                    off.wall.p50 / o.wall.p50.max(1e-6)
                );
                scene.set_backface_culling(true);

                host.set_mode(ViewportMode::OnDemand);
                *host.camera_mut() = cam_fn(0);
                gpu.frame(&mut host, &mut [&mut scene]);
                let mut idle = Vec::with_capacity(60);
                for _ in 0..60 {
                    host.mark_dirty(DirtyFlags::OVERLAY);
                    let t0 = Instant::now();
                    gpu.frame(&mut host, &mut [&mut scene]);
                    idle.push(ms(t0));
                }
                let s = stats(&mut idle);
                println!(
                    "[{label:9}] OnDemand overlay-only | wall p50={:6.3}ms p95={:6.3}ms p99={:6.3}ms",
                    s.p50, s.p95, s.p99
                );
            }
        }
        Ok(())
    }

    fn run_instancing(gpu: &Gpu) -> Result<(), Error> {
        gpu.header("SUITE 2: GPU INSTANCING CEILING");
        let mut proto = Mesh3D::at_origin(Vec3::ZERO);
        proto.push_box(
            Vec3::new(-0.35, -0.35, 0.0),
            Vec3::new(0.35, 0.35, 1.0),
            [255, 255, 255, 255],
            PickId::NONE,
            false,
        );
        for count in [100_000u32, 500_000, 1_000_000, 2_000_000] {
            let side = f64::from(count).sqrt().ceil() as u32;
            let half = side as f32 * 0.5;
            let instances: Vec<Instance3D> = (0..count)
                .map(|i| {
                    let gx = (i % side) as f32 - half;
                    let gy = (i / side) as f32 - half;
                    let h = 1.0 + ((gx * 0.17).sin() * (gy * 0.17).cos()).abs() * 6.0;
                    Instance3D::new(
                        [gx * 1.2, gy * 1.2, 0.0],
                        [1.0, 1.0, h],
                        [100, 185, 235, 255],
                        PickId::new(5, i + 1, 0),
                    )
                })
                .collect();
            let mut layer = InstancedMesh3DLayer::new(5, Vec3::ZERO, proto.clone());
            layer.set_closed_solid(true);
            if std::env::var_os("INST_HIZ").is_some() {
                layer.set_occlusion_culling(true);
            }
            layer.set_instances(instances);
            let mut host = gpu.make_host(ViewportMode::Continuous)?;
            let rad = f64::from(half) * 1.35 + 25.0;
            let cam_fn = orbit_cam(rad, rad * 0.55, Vec3::new(0.0, 0.0, 2.0), 60, 0.2);
            let o = gpu.orbit(&mut host, &mut [&mut layer], &cam_fn, warmup(), frames());
            println!(
                "[inst {count:7}] tris={:5.2}M | VRAM={:6.1}MB | {}",
                f64::from(count) * 12.0 / 1e6,
                gpu.vram_mb(),
                o.line()
            );
        }
        Ok(())
    }

    fn run_cad2d(gpu: &Gpu) -> Result<(), Error> {
        gpu.header("SUITE 3: 2D CAD VECTOR CEILING (UTM 661 KM)");
        let utm = Vec2::new(661_858.0, 4_491_159.0);
        for seg_count in [500_000u32, 1_000_000, 2_000_000] {
            let t0 = Instant::now();
            let mut mesh = Mesh2D::default();
            let style = DrawStyle2D::new(
                [90, 185, 255, 230],
                false,
                order_to_depth(10, 100),
                PickId::NONE,
            );
            for i in 0..seg_count {
                let p0 = utm + Vec2::new(f64::from(i % 1000) * 2.0, f64::from(i / 1000));
                let p1 = if i % 2 == 0 {
                    p0 + Vec2::new(1.7, 0.0)
                } else {
                    p0 + Vec2::new(0.0, 0.85)
                };
                mesh.push_line(p0, p1, style);
            }
            mesh.optimize_spatial();
            let build_ms = ms(t0);
            let mut layer = Scene2DLayer::new(4);
            let t_up = Instant::now();
            layer.upload_static_mesh(&gpu.device, &gpu.queue, &mesh);
            let up_ms = ms(t_up);
            let mut host = gpu.make_host(ViewportMode::Continuous)?;
            let cam_fn = |frame: usize| {
                let t = (frame % 60) as f64 / 60.0;
                let tau = t * std::f64::consts::TAU;
                Camera::ortho_2d(
                    utm + Vec2::new(400.0 + t * 800.0, 250.0 + tau.sin() * 120.0),
                    1.5 + tau.cos() * 0.5,
                )
            };
            let o = gpu.orbit(&mut host, &mut [&mut layer], cam_fn, warmup(), frames());
            println!(
                "[2D {seg_count:7} segs] build={build_ms:6.1}ms up={up_ms:5.1}ms | VRAM={:6.1}MB | {}",
                gpu.vram_mb(),
                o.line()
            );
        }

        let t0 = Instant::now();
        let mut mesh = Mesh2D::default();
        let stroke = StrokeStyle2D::dashed(2.5, DashPattern::DASHED)
            .with_cap(LineCap::Round)
            .with_join(LineJoin::Round);
        let curve = DrawStyle2D::new(
            [255, 190, 90, 255],
            false,
            order_to_depth(30, 100),
            PickId::NONE,
        );
        for i in 0..10_000u32 {
            let b = utm + Vec2::new(f64::from(i % 100) * 14.0, f64::from(i / 100) * 14.0);
            mesh.push_cubic_bezier_styled(
                b,
                b + Vec2::new(3.5, 9.0),
                b + Vec2::new(8.5, -5.0),
                b + Vec2::new(12.0, 4.0),
                0.25,
                stroke,
                curve,
            );
        }
        let fill = DrawStyle2D::new(
            [50, 95, 145, 190],
            false,
            order_to_depth(15, 100),
            PickId::NONE,
        );
        let hatch = DrawStyle2D::new(
            [185, 225, 255, 220],
            false,
            order_to_depth(20, 100),
            PickId::NONE,
        );
        let hs = HatchStyle {
            pattern: HatchPattern::Ansi31,
            scale: 1.5,
            rotation_rad: 0.0,
            origin: utm,
            line_width_pt: Some(1.2),
            background_fill: None,
        };
        for i in 0..2_500u32 {
            let b = utm + Vec2::new(f64::from(i % 50) * 26.0, f64::from(i / 50) * 26.0);
            let outer = [
                b,
                b + Vec2::new(20.0, 0.0),
                b + Vec2::new(20.0, 20.0),
                b + Vec2::new(0.0, 20.0),
            ];
            let hole = [
                b + Vec2::new(6.0, 6.0),
                b + Vec2::new(6.0, 14.0),
                b + Vec2::new(14.0, 14.0),
                b + Vec2::new(14.0, 6.0),
            ];
            mesh.push_polygon_fill(&outer, &[&hole], fill);
            mesh.push_hatch(&outer, &[&hole], &hs, hatch);
        }
        mesh.optimize_spatial();
        let build_ms = ms(t0);
        let mut layer = Scene2DLayer::new(4);
        let t_up = Instant::now();
        layer.upload_static_mesh(&gpu.device, &gpu.queue, &mesh);
        let up_ms = ms(t_up);
        let mut host = gpu.make_host(ViewportMode::Continuous)?;
        let cam_fn = |frame: usize| {
            let t = (frame % 60) as f64 / 60.0;
            Camera::ortho_2d(utm + Vec2::new(450.0 + t * 400.0, 500.0), 2.5)
        };
        let o = gpu.orbit(&mut host, &mut [&mut layer], cam_fn, warmup(), frames());
        println!(
            "[2D 10k Bezier + 2.5k Hatch] build={build_ms:6.1}ms up={up_ms:5.1}ms | VRAM={:6.1}MB | {}",
            gpu.vram_mb(),
            o.line()
        );
        Ok(())
    }

    /// Delegating layer that accumulates CPU time spent in `prepare`, pass hooks and `paint`.
    struct Timed<L> {
        inner: L,
        /// Accumulated nanoseconds (`Sync` because layers are shared across threads).
        spent: std::sync::atomic::AtomicU64,
    }

    impl<L> Timed<L> {
        fn add(&self, t: Instant) {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.spent
                .fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        }

        /// Returns and resets the accumulated milliseconds.
        fn take(&self) -> f64 {
            self.spent.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
        }
    }

    impl<L: ViewportLayer<()>> ViewportLayer<()> for Timed<L> {
        fn id(&self) -> u16 {
            self.inner.id()
        }

        fn phases(&self) -> iletki::DrawPhaseMask {
            self.inner.phases()
        }

        fn revision(&self) -> iletki::LayerRevision {
            self.inner.revision()
        }

        fn pass_hooks(&self, viewport_id: iletki::ViewportId) -> iletki::PassHookMask {
            self.inner.pass_hooks(viewport_id)
        }

        fn prepare(&mut self, ctx: &mut iletki::PrepareCtx<'_, ()>) -> bool {
            let t = Instant::now();
            let pending = self.inner.prepare(ctx);
            self.add(t);
            pending
        }

        fn encode_pass_hook(
            &mut self,
            stage: iletki::PassHookStage,
            encoder: &mut wgpu::CommandEncoder,
            ctx: &iletki::PassHookCtx<'_, ()>,
        ) {
            let t = Instant::now();
            self.inner.encode_pass_hook(stage, encoder, ctx);
            self.add(t);
        }

        fn paint(
            &self,
            phase: iletki::DrawPhase,
            pass: &mut wgpu::RenderPass<'_>,
            ctx: &iletki::PaintCtx<'_, ()>,
        ) {
            let t = Instant::now();
            self.inner.paint(phase, pass, ctx);
            self.add(t);
        }
    }

    /// Orbit that also reports the wrapped layer's own CPU time per frame (p50/p95).
    fn orbit_layer_cpu<F: Fn(usize) -> Camera>(
        gpu: &Gpu,
        host: &mut ViewportHost,
        layer: &mut Timed<PointCloud3DLayer>,
        cam_fn: F,
    ) -> (Orbit, Stats) {
        let (warmup, frames) = (warmup(), frames());
        for i in 0..warmup {
            *host.camera_mut() = cam_fn(i);
            gpu.frame(host, &mut [layer]);
        }
        let mut layer_ms = Vec::with_capacity(frames);
        let mut wall = Vec::with_capacity(frames);
        let mut cpu = Vec::with_capacity(frames);
        let _ = layer.take();
        for i in 0..frames {
            *host.camera_mut() = cam_fn(warmup + i);
            let t0 = Instant::now();
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            host.render_to_texture(&gpu.device, &gpu.queue, &mut enc, &(), &mut [&mut *layer]);
            let sub = gpu.queue.submit([enc.finish()]);
            cpu.push(ms(t0));
            gpu.wait(sub);
            wall.push(ms(t0));
            layer_ms.push(layer.take());
        }
        let orbit = Orbit {
            wall: stats(&mut wall),
            cpu: stats(&mut cpu),
        };
        gpu.profile(host, &mut [&mut *layer], &cam_fn, warmup + frames);
        let _ = layer.take();
        (orbit, stats(&mut layer_ms))
    }

    fn run_lidar(gpu: &Gpu) -> Result<(), Error> {
        gpu.header("SUITE 4: LIDAR POINT CLOUD CEILING (UTM 661 KM + EDL)");
        let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
        let cases: [(&str, usize, Option<u32>); 4] = [
            ("1M_pts", 1_000_000, None),
            ("5M_pts", 5_000_000, Some(1_000_000)),
            ("10M_pts", 10_000_000, Some(1_500_000)),
            ("20M_pts", 20_000_000, Some(2_000_000)),
        ];
        let only = std::env::var("LIDAR_CASES").ok();
        for (label, count, lod_budget) in cases {
            if only
                .as_deref()
                .is_some_and(|o| !o.split(',').any(|c| c == label))
            {
                continue;
            }
            let t_gen = Instant::now();
            let mut cloud = PointCloud::with_capacity(utm, count);
            let side = (count as f64).sqrt().ceil() as usize;
            let inv_side = 1.0 / side.max(1) as f64;
            for i in 0..count {
                let (ix, iy) = (i % side, i / side);
                let fx = (ix as f64 * inv_side - 0.5) * 80.0;
                let fy = (iy as f64 * inv_side - 0.5) * 80.0;
                let fz =
                    (fx * 0.14).sin() * (fy * 0.14).cos() * 4.5 + ((ix ^ iy) & 7) as f64 * 0.08;
                cloud.push_point_scalar(
                    Vec3::new(fx, fy, fz),
                    [120, 180, 130, 255],
                    ((fz + 6.0) * 8.0).clamp(0.0, 100.0) as f32,
                    PickId::NONE,
                );
            }
            let gen_ms = ms(t_gen);
            let config = |lod_point_budget| PointCloudConfig {
                shape: PointShape::Circle,
                size: PointSizeMode::Pixels(3.0),
                lod_point_budget,
            };
            let mut layer = PointCloud3DLayer::new(10);
            layer.set_gpu_culling_enabled(
                std::env::var_os("POINTS_GPU_CULL").is_none_or(|v| v != "0"),
            );
            layer.set_config(config(None));
            layer.set_color_mode(ColorMode::Elevation {
                map: ColorMap::Turbo,
                axis: ElevationAxis::Z,
                min: 115.0,
                max: 126.0,
            });
            layer.set_edl(EdlConfig::default());
            let _ = layer.insert(cloud);
            let mut layer = Timed {
                inner: layer,
                spent: std::sync::atomic::AtomicU64::new(0),
            };

            let mut host = gpu.make_host(ViewportMode::Continuous)?;
            let cam_fn = |frame: usize| {
                let a = (frame % 60) as f64 * std::f64::consts::TAU / 60.0;
                Camera::perspective_3d(
                    utm + Vec3::new(58.0 * a.sin(), -58.0 * a.cos(), 34.0),
                    utm,
                    Vec3::Z,
                    50.0_f64.to_radians(),
                    0.2,
                )
            };
            let t_up = Instant::now();
            *host.camera_mut() = cam_fn(0);
            gpu.frame(&mut host, &mut [&mut layer]);
            let up_ms = ms(t_up);
            let _ = layer.take();
            let vram = gpu.vram_mb();
            let layer_line =
                |s: Stats| format!("layer_cpu p50={:5.3}ms p95={:5.3}ms", s.p50, s.p95);
            let (raw, raw_cpu) = orbit_layer_cpu(gpu, &mut host, &mut layer, cam_fn);
            println!(
                "[{label:7}] gen={gen_ms:5.0}ms octree+up={up_ms:5.0}ms leaves={:4} | VRAM={vram:5.1}MB ({:4.1} B/pt) | EDL=OFF {} {}",
                layer.inner.leaf_count(),
                vram * 1024.0 * 1024.0 / count as f64,
                raw.line(),
                layer_line(raw_cpu)
            );
            layer.inner.set_edl(EdlConfig::enabled());
            let (edl, edl_cpu) = orbit_layer_cpu(gpu, &mut host, &mut layer, cam_fn);
            println!("[{label:7}] EDL=ON  {} {}", edl.line(), layer_line(edl_cpu));
            if let Some(budget) = lod_budget {
                layer.inner.set_config(config(Some(budget)));
                let (lod, lod_cpu) = orbit_layer_cpu(gpu, &mut host, &mut layer, cam_fn);
                println!(
                    "[{label:7}] LOD budget={budget:7} + EDL=ON {} {}",
                    lod.line(),
                    layer_line(lod_cpu)
                );
            }
        }
        Ok(())
    }

    fn pbr_env() -> PbrEnvironment {
        PbrEnvironment {
            preset: EnvironmentPreset::Studio,
            tone_map: ToneMap::AgX,
            shadows: ShadowConfig::default(),
            ..PbrEnvironment::default()
        }
    }

    fn run_pbr(gpu: &Gpu) -> Result<(), Error> {
        gpu.header("SUITE 5: PBR + HDR IBL + 3-CASCADE CSM (AgX)");
        for (label, sphere_count) in [("500k_PBR", 256usize), ("2M_PBR", 1024)] {
            let mut layer = PbrScene3DLayer::new(9);
            layer.set_environment(pbr_env());
            let mat = layer.insert_material(PbrMaterial {
                base_color: [0.88, 0.72, 0.38, 1.0],
                metallic: 0.75,
                roughness: 0.28,
                ..PbrMaterial::default()
            });
            let side = (sphere_count as f64).sqrt().ceil() as usize;
            let half = (side as f64 - 1.0) * 1.1;
            let mut proto = PbrMesh::at_origin(Vec3::ZERO).with_material(mat);
            proto.push_uv_sphere(Vec3::ZERO, 0.85, 32, 32, PickId::NONE);
            let tris = sphere_count * (proto.indices.len() / 3);
            for i in 0..sphere_count {
                let mut m = proto.clone();
                m.origin = Vec3::new(
                    (i % side) as f64 * 2.2 - half,
                    (i / side) as f64 * 2.2 - half,
                    0.85,
                );
                layer.insert_mesh(m);
            }
            let mut host = gpu.make_host(ViewportMode::Continuous)?;
            let rad = half * 1.9 + 6.0;
            let cam_fn = orbit_cam(rad, rad * 0.55, Vec3::ZERO, 60, 0.1);
            let off = gpu.orbit(&mut host, &mut [&mut layer], &cam_fn, warmup(), frames());
            let vram_off = gpu.vram_mb();
            println!(
                "[{label:9}] meshes={sphere_count} tris={:.2}M CSM=OFF | VRAM={vram_off:6.1}MB | {}",
                tris as f64 / 1e6,
                off.line()
            );
            let mut env = layer.environment();
            env.shadows = ShadowConfig {
                enabled: true,
                resolution: 1024,
                ..ShadowConfig::default()
            };
            layer.set_environment(env);
            let on = gpu.orbit(&mut host, &mut [&mut layer], &cam_fn, warmup(), frames());
            let vram_on = gpu.vram_mb();
            println!(
                "[{label:9}] meshes={sphere_count} tris={:.2}M CSM=1024 | VRAM={vram_on:6.1}MB (+{:.1}MB) | {}",
                tris as f64 / 1e6,
                vram_on - vram_off,
                on.line()
            );
        }

        let glb_path = fixture("hospital.glb");
        let Ok(bytes) = std::fs::read(&glb_path) else {
            println!("[Hospital PBR] skipped: {} not found", glb_path.display());
            return Ok(());
        };
        let t_parse = Instant::now();
        let imported = load_glb_bytes(&bytes)?;
        let parse_ms = ms(t_parse);
        drop(bytes);
        let mut bounds = Bounds3::EMPTY;
        let mut tris = 0usize;
        for m in &imported.meshes {
            let wb = m.world_bounds();
            if !wb.is_empty() {
                bounds.include(wb.min);
                bounds.include(wb.max);
            }
            tris += if m.indices.is_empty() {
                m.positions.len() / 3
            } else {
                m.indices.len() / 3
            };
        }
        let center = bounds.center().unwrap_or(Vec3::ZERO);
        let radius = bounds.radius() * 2.2;
        let mut layer = PbrScene3DLayer::new(9);
        layer.set_environment(pbr_env());
        let _ = insert_imported_scene_pbr(&mut layer, &imported, 9);
        let meshes = imported.meshes.len();
        drop(imported);
        let mut host = gpu.make_host(ViewportMode::Continuous)?;
        let cam_fn = |frame: usize| {
            let a = (frame % 30) as f64 * std::f64::consts::TAU / 30.0;
            Camera::perspective_3d(
                center + Vec3::new(radius * a.sin(), -radius * a.cos(), radius * 0.65),
                center,
                Vec3::Z,
                55.0_f64.to_radians(),
                radius / 1500.0,
            )
        };
        let off = gpu.orbit(&mut host, &mut [&mut layer], cam_fn, warmup(), frames());
        let vram_off = gpu.vram_mb();
        println!(
            "[Hospital PBR] meshes={meshes} tris={:.2}M glb_parse={parse_ms:.0}ms | CSM=OFF VRAM={vram_off:6.1}MB | {}",
            tris as f64 / 1e6,
            off.line()
        );
        let mut env = layer.environment();
        env.shadows = ShadowConfig {
            enabled: true,
            resolution: 1024,
            cascade_splits: [
                (radius * 0.25) as f32,
                (radius * 0.75) as f32,
                (radius * 2.0) as f32,
            ],
            ..ShadowConfig::default()
        };
        layer.set_environment(env);
        let on = gpu.orbit(&mut host, &mut [&mut layer], cam_fn, warmup(), frames());
        println!(
            "[Hospital PBR] meshes={meshes} tris={:.2}M CSM=1024 | CSM=ON  VRAM={:6.1}MB | {}",
            tris as f64 / 1e6,
            gpu.vram_mb(),
            on.line()
        );
        Ok(())
    }

    /// Writes `bytes` at `offset` when the range fits (synthetic file headers).
    fn put(buf: &mut [u8], offset: usize, bytes: &[u8]) {
        if let Some(dst) = buf.get_mut(offset..offset.saturating_add(bytes.len())) {
            dst.copy_from_slice(bytes);
        }
    }

    fn run_cpu_io() -> Result<(), Error> {
        println!(
            "\n================ SUITE 6: ZERO-DEP iletki-io + CPU-BVH / OSNAP ON HOSPITAL ================"
        );
        let glb_path = fixture("hospital.glb");
        match std::fs::read(&glb_path) {
            Ok(bytes) => hospital_glb_cpu(&bytes)?,
            Err(_) => println!(
                "[IO GLB Hospital] skipped: {} not found",
                glb_path.display()
            ),
        }

        let stl_tris = 1_000_000u32;
        let mut stl = vec![0u8; 80];
        stl.extend_from_slice(&stl_tris.to_le_bytes());
        let mut rec = [0u8; 50];
        put(&mut rec, 8, &1.0f32.to_le_bytes());
        put(&mut rec, 24, &1.0f32.to_le_bytes());
        put(&mut rec, 40, &1.0f32.to_le_bytes());
        stl.reserve(stl_tris as usize * 50);
        for _ in 0..stl_tris {
            stl.extend_from_slice(&rec);
        }
        // Parsers run 2 untimed and 10 timed times; lines report the median (min..max).
        let stl_mb = stl.len() as f64 / (1024.0 * 1024.0);
        let (stl_scene, stl_ms, stl_min, stl_max) = repeat_ms(2, 10, || Ok(load_stl_bytes(&stl)?))?;
        println!(
            "[IO Binary STL 1M] size={stl_mb:5.1}MB verts={} | parse median={stl_ms:6.1}ms ({stl_min:.1}..{stl_max:.1}) ({:6.1} MB/s, {:.2} M tri/s)",
            stl_scene.meshes.first().map_or(0, |m| m.positions.len()),
            stl_mb / (stl_ms / 1e3),
            1.0 / (stl_ms / 1e3)
        );

        // 1.2M triangles make a ~55 MB file, large enough to time steady parsing throughput.
        let obj_tris = 1_200_000u32;
        let mut obj = String::with_capacity(64_000_000);
        {
            use std::fmt::Write as _;
            for i in 0..obj_tris + 2 {
                let _ = writeln!(
                    obj,
                    "v {:.3} {:.3} {:.3}",
                    f64::from(i % 500),
                    f64::from(i / 500),
                    1.0
                );
            }
            for i in 1..=obj_tris {
                let _ = writeln!(obj, "f {} {} {}", i, i + 1, i + 2);
            }
        }
        let obj_mb = obj.len() as f64 / (1024.0 * 1024.0);
        let (obj_scene, obj_ms, obj_min, obj_max) =
            repeat_ms(2, 10, || Ok(load_obj_bytes(obj.as_bytes())?))?;
        println!(
            "[IO OBJ 1.2M tris] size={obj_mb:5.1}MB verts={} | parse median={obj_ms:6.1}ms ({obj_min:.1}..{obj_max:.1}) ({:6.1} MB/s)",
            obj_scene.meshes.first().map_or(0, |m| m.positions.len()),
            obj_mb / (obj_ms / 1e3)
        );

        let las_pts = 5_000_000u32;
        let mut las = vec![0u8; 227 + las_pts as usize * 26];
        put(&mut las, 0, b"LASF");
        put(&mut las, 24, &[1, 2]);
        put(&mut las, 94, &227u16.to_le_bytes());
        put(&mut las, 96, &227u32.to_le_bytes());
        put(&mut las, 104, &[2]);
        put(&mut las, 105, &26u16.to_le_bytes());
        put(&mut las, 107, &las_pts.to_le_bytes());
        for (i, v) in [
            0.001_f64,
            0.001,
            0.001,
            661_858.0,
            4_491_159.0,
            120.0,
            661_900.0,
            661_800.0,
            4_491_200.0,
            4_491_100.0,
            130.0,
            110.0,
        ]
        .iter()
        .enumerate()
        {
            put(&mut las, 131 + i * 8, &v.to_le_bytes());
        }
        let las_mb = las.len() as f64 / (1024.0 * 1024.0);
        let (cloud, las_ms, _, _) = repeat_ms(2, 10, || Ok(load_las_bytes(&las)?))?;
        struct NullSink(usize);
        impl PointSink for NullSink {
            fn push_point(&mut self, _: Vec3, _: [u8; 4], _: f32, _: u8) {
                self.0 += 1;
            }
        }
        let (sink, stream_ms, _, _) = repeat_ms(2, 10, || {
            let mut sink = NullSink(0);
            let _ = stream_las_bytes(&las, &mut sink)?;
            Ok(sink)
        })?;
        println!(
            "[IO LAS 1.2  5M  ] size={las_mb:5.1}MB pts={} | load median={las_ms:5.1}ms ({:6.1} MB/s) | stream median={stream_ms:5.1}ms ({:6.1} MB/s, sink={})",
            cloud.points.len(),
            las_mb / (las_ms / 1e3),
            las_mb / (stream_ms / 1e3),
            sink.0
        );
        Ok(())
    }

    fn hospital_glb_cpu(bytes: &[u8]) -> Result<(), Error> {
        let mb = bytes.len() as f64 / (1024.0 * 1024.0);
        let t0 = Instant::now();
        let scene = load_glb_bytes(bytes)?;
        let parse_ms = ms(t0);
        let tris: usize = scene
            .meshes
            .iter()
            .map(|m| {
                if m.indices.is_empty() {
                    m.positions.len() / 3
                } else {
                    m.indices.len() / 3
                }
            })
            .sum();
        println!(
            "[IO GLB Hospital] size={mb:6.1}MB meshes={} tris={:.2}M | parse={parse_ms:6.1}ms ({:6.1} MB/s, {:.2} M tri/s)",
            scene.meshes.len(),
            tris as f64 / 1e6,
            mb / (parse_ms / 1e3),
            (tris as f64 / 1e6) / (parse_ms / 1e3)
        );

        let mut scene3d = Scene3DLayer::new(1);
        scene3d.set_cpu_bvh_enabled(true);
        let mut bounds = Bounds3::EMPTY;
        let t_ins = Instant::now();
        for (idx, m) in scene.meshes.iter().enumerate() {
            let wb = m.world_bounds();
            if !wb.is_empty() {
                bounds.include(wb.min);
                bounds.include(wb.max);
            }
            let obj = u32::try_from(idx + 1).unwrap_or(u32::MAX);
            let mesh =
                iletki::imported_mesh_to_mesh3d(m, [180, 190, 200, 255], PickId::new(1, obj, 0));
            let _ = scene3d.insert(mesh);
        }
        let ins_ms = ms(t_ins);
        let t_bvh = Instant::now();
        let bvh = scene3d.cpu_bvh_mut().ok_or("CPU BVH is not enabled")?;
        bvh.ensure_built();
        let bvh_ms = ms(t_bvh);
        println!(
            "[BVH Hospital] insert={ins_ms:.1}ms tlas_build={bvh_ms:.1}ms instances={}",
            bvh.instance_count()
        );
        let center = bounds.center().unwrap_or(Vec3::ZERO);
        let radius = bounds.radius() * 2.2;
        let cam = Camera::perspective_3d(
            center + Vec3::new(0.0, -radius, radius * 0.65),
            center,
            Vec3::Z,
            55.0_f64.to_radians(),
            radius / 1500.0,
        );
        query_suite(bvh, &cam, "Hospital GLB", (480.0, 240.0, 38.0, 30.0));
        Ok(())
    }

    /// Raycast, OSNAP and selection latency over a fixed screen grid.
    fn query_suite(
        bvh: &mut iletki::SceneBvh,
        cam: &Camera,
        tag: &str,
        grid: (f64, f64, f64, f64),
    ) {
        let vp = Vec2::new(f64::from(WIDTH), f64::from(HEIGHT));
        let (x0, y0, dx, dy) = grid;
        let point = |i: usize, cols: usize, sy: f64| {
            Vec2::new(x0 + (i % cols) as f64 * dx, y0 + (i / cols) as f64 * sy)
        };

        // The first query builds every part's BVH on demand; it is reported on its own so the
        // query statistics describe built trees.
        let first_query_ms = cam.screen_ray(point(0, 25, dy), vp).map_or(0.0, |r| {
            let t = Instant::now();
            std::hint::black_box(bvh.raycast(r, &[], RAY_MAX_T));
            ms(t)
        });
        let mut ray = Vec::with_capacity(500);
        let mut ray_hits = 0usize;
        for i in 0..500 {
            if let Some(r) = cam.screen_ray(point(i, 25, dy), vp) {
                let t = Instant::now();
                let hit = bvh.raycast(r, &[], RAY_MAX_T);
                ray.push(us(t));
                ray_hits += usize::from(hit.is_some());
            }
        }
        let s = stats(&mut ray);
        println!(
            "[Raycast {tag}] first={first_query_ms:.1}ms | hits={ray_hits}/500 | p50={:7.2}µs p95={:7.2}µs p99={:7.2}µs max={:7.2}µs mean={:7.2}µs",
            s.p50, s.p95, s.p99, s.max, s.mean
        );

        let snap_cfg = SnapConfig {
            mask: SnapMask::ALL,
            tolerance_px: 12.0,
            visible_only: true,
            ..SnapConfig::default()
        };
        // One untimed pass over the same points first: the timed pass reports steady queries,
        // with hits (a snap found) and misses split, since a miss searches the whole tolerance.
        for timed in [false, true] {
            let mut snap = Vec::with_capacity(300);
            let mut hit_us = Vec::with_capacity(300);
            let mut miss_us = Vec::with_capacity(300);
            let mut occ = Vec::with_capacity(300);
            for i in 0..300 {
                iletki::reset_occlusion_raycast_count();
                let t = Instant::now();
                let h = snap_scene(bvh, cam, point(i, 20, dy * 1.2), vp, snap_cfg);
                let took = us(t);
                snap.push(took);
                occ.push(iletki::last_occlusion_raycast_count() as f64);
                if h.is_some() {
                    hit_us.push(took);
                } else {
                    miss_us.push(took);
                }
            }
            if !timed {
                continue;
            }
            let hits = hit_us.len();
            let (s, o) = (stats(&mut snap), stats(&mut occ));
            let (h, m) = (stats(&mut hit_us), stats(&mut miss_us));
            println!(
                "[OSNAP {tag}] hits={hits}/300 | p50={:7.2}µs p95={:7.2}µs p99={:7.2}µs max={:7.2}µs mean={:7.2}µs | hit p50={:.2} p95={:.2} | miss p50={:.2} p95={:.2} | occ_rays p50={:.0} p95={:.0}",
                s.p50, s.p95, s.p99, s.max, s.mean, h.p50, h.p95, m.p50, m.p95, o.p50, o.p95
            );
        }

        let filter = SelectionFilter {
            mask: SelectionMask::ALL,
            policy: SelectionPolicy::VisibleOnly,
            tolerance_px: 12.0,
            layer_filter: None,
        };
        let mut sel = Vec::with_capacity(200);
        let (mut hit_us, mut miss_us) = (Vec::new(), Vec::new());
        for i in 0..200 {
            let t = Instant::now();
            let h = select_scene(bvh, cam, point(i, 20, dy * 1.6), vp, filter);
            let took = us(t);
            sel.push(took);
            if h.is_empty() {
                miss_us.push(took);
            } else {
                hit_us.push(took);
            }
        }
        let hits = hit_us.len();
        let s = stats(&mut sel);
        let (h, m) = (stats(&mut hit_us), stats(&mut miss_us));
        println!(
            "[Select {tag}] hits={hits}/200 | p50={:7.2}µs p95={:7.2}µs p99={:7.2}µs max={:7.2}µs mean={:7.2}µs | hit p50={:.2} p95={:.2} | miss p50={:.2} p95={:.2}",
            s.p50, s.p95, s.p99, s.max, s.mean, h.p50, h.p95, m.p50, m.p95
        );
    }

    fn read_rss_mb() -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("VmRSS:"))
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|kb| kb.parse::<f64>().ok())
            })
            .map_or(0.0, |kb| kb / 1024.0)
    }

    fn run_hospital_bvh_17k(serial: bool) -> Result<(), Error> {
        println!(
            "\n================ SUITE 7: CPU-BVH + OSNAP + SELECTION (17,236-PART HOSPITAL) ================"
        );
        let path = fixture("hospital-opaque.iltmesh");
        if !path.exists() {
            println!("[BVH 17k] skipped: {} not found", path.display());
            return Ok(());
        }
        let rss_base = read_rss_mb();
        let fixture = crate::assembly_fixture::load(&path)?;
        let center = fixture.bounds.center().ok_or("fixture has empty bounds")?;
        let radius = fixture.bounds.radius() * 2.0;
        let tris = fixture.triangles as f64 / 1e6;
        let rss_loaded = read_rss_mb();

        if serial {
            let t0 = Instant::now();
            let mut bvh = iletki::SceneBvh::new();
            for (slot, m) in fixture.meshes.into_iter().enumerate() {
                let blas = std::sync::Arc::new(iletki::triangle_bvh_from_mesh3d(&m));
                bvh.set_instance(slot, m.origin, true, blas);
            }
            bvh.ensure_built();
            println!(
                "[BVH 17k/{tris:.2}M eager] build+tlas={:.1}ms | bvh_mem={:.1}MB | rss_base={rss_base:.1}MB rss_loaded={rss_loaded:.1}MB rss_after={:.1}MB",
                ms(t0),
                bvh.memory_bytes() as f64 / (1024.0 * 1024.0),
                read_rss_mb()
            );
            return Ok(());
        }

        let cam = Camera::perspective_3d(
            center + Vec3::new(0.0, -radius, radius * 0.65),
            center,
            Vec3::Z,
            55.0_f64.to_radians(),
            radius / 1500.0,
        );
        let mut scene = Scene3DLayer::new(1);
        for m in fixture.meshes {
            let _ = scene.insert(m);
        }
        let t_enable = Instant::now();
        scene.set_cpu_bvh_enabled(true);
        let enable_ms = ms(t_enable);
        let snap_cfg = SnapConfig {
            mask: SnapMask::ALL,
            tolerance_px: 12.0,
            visible_only: true,
            ..SnapConfig::default()
        };
        let bvh = scene.cpu_bvh_mut().ok_or("CPU BVH is not enabled")?;
        let pending = bvh.pending_blas_count();
        let t_first = Instant::now();
        let first = snap_scene(
            bvh,
            &cam,
            Vec2::new(f64::from(WIDTH) * 0.5, f64::from(HEIGHT) * 0.5),
            Vec2::new(f64::from(WIDTH), f64::from(HEIGHT)),
            snap_cfg,
        );
        println!(
            "[BVH Lazy Enable] set_cpu_bvh_enabled={enable_ms:.2}ms pending={pending} | first_snap={:.2}ms hit={} built={}",
            ms(t_first),
            first.is_some(),
            bvh.built_blas_count()
        );
        let t_all = Instant::now();
        bvh.build_all_blas();
        println!(
            "[BVH 17k/{tris:.2}M] build_all_blas={:.1}ms | bvh_mem={:.1}MB | rss_base={rss_base:.1}MB rss_loaded={rss_loaded:.1}MB rss_proc={:.1}MB",
            ms(t_all),
            bvh.memory_bytes() as f64 / (1024.0 * 1024.0),
            read_rss_mb()
        );
        query_suite(bvh, &cam, "17k", (460.0, 240.0, 40.0, 30.0));
        Ok(())
    }

    pub(crate) fn run() -> Result<(), Error> {
        let suite = std::env::args().nth(1).unwrap_or_else(|| "all".into());
        match suite.as_str() {
            "cpu_io" => return run_cpu_io(),
            "bvh17k" => return run_hospital_bvh_17k(false),
            "bvh17k-serial" => return run_hospital_bvh_17k(true),
            _ => {}
        }
        let gpu = Gpu::new()?;
        match suite.as_str() {
            "scale3d" => run_scale3d(&gpu, false),
            "ultra3d" => run_scale3d(&gpu, true),
            "instancing" => run_instancing(&gpu),
            "cad2d" => run_cad2d(&gpu),
            "lidar" => run_lidar(&gpu),
            "pbr" => run_pbr(&gpu),
            "all" => {
                run_scale3d(&gpu, false)?;
                run_instancing(&gpu)?;
                run_cad2d(&gpu)?;
                run_lidar(&gpu)?;
                run_pbr(&gpu)
            }
            other => Err(format!("unknown suite `{other}`").into()),
        }
    }
}
