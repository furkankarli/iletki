//! iletki adapter of the cross-library comparison (`docs/benchmarks/repro/compare.sh`).
//!
//! Runs one job written by the orchestrator: loads the shared dataset through the public
//! `iletki` API exactly like an application would, then measures time-to-first-pixel, per-frame
//! synchronized latency, pipelined throughput, and writes a screenshot for visual validation.
//!
//! ```text
//! cargo run --release --locked -p iletki --features cad2d,cad3d,points,io \
//!     --example compare_bench -- <job.txt>
//! ```
//!
//! The job file is `key=value` lines (see `docs/benchmarks/repro/compare/README.md`). Adapter
//! selection: `COMPARE_GPU_MATCH=<substring of the adapter name>` (plus the Vulkan ICD the
//! orchestrator sets). Built without `profiling` on purpose: timing runs carry no query overhead.
//!
//! Attribution: build with `--features profiling` and set `PROFILE_PASSES=<n>` to print, after
//! the screenshot, the median GPU pass and CPU scope timings of `n` extra frames that follow
//! the camera path. Keep such builds apart from timing runs.

#![allow(clippy::print_stdout, clippy::print_stderr)]

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use iletki::gpu::{DepthPrepass, wgpu};
    use iletki::{
        Camera, DrawStyle2D, Mesh2D, PickId, Plane, PointCloud3DLayer, PointCloudConfig,
        PointShape, Scene2DLayer, Scene3DLayer, SectionCapConfig, UploadBudget, Vec2, Vec3,
        ViewportConfig, ViewportHost, ViewportLayer, ViewportMode, insert_imported_point_cloud,
        insert_imported_scene_3d, load_glb_bytes, load_las_bytes, order_to_depth,
    };
    use std::collections::{HashMap, VecDeque};
    use std::fmt::Write as _;
    use std::future::Future;
    use std::io::Write as _;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use std::time::Instant;

    type Error = Box<dyn std::error::Error>;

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

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    struct Job(HashMap<String, String>);

    impl Job {
        fn load(path: &str) -> Result<Self, Error> {
            let text = std::fs::read_to_string(path)?;
            let map = text
                .lines()
                .filter(|l| !l.trim_start().starts_with('#'))
                .filter_map(|l| l.split_once('='))
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect();
            Ok(Self(map))
        }

        fn str(&self, key: &str) -> Result<&str, Error> {
            self.0
                .get(key)
                .map(String::as_str)
                .ok_or_else(|| format!("job is missing `{key}`").into())
        }

        fn num<T: std::str::FromStr>(&self, key: &str) -> Result<T, Error> {
            self.str(key)?
                .parse()
                .map_err(|_| format!("job key `{key}` is not a number").into())
        }

        fn rgba(&self, key: &str) -> Result<[u8; 4], Error> {
            let v: Vec<u8> = self
                .str(key)?
                .split(',')
                .map(|s| s.trim().parse::<u8>())
                .collect::<Result<_, _>>()?;
            match v.as_slice() {
                [r, g, b, a] => Ok([*r, *g, *b, *a]),
                _ => Err(format!("job key `{key}` needs r,g,b,a").into()),
            }
        }
    }

    fn load_cameras(path: &str, height_px: f64) -> Result<Vec<Camera>, Error> {
        let mut out = Vec::new();
        for line in std::fs::read_to_string(path)?.lines() {
            if line.trim_start().starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let kind = it.next().unwrap_or("#");
            let v: Vec<f64> = it.map(str::parse).collect::<Result<_, _>>()?;
            match (kind, v.as_slice()) {
                ("persp", [ex, ey, ez, tx, ty, tz, ux, uy, uz, fovy, near, _far]) => {
                    out.push(Camera::perspective_3d(
                        Vec3::new(*ex, *ey, *ez),
                        Vec3::new(*tx, *ty, *tz),
                        Vec3::new(*ux, *uy, *uz),
                        fovy.to_radians(),
                        *near,
                    ));
                }
                ("ortho", [cx, cy, half_h]) => {
                    out.push(Camera::ortho_2d(
                        Vec2::new(*cx, *cy),
                        0.5 * height_px / half_h,
                    ));
                }
                (k, _) => return Err(format!("bad camera line kind `{k}`").into()),
            }
        }
        if out.is_empty() {
            return Err("camera file has no poses".into());
        }
        Ok(out)
    }

    struct Gpu {
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: String,
    }

    impl Gpu {
        fn new() -> Result<Self, Error> {
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let wanted = std::env::var("COMPARE_GPU_MATCH").unwrap_or_default();
            let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::all()));
            let adapter = adapters
                .into_iter()
                .filter(|a| a.get_info().name.contains(&wanted))
                .max_by_key(|a| match a.get_info().device_type {
                    wgpu::DeviceType::DiscreteGpu => 3,
                    wgpu::DeviceType::IntegratedGpu => 2,
                    wgpu::DeviceType::Cpu => 0,
                    _ => 1,
                })
                .ok_or_else(|| format!("no adapter matching `{wanted}`"))?;
            let info = adapter.get_info();
            let renderer = format!(
                "{} ({:?}; {} {})",
                info.name, info.backend, info.driver, info.driver_info
            );
            #[cfg_attr(not(feature = "profiling"), allow(unused_mut))]
            let mut wanted = ViewportHost::recommended_features(&adapter);
            #[cfg(feature = "profiling")]
            if std::env::var_os("PROFILE_PASSES").is_some() {
                wanted |= wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY;
            }
            let features = adapter.features() & wanted;
            let mut limits = adapter.limits();
            limits.max_buffer_size = limits.max_buffer_size.min(2_147_483_648);
            limits.max_storage_buffer_binding_size =
                limits.max_storage_buffer_binding_size.min(2_147_483_648);
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("compare_bench"),
                required_features: features,
                required_limits: limits,
                ..Default::default()
            }))?;
            Ok(Self {
                adapter,
                device,
                queue,
                renderer,
            })
        }

        fn submit(
            &self,
            host: &mut ViewportHost,
            layers: &mut [&mut dyn ViewportLayer<()>],
        ) -> wgpu::SubmissionIndex {
            let mut enc = self.device.create_command_encoder(&Default::default());
            host.render_to_texture(&self.device, &self.queue, &mut enc, &(), layers);
            self.queue.submit([enc.finish()])
        }

        fn wait(&self, idx: wgpu::SubmissionIndex) {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(idx),
                timeout: None,
            });
        }
    }

    struct Out {
        file: std::fs::File,
        prefix: String,
    }

    impl Out {
        fn row(&mut self, phase: &str, frame: i64, ms: f64, extra: &str) -> Result<(), Error> {
            writeln!(self.file, "{},{phase},{frame},{ms:.6},{extra}", self.prefix)?;
            Ok(())
        }
    }

    /// The loaded scene: one boxed layer the measurement loops render.
    enum Scene {
        D2(Box<Scene2DLayer>),
        D3(Box<Scene3DLayer>),
        Points(Box<PointCloud3DLayer>),
    }

    impl Scene {
        fn layer(&mut self) -> &mut dyn ViewportLayer<()> {
            match self {
                Self::D2(l) => l.as_mut(),
                Self::D3(l) => l.as_mut(),
                Self::Points(l) => l.as_mut(),
            }
        }
    }

    fn read_seg2(bytes: &[u8]) -> Result<Vec<[f64; 4]>, Error> {
        let (magic, rest) = bytes.split_at_checked(8).ok_or("seg2 too short")?;
        if magic != b"ILSEG2\0\0" {
            return Err("not a seg2 file".into());
        }
        let (count, body) = rest.split_at_checked(8).ok_or("seg2 too short")?;
        let count = usize::try_from(u64::from_le_bytes(count.try_into()?))?;
        let need = count.checked_mul(32).ok_or("seg2 count overflow")?;
        let body = body.get(..need).ok_or("seg2 truncated")?;
        let mut out = Vec::with_capacity(count);
        for rec in body.as_chunks::<32>().0 {
            let mut v = [0.0_f64; 4];
            for (dst, src) in v.iter_mut().zip(rec.as_chunks::<8>().0) {
                *dst = f64::from_le_bytes(*src);
            }
            out.push(v);
        }
        Ok(out)
    }

    /// File read -> parse -> scene build. The caller times this plus the first frame as TTFP.
    fn load_scene(gpu: &Gpu, job: &Job) -> Result<(Scene, String), Error> {
        let path = job.str("dataset")?;
        let bytes = std::fs::read(path)?;
        match job.str("suite")? {
            "2d" => {
                let segs = read_seg2(&bytes)?;
                drop(bytes);
                let style = DrawStyle2D::new(
                    job.rgba("style.line_rgba8")?,
                    false,
                    order_to_depth(10, 100),
                    PickId::NONE,
                );
                let mut mesh = Mesh2D {
                    lines: Vec::with_capacity(segs.len() * 2),
                    ..Default::default()
                };
                for [x0, y0, x1, y1] in &segs {
                    mesh.push_line(Vec2::new(*x0, *y0), Vec2::new(*x1, *y1), style);
                }
                // Recommended path for large static drawings: spatial tiles (pixel-identical).
                mesh.optimize_spatial();
                let mut layer = Scene2DLayer::new(1);
                layer.upload_static_mesh(&gpu.device, &gpu.queue, &mesh);
                Ok((
                    Scene::D2(Box::new(layer)),
                    format!("segments={}", segs.len()),
                ))
            }
            "3d" => {
                let t = Instant::now();
                let imported = load_glb_bytes(&bytes)?;
                let parse_ms = ms(t);
                drop(bytes);
                let mut layer = Scene3DLayer::new(1);
                if job.str("style.backface_culling").unwrap_or("false") == "true" {
                    layer.set_backface_culling(true);
                }
                let t = Instant::now();
                let ids = insert_imported_scene_3d(&mut layer, &imported, 1);
                let insert_ms = ms(t);
                let info = format!(
                    "meshes={};triangles={};parse_ms={parse_ms:.1};insert_ms={insert_ms:.1}",
                    ids.len(),
                    imported.total_triangles()
                );
                Ok((Scene::D3(Box::new(layer)), info))
            }
            "points" => {
                let cloud = load_las_bytes(&bytes)?;
                drop(bytes);
                let mut layer = PointCloud3DLayer::new(10);
                // Defaults match the workload: round splats, 3 px, no LOD budget. The optional,
                // iletki-only `style.iletki_point_shape` (`circle`, `disc`, `square`) compares
                // splat styles; published comparisons keep the default antialiased circle.
                let shape = match job.str("style.iletki_point_shape").unwrap_or("circle") {
                    "circle" => PointShape::Circle,
                    "disc" => PointShape::Disc,
                    "square" => PointShape::Square,
                    other => return Err(format!("unknown point shape `{other}`").into()),
                };
                layer.set_config(PointCloudConfig {
                    shape,
                    ..PointCloudConfig::default()
                });
                let _ = insert_imported_point_cloud(&mut layer, &cloud, None);
                Ok((
                    Scene::Points(Box::new(layer)),
                    format!("points={}", cloud.points.len()),
                ))
            }
            other => Err(format!("unknown suite `{other}`").into()),
        }
    }

    fn write_ppm(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<(), Error> {
        let mut out = Vec::with_capacity(32 + rgba.len() / 4 * 3);
        out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
        for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
            out.extend_from_slice(&[r, g, b]);
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    pub(super) fn run() -> Result<(), Error> {
        let job_path = std::env::args()
            .nth(1)
            .ok_or("usage: compare_bench <job.txt>")?;
        let job = Job::load(&job_path)?;
        let width: u32 = job.num("width")?;
        let height: u32 = job.num("height")?;
        let msaa: u32 = job.num("msaa")?;
        let warmup: usize = job.num("warmup")?;
        let frames: usize = job.num("frames")?;
        let tp_frames: usize = job.num("throughput_frames")?;
        let in_flight: usize = job.num("frames_in_flight")?;
        let shot_frame: usize = job.num("screenshot_frame")?;
        let bg = job.rgba("background_rgba8")?;
        let cams = load_cameras(job.str("cameras")?, f64::from(height))?;
        let cam = |i: usize| -> Result<Camera, Error> {
            Ok(cams.get(i % cams.len()).ok_or("camera index")?.clone())
        };

        let gpu = Gpu::new()?;
        println!("RENDERER: {}", gpu.renderer);
        let mut out = Out {
            file: std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(job.str("out_csv")?)?,
            prefix: format!(
                "iletki,{},\"{}\",{},{}",
                env!("CARGO_PKG_VERSION"),
                gpu.renderer.replace('"', "'"),
                job.str("scenario")?,
                job.str("run")?
            ),
        };

        // Context and viewport exist before the clock starts, as in every adapter: TTFP covers
        // what opening a model costs in a running application.
        // `Rgba8Unorm` output stores the clear color as given, so sRGB8 maps 1:1.
        let unorm = |c: u8| f64::from(c) / 255.0;
        let mut host = ViewportHost::new_with_adapter(
            &gpu.device,
            &gpu.adapter,
            ViewportConfig {
                color_format: wgpu::TextureFormat::Rgba8Unorm,
                msaa_samples: msaa,
                mode: ViewportMode::Continuous,
                initial_px: [width, height],
                upload_budget: UploadBudget::UNLIMITED,
                clear_color: [unorm(bg[0]), unorm(bg[1]), unorm(bg[2]), 1.0],
                ..ViewportConfig::default()
            },
        )?;
        // Optional `depth_prepass = auto | on | off` (default `auto`).
        host.set_depth_prepass(match job.0.get("depth_prepass").map(String::as_str) {
            None | Some("auto") => DepthPrepass::Auto,
            Some("on") => DepthPrepass::On,
            Some("off") => DepthPrepass::Off,
            Some(other) => return Err(format!("bad depth_prepass `{other}`").into()),
        });

        let t0 = Instant::now();
        let (mut scene, info) = load_scene(&gpu, &job)?;
        let load_ms = ms(t0);
        // Optional, iletki-only `style.iletki_section = none | plane | caps`: one oblique clip
        // plane through the model's center, with solid section caps for `caps`.
        let section: Vec<Plane> = match (
            job.str("style.iletki_section").unwrap_or("none"),
            &mut scene,
        ) {
            ("none", _) => Vec::new(),
            (kind @ ("plane" | "caps"), Scene::D3(layer)) => {
                if kind == "caps" {
                    layer.set_section_caps(SectionCapConfig::solid([0.85, 0.55, 0.2, 1.0]));
                }
                let center = layer.world_bounds().center().ok_or("empty scene")?;
                vec![Plane::from_normal_point(Vec3::new(1.0, 0.35, 0.2), center).ok_or("plane")?]
            }
            (other, _) => return Err(format!("bad style.iletki_section `{other}`").into()),
        };
        let cam = |i: usize| -> Result<Camera, Error> {
            let mut camera = cam(i)?;
            camera.set_clip_planes(&section);
            Ok(camera)
        };
        *host.camera_mut() = cam(0)?;
        let sub = gpu.submit(&mut host, &mut [scene.layer()]);
        gpu.wait(sub);
        let ttfp = ms(t0);
        out.row("load", -1, load_ms, &info)?;
        out.row("ttfp", -1, ttfp, &info)?;

        for i in 0..warmup {
            *host.camera_mut() = cam(i)?;
            let sub = gpu.submit(&mut host, &mut [scene.layer()]);
            gpu.wait(sub);
        }
        let mut lines = String::new();
        let mut cpu_total = 0.0;
        for i in 0..frames {
            *host.camera_mut() = cam(warmup + i)?;
            let t = Instant::now();
            let sub = gpu.submit(&mut host, &mut [scene.layer()]);
            let cpu = ms(t);
            gpu.wait(sub);
            let wall = ms(t);
            cpu_total += cpu;
            let _ = writeln!(lines, "{},frame,{i},{wall:.6},cpu_ms={cpu:.6}", out.prefix);
        }
        out.file.write_all(lines.as_bytes())?;

        let mut pending = VecDeque::with_capacity(in_flight + 1);
        let t = Instant::now();
        for i in 0..tp_frames {
            *host.camera_mut() = cam(i)?;
            pending.push_back(gpu.submit(&mut host, &mut [scene.layer()]));
            if pending.len() > in_flight.max(1)
                && let Some(idx) = pending.pop_front()
            {
                gpu.wait(idx);
            }
        }
        if let Some(idx) = pending.pop_back() {
            gpu.wait(idx);
        }
        let total = ms(t);
        out.row(
            "throughput",
            -1,
            total / tp_frames.max(1) as f64,
            &format!("frames={tp_frames};in_flight={in_flight};total_ms={total:.3}"),
        )?;

        *host.camera_mut() = cam(shot_frame)?;
        let sub = gpu.submit(&mut host, &mut [scene.layer()]);
        gpu.wait(sub);
        let img = host.readback_rgba_blocking(&gpu.device, &gpu.queue)?;
        let shot = format!("{}.ppm", job.str("shot")?);
        write_ppm(&shot, img.width, img.height, &img.pixels)?;
        // Live GPU allocations, where the backend reports them (Vulkan, DX12).
        let gpu_mb = gpu
            .device
            .generate_allocator_report()
            .map_or(-1.0, |r| r.total_allocated_bytes as f64 / (1024.0 * 1024.0));
        println!(
            "[iletki {}] ttfp={ttfp:.1}ms load={load_ms:.1}ms cpu_avg={:.3}ms prepass={} gpu_alloc={gpu_mb:.1}MB shot={shot}",
            job.str("scenario")?,
            cpu_total / frames.max(1) as f64,
            host.depth_prepass_active()
        );
        #[cfg(feature = "profiling")]
        profile(&gpu, &mut host, &mut scene, &cam, warmup)?;
        Ok(())
    }

    /// Prints median GPU pass and CPU scope timings of `PROFILE_PASSES` frames (see module docs).
    #[cfg(feature = "profiling")]
    fn profile(
        gpu: &Gpu,
        host: &mut ViewportHost,
        scene: &mut Scene,
        cam: &dyn Fn(usize) -> Result<Camera, Error>,
        first: usize,
    ) -> Result<(), Error> {
        let Some(count) = std::env::var("PROFILE_PASSES")
            .ok()
            .map(|raw| raw.parse::<usize>().unwrap_or(1).max(1))
        else {
            return Ok(());
        };
        let mut rows: [Vec<(&'static str, Vec<f64>)>; 2] = [Vec::new(), Vec::new()];
        let mut counters = Vec::new();
        for i in 0..count {
            *host.camera_mut() = cam(first + i)?;
            iletki::gpu::profiling::begin(&gpu.device);
            let sub = gpu.submit(host, &mut [scene.layer()]);
            gpu.wait(sub);
            let cap = iletki::gpu::profiling::finish(&gpu.device, &gpu.queue)?;
            for (into, timings) in rows.iter_mut().zip([cap.gpu, cap.cpu]) {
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
        for (kind, timings) in ["GPU", "CPU"].into_iter().zip(rows) {
            let cells: Vec<String> = timings
                .into_iter()
                .map(|(label, mut samples)| {
                    samples.sort_by(f64::total_cmp);
                    let median = samples.get(samples.len() / 2).copied().unwrap_or(0.0);
                    format!("{label}={median:.3}ms")
                })
                .collect();
            println!("[PROFILE {kind} median of {count}] {}", cells.join(" | "));
        }
        if !counters.is_empty() {
            let cells: Vec<String> = counters.iter().map(|(n, v)| format!("{n}={v}")).collect();
            println!("[PROFILE CNT last frame] {}", cells.join(" | "));
        }
        Ok(())
    }
}
