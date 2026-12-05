//! Headless benchmark for rendering and picking thousands of independently stored 3D chunks.
//!
//! Run with `cargo run --release --locked -p iletki --features profiling --example assembly_bench
//! -- <output-dir> <variant> <run>`. Set `ILETKI_PRIMARY_ONLY=1` to run the acceptance fixture.
//! Set `ILETKI_ASSEMBLY_CASE=20000/wide` to isolate a particular size and view.
//! Set `ILETKI_ASSEMBLY_MESH` to load a tessellated model fixture instead of the synthetic grid.
//! Set `ILETKI_ASSEMBLY_PRESET=cad` to draw with the full CAD look preset (see `apply_look`).

#![allow(clippy::print_stderr)]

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
    use iletki::gpu::{RgbaImage, profiling, wgpu};
    use iletki::{
        Camera, Chunk3DId, ContactShadowConfig, DiagnosticView, EdgeDash, EdgeStyle,
        GroundShadowConfig, GtaoConfig, HiddenEdgeStyle, Mesh3D, PickHit, PickId, Plane,
        Scene3DLayer, SceneLighting, SectionCapColors, SectionCapConfig, SectionCapPattern,
        SilhouetteConfig, Vec3, ViewportConfig, ViewportHost, VisualStyle,
    };
    use std::fs::{self, File};
    use std::future::Future;
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use std::time::Instant;

    type Error = Box<dyn std::error::Error>;
    const SIZE: [u32; 2] = [1024, 768];
    const ORBIT_PERIOD: u32 = 30;
    const WARMUP: u32 = 60;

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

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Style {
        Faces,
        Edges,
        Section,
    }

    /// `ILETKI_ASSEMBLY_PRESET=cad` turns on the full CAD look preset at once.
    fn cad_preset() -> Result<bool, Error> {
        match std::env::var("ILETKI_ASSEMBLY_PRESET").as_deref() {
            Err(_) => Ok(false),
            Ok("cad") => Ok(true),
            Ok(_) => Err("expected cad for ILETKI_ASSEMBLY_PRESET".into()),
        }
    }

    /// The value of a look switch: unset falls back to the preset (`Some("")` when it is on), and
    /// `0` turns the part off, so `ILETKI_ASSEMBLY_SILHOUETTE=0` drops it from the preset.
    fn knob(name: &str, preset: bool) -> Option<String> {
        match std::env::var(name) {
            Ok(value) if value == "0" => None,
            Ok(value) => Some(value),
            Err(_) => preset.then(String::new),
        }
    }

    impl Style {
        fn from_env() -> Result<Self, Error> {
            match std::env::var("ILETKI_ASSEMBLY_STYLE").as_deref() {
                Err(_) if cad_preset()? => Ok(Self::Section),
                Err(_) | Ok("faces") => Ok(Self::Faces),
                Ok("edges") => Ok(Self::Edges),
                Ok("edges-section") => Ok(Self::Section),
                _ => Err("expected faces, edges or edges-section".into()),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Case {
        chunks: u32,
        view: &'static str,
        model: Option<(Vec3, f64)>,
        style: Style,
    }

    impl Case {
        fn primary(self) -> bool {
            self.chunks == 4_000 && self.view == "near"
        }

        fn acceptance_wide(self) -> bool {
            matches!(self.chunks, 20_000 | 100_000)
                && matches!(self.view, "wide" | "split" | "wide-dual")
        }

        fn camera(self, frame: u32, secondary: bool) -> Camera {
            let mut camera = self.orbit_camera(frame, secondary);
            if self.style == Style::Section {
                let center = self.model.map_or(
                    Vec3::new(63.0, f64::from(self.chunks.div_ceil(64)), 0.0),
                    |model| model.0,
                );
                let angle = f64::from(frame % ORBIT_PERIOD) * std::f64::consts::TAU
                    / f64::from(ORBIT_PERIOD);
                if let Some(plane) =
                    Plane::from_normal_point(Vec3::new(angle.sin(), angle.cos(), 0.15), center)
                {
                    camera.set_clip_planes(&[plane]);
                }
            }
            camera
        }

        fn orbit_camera(self, frame: u32, secondary: bool) -> Camera {
            let angle =
                f64::from(frame % ORBIT_PERIOD) * std::f64::consts::TAU / f64::from(ORBIT_PERIOD);
            if let Some((focus, radius)) = self.model {
                if secondary {
                    return Camera::ortho_3d(
                        focus + Vec3::Z * radius,
                        focus,
                        Vec3::Y,
                        radius,
                        radius / 1500.0,
                        radius * 3.0,
                    );
                }
                let eye =
                    focus + Vec3::new(radius * angle.sin(), -radius * angle.cos(), radius * 0.65);
                return Camera::perspective_3d(
                    eye,
                    focus,
                    Vec3::Z,
                    55_f64.to_radians(),
                    radius / 1500.0,
                );
            }
            let focus = Vec3::new(30.0, 4.0, 0.8);
            if matches!(self.view, "wide" | "split" | "wide-dual") {
                let half_y = f64::from(self.chunks.div_ceil(64));
                let focus = Vec3::new(63.0, half_y, 0.8);
                let radius = half_y.max(64.0) * 2.0;
                if secondary {
                    return Camera::ortho_3d(
                        focus + Vec3::Z * radius,
                        focus,
                        Vec3::Y,
                        radius,
                        0.05,
                        radius * 3.0,
                    );
                }
                let eye = focus + Vec3::new(radius * angle.sin(), -radius * angle.cos(), radius);
                return Camera::perspective_3d(eye, focus, Vec3::Z, 55_f64.to_radians(), 0.05);
            }
            if secondary {
                Camera::ortho_3d(focus + Vec3::Z * 15.0, focus, Vec3::Y, 16.0, 0.05, 100.0)
            } else {
                let eye = focus + Vec3::new(7.0 * angle.sin(), -7.0 * angle.cos(), 5.0);
                Camera::perspective_3d(eye, focus, Vec3::Z, 55_f64.to_radians(), 0.05)
            }
        }

        fn make_scene(
            self,
            batch: bool,
            pack_geometry: bool,
        ) -> (Scene3DLayer, Vec<(Chunk3DId, Vec3)>) {
            let mut scene = Scene3DLayer::new(1);
            scene.set_profile_batch_uniforms(batch);
            scene.set_profile_batch_geometry(pack_geometry);
            let mut edits = Vec::new();
            let mut order: Vec<_> = (0..self.chunks).collect();
            if std::env::var_os("ILETKI_ASSEMBLY_SHUFFLE").is_some() {
                // An odd multiplier permutes the keys and distributes nearby parts across slots.
                order.sort_unstable_by_key(|i| i.wrapping_mul(0x9e37_79b9));
            }
            for i in order {
                let x = f64::from(i % 64) * 2.0;
                let y = f64::from(i / 64) * 2.0;
                let origin = Vec3::new(x, y, 0.0);
                let mut mesh = Mesh3D::at_origin(origin);
                let min = Vec3::new(-0.6, -0.6, 0.0);
                let max = Vec3::new(0.6, 0.6, 1.6);
                let id = PickId::new(1, i + 1, 0);
                let color = [120, 170, 200, 255];
                if self.style == Style::Faces {
                    mesh.push_box(min, max, color, id, false);
                } else {
                    mesh.push_box_with_edges(min, max, color, [24, 32, 40, 160], id, false);
                }
                let id = scene.insert(mesh);
                if i % 100 == 0 {
                    edits.push((id, origin));
                }
            }
            (scene, edits)
        }
    }

    struct Gpu {
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    impl Gpu {
        fn new() -> Result<Self, Error> {
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let adapter = block_on(instance.request_adapter(&Default::default()))?;
            let mut required_features = adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY
                    | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
            if std::env::var_os("ILETKI_ASSEMBLY_SAMPLED_SECTION").is_none() {
                required_features |= adapter.features() & wgpu::Features::CLIP_DISTANCES;
            }
            if knob("ILETKI_ASSEMBLY_SECTION_CAPS", cad_preset()?).is_some() {
                required_features |= adapter.features() & wgpu::Features::DEPTH32FLOAT_STENCIL8;
            }
            if std::env::var_os("ILETKI_PROFILE").is_some() {
                // Timestamps inside passes split edge, splat and cascade draws; timing runs
                // leave the device exactly as before.
                required_features |=
                    adapter.features() & wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
            }
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features,
                ..Default::default()
            }))?;
            eprintln!(
                "{:?}; features: {:?}",
                adapter.get_info(),
                required_features
            );
            Ok(Self {
                adapter,
                device,
                queue,
            })
        }

        fn wait(&self, submission_index: wgpu::SubmissionIndex) -> Result<(), wgpu::PollError> {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: None,
            })?;
            Ok(())
        }
    }

    /// Resident and peak resident set size from `/proc/self/status`; empty where unavailable.
    fn process_memory() -> [String; 2] {
        let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
        ["VmRSS:", "VmHWM:"].map(|key| {
            status
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .and_then(|rest| rest.trim().strip_suffix("kB"))
                .and_then(|kib| kib.trim().parse::<u64>().ok())
                .map_or_else(String::new, |kib| (kib * 1024).to_string())
        })
    }

    fn hash_bytes(bytes: impl IntoIterator<Item = u8>) -> u64 {
        bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        })
    }

    fn hit_hash(hits: &[PickHit]) -> u64 {
        hash_bytes(hits.iter().flat_map(|hit| {
            let position = hit.world_pos.map(|pos| [pos.x, pos.y, pos.z]);
            hit.id
                .to_u64()
                .to_le_bytes()
                .into_iter()
                .chain(hit.depth.to_le_bytes())
                .chain([u8::from(position.is_some())])
                .chain(position.into_iter().flatten().flat_map(f64::to_le_bytes))
        }))
    }

    fn record_capture(
        file: &mut impl Write,
        label: &str,
        frame: u32,
        capture: profiling::Capture,
    ) -> std::io::Result<()> {
        for (name, time) in capture.cpu {
            writeln!(file, "{label},{frame},cpu,{name},{}", time.as_nanos())?;
        }
        for (name, time) in capture.gpu {
            writeln!(file, "{label},{frame},gpu,{name},{}", time.as_nanos())?;
        }
        for (name, count) in capture.counters {
            writeln!(file, "{label},{frame},count,{name},{count}")?;
        }
        Ok(())
    }

    struct Benchmark<'a> {
        gpu: &'a Gpu,
        samples: BufWriter<File>,
        profile: BufWriter<File>,
        memory: Option<BufWriter<File>>,
        images: Option<PathBuf>,
        run: u32,
        variant: String,
        size: [u32; 2],
    }

    impl Benchmark<'_> {
        fn run_case(
            &mut self,
            case: Case,
            mut scene: Scene3DLayer,
            edits: &[(Chunk3DId, Vec3)],
        ) -> Result<(), Error> {
            if std::env::var_os("ILETKI_ASSEMBLY_NO_SECTION_CULL").is_some() {
                scene.set_profile_section_culling(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_SECTION_GROUPS").is_some() {
                scene.set_profile_section_groups(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_SECTION_BRIDGING").is_some() {
                scene.set_profile_section_bridging(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_REPEATED_PAGES").is_some() {
                scene.set_profile_repeated_pages(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_INDEXED").is_some() {
                scene.set_profile_indexed_geometry(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_STORAGE").is_some() {
                scene.set_profile_storage_transforms(false);
            }
            if std::env::var_os("ILETKI_ASSEMBLY_NO_GPU_CULL").is_some() {
                scene.set_profile_gpu_culling(false);
            }
            self.record_memory(case, "before-targets")?;
            let host = |initial_px| {
                ViewportHost::new_with_adapter(
                    &self.gpu.device,
                    &self.gpu.adapter,
                    ViewportConfig {
                        initial_px,
                        ..Default::default()
                    },
                )
            };
            let [width, height] = self.size;
            let split = case.view == "split";
            if split && width < 2 {
                return Err("split benchmark requires at least two pixels of width".into());
            }
            let left = if split { width / 2 } else { width };
            let right = if split { width - left } else { width };
            let mut main = host([right, height])?;
            let mut second = matches!(case.view, "dual" | "split" | "wide-dual")
                .then(|| host([left, height]))
                .transpose()?;
            *main.camera_mut() = case.camera(0, false);
            if let Some(second) = second.as_mut() {
                *second.camera_mut() = case.camera(0, true);
            }
            self.orbit(case, &mut scene, &mut main, &mut second, edits)?;
            self.record_memory(case, "after-orbit")?;
            if (case.primary() || case.model.is_some() || case.chunks == 100_000)
                && self.variant != "visibility-only"
                && std::env::var_os("ILETKI_ASSEMBLY_ORBIT_ONLY").is_none()
            {
                self.picking(case, &mut scene, &mut main)?;
            }
            self.record_memory(case, "after-pick")?;
            drop(second);
            drop(main);
            drop(scene);
            if self.memory.is_some() {
                self.gpu.wait(self.gpu.queue.submit([]))?;
                self.record_memory(case, "closed")?;
            }
            self.samples.flush()?;
            self.profile.flush()?;
            if let Some(memory) = &mut self.memory {
                memory.flush()?;
            }
            Ok(())
        }

        fn record_memory(&mut self, case: Case, stage: &str) -> std::io::Result<()> {
            let Some(output) = &mut self.memory else {
                return Ok(());
            };
            let (allocated, reserved) = self.gpu.device.generate_allocator_report().map_or_else(
                || (String::new(), String::new()),
                |report| {
                    (
                        report.total_allocated_bytes.to_string(),
                        report.total_reserved_bytes.to_string(),
                    )
                },
            );
            let [rss, peak] = process_memory();
            writeln!(
                output,
                "{},{},{stage},{allocated},{reserved},{rss},{peak}",
                case.chunks, case.view
            )
        }

        fn orbit(
            &mut self,
            case: Case,
            scene: &mut Scene3DLayer,
            main: &mut ViewportHost,
            second: &mut Option<ViewportHost>,
            edits: &[(Chunk3DId, Vec3)],
        ) -> Result<(), Error> {
            let gpu = self.gpu;
            // A profiled first frame pays for its timestamp queries: its timings get their own
            // names so they never mix with those of timing runs.
            let profile_load = std::env::var_os("ILETKI_PROFILE").is_some();
            let (first_name, complete_name) = if profile_load {
                ("first-frame-profiled", "streaming-complete-profiled")
            } else {
                ("first-frame", "streaming-complete")
            };
            let stream_start = Instant::now();
            for frame in 0..=case.chunks {
                if frame == 0 && profile_load {
                    profiling::begin(&gpu.device);
                }
                let start = Instant::now();
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let mut streaming = main
                    .render_to_texture(&gpu.device, &gpu.queue, &mut encoder, &(), &mut [scene])
                    .stats
                    .streaming_pending;
                if let Some(second) = second.as_mut() {
                    streaming |= second
                        .render_to_texture(&gpu.device, &gpu.queue, &mut encoder, &(), &mut [scene])
                        .stats
                        .streaming_pending;
                }
                let commands = encoder.finish();
                // `cpu_ms` is preparation and encoding; the rest of `wall_ms` waits for the GPU.
                let encode = elapsed_ms(start);
                gpu.wait(gpu.queue.submit([commands]))?;
                if frame == 0 {
                    self.record(case, first_name, frame, encode, elapsed_ms(start), "")?;
                    if profile_load {
                        let capture = profiling::finish(&gpu.device, &gpu.queue)?;
                        record_capture(&mut self.profile, "first-frame", frame, capture)?;
                    }
                    self.record_memory(case, "first-frame")?;
                }
                if !streaming {
                    self.record(
                        case,
                        complete_name,
                        frame,
                        0.0,
                        elapsed_ms(stream_start),
                        "",
                    )?;
                    self.record_memory(case, "streaming-complete")?;
                    break;
                }
                if frame == case.chunks {
                    return Err("scene is still streaming after preparation".into());
                }
            }
            let long = case.primary() || case.acceptance_wide() || case.model.is_some();
            let samples = if long { 360 } else { 60 };
            let profile = std::env::var_os("ILETKI_PROFILE").is_some() && long;
            let traces = match (profile, case.style) {
                (true, Style::Section) => ORBIT_PERIOD,
                (true, _) => 8,
                (false, _) => 0,
            };
            let signatures =
                self.images.is_some() || std::env::var_os("ILETKI_ASSEMBLY_SIGNATURES").is_some();
            let edit_scene = std::env::var_os("ILETKI_ASSEMBLY_EDITS").is_some();
            let edit_visibility = std::env::var_os("ILETKI_ASSEMBLY_VISIBILITY_EDITS").is_some();
            let overlap = std::env::var_os("ILETKI_ASSEMBLY_OVERLAP").is_some();
            // Every frame repaints the first orbit view (and section plane).
            let static_camera = std::env::var_os("ILETKI_ASSEMBLY_STATIC_CAMERA").is_some();
            let trace_end = WARMUP + samples + traces;
            let mut model_seen = false;
            for frame in 0..trace_end + if signatures { ORBIT_PERIOD } else { 0 } {
                let start = Instant::now();
                let edited = (edit_scene || edit_visibility) && frame % 6 == 0;
                if edited {
                    let toggled = frame % 12 == 0;
                    let delta = if toggled { 0.2 } else { 0.0 };
                    for &(id, origin) in edits {
                        if edit_scene {
                            scene.set_origin(id, origin + Vec3::X * delta);
                        }
                        if edit_visibility {
                            scene.set_visible(id, !toggled);
                        }
                    }
                }
                let view = if static_camera { 0 } else { frame };
                *main.camera_mut() = case.camera(view, false);
                if let Some(second) = second.as_mut() {
                    *second.camera_mut() = case.camera(view, true);
                }
                let trace = (WARMUP + samples..trace_end).contains(&frame);
                if trace {
                    profiling::begin(&gpu.device);
                }
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                main.render_to_texture(&gpu.device, &gpu.queue, &mut encoder, &(), &mut [scene]);
                if let Some(second) = second.as_mut() {
                    if overlap {
                        gpu.queue.submit([encoder.finish()]);
                        encoder = gpu.device.create_command_encoder(&Default::default());
                    }
                    second.render_to_texture(
                        &gpu.device,
                        &gpu.queue,
                        &mut encoder,
                        &(),
                        &mut [scene],
                    );
                }
                let commands = encoder.finish();
                let encode = elapsed_ms(start);
                gpu.wait(gpu.queue.submit([commands]))?;
                let wall = elapsed_ms(start);
                if trace {
                    let capture = profiling::finish(&gpu.device, &gpu.queue)?;
                    let label = if case.acceptance_wide() {
                        "orbit-20000-wide"
                    } else {
                        "orbit"
                    };
                    record_capture(&mut self.profile, label, frame, capture)?;
                } else if frame >= WARMUP {
                    let reference_frame = if signatures {
                        frame >= trace_end
                    } else {
                        frame == WARMUP
                    };
                    let signature = if reference_frame {
                        let image = main.readback_rgba_blocking(&gpu.device, &gpu.queue)?;
                        if case.model.is_some() && !model_seen {
                            model_seen = image.pixels.get(..4).is_some_and(|background| {
                                image
                                    .pixels
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .any(|pixel| pixel != background)
                            });
                        }
                        let phase = frame.saturating_sub(trace_end);
                        self.record_image(case, phase, "main", &image)?;
                        let hash = hash_bytes(image.pixels);
                        if let Some(second) = second.as_ref() {
                            let image = second.readback_rgba_blocking(&gpu.device, &gpu.queue)?;
                            self.record_image(case, phase, "second", &image)?;
                            format!("{hash:016x}/{:016x}", hash_bytes(image.pixels))
                        } else {
                            format!("{hash:016x}")
                        }
                    } else {
                        String::new()
                    };
                    if frame >= trace_end {
                        self.record(
                            case,
                            "image-signature",
                            frame - WARMUP,
                            0.0,
                            0.0,
                            &signature,
                        )?;
                    } else {
                        self.record(case, "orbit", frame - WARMUP, encode, wall, &signature)?;
                        if edited {
                            self.record(case, "edit-frame", frame - WARMUP, encode, wall, "")?;
                        }
                    }
                }
            }
            if case.model.is_some() && !model_seen {
                return Err("the model produced only uniform reference images".into());
            }
            Ok(())
        }

        fn record_image(
            &self,
            case: Case,
            phase: u32,
            view: &str,
            image: &RgbaImage,
        ) -> Result<(), Error> {
            let save_all = std::env::var_os("ILETKI_ASSEMBLY_ALL_IMAGES").is_some();
            if let Some(directory) = &self.images
                && (save_all || phase.is_multiple_of(10))
            {
                let filename = format!(
                    "{}-{}-{phase:02}-{view}-{}x{}.rgba",
                    case.chunks, case.view, image.width, image.height,
                );
                fs::write(directory.join(filename), &image.pixels)?;
            }
            Ok(())
        }

        fn picking(
            &mut self,
            case: Case,
            scene: &mut Scene3DLayer,
            main: &mut ViewportHost,
        ) -> Result<(), Error> {
            let gpu = self.gpu;
            *main.camera_mut() = case.camera(35, false);
            let samples = 360;
            let profile = std::env::var_os("ILETKI_PROFILE").is_some();
            let [x, y] = main.size().active_px.map(|dimension| dimension / 2);
            let click = [x.saturating_sub(2), y.saturating_sub(2), 5, 5];
            let marquee = [x.saturating_sub(128), y.saturating_sub(128), 256, 256];
            for (label, rect) in [("click", click), ("marquee", marquee), ("hover", click)] {
                for frame in 0..WARMUP + samples + if profile { 8 } else { 0 } {
                    let trace = frame >= WARMUP + samples;
                    if trace {
                        profiling::begin(&gpu.device);
                    }
                    let start = Instant::now();
                    let (submit, hits) = if label == "hover" {
                        // One in flight, with deterministic cursor displacement. Polling here
                        // measures readiness under load without tying it to a GUI refresh tick.
                        let [x, y, w, h] = rect;
                        let mut pending = main.begin_pick_rect(
                            &gpu.device,
                            &gpu.queue,
                            &(),
                            &mut [scene],
                            [x.saturating_add(frame % 11), y, w, h],
                        )?;
                        let submit = elapsed_ms(start);
                        let hits = loop {
                            match pending.try_read() {
                                Poll::Ready(hits) => break hits?,
                                Poll::Pending => std::thread::yield_now(),
                            }
                        };
                        (submit, hits)
                    } else {
                        (
                            0.0,
                            main.pick_rect_blocking(
                                &gpu.device,
                                &gpu.queue,
                                &(),
                                &mut [scene],
                                rect,
                            )?,
                        )
                    };
                    let wall = elapsed_ms(start);
                    if trace {
                        let capture = profiling::finish(&gpu.device, &gpu.queue)?;
                        record_capture(&mut self.profile, label, frame, capture)?;
                    } else if frame >= WARMUP {
                        self.record(
                            case,
                            label,
                            frame - WARMUP,
                            submit,
                            wall,
                            &format!("{:016x}", hit_hash(&hits)),
                        )?;
                    }
                }
            }
            if main.supports_color_frame_selection(&gpu.device) {
                let preview_samples = 120u32;
                let [mx, my, mw, mh] = marquee;
                for (label, moving) in [
                    ("marquee-preview-static", false),
                    ("marquee-preview-moving", true),
                ] {
                    *main.camera_mut() = case.camera(35, false);
                    for frame in 0..WARMUP + preview_samples + if profile { 8 } else { 0 } {
                        let trace = frame >= WARMUP + preview_samples;
                        if trace {
                            profiling::begin(&gpu.device);
                        }
                        if moving {
                            *main.camera_mut() = case.camera(35 + frame, false);
                        }
                        let shift = frame % 17;
                        let rect = [mx.saturating_add(shift), my, mw, mh];
                        let start = Instant::now();
                        main.set_color_frame_selection_rect(Some(rect));
                        let mut encoder = gpu.device.create_command_encoder(&Default::default());
                        main.render_to_texture(
                            &gpu.device,
                            &gpu.queue,
                            &mut encoder,
                            &(),
                            &mut [scene],
                        );
                        let commands = encoder.finish();
                        let encode = elapsed_ms(start);
                        gpu.queue.submit([commands]);
                        let slots = if let Some(mut pending) =
                            main.take_color_frame_selection_preview(&gpu.device)
                        {
                            loop {
                                match pending.try_read() {
                                    Poll::Ready(res) => break res?,
                                    Poll::Pending => std::thread::yield_now(),
                                }
                            }
                        } else {
                            Vec::new()
                        };
                        let wall = elapsed_ms(start);
                        if trace {
                            let capture = profiling::finish(&gpu.device, &gpu.queue)?;
                            record_capture(&mut self.profile, label, frame, capture)?;
                        } else if frame >= WARMUP {
                            let sig = hash_bytes(slots.iter().flat_map(|s| s.to_le_bytes()));
                            self.record(
                                case,
                                label,
                                frame - WARMUP,
                                encode,
                                wall,
                                &format!("{sig:016x}"),
                            )?;
                        }
                    }
                    main.set_color_frame_selection_rect(None);
                }
            }
            Ok(())
        }

        fn record(
            &mut self,
            case: Case,
            workload: &str,
            frame: u32,
            cpu: f64,
            wall: f64,
            signature: &str,
        ) -> std::io::Result<()> {
            writeln!(
                self.samples,
                "{},{},{},{},{},{},{cpu:.6},{wall:.6},{signature}",
                self.variant, self.run, case.chunks, case.view, workload, frame
            )
        }
    }

    type SmoothScene = (Scene3DLayer, Vec<(Chunk3DId, Vec3)>, Vec3, f64, f64, usize);

    fn make_smooth_scene(pack: bool) -> SmoothScene {
        use iletki::{Bounds3, Vertex3D};

        let mut scene = Scene3DLayer::new(1);
        scene.set_profile_batch_geometry(pack);
        let mut edits = Vec::new();
        let mut bounds = Bounds3::EMPTY;
        let mut triangles = 0usize;

        let build_sphere = |stacks: usize, slices: usize, r: f32, color: [u8; 4]| {
            let mut verts = Vec::with_capacity(stacks * slices * 6);
            for st in 0..stacks {
                let phi0 = std::f32::consts::PI * (st as f32) / (stacks as f32);
                let phi1 = std::f32::consts::PI * ((st + 1) as f32) / (stacks as f32);
                for sl in 0..slices {
                    let th0 = std::f32::consts::TAU * (sl as f32) / (slices as f32);
                    let th1 = std::f32::consts::TAU * ((sl + 1) as f32) / (slices as f32);
                    let pt = |phi: f32, th: f32| {
                        let nx = phi.sin() * th.cos();
                        let ny = phi.sin() * th.sin();
                        let nz = phi.cos();
                        Vertex3D::new([nx * r, ny * r, nz * r], [nx, ny, nz], color)
                    };
                    let v00 = pt(phi0, th0);
                    let v10 = pt(phi1, th0);
                    let v11 = pt(phi1, th1);
                    let v01 = pt(phi0, th1);
                    if st > 0 {
                        verts.extend_from_slice(&[v00, v10, v11]);
                    }
                    if st + 1 < stacks {
                        verts.extend_from_slice(&[v00, v11, v01]);
                    }
                }
            }
            verts
        };

        let build_cylinder = |segs: usize, rings: usize, r: f32, h: f32, color: [u8; 4]| {
            let mut verts = Vec::with_capacity(segs * rings * 6);
            for rg in 0..rings {
                let z0 = -0.5 * h + h * (rg as f32) / (rings as f32);
                let z1 = -0.5 * h + h * ((rg + 1) as f32) / (rings as f32);
                for sg in 0..segs {
                    let a0 = std::f32::consts::TAU * (sg as f32) / (segs as f32);
                    let a1 = std::f32::consts::TAU * ((sg + 1) as f32) / (segs as f32);
                    let n0 = [a0.cos(), a0.sin(), 0.0];
                    let n1 = [a1.cos(), a1.sin(), 0.0];
                    let v00 = Vertex3D::new([n0[0] * r, n0[1] * r, z0], n0, color);
                    let v10 = Vertex3D::new([n1[0] * r, n1[1] * r, z0], n1, color);
                    let v11 = Vertex3D::new([n1[0] * r, n1[1] * r, z1], n1, color);
                    let v01 = Vertex3D::new([n0[0] * r, n0[1] * r, z1], n0, color);
                    verts.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
                }
            }
            verts
        };

        for i in 0..500u32 {
            let gx = f64::from(i % 25) * 3.0;
            let gy = f64::from(i / 25) * 3.0;
            let origin = Vec3::new(gx, gy, 0.0);
            let color = [
                ((i * 53 + 80) % 200 + 40) as u8,
                ((i * 97 + 110) % 200 + 40) as u8,
                ((i * 131 + 140) % 200 + 40) as u8,
                255,
            ];
            let mut mesh = Mesh3D::at_origin(origin);
            let verts = if i % 2 == 0 {
                build_sphere(32, 48, 1.1, color)
            } else {
                build_cylinder(64, 24, 0.9, 2.2, color)
            };
            let pick = PickId::new(1, i + 1, 0).to_rg32u();
            mesh.pick_ids.resize(verts.len(), pick);
            mesh.local_bounds =
                Bounds3::from_corners(Vec3::new(-1.1, -1.1, -1.1), Vec3::new(1.1, 1.1, 1.1));
            triangles += verts.len() / 3;
            mesh.vertices = verts;
            let wb = mesh.world_bounds();
            bounds.include(wb.min);
            bounds.include(wb.max);
            let id = scene.insert(mesh);
            if i % 100 == 0 {
                edits.push((id, origin));
            }
        }
        let focus = bounds.center().unwrap_or(Vec3::ZERO);
        let radius = bounds.radius() * 2.2;
        (scene, edits, focus, radius, bounds.min.z, triangles)
    }

    fn elapsed_ms(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1000.0
    }

    /// Feature edges for a triangle-only fixture: boundary and non-manifold edges and creases
    /// sharper than `crease_deg` between faces that share an edge's exact end points. Returns the
    /// number of segments added. Edges are emitted in a fixed order, so runs draw the same image.
    fn add_feature_edges(mesh: &mut Mesh3D, crease_deg: f32) -> usize {
        use std::collections::HashMap;

        type Key = ([u32; 3], [u32; 3]);
        let crease_cos = crease_deg.to_radians().cos();
        let mut shared: HashMap<Key, ([f32; 3], u32, bool)> = HashMap::new();
        for triangle in mesh.vertices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.each_ref().map(|vertex| vertex.position);
            let (u, v) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let length = cross.iter().map(|x| x * x).sum::<f32>().sqrt();
            if !(length.is_finite() && length > 0.0) {
                continue;
            }
            let normal = cross.map(|x| x / length);
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let (p, q) = (p.map(f32::to_bits), q.map(f32::to_bits));
                let key = if p <= q { (p, q) } else { (q, p) };
                let entry = shared.entry(key).or_insert((normal, 0, false));
                if entry.1 > 0 {
                    let cos: f32 = entry.0.iter().zip(normal).map(|(x, y)| x * y).sum();
                    entry.2 |= cos < crease_cos;
                }
                entry.1 += 1;
            }
        }
        let mut edges: Vec<Key> = shared
            .into_iter()
            .filter(|(_, (_, faces, crease))| *faces != 2 || *crease)
            .map(|(key, _)| key)
            .collect();
        edges.sort_unstable();
        let point = |bits: [u32; 3]| {
            let [x, y, z] = bits.map(|bits| f64::from(f32::from_bits(bits)));
            Vec3::new(x, y, z)
        };
        for &(p, q) in &edges {
            mesh.push_edge_line(point(p), point(q), [24, 32, 40, 255]);
        }
        edges.len()
    }

    /// Studio lighting preset for a view looking down.
    fn studio_lighting() -> SceneLighting {
        let mut light = SceneLighting::default();
        // `normalize(0.8 · back + (-0.3, 0.2, 0.6))` with `back` pointing up.
        let key: [f32; 3] = [-0.3, 0.2, 1.4];
        let length = key.iter().map(|v| v * v).sum::<f32>().sqrt();
        light.key_direction = key.map(|v| v / length);
        light.key_color = [1.0; 3];
        light.key_intensity = 0.38;
        light.fill_intensity = 0.0;
        light.headlight_intensity = 0.25;
        light.sky_color = [1.0; 3];
        light.ground_color = [1.0; 3];
        light.sky_intensity = 0.42;
        light.ground_intensity = 0.42;
        light.specular_intensity = 0.25;
        light.specular_power = 40.0;
        light.max_diffuse = 8.0;
        light.backface_tint = 1.0;
        light.display_space = true;
        light.headlight_from_view_axis = true;
        light
    }

    /// CAD look switches. `ILETKI_ASSEMBLY_PRESET=cad` turns all of them on at once (1.3 px
    /// aliased edges, 1 px hidden edges, back-face culling, studio light, hatched caps coloured by
    /// the cut part, a 1.5 px silhouette, a ground shadow under the model and contact shadows).
    /// Each switch also works alone; `0` removes it from the preset:
    ///
    /// - `ILETKI_ASSEMBLY_FEATURE_EDGES=<degrees>`: give a triangle-only fixture boundary and
    ///   crease edges (`30` in the preset; see `add_feature_edges`).
    /// - `ILETKI_ASSEMBLY_EDGE_WIDTH=<px>`: wide model edges (`1.3` in the preset).
    /// - `ILETKI_ASSEMBLY_HIDDEN_EDGES=solid|dash`: hidden edges (`solid` in the preset).
    /// - `ILETKI_ASSEMBLY_SILHOUETTE=<px>`: depth silhouettes at 2 % depth jumps (`1.5`).
    /// - `ILETKI_ASSEMBLY_GROUND_SHADOW=1`: a ground shadow at the bottom of the scene.
    /// - `ILETKI_ASSEMBLY_CONTACT_SHADOWS=1`: screen-space contact shadows.
    /// - `ILETKI_ASSEMBLY_BACKFACE_CULL=1` and `ILETKI_ASSEMBLY_STUDIO_LIGHT=1`.
    /// - `ILETKI_ASSEMBLY_SECTION_CAPS=solid|hatch|cross` (`hatch` from the cut part in the preset).
    fn apply_look(scene: &mut Scene3DLayer, ground: f64) -> Result<(), Error> {
        let preset = cad_preset()?;
        let width = knob("ILETKI_ASSEMBLY_EDGE_WIDTH", preset);
        let hidden = knob("ILETKI_ASSEMBLY_HIDDEN_EDGES", preset);
        if width.is_some() || hidden.is_some() {
            let mut style = scene.edge_style().antialiased(!preset);
            if let Some(raw) = width {
                let px = if raw.is_empty() { 1.3 } else { raw.parse()? };
                style = EdgeStyle::new(px).antialiased(!preset);
            }
            let hidden = match hidden.as_deref() {
                None => None,
                Some("" | "1" | "solid") => Some(None),
                Some("dash") => Some(Some(EdgeDash::HIDDEN)),
                Some(_) => return Err("expected solid or dash for HIDDEN_EDGES".into()),
            };
            if let Some(dash) = hidden {
                style = style.hidden(Some(
                    HiddenEdgeStyle::new([128, 132, 140, 255])
                        .width(1.0)
                        .dash(dash),
                ));
            }
            scene.set_edge_style(style);
        }
        if let Some(raw) = knob("ILETKI_ASSEMBLY_SILHOUETTE", preset) {
            let px = if raw.is_empty() || raw == "1" {
                1.5
            } else {
                raw.parse()?
            };
            scene.set_silhouette(Some(
                SilhouetteConfig::new([24, 28, 34, 255])
                    .width(px)
                    .depth_ratio(0.02),
            ));
        }
        if knob("ILETKI_ASSEMBLY_GROUND_SHADOW", preset).is_some() {
            scene.set_ground_shadow(Some(GroundShadowConfig::new(ground)));
        }
        if knob("ILETKI_ASSEMBLY_CONTACT_SHADOWS", preset).is_some() {
            scene.set_contact_shadows(Some(ContactShadowConfig::default()));
        }
        if knob("ILETKI_ASSEMBLY_BACKFACE_CULL", preset).is_some() {
            scene.set_backface_culling(true);
        }
        if knob("ILETKI_ASSEMBLY_STUDIO_LIGHT", preset).is_some() {
            scene.set_lighting(studio_lighting());
        }
        if knob("ILETKI_ASSEMBLY_SECTION_CAPS", preset).is_some_and(|raw| raw.is_empty()) {
            let tint = [0.92, 0.90, 0.86];
            scene.set_section_caps(SectionCapConfig {
                enabled: true,
                color: [tint[0], tint[1], tint[2], 1.0],
                pattern: SectionCapPattern::Hatch,
                hatch_color: [tint[0] * 0.6, tint[1] * 0.6, tint[2] * 0.6, 1.0],
                ..SectionCapConfig::default()
            });
            scene.set_section_cap_colors(SectionCapColors::FromChunk { weight: 0.65 });
        }
        Ok(())
    }

    fn apply_m6_env(scene: &mut Scene3DLayer, ground: f64) -> Result<(), Error> {
        apply_look(scene, ground)?;
        if let Ok(raw) = std::env::var("ILETKI_ASSEMBLY_GTAO") {
            let radius = if raw == "1" || raw.eq_ignore_ascii_case("true") {
                0.75
            } else {
                raw.parse::<f32>()?
            };
            scene.set_gtao(GtaoConfig::with_radius(radius));
        }
        if let Ok(raw) = std::env::var("ILETKI_ASSEMBLY_SECTION_CAPS")
            && !matches!(raw.as_str(), "" | "0")
        {
            let cfg = match raw.as_str() {
                "solid" => SectionCapConfig::solid([0.85, 0.28, 0.22, 1.0]),
                "hatch" => {
                    SectionCapConfig::hatch([0.92, 0.90, 0.86, 1.0], [0.18, 0.20, 0.24, 1.0], 0.35)
                }
                "cross" => SectionCapConfig::cross_hatch(
                    [0.92, 0.90, 0.86, 1.0],
                    [0.18, 0.20, 0.24, 1.0],
                    0.35,
                ),
                _ => return Err("expected solid, hatch or cross for SECTION_CAPS".into()),
            };
            scene.set_section_caps(cfg);
        }
        if std::env::var_os("ILETKI_ASSEMBLY_OIT").is_some() {
            scene.set_oit_enabled(true);
        }
        if let Ok(raw) = std::env::var("ILETKI_ASSEMBLY_VISUAL_STYLE") {
            let style = match raw.as_str() {
                "shaded-edges" => VisualStyle::ShadedWithEdges,
                "shaded" => VisualStyle::Shaded,
                "technical" => VisualStyle::Technical,
                "wireframe" => VisualStyle::Wireframe,
                "xray" => VisualStyle::XRay,
                _ => {
                    return Err(
                        "expected shaded-edges, shaded, technical, wireframe or xray".into(),
                    );
                }
            };
            scene.set_visual_style(style);
        }
        if let Ok(raw) = std::env::var("ILETKI_ASSEMBLY_DIAGNOSTIC") {
            let view = match raw.as_str() {
                "none" => DiagnosticView::None,
                "normals" => DiagnosticView::Normals,
                "facets" => DiagnosticView::Facets,
                "backfaces" => DiagnosticView::Backfaces,
                "overdraw" => DiagnosticView::Overdraw,
                "chunks" => DiagnosticView::Chunks,
                "depth" => DiagnosticView::Depth,
                _ => {
                    return Err(
                        "expected none, normals, facets, backfaces, overdraw, chunks or depth"
                            .into(),
                    );
                }
            };
            scene.set_diagnostic_view(view);
        }
        Ok(())
    }

    fn viewport_size() -> Result<[u32; 2], Error> {
        let Ok(value) = std::env::var("ILETKI_ASSEMBLY_SIZE") else {
            return Ok(SIZE);
        };
        let (width, height) = value.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
        let size = [width.parse()?, height.parse()?];
        if size.contains(&0) {
            return Err("benchmark dimensions must be positive".into());
        }
        Ok(size)
    }

    pub(super) fn run() -> Result<(), Error> {
        let mut args = std::env::args_os().skip(1);
        let output = args.next().ok_or("missing output directory")?;
        let output = Path::new(&output);
        let variant = args
            .next()
            .and_then(|arg| arg.into_string().ok())
            .ok_or("missing variant label")?;
        let run = args
            .next()
            .and_then(|arg| arg.into_string().ok())
            .ok_or("missing run number")?
            .parse()?;
        fs::create_dir_all(output)?;
        let gpu = Gpu::new()?;
        let memory = if std::env::var_os("ILETKI_ASSEMBLY_MEMORY").is_some() {
            let mut output = BufWriter::new(File::create(output.join("memory.csv"))?);
            writeln!(
                output,
                "chunks,view,stage,gpu_allocated_bytes,gpu_reserved_bytes,rss_bytes,rss_peak_bytes"
            )?;
            Some(output)
        } else {
            None
        };
        let images = if std::env::var_os("ILETKI_ASSEMBLY_IMAGES").is_some() {
            let directory = output.join("images");
            fs::create_dir_all(&directory)?;
            Some(directory)
        } else {
            None
        };
        let mut bench = Benchmark {
            gpu: &gpu,
            samples: BufWriter::new(File::create(output.join("frames.csv"))?),
            profile: BufWriter::new(File::create(output.join("profile.csv"))?),
            memory,
            images,
            run,
            variant,
            size: viewport_size()?,
        };
        writeln!(
            bench.samples,
            "variant,run,chunks,view,workload,frame,cpu_ms,wall_ms,signature"
        )?;
        writeln!(bench.profile, "workload,frame,kind,label,value")?;
        let style = Style::from_env()?;
        let pack = !matches!(
            bench.variant.as_str(),
            "geometry-direct" | "visibility-only"
        );
        if std::env::var_os("ILETKI_ASSEMBLY_SMOOTH").is_some() {
            let started = Instant::now();
            let (mut scene, edits, focus, radius, ground, triangles) = make_smooth_scene(pack);
            apply_m6_env(&mut scene, ground)?;
            let case = Case {
                chunks: 500,
                view: "model",
                model: Some((focus, radius)),
                style,
            };
            eprintln!(
                "smooth synthetic: 500 chunks, {triangles} triangles, {:?} pixels",
                bench.size
            );
            bench.record(case, "scene-build", 0, 0.0, elapsed_ms(started), "")?;
            return bench.run_case(case, scene, &edits);
        }
        if let Some(path) = std::env::var_os("ILETKI_ASSEMBLY_MESH") {
            let started = Instant::now();
            let fixture = crate::assembly_fixture::load(Path::new(&path))?;
            let decoded_ms = elapsed_ms(started);
            let chunks = u32::try_from(fixture.meshes.len())?;
            let focus = fixture.bounds.center().ok_or("model has no bounds")?;
            let orbit_scale = if std::env::var_os("ILETKI_ASSEMBLY_MODEL_CLOSE").is_some() {
                0.85
            } else {
                2.6
            };
            let radius = fixture.bounds.radius() * orbit_scale;
            if !focus.is_finite() || !radius.is_finite() || radius <= 0.0 {
                return Err("invalid model camera bounds".into());
            }
            let case = Case {
                chunks,
                view: if std::env::var_os("ILETKI_ASSEMBLY_SPLIT").is_some() {
                    "split"
                } else if std::env::var_os("ILETKI_ASSEMBLY_DUAL").is_some() {
                    "dual"
                } else {
                    "model"
                },
                model: Some((focus, radius)),
                style,
            };
            let mut meshes = fixture.meshes;
            if let Some(raw) = knob("ILETKI_ASSEMBLY_FEATURE_EDGES", cad_preset()?) {
                let crease = if raw.is_empty() || raw == "1" {
                    30.0
                } else {
                    raw.parse()?
                };
                let started = Instant::now();
                let segments: usize = meshes
                    .iter_mut()
                    .filter(|mesh| mesh.edges.is_empty())
                    .map(|mesh| add_feature_edges(mesh, crease))
                    .sum();
                let derive_ms = elapsed_ms(started);
                eprintln!("feature edges: {segments} segments at {crease} degrees");
                bench.record(
                    case,
                    "feature-edges",
                    0,
                    0.0,
                    derive_ms,
                    &segments.to_string(),
                )?;
            }
            let insert_started = Instant::now();
            let mut scene = Scene3DLayer::new(1);
            scene.set_profile_batch_geometry(pack);
            let mut edits = Vec::new();
            for (index, mesh) in meshes.into_iter().enumerate() {
                let origin = mesh.origin;
                let id = scene.insert(mesh);
                if index % 100 == 0 {
                    edits.push((id, origin));
                }
            }
            let insert_ms = elapsed_ms(insert_started);
            apply_m6_env(&mut scene, fixture.bounds.min.z)?;
            eprintln!(
                "model: {chunks} chunks, {} triangles, {:?} pixels",
                fixture.triangles, bench.size
            );
            bench.record(case, "scene-load", 0, 0.0, decoded_ms + insert_ms, "")?;
            bench.record(case, "fixture-decode", 0, 0.0, decoded_ms, "")?;
            bench.record(case, "scene-insert", 0, 0.0, insert_ms, "")?;
            return bench.run_case(case, scene, &edits);
        }
        let primary_only = std::env::var_os("ILETKI_PRIMARY_ONLY").is_some();
        let filter = std::env::var("ILETKI_ASSEMBLY_CASE").ok();
        let mut ran_case = false;
        for chunks in [1000, 4000, 20000, 100_000] {
            for view in ["near", "wide", "dual", "split", "wide-dual"] {
                let case = Case {
                    chunks,
                    view,
                    model: None,
                    style,
                };
                if (chunks == 100_000 && !case.acceptance_wide())
                    || (filter.is_none()
                        && (chunks == 100_000 || matches!(view, "split" | "wide-dual")))
                    || (primary_only && !case.primary())
                    || filter
                        .as_ref()
                        .is_some_and(|filter| filter != &format!("{chunks}/{view}"))
                {
                    continue;
                }
                ran_case = true;
                let started = Instant::now();
                let (mut scene, edits) = case.make_scene(bench.variant != "visibility-only", pack);
                apply_m6_env(&mut scene, 0.0)?;
                bench.record(case, "scene-build", 0, 0.0, elapsed_ms(started), "")?;
                bench.run_case(case, scene, &edits)?;
            }
        }
        if !ran_case {
            return Err("no assembly workload matches the selected case".into());
        }
        Ok(())
    }
}
