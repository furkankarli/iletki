//! Composable zero-overhead plugin contract ([`ViewportPlugin`]) and high-level ergonomic
//! [`Viewport`] / [`ViewportBuilder`] runtime built directly over [`ViewportHost`].
//!
//! Power users needing manual multi-viewport sharing can continue using [`ViewportHost`] directly;
//! applications wanting a 10-line drop-in interactive viewport with priority-routed plugins
//! (ViewCube, Gizmos, CAD Snapping, Annotations, custom tools) can compose them via [`Viewport`].

use crate::error::ViewportError;
#[cfg(not(target_arch = "wasm32"))]
use crate::host::RgbaImage;
use crate::host::{FrameOutput, FrameStats, PassTargetDesc, PendingPick, ViewportHost};
use crate::layer::ViewportLayer;
use crate::target::ViewportConfig;
#[cfg(not(target_arch = "wasm32"))]
use iletki_core::PickHit;
use iletki_core::{
    Blackboard, Bounds3, Camera, CameraRig, CameraRigOperator, CameraTransition, DirtyFlags,
    OperatorCtx, OperatorOutcome, PRIORITY_TOOL, SpatialQuery, ViewportCommand, ViewportInput,
    ViewportOperator,
};
use std::any::Any;
use std::marker::PhantomData;

/// Unified plugin trait combining priority-routed input handling, frame ticks, optional GPU
/// [`ViewportLayer`] rendering, and optional [`SpatialQuery`] geometry access.
///
/// Third-party and first-party plugins implement this exact same trait with zero `unsafe` and zero
/// overhead when inactive.
pub trait ViewportPlugin<W = ()>: wgpu::WasmNotSendSync + 'static {
    /// Stable unique identifier for lookup and removal (e.g. `"iletki.viewcube"`).
    fn id(&self) -> &'static str;

    /// Input dispatch priority (higher values run first; see `PRIORITY_HUD_WIDGET`,
    /// `PRIORITY_GIZMO`, `PRIORITY_TOOL`, `PRIORITY_CAMERA`).
    fn priority(&self) -> i32 {
        PRIORITY_TOOL
    }

    /// Whether this plugin currently participates in input routing, ticking, and rendering.
    fn enabled(&self) -> bool {
        true
    }

    /// Handles a single [`ViewportInput`] event against `ctx`.
    fn on_input(&mut self, _input: &ViewportInput, _ctx: &mut OperatorCtx<'_>) -> OperatorOutcome {
        OperatorOutcome::ignored()
    }

    /// Advances time-based plugin animations (`dt_secs`), returning any invalidated [`DirtyFlags`].
    fn on_tick(&mut self, _dt_secs: f64, _ctx: &mut OperatorCtx<'_>) -> DirtyFlags {
        DirtyFlags::NONE
    }

    /// Exposes this plugin's [`ViewportLayer`], if it renders GPU geometry or pass hooks.
    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        None
    }

    /// Exposes this plugin's mutable [`ViewportLayer`], if it renders GPU geometry or pass hooks.
    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        None
    }

    /// Exposes a [`SpatialQuery`] interface when this plugin owns queryable scene geometry.
    fn spatial_mut(&mut self) -> Option<&mut dyn SpatialQuery> {
        None
    }

    /// Returns `self` as `&dyn Any` for typed downcasting via [`Viewport::plugin`].
    fn as_any(&self) -> &dyn Any;

    /// Returns `self` as `&mut dyn Any` for typed downcasting via [`Viewport::plugin_mut`].
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Zero-boilerplate adapter wrapping any plain [`ViewportLayer`] as a [`ViewportPlugin`].
pub struct LayerPlugin<L, W = ()> {
    id: &'static str,
    layer: L,
    enabled: bool,
    _world: PhantomData<fn(&W)>,
}

impl<L: std::fmt::Debug, W> std::fmt::Debug for LayerPlugin<L, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerPlugin")
            .field("id", &self.id)
            .field("enabled", &self.enabled)
            .field("layer", &self.layer)
            .finish()
    }
}

impl<L, W> LayerPlugin<L, W> {
    /// Wraps `layer` as an enabled plugin with identifier `id`.
    #[must_use]
    pub const fn new(id: &'static str, layer: L) -> Self {
        Self {
            id,
            layer,
            enabled: true,
            _world: PhantomData,
        }
    }

    /// Returns a shared reference to the inner layer.
    #[must_use]
    pub const fn inner(&self) -> &L {
        &self.layer
    }

    /// Returns a mutable reference to the inner layer.
    #[must_use]
    pub fn inner_mut(&mut self) -> &mut L {
        &mut self.layer
    }

    /// Enables or disables this plugin cleanly.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }
}

impl<L, W> ViewportPlugin<W> for LayerPlugin<L, W>
where
    L: ViewportLayer<W> + 'static,
    W: 'static,
{
    fn id(&self) -> &'static str {
        self.id
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Adapter wrapping a scene layer that implements both [`ViewportLayer`] and [`SpatialQuery`]
/// (such as `Scene3DLayer`) so plugins can query it analytically without coupling to its type.
pub struct SpatialLayerPlugin<L, W = ()> {
    id: &'static str,
    layer: L,
    enabled: bool,
    _world: PhantomData<fn(&W)>,
}

impl<L: std::fmt::Debug, W> std::fmt::Debug for SpatialLayerPlugin<L, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialLayerPlugin")
            .field("id", &self.id)
            .field("enabled", &self.enabled)
            .field("layer", &self.layer)
            .finish()
    }
}

impl<L, W> SpatialLayerPlugin<L, W> {
    /// Wraps spatial scene `layer` as an enabled plugin with identifier `id`.
    #[must_use]
    pub const fn new(id: &'static str, layer: L) -> Self {
        Self {
            id,
            layer,
            enabled: true,
            _world: PhantomData,
        }
    }

    /// Returns a shared reference to the inner scene layer.
    #[must_use]
    pub const fn inner(&self) -> &L {
        &self.layer
    }

    /// Returns a mutable reference to the inner scene layer.
    #[must_use]
    pub fn inner_mut(&mut self) -> &mut L {
        &mut self.layer
    }

    /// Enables or disables this scene plugin.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }
}

impl<L, W> ViewportPlugin<W> for SpatialLayerPlugin<L, W>
where
    L: ViewportLayer<W> + SpatialQuery + 'static,
    W: 'static,
{
    fn id(&self) -> &'static str {
        self.id
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn layer(&self) -> Option<&dyn ViewportLayer<W>> {
        Some(&self.layer)
    }

    fn layer_mut(&mut self) -> Option<&mut dyn ViewportLayer<W>> {
        Some(&mut self.layer)
    }

    fn spatial_mut(&mut self) -> Option<&mut dyn SpatialQuery> {
        Some(&mut self.layer)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Fluent builder constructing a batteries-included [`Viewport`] in a few lines.
pub struct ViewportBuilder<W = ()> {
    config: ViewportConfig,
    camera: Option<Camera>,
    rig: Option<Box<dyn ViewportOperator>>,
    scene: Option<Box<dyn ViewportPlugin<W>>>,
    plugins: Vec<Box<dyn ViewportPlugin<W>>>,
    scene_bounds: Option<Bounds3>,
    pipeline_cache: Option<wgpu::PipelineCache>,
}

impl<W> std::fmt::Debug for ViewportBuilder<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ViewportBuilder")
            .field("config", &self.config)
            .field("has_camera", &self.camera.is_some())
            .field("has_rig", &self.rig.is_some())
            .field("has_scene", &self.scene.is_some())
            .field("plugin_count", &self.plugins.len())
            .finish()
    }
}

impl<W: 'static> ViewportBuilder<W> {
    /// Starts a builder with `config`.
    #[must_use]
    pub fn new(config: ViewportConfig) -> Self {
        Self {
            config,
            camera: None,
            rig: None,
            scene: None,
            plugins: Vec::new(),
            scene_bounds: None,
            pipeline_cache: None,
        }
    }

    /// Sets the initial viewport [`Camera`].
    #[must_use]
    pub fn with_camera(mut self, camera: Camera) -> Self {
        self.camera = Some(camera);
        self
    }

    /// Sets the fallback [`CameraRig`] (`OrbitRig`, `Cad2DRig`, `FlyRig`, or custom rig).
    #[must_use]
    pub fn with_rig<R: CameraRig + 'static>(mut self, rig: R) -> Self {
        self.rig = Some(Box::new(CameraRigOperator::new(rig)));
        self
    }

    /// Registers the primary spatial scene layer (`ViewportLayer + SpatialQuery`, e.g.
    /// `Scene3DLayer`), automatically making it queryable by every attached plugin.
    #[must_use]
    pub fn with_spatial_scene<L>(mut self, id: &'static str, scene: L) -> Self
    where
        L: ViewportLayer<W> + SpatialQuery + 'static,
    {
        self.scene = Some(Box::new(SpatialLayerPlugin::new(id, scene)));
        self
    }

    /// Registers a plain render-only [`ViewportLayer`] as a plugin.
    #[must_use]
    pub fn with_layer<L>(mut self, id: &'static str, layer: L) -> Self
    where
        L: ViewportLayer<W> + 'static,
    {
        self.plugins.push(Box::new(LayerPlugin::new(id, layer)));
        self
    }

    /// Registers a full [`ViewportPlugin`] (input operator + tick + optional layer/pass hooks).
    #[must_use]
    pub fn with_plugin<P: ViewportPlugin<W>>(mut self, plugin: P) -> Self {
        self.plugins.push(Box::new(plugin));
        self
    }

    /// Sets an explicit conservative scene bounding box override (for ViewCube / Fit framing when
    /// no spatial scene reports bounds).
    #[must_use]
    pub fn with_scene_bounds(mut self, bounds: Bounds3) -> Self {
        self.scene_bounds = Some(bounds);
        self
    }

    /// Attaches an optional [`wgpu::PipelineCache`] for all pipelines compiled by the built
    /// viewport and its layers.
    #[must_use]
    pub fn with_pipeline_cache(mut self, cache: wgpu::PipelineCache) -> Self {
        self.pipeline_cache = Some(cache);
        self
    }

    /// Finalizes the [`Viewport`] using only `device`.
    pub fn build(self, device: &wgpu::Device) -> Result<Viewport<W>, ViewportError> {
        let host = ViewportHost::new(device, self.config)?;
        Ok(self.finish(host))
    }

    /// Finalizes the [`Viewport`] using both `device` and `adapter` (enabling optional hardware
    /// capabilities such as `CLIP_DISTANCES` and `MULTI_DRAW_INDIRECT_COUNT`).
    pub fn build_with_adapter(
        self,
        device: &wgpu::Device,
        adapter: &wgpu::Adapter,
    ) -> Result<Viewport<W>, ViewportError> {
        let host = ViewportHost::new_with_adapter(device, adapter, self.config)?;
        Ok(self.finish(host))
    }

    fn finish(self, mut host: ViewportHost) -> Viewport<W> {
        if let Some(cache) = self.pipeline_cache {
            host.set_pipeline_cache(Some(cache));
        }
        if let Some(cam) = self.camera {
            *host.camera_mut() = cam;
        }
        Viewport {
            host,
            transition: CameraTransition::default(),
            rig: self.rig,
            scene: self.scene,
            plugins: self.plugins,
            blackboard: Blackboard::new(),
            scene_bounds_override: self.scene_bounds,
            input_order: Vec::new(),
        }
    }
}

/// High-level composable viewport runtime managing [`ViewportHost`], camera rig, smooth camera
/// transitions, primary spatial scene, and priority-routed [`ViewportPlugin`]s.
pub struct Viewport<W = ()> {
    host: ViewportHost,
    transition: CameraTransition,
    rig: Option<Box<dyn ViewportOperator>>,
    scene: Option<Box<dyn ViewportPlugin<W>>>,
    plugins: Vec<Box<dyn ViewportPlugin<W>>>,
    blackboard: Blackboard,
    scene_bounds_override: Option<Bounds3>,
    input_order: Vec<usize>,
}

impl<W: 'static> std::fmt::Debug for Viewport<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let plugin_ids: Vec<&'static str> = self.plugins.iter().map(|p| p.id()).collect();
        f.debug_struct("Viewport")
            .field("host", &self.host)
            .field("plugins", &plugin_ids)
            .field("has_scene", &self.scene.is_some())
            .finish()
    }
}

impl<W: 'static> Viewport<W> {
    /// Starts a fluent [`ViewportBuilder`] for `config`.
    #[must_use]
    pub fn builder(config: ViewportConfig) -> ViewportBuilder<W> {
        ViewportBuilder::new(config)
    }

    /// Returns a shared reference to the underlying [`ViewportHost`].
    #[must_use]
    pub const fn host(&self) -> &ViewportHost {
        &self.host
    }

    /// Returns a mutable reference to the underlying [`ViewportHost`].
    #[must_use]
    pub fn host_mut(&mut self) -> &mut ViewportHost {
        &mut self.host
    }

    /// Replaces or clears the optional [`wgpu::PipelineCache`] attached to this viewport.
    pub fn set_pipeline_cache(&mut self, cache: Option<wgpu::PipelineCache>) {
        self.host.set_pipeline_cache(cache);
    }

    /// Returns the currently attached [`wgpu::PipelineCache`], if any.
    #[must_use]
    pub const fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.host.pipeline_cache()
    }

    /// Returns the active [`Camera`].
    #[must_use]
    pub fn camera(&self) -> &Camera {
        self.host.camera()
    }

    /// Returns a mutable reference to the active [`Camera`].
    #[must_use]
    pub fn camera_mut(&mut self) -> &mut Camera {
        self.host.camera_mut()
    }

    /// Returns the shared plugin [`Blackboard`].
    #[must_use]
    pub const fn blackboard(&self) -> &Blackboard {
        &self.blackboard
    }

    /// Returns a mutable reference to the shared plugin [`Blackboard`].
    #[must_use]
    pub fn blackboard_mut(&mut self) -> &mut Blackboard {
        &mut self.blackboard
    }

    /// Overrides the conservative scene bounds used by navigation widgets (`None` uses the
    /// primary spatial scene's live `world_bounds()`).
    pub fn set_scene_bounds(&mut self, bounds: Option<Bounds3>) {
        self.scene_bounds_override = bounds;
    }

    /// Resizes the offscreen viewport target cleanly.
    pub fn resize(&mut self, device: &wgpu::Device, physical_px: [u32; 2], dpi_scale: f32) {
        self.host.resize(device, physical_px, dpi_scale);
    }

    /// Appends a [`ViewportPlugin`] dynamically at runtime.
    pub fn add_plugin<P: ViewportPlugin<W>>(&mut self, plugin: P) {
        self.plugins.push(Box::new(plugin));
        self.host.mark_dirty(DirtyFlags::ALL);
    }

    /// Removes the first plugin matching `id`, returning `true` if removed.
    pub fn remove_plugin(&mut self, id: &str) -> bool {
        if let Some(pos) = self.plugins.iter().position(|p| p.id() == id) {
            self.plugins.remove(pos);
            self.host.mark_dirty(DirtyFlags::ALL);
            true
        } else {
            false
        }
    }

    /// Looks up a registered plugin by concrete type `P`.
    #[must_use]
    pub fn plugin<P: ViewportPlugin<W>>(&self) -> Option<&P> {
        self.plugins
            .iter()
            .find_map(|p| p.as_any().downcast_ref::<P>())
    }

    /// Looks up a mutable registered plugin by concrete type `P`.
    #[must_use]
    pub fn plugin_mut<P: ViewportPlugin<W>>(&mut self) -> Option<&mut P> {
        self.plugins
            .iter_mut()
            .find_map(|p| p.as_any_mut().downcast_mut::<P>())
    }

    /// Looks up the primary spatial scene layer by concrete type `L` (registered via
    /// [`ViewportBuilder::with_spatial_scene`]).
    #[must_use]
    pub fn scene<L: ViewportLayer<W> + SpatialQuery + 'static>(&self) -> Option<&L> {
        self.scene
            .as_ref()?
            .as_any()
            .downcast_ref::<SpatialLayerPlugin<L, W>>()
            .map(SpatialLayerPlugin::inner)
    }

    /// Looks up the mutable primary spatial scene layer by concrete type `L`.
    #[must_use]
    pub fn scene_mut<L: ViewportLayer<W> + SpatialQuery + 'static>(&mut self) -> Option<&mut L> {
        self.scene
            .as_mut()?
            .as_any_mut()
            .downcast_mut::<SpatialLayerPlugin<L, W>>()
            .map(SpatialLayerPlugin::inner_mut)
    }

    /// Replaces the fallback [`CameraRig`] at runtime (`None` disables built-in camera input).
    pub fn set_rig<R: CameraRig + 'static>(&mut self, rig: Option<R>) {
        self.rig = rig.map(|r| Box::new(CameraRigOperator::new(r)) as Box<dyn ViewportOperator>);
    }

    /// Starts a smooth camera transition to `target` over `duration_s` seconds.
    pub fn start_transition(&mut self, target: Camera, duration_s: f64) {
        let from = self.host.camera().clone();
        self.transition.start(from, target, duration_s);
    }

    /// Cancels any active camera transition immediately.
    pub fn cancel_transition(&mut self) {
        self.transition.cancel();
    }

    /// Returns `true` if a smooth camera transition is currently animating.
    #[must_use]
    pub fn is_transitioning(&self) -> bool {
        self.transition.is_active()
    }

    /// Routes `input` through enabled plugins in descending `priority()` order, then through the
    /// fallback [`CameraRig`] if unconsumed.
    pub fn on_input(&mut self, input: &ViewportInput) -> OperatorOutcome {
        let viewport_size = self.host.logical_size();
        let scene_bounds = self.resolved_scene_bounds();
        let cam_before = self.host.camera().clone();

        self.input_order.clear();
        self.input_order.extend(0..self.plugins.len());
        self.input_order.sort_by(|&a, &b| {
            let pa = self.plugins.get(a).map_or(i32::MIN, |p| p.priority());
            let pb = self.plugins.get(b).map_or(i32::MIN, |p| p.priority());
            pb.cmp(&pa).then_with(|| a.cmp(&b))
        });

        let mut combined = OperatorOutcome::ignored();
        let spatial = self.scene.as_deref_mut().and_then(|s| s.spatial_mut());
        let mut ctx = OperatorCtx {
            camera: self.host.camera_raw_mut(),
            transition: &mut self.transition,
            viewport_size,
            scene_bounds,
            spatial,
            blackboard: &mut self.blackboard,
        };

        for idx in 0..self.input_order.len() {
            let Some(&plugin_idx) = self.input_order.get(idx) else {
                continue;
            };
            let Some(plugin) = self.plugins.get_mut(plugin_idx) else {
                continue;
            };
            if !plugin.enabled() {
                continue;
            }
            let out = plugin.on_input(input, &mut ctx);
            let consumed = out.is_consumed();
            combined.merge(out);
            if consumed {
                break;
            }
        }

        if !combined.is_consumed()
            && let Some(rig) = self.rig.as_deref_mut()
            && rig.enabled()
        {
            let rig_out = rig.on_input(input, &mut ctx);
            combined.merge(rig_out);
        }

        if *self.host.camera() != cam_before {
            combined.dirty = combined.dirty.union(DirtyFlags::CAMERA);
        }
        if !combined.dirty.is_empty() {
            self.host.mark_dirty(combined.dirty);
        }
        combined
    }

    /// Advances active camera transitions, rig motion, and plugin animations by `dt_secs`.
    ///
    /// Returns `true` if any state changed and another frame should be rendered (`false` on idle,
    /// preserving `0%` GPU/CPU idle overhead in `OnDemand` mode).
    pub fn tick(&mut self, dt_secs: f64) -> bool {
        let viewport_size = self.host.logical_size();
        let scene_bounds = self.resolved_scene_bounds();
        let cam_before = self.host.camera().clone();
        let mut dirty = DirtyFlags::NONE;

        let spatial = self.scene.as_deref_mut().and_then(|s| s.spatial_mut());
        let mut ctx = OperatorCtx {
            camera: self.host.camera_raw_mut(),
            transition: &mut self.transition,
            viewport_size,
            scene_bounds,
            spatial,
            blackboard: &mut self.blackboard,
        };

        if ctx.transition.is_active() && ctx.transition.tick(dt_secs, ctx.camera) {
            dirty = dirty.union(DirtyFlags::CAMERA);
        }
        for plugin in &mut self.plugins {
            if plugin.enabled() {
                dirty = dirty.union(plugin.on_tick(dt_secs, &mut ctx));
            }
        }
        if let Some(rig) = self.rig.as_deref_mut()
            && rig.enabled()
        {
            dirty = dirty.union(rig.on_tick(dt_secs, &mut ctx));
        }

        if *self.host.camera() != cam_before {
            dirty = dirty.union(DirtyFlags::CAMERA);
        }
        if !dirty.is_empty() {
            self.host.mark_dirty(dirty);
            true
        } else {
            false
        }
    }

    /// Renders all enabled scene and plugin layers into the host's owned offscreen target.
    pub fn render_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        world: &W,
    ) -> FrameOutput<'_> {
        let mut layers: Vec<&mut dyn ViewportLayer<W>> = Vec::with_capacity(self.plugins.len() + 1);
        if let Some(scene) = self.scene.as_deref_mut()
            && scene.enabled()
            && let Some(layer) = scene.layer_mut()
        {
            layers.push(layer);
        }
        for plugin in &mut self.plugins {
            if plugin.enabled()
                && let Some(layer) = plugin.layer_mut()
            {
                layers.push(layer);
            }
        }
        self.host
            .render_to_texture(device, queue, encoder, world, &mut layers)
    }

    /// Prepares all enabled scene and plugin layers for subsequent [`Self::paint_into_pass`].
    pub fn prepare_for_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        world: &W,
        pass_target: PassTargetDesc,
    ) -> Result<FrameStats, ViewportError> {
        let mut layers: Vec<&mut dyn ViewportLayer<W>> = Vec::with_capacity(self.plugins.len() + 1);
        if let Some(scene) = self.scene.as_deref_mut()
            && scene.enabled()
            && let Some(layer) = scene.layer_mut()
        {
            layers.push(layer);
        }
        for plugin in &mut self.plugins {
            if plugin.enabled()
                && let Some(layer) = plugin.layer_mut()
            {
                layers.push(layer);
            }
        }
        self.host
            .prepare_for_pass(device, queue, encoder, world, &mut layers, pass_target)
    }

    /// Blits the prepared viewport output into a host-owned `wgpu::RenderPass`.
    pub fn paint_into_pass(&self, pass: &mut wgpu::RenderPass<'_>, pass_target: PassTargetDesc) {
        self.host.paint_into_pass(pass, pass_target);
    }

    /// Starts an asynchronous 64-bit GPU pick over physical rectangle `rect_px`.
    pub fn begin_pick_rect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &W,
        rect_px: [u32; 4],
    ) -> Result<PendingPick, ViewportError> {
        let mut layers: Vec<&mut dyn ViewportLayer<W>> = Vec::with_capacity(self.plugins.len() + 1);
        if let Some(scene) = self.scene.as_deref_mut()
            && scene.enabled()
            && let Some(layer) = scene.layer_mut()
        {
            layers.push(layer);
        }
        for plugin in &mut self.plugins {
            if plugin.enabled()
                && let Some(layer) = plugin.layer_mut()
            {
                layers.push(layer);
            }
        }
        self.host
            .begin_pick_rect(device, queue, world, &mut layers, rect_px)
    }

    /// Blocking 64-bit GPU pick over physical rectangle `rect_px` (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pick_rect_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &W,
        rect_px: [u32; 4],
    ) -> Result<Vec<PickHit>, ViewportError> {
        let mut layers: Vec<&mut dyn ViewportLayer<W>> = Vec::with_capacity(self.plugins.len() + 1);
        if let Some(scene) = self.scene.as_deref_mut()
            && scene.enabled()
            && let Some(layer) = scene.layer_mut()
        {
            layers.push(layer);
        }
        for plugin in &mut self.plugins {
            if plugin.enabled()
                && let Some(layer) = plugin.layer_mut()
            {
                layers.push(layer);
            }
        }
        self.host
            .pick_rect_blocking(device, queue, world, &mut layers, rect_px)
    }

    /// Blocking RGBA readback of the active viewport output (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_rgba_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<RgbaImage, ViewportError> {
        self.host.readback_rgba_blocking(device, queue)
    }

    /// Convenience helper returning all commands requested during a single input step.
    pub fn dispatch_input(&mut self, input: &ViewportInput) -> Vec<ViewportCommand> {
        self.on_input(input).commands
    }

    fn resolved_scene_bounds(&mut self) -> Bounds3 {
        if let Some(b) = self.scene_bounds_override {
            return b;
        }
        self.scene
            .as_deref_mut()
            .and_then(|s| s.spatial_mut())
            .map_or(Bounds3::EMPTY, |sq| sq.world_bounds())
    }
}
