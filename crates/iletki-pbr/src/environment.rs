//! Procedural HDR IBL environments, directional lighting, CSM shadows, and AgX/ACES tone mapping.

use iletki_core::Vec3;
pub use iletki_wgpu::{EnvironmentPreset, ToneMap};

/// Primary directional sun/key light in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalLight {
    /// World-space light propagation direction (pointing FROM light TOWARD scene).
    pub direction: Vec3,
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Radiance intensity multiplier (`>= 0.0`).
    pub intensity: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(-0.45, 0.55, -0.70)
                .normalized()
                .unwrap_or(Vec3::new(0.0, 0.0, -1.0)),
            color: [1.0, 0.97, 0.92],
            intensity: 3.0,
        }
    }
}

impl DirectionalLight {
    /// Clamps direction, color, and intensity into finite, valid values.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let direction = self
            .direction
            .normalized()
            .unwrap_or(Vec3::new(-0.45, 0.55, -0.70));
        let c = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 100.0)
            } else {
                1.0
            }
        };
        let intensity = if self.intensity.is_finite() {
            self.intensity.clamp(0.0, 1000.0)
        } else {
            3.0
        };
        Self {
            direction,
            color: [c(self.color[0]), c(self.color[1]), c(self.color[2])],
            intensity,
        }
    }
}

/// Opt-in 3-cascade Directional Cascaded Shadow Maps (CSM) configuration.
///
/// Disabled by default (`0 B` shadow atlas VRAM and `0 ms` `PreScene` hook).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowConfig {
    /// Enables 3-cascade directional shadow maps (`false` by default).
    pub enabled: bool,
    /// Shadow map resolution per cascade tile (`256..=2048`, default `1024`).
    pub resolution: u32,
    /// Monotonically increasing camera-relative cascade far distances in world units.
    pub cascade_splits: [f32; 3],
    /// Constant depth bias preventing shadow acne (`0.0..=0.02`, default `0.0015`).
    pub depth_bias: f32,
    /// Normal-offset bias in world units scaled by cascade texel size (`0.0..=4.0`, default `1.5`).
    pub normal_bias: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            resolution: 1024,
            cascade_splits: [12.0, 45.0, 160.0],
            depth_bias: 0.0015,
            normal_bias: 1.5,
        }
    }
}

impl ShadowConfig {
    /// Returns an enabled CSM shadow configuration with balanced defaults.
    #[must_use]
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Clamps resolution, cascade splits, and biases into safe ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let resolution = self.resolution.clamp(256, 2048);
        let s0 = if self.cascade_splits[0].is_finite() && self.cascade_splits[0] > 0.2 {
            self.cascade_splits[0].clamp(0.2, 1e5)
        } else {
            12.0
        };
        let s1 = if self.cascade_splits[1].is_finite() && self.cascade_splits[1] > s0 * 1.2 {
            self.cascade_splits[1].clamp(s0 * 1.2, 5e5)
        } else {
            s0 * 3.5
        };
        let s2 = if self.cascade_splits[2].is_finite() && self.cascade_splits[2] > s1 * 1.2 {
            self.cascade_splits[2].clamp(s1 * 1.2, 2e6)
        } else {
            s1 * 3.5
        };
        let depth_bias = if self.depth_bias.is_finite() {
            self.depth_bias.clamp(0.0, 0.05)
        } else {
            0.0015
        };
        let normal_bias = if self.normal_bias.is_finite() {
            self.normal_bias.clamp(0.0, 8.0)
        } else {
            1.5
        };
        Self {
            enabled: self.enabled,
            resolution,
            cascade_splits: [s0, s1, s2],
            depth_bias,
            normal_bias,
        }
    }
}

/// Complete PBR lighting, IBL, shadow, and tone-mapping environment for [`crate::PbrScene3DLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PbrEnvironment {
    /// Primary directional light.
    pub sun: DirectionalLight,
    /// Procedural HDR environment preset.
    pub preset: EnvironmentPreset,
    /// Up axis used to orient the environment hemisphere (`Vec3::Z` Z-up default).
    pub up_axis: Vec3,
    /// Global IBL radiance multiplier (`0.0..=10.0`, default `1.0`).
    pub ibl_intensity: f32,
    /// Linear camera exposure multiplier (`0.05..=20.0`, default `1.0`).
    pub exposure: f32,
    /// Filmic display tone-mapping operator (`ToneMap::AgX` default).
    pub tone_map: ToneMap,
    /// Opt-in 3-cascade directional shadow map configuration.
    pub shadows: ShadowConfig,
}

impl Default for PbrEnvironment {
    fn default() -> Self {
        Self {
            sun: DirectionalLight::default(),
            preset: EnvironmentPreset::Studio,
            up_axis: Vec3::Z,
            ibl_intensity: 1.0,
            exposure: 1.0,
            tone_map: ToneMap::AgX,
            shadows: ShadowConfig::default(),
        }
    }
}

impl PbrEnvironment {
    /// Returns a sanitized copy with finite, safe parameter bounds.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let up_axis = self.up_axis.normalized().unwrap_or(Vec3::Z);
        let ibl_intensity = if self.ibl_intensity.is_finite() {
            self.ibl_intensity.clamp(0.0, 10.0)
        } else {
            1.0
        };
        let exposure = if self.exposure.is_finite() {
            self.exposure.clamp(0.05, 20.0)
        } else {
            1.0
        };
        Self {
            sun: self.sun.sanitized(),
            preset: self.preset,
            up_axis,
            ibl_intensity,
            exposure,
            tone_map: self.tone_map,
            shadows: self.shadows.sanitized(),
        }
    }
}
