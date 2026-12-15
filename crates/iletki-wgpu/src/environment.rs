//! Shared procedural HDR environment presets, display tone-mapping operators, and reusable
//! WGSL shading snippets (`TONEMAP_WGSL`, `STUDIO_IBL_WGSL`).

/// Shared WGSL tone-mapping functions (`iletki_tonemap_agx`, `iletki_tonemap_aces`,
/// `iletki_tonemap_pbr_neutral`, `iletki_apply_tonemap`).
pub const TONEMAP_WGSL: &str = include_str!("shaders/tonemap.wgsl");

/// Shared WGSL procedural studio IBL and Fdez-Agüera multi-scattering GGX helpers
/// (`iletki_env_brdf_ab`, `iletki_ibl_multi_scatter`, `iletki_sample_procedural_env`).
pub const STUDIO_IBL_WGSL: &str = include_str!("shaders/studio_ibl.wgsl");

/// Display tone-mapping curve applied to linear HDR radiance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ToneMap {
    /// Clean-room AgX filmic tone mapper (smooth highlight desaturation, default).
    #[default]
    AgX,
    /// Narkowicz ACES Filmic curve (high contrast).
    Aces,
    /// Khronos PBR Neutral tone mapper (preserves accurate CAD/product brand hues).
    PbrNeutral,
    /// Linear clamp (`[0, 1]`, no filmic shoulder).
    Linear,
}

impl ToneMap {
    /// Returns the compact WGSL mode code (`0 = AgX`, `1 = Aces`, `2 = PbrNeutral`, `3 = Linear`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::AgX => 0,
            Self::Aces => 1,
            Self::PbrNeutral => 2,
            Self::Linear => 3,
        }
    }

    /// Evaluates this tone-mapping operator on a linear HDR RGB triplet on the CPU, matching
    /// `iletki_apply_tonemap` in [`TONEMAP_WGSL`]. Non-finite inputs clamp safely to `0.0`.
    #[must_use]
    pub fn apply(self, hdr: [f32; 3], exposure: f32) -> [f32; 3] {
        let exp = if exposure.is_finite() && exposure > 0.0 {
            exposure
        } else {
            0.0
        };
        let exposed = [
            sanitize_nonneg(hdr[0]) * exp,
            sanitize_nonneg(hdr[1]) * exp,
            sanitize_nonneg(hdr[2]) * exp,
        ];
        match self {
            Self::AgX => tonemap_agx_cpu(exposed),
            Self::Aces => tonemap_aces_cpu(exposed),
            Self::PbrNeutral => tonemap_pbr_neutral_cpu(exposed),
            Self::Linear => [
                exposed[0].clamp(0.0, 1.0),
                exposed[1].clamp(0.0, 1.0),
                exposed[2].clamp(0.0, 1.0),
            ],
        }
    }
}

/// Procedural HDR image-based lighting (IBL) environment preset.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum EnvironmentPreset {
    /// Balanced neutral CAD/product studio with overhead softboxes and warm/cool fill.
    #[default]
    Studio,
    /// Physical outdoor Rayleigh sky dome with warm ground bounce.
    OutdoorSky,
    /// High-contrast architectural warehouse skylights ideal for brushed/polished metals.
    Warehouse,
    /// Custom linear zenith, horizon, and ground radiance colors.
    Custom {
        /// Linear zenith sky radiance (`+Z` / `+Y` up).
        zenith: [f32; 3],
        /// Linear horizon radiance.
        horizon: [f32; 3],
        /// Linear ground bounce radiance.
        ground: [f32; 3],
    },
}

impl EnvironmentPreset {
    /// Returns sanitized `(zenith, horizon, ground)` linear HDR colors for this preset.
    #[must_use]
    pub fn colors(self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let clamp_rgb = |rgb: [f32; 3]| {
            [
                if rgb[0].is_finite() {
                    rgb[0].clamp(0.0, 100.0)
                } else {
                    0.5
                },
                if rgb[1].is_finite() {
                    rgb[1].clamp(0.0, 100.0)
                } else {
                    0.5
                },
                if rgb[2].is_finite() {
                    rgb[2].clamp(0.0, 100.0)
                } else {
                    0.5
                },
            ]
        };
        match self {
            Self::Studio => ([0.95, 0.98, 1.05], [0.55, 0.58, 0.62], [0.22, 0.21, 0.20]),
            Self::OutdoorSky => ([0.28, 0.54, 1.05], [0.78, 0.86, 0.98], [0.24, 0.21, 0.17]),
            Self::Warehouse => ([0.35, 0.37, 0.40], [0.42, 0.40, 0.38], [0.14, 0.14, 0.15]),
            Self::Custom {
                zenith,
                horizon,
                ground,
            } => (clamp_rgb(zenith), clamp_rgb(horizon), clamp_rgb(ground)),
        }
    }

    /// Returns the WGSL procedural dome style ID (`0 = Studio`, `1 = OutdoorSky`, `2 = Warehouse`,
    /// `3 = Custom`).
    #[must_use]
    pub const fn style_id(self) -> u32 {
        match self {
            Self::Studio => 0,
            Self::OutdoorSky => 1,
            Self::Warehouse => 2,
            Self::Custom { .. } => 3,
        }
    }

    /// Returns a sanitized copy with any non-finite or out-of-range custom colors clamped.
    #[must_use]
    pub fn sanitized(self) -> Self {
        match self {
            Self::Custom { .. } => {
                let (zenith, horizon, ground) = self.colors();
                Self::Custom {
                    zenith,
                    horizon,
                    ground,
                }
            }
            other => other,
        }
    }
}

fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

fn tonemap_aces_cpu(x: [f32; 3]) -> [f32; 3] {
    let f = |v: f32| {
        let num = v * (2.51 * v + 0.03);
        let den = v * (2.43 * v + 0.59) + 0.14;
        (num / den).clamp(0.0, 1.0)
    };
    [f(x[0]), f(x[1]), f(x[2])]
}

fn tonemap_pbr_neutral_cpu(c: [f32; 3]) -> [f32; 3] {
    let start_compression = 0.8_f32 - 0.04;
    let desaturation = 0.15_f32;
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let mut color = [
        (c[0] - offset).max(0.0),
        (c[1] - offset).max(0.0),
        (c[2] - offset).max(0.0),
    ];
    let peak = color[0].max(color[1]).max(color[2]);
    if peak < start_compression {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    let scale = new_peak / peak;
    for ch in &mut color {
        *ch *= scale;
    }
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    [
        color[0] + (new_peak - color[0]) * g,
        color[1] + (new_peak - color[1]) * g,
        color[2] + (new_peak - color[2]) * g,
    ]
}

fn tonemap_agx_cpu(val: [f32; 3]) -> [f32; 3] {
    // Column-major matrix matching WGSL `mat3x3<f32>`.
    let mul = |m: [[f32; 3]; 3], v: [f32; 3]| {
        [
            m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
        ]
    };
    let inset = [
        [0.84247906_f32, 0.04232824, 0.04237565],
        [0.078_433_6, 0.87846864, 0.078_433_6],
        [0.07922375, 0.07916613, 0.879_143],
    ];
    let outset = [
        [1.196_879_f32, -0.05289685, -0.05297163],
        [-0.09802088, 1.151_903_2, -0.09804345],
        [-0.09902974, -0.09896118, 1.151_073_7],
    ];
    let min_ev = -12.47393_f32;
    let max_ev = 4.026069_f32;
    let mut v = mul(inset, val);
    for ch in &mut v {
        let log_v = ((ch.max(1e-6).log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0);
        let x2 = log_v * log_v;
        let x4 = x2 * x2;
        *ch = 15.5 * x4 * x2 - 40.14 * x4 * log_v + 31.96 * x4 - 6.868 * x2 * log_v
            + 0.4298 * x2
            + 0.1191 * log_v
            - 0.00232;
    }
    let out = mul(outset, v);
    [
        out[0].clamp(0.0, 1.0).powf(2.2),
        out[1].clamp(0.0, 1.0).powf(2.2),
        out[2].clamp(0.0, 1.0).powf(2.2),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tonemap_curves_are_bounded_monotonic_and_nan_safe() {
        for mode in [
            ToneMap::AgX,
            ToneMap::Aces,
            ToneMap::PbrNeutral,
            ToneMap::Linear,
        ] {
            let hostile = mode.apply([f32::NAN, f32::INFINITY, -5.0], f32::NAN);
            assert!(hostile.iter().all(|c| c.is_finite() && *c == 0.0));

            let mut prev = 0.0_f32;
            for step in 0..=20 {
                let lum = (step as f32) * 0.5;
                let out = mode.apply([lum, lum, lum], 1.0);
                assert!(
                    out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
                    "{mode:?} out of [0,1] at lum={lum}: {out:?}"
                );
                assert!(
                    out[0] + 1e-4 >= prev,
                    "{mode:?} not monotonic at lum={lum}: {prev} -> {}",
                    out[0]
                );
                prev = out[0];
            }
        }
        // PBR Neutral preserves mid-tone saturated hues below the compression knee.
        let mid = ToneMap::PbrNeutral.apply([0.5, 0.1, 0.05], 1.0);
        assert!(mid[0] > 0.4 && mid[0] > mid[1] * 3.0);
    }

    #[test]
    fn environment_preset_sanitizes_hostile_custom_colors() {
        let bad = EnvironmentPreset::Custom {
            zenith: [f32::NAN, -1.0, 500.0],
            horizon: [f32::INFINITY, 0.5, f32::NEG_INFINITY],
            ground: [-10.0, 2.0, f32::NAN],
        };
        let (z, h, g) = bad.colors();
        assert_eq!(z, [0.5, 0.0, 100.0]);
        assert_eq!(h, [0.5, 0.5, 0.5]);
        assert_eq!(g, [0.0, 2.0, 0.5]);
    }
}
