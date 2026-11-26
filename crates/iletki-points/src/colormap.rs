//! Perceptually uniform 1D scientific colormap LUTs and point color mapping modes.

/// Built-in or custom 256-entry 1D scientific colormap lookup table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColorMap {
    /// Perceptually uniform dark-purple to bright-yellow palette (colorblind-safe default).
    Viridis,
    /// Perceptually uniform indigo to warm-yellow palette.
    Plasma,
    /// Perceptually uniform black to bright-yellow-white palette.
    Inferno,
    /// High-contrast smooth rainbow alternative (ideal for elevation/depth heatmaps).
    Turbo,
    /// Diverging blue → neutral-white → red palette (ideal for signed FEA/CFD residuals).
    Coolwarm,
    /// Linear luminance ramp from black to white (ideal for LiDAR intensity).
    Grayscale,
    /// User-supplied 256-entry sRGB RGBA8 lookup table.
    Custom(Box<[[u8; 4]; 256]>),
}

/// Axis used for [`ColorMode::Elevation`] mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElevationAxis {
    /// World `+X` coordinate.
    X,
    /// World `+Y` coordinate (Y-up scenes).
    Y,
    /// World `+Z` coordinate (Z-up CAD/GIS/LiDAR default).
    #[default]
    Z,
}

impl ElevationAxis {
    pub(crate) const fn unit_vec(self) -> [f32; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }

    pub(crate) const fn project_f64(self, v: iletki_core::Vec3) -> f64 {
        match self {
            Self::X => v.x,
            Self::Y => v.y,
            Self::Z => v.z,
        }
    }
}

/// How [`crate::PointCloud3DLayer`] shades each point's base color.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ColorMode {
    /// Uses each [`crate::Point3D::color`] directly.
    #[default]
    VertexColor,
    /// Maps each [`crate::Point3D::scalar`] across `min..=max` through a 256-entry 1D [`ColorMap`].
    Scalar {
        /// 1D colormap palette.
        map: ColorMap,
        /// Scalar value mapped to LUT entry `0`.
        min: f32,
        /// Scalar value mapped to LUT entry `255`.
        max: f32,
    },
    /// Maps `f64` world-space elevation along `axis` across `min..=max` through a 256-entry 1D
    /// [`ColorMap`], keeping full `f64` offset precision even at UTM/GIS heights.
    Elevation {
        /// 1D colormap palette.
        map: ColorMap,
        /// World coordinate axis (`Z` by default).
        axis: ElevationAxis,
        /// World elevation mapped to LUT entry `0`.
        min: f64,
        /// World elevation mapped to LUT entry `255`.
        max: f64,
    },
}

impl ColorMap {
    /// Samples this colormap into a 256-entry RGBA8 lookup table (`1024` bytes).
    #[must_use]
    pub fn build_lut(&self) -> [[u8; 4]; 256] {
        match self {
            Self::Custom(table) => **table,
            Self::Viridis => interpolate_stops(&VIRIDIS_STOPS),
            Self::Plasma => interpolate_stops(&PLASMA_STOPS),
            Self::Inferno => interpolate_stops(&INFERNO_STOPS),
            Self::Turbo => interpolate_stops(&TURBO_STOPS),
            Self::Coolwarm => interpolate_stops(&COOLWARM_STOPS),
            Self::Grayscale => interpolate_stops(&GRAYSCALE_STOPS),
        }
    }
}

const VIRIDIS_STOPS: [(f32, [u8; 3]); 8] = [
    (0.000, [68, 1, 84]),
    (0.143, [71, 44, 122]),
    (0.286, [59, 81, 139]),
    (0.429, [44, 113, 142]),
    (0.571, [33, 144, 141]),
    (0.714, [70, 178, 113]),
    (0.857, [154, 212, 65]),
    (1.000, [253, 231, 37]),
];

const PLASMA_STOPS: [(f32, [u8; 3]); 8] = [
    (0.000, [13, 8, 135]),
    (0.143, [75, 3, 161]),
    (0.286, [125, 3, 168]),
    (0.429, [168, 34, 150]),
    (0.571, [203, 70, 121]),
    (0.714, [229, 107, 93]),
    (0.857, [248, 148, 65]),
    (1.000, [240, 249, 33]),
];

const INFERNO_STOPS: [(f32, [u8; 3]); 8] = [
    (0.000, [0, 0, 4]),
    (0.143, [40, 11, 84]),
    (0.286, [101, 21, 110]),
    (0.429, [159, 42, 99]),
    (0.571, [212, 72, 66]),
    (0.714, [245, 125, 21]),
    (0.857, [250, 193, 39]),
    (1.000, [252, 255, 164]),
];

const TURBO_STOPS: [(f32, [u8; 3]); 9] = [
    (0.000, [48, 18, 59]),
    (0.125, [70, 107, 227]),
    (0.250, [40, 188, 235]),
    (0.375, [50, 242, 152]),
    (0.500, [164, 252, 60]),
    (0.625, [238, 207, 58]),
    (0.750, [251, 126, 33]),
    (0.875, [208, 47, 5]),
    (1.000, [122, 4, 3]),
];

const COOLWARM_STOPS: [(f32, [u8; 3]); 7] = [
    (0.000, [59, 76, 192]),
    (0.167, [103, 136, 238]),
    (0.333, [154, 187, 255]),
    (0.500, [221, 221, 221]),
    (0.667, [247, 168, 137]),
    (0.833, [226, 105, 82]),
    (1.000, [180, 4, 38]),
];

const GRAYSCALE_STOPS: [(f32, [u8; 3]); 2] = [(0.0, [0, 0, 0]), (1.0, [255, 255, 255])];

fn interpolate_stops(stops: &[(f32, [u8; 3])]) -> [[u8; 4]; 256] {
    let mut lut = [[0u8, 0, 0, 255]; 256];
    let Some(first) = stops.first() else {
        return lut;
    };
    let last = stops.last().unwrap_or(first);
    for (idx, dst) in lut.iter_mut().enumerate() {
        let t = (idx as f32) / 255.0;
        let mut lo = *first;
        let mut hi = *last;
        for pair in stops.windows(2) {
            if let [a, b] = pair
                && t >= a.0
                && t <= b.0
            {
                lo = *a;
                hi = *b;
                break;
            }
        }
        let span = hi.0 - lo.0;
        let f = if span > 1e-6 {
            ((t - lo.0) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lerp = |a: u8, b: u8| -> u8 {
            (f32::from(a) + (f32::from(b) - f32::from(a)) * f)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        *dst = [
            lerp(lo.1[0], hi.1[0]),
            lerp(lo.1[1], hi.1[1]),
            lerp(lo.1[2], hi.1[2]),
            255,
        ];
    }
    lut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormaps_preserve_endpoints_and_monotonic_grayscale() {
        let gray = ColorMap::Grayscale.build_lut();
        assert_eq!(gray[0], [0, 0, 0, 255]);
        assert_eq!(gray[255], [255, 255, 255, 255]);
        for i in 1..256 {
            assert!(gray[i][0] >= gray[i - 1][0]);
        }

        let viridis = ColorMap::Viridis.build_lut();
        assert_eq!(viridis[0], [68, 1, 84, 255]);
        assert_eq!(viridis[255], [253, 231, 37, 255]);

        let cw = ColorMap::Coolwarm.build_lut();
        assert!(cw[0][2] > cw[0][0]); // blue at 0
        assert!(cw[255][0] > cw[255][2]); // red at 1
    }
}
