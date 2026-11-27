//! Camera-relative 3-cascade Directional Cascaded Shadow Map (CSM) matrices and 2D atlas targets.
//!
//! Uses a single horizontal 3-tile 2D depth atlas (`3 * res × res`, `Depth32Float`) so shadow
//! sampling works identically across Vulkan, Metal, DX12, WebGPU, and OpenGL/WebGL2 via standard
//! `texture_depth_2d` + `sampler_comparison`.

use crate::environment::ShadowConfig;
use iletki_core::{Bounds3, Camera, Projection, Vec2, Vec3};
use iletki_wgpu::wgpu;

/// Computed camera-relative view-projection matrices and texel sizes for the 3 CSM cascades.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CascadeMatrices {
    pub(crate) light_vp: [[[f32; 4]; 4]; 3],
    pub(crate) splits: [f32; 3],
    pub(crate) texel_world_sizes: [f32; 3],
}

impl Default for CascadeMatrices {
    fn default() -> Self {
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            light_vp: [id, id, id],
            splits: [12.0, 45.0, 160.0],
            texel_world_sizes: [0.02, 0.08, 0.30],
        }
    }
}

/// Builds texel-snapped camera-relative orthographic light matrices for 3 cascades covering
/// `camera` and `scene_bounds` with zero jitter even at UTM coordinates.
pub(crate) fn compute_cascades(
    camera: &Camera,
    logical_size: Vec2,
    light_dir: Vec3,
    scene_bounds: Bounds3,
    config: ShadowConfig,
) -> CascadeMatrices {
    let cfg = config.sanitized();
    let cam_pos = camera.position_3d();
    let fwd = camera.forward_3d().normalized().unwrap_or(-Vec3::Z);
    let light_fwd = light_dir.normalized().unwrap_or(Vec3::new(-0.4, 0.5, -0.7));
    let light_up_hint = if light_fwd.z.abs() < 0.92 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = light_fwd
        .cross(light_up_hint)
        .normalized()
        .unwrap_or(Vec3::X);
    let light_up = light_right.cross(light_fwd).normalized().unwrap_or(Vec3::Y);

    let aspect = (logical_size.x / logical_size.y.max(1.0)).clamp(0.1, 10.0);
    let (tan_half_y, ortho_half_h, is_persp) = match camera.projection {
        Projection::Perspective3D { fov_y, .. } => {
            ((fov_y * 0.5).clamp(0.05, 1.45).tan(), 0.0, true)
        }
        Projection::Ortho3D { view_height, .. } => (0.0, (view_height * 0.5).max(0.5), false),
        Projection::Ortho2D { .. } => (0.0, 10.0, false),
    };

    // Scene depth extent along the light direction (camera-relative) so casters behind the camera
    // still project shadows into the visible frustum!
    let mut scene_min_z = -f64::from(cfg.cascade_splits[2]) * 1.5;
    let mut scene_max_z = f64::from(cfg.cascade_splits[2]) * 1.5;
    if !scene_bounds.is_empty() && cam_pos.is_finite() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let xs = [scene_bounds.min.x, scene_bounds.max.x];
        let ys = [scene_bounds.min.y, scene_bounds.max.y];
        let zs = [scene_bounds.min.z, scene_bounds.max.z];
        for x in xs {
            for y in ys {
                for z in zs {
                    let rel = Vec3::new(x, y, z) - cam_pos;
                    let lz = rel.dot(light_fwd);
                    if lz.is_finite() {
                        lo = lo.min(lz);
                        hi = hi.max(lz);
                    }
                }
            }
        }
        if lo.is_finite() && hi.is_finite() {
            scene_min_z = lo - 5.0;
            scene_max_z = hi + 5.0;
        }
    }

    let mut out = CascadeMatrices {
        splits: cfg.cascade_splits,
        ..CascadeMatrices::default()
    };
    let mut prev_split = 0.05_f64;
    let res_f = f64::from(cfg.resolution);

    for ((split, dst_vp), dst_texel) in cfg
        .cascade_splits
        .iter()
        .zip(out.light_vp.iter_mut())
        .zip(out.texel_world_sizes.iter_mut())
    {
        let far_split = f64::from(*split).max(prev_split + 0.25);
        let mid_dist = (prev_split + far_split) * 0.5;
        let half_len = (far_split - prev_split) * 0.5;
        let half_h = if is_persp {
            far_split * tan_half_y
        } else {
            ortho_half_h
        };
        let half_w = half_h * aspect;
        let radius = (half_len * half_len + half_h * half_h + half_w * half_w)
            .sqrt()
            .max(1.0);

        // Camera-relative cascade sphere center snapped to shadow texel grid in world space.
        let center_rel = fwd * mid_dist;
        let center_world = cam_pos + center_rel;
        let texel_size = (radius * 2.0) / res_f;
        let snapped_x = (center_world.dot(light_right) / texel_size).floor() * texel_size;
        let snapped_y = (center_world.dot(light_up) / texel_size).floor() * texel_size;
        let rel_cx = snapped_x - cam_pos.dot(light_right);
        let rel_cy = snapped_y - cam_pos.dot(light_up);

        let z_min = scene_min_z.min(center_rel.dot(light_fwd) - radius * 2.0);
        let z_max = scene_max_z.max(center_rel.dot(light_fwd) + radius * 2.0);
        let z_span = (z_max - z_min).max(1.0);

        // Standard [0, 1] orthographic matrix mapping camera-relative world pos -> shadow clip space:
        // x_ndc = (dot(p, right) - rel_cx) / radius
        // y_ndc = (dot(p, up)    - rel_cy) / radius
        // z_ndc = (dot(p, fwd)   - z_min)  / z_span
        let inv_r = 1.0 / radius;
        let inv_z = 1.0 / z_span;
        *dst_vp = [
            [
                (light_right.x * inv_r) as f32,
                (light_up.x * inv_r) as f32,
                (light_fwd.x * inv_z) as f32,
                0.0,
            ],
            [
                (light_right.y * inv_r) as f32,
                (light_up.y * inv_r) as f32,
                (light_fwd.y * inv_z) as f32,
                0.0,
            ],
            [
                (light_right.z * inv_r) as f32,
                (light_up.z * inv_r) as f32,
                (light_fwd.z * inv_z) as f32,
                0.0,
            ],
            [
                (-rel_cx * inv_r) as f32,
                (-rel_cy * inv_r) as f32,
                (-z_min * inv_z) as f32,
                1.0,
            ],
        ];
        *dst_texel = texel_size as f32;
        prev_split = far_split;
    }
    out
}

/// Conservative orthographic light-frustum AABB intersection test matching `pbr_cull.wgsl`.
///
/// `light_vp` is a column-major camera-relative orthographic projection mapping camera-relative
/// positions into `[-1, 1] x [-1, 1] x [0, 1]`. Because [`compute_cascades`] spans the full scene
/// depth along the light direction, no shadow caster between light and receiver is ever culled.
#[inline]
pub(crate) fn aabb_intersects_cascade(
    light_vp: &[[f32; 4]; 4],
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> bool {
    if !bmin.into_iter().all(f32::is_finite) || !bmax.into_iter().all(f32::is_finite) {
        return true;
    }
    let cx = (bmin[0] + bmax[0]) * 0.5;
    let cy = (bmin[1] + bmax[1]) * 0.5;
    let cz = (bmin[2] + bmax[2]) * 0.5;
    let ex = (bmax[0] - bmin[0]).abs() * 0.5;
    let ey = (bmax[1] - bmin[1]).abs() * 0.5;
    let ez = (bmax[2] - bmin[2]).abs() * 0.5;

    let m0 = light_vp[0];
    let m1 = light_vp[1];
    let m2 = light_vp[2];
    let m3 = light_vp[3];

    let lcx = m0[0] * cx + m1[0] * cy + m2[0] * cz + m3[0];
    let lcy = m0[1] * cx + m1[1] * cy + m2[1] * cz + m3[1];
    let lcz = m0[2] * cx + m1[2] * cy + m2[2] * cz + m3[2];

    let lex = m0[0].abs() * ex + m1[0].abs() * ey + m2[0].abs() * ez;
    let ley = m0[1].abs() * ex + m1[1].abs() * ey + m2[1].abs() * ez;
    let lez = m0[2].abs() * ex + m1[2].abs() * ey + m2[2].abs() * ez;

    let eps_x = lex * 1e-4 + 1e-4;
    let eps_y = ley * 1e-4 + 1e-4;
    let eps_z = lez * 1e-4 + 1e-4;

    (lcx + lex + eps_x) >= -1.0
        && (lcx - lex - eps_x) <= 1.0
        && (lcy + ley + eps_y) >= -1.0
        && (lcy - ley - eps_y) <= 1.0
        && (lcz + lez + eps_z) >= 0.0
        && (lcz - lez - eps_z) <= 1.0
}

/// Per-viewport 3-tile horizontal 2D shadow atlas (`3 * resolution × resolution`, `Depth32Float`).
pub(crate) struct ShadowAtlas {
    pub(crate) resolution: u32,
    pub(crate) view: wgpu::TextureView,
    pub(crate) generation: u64,
}

impl ShadowAtlas {
    pub(crate) fn new(device: &wgpu::Device, resolution: u32, generation: u64) -> Self {
        let res = resolution.clamp(256, 2048);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iletki-pbr csm shadow atlas"),
            size: wgpu::Extent3d {
                width: res * 3,
                height: res,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            resolution: res,
            view,
            generation,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm_cascades_stay_finite_and_ordered_at_utm_coordinates() {
        let utm = Vec3::new(661_858.0, 4_491_159.0, 120.0);
        let cam = Camera::perspective_3d(
            utm + Vec3::new(10.0, -15.0, 8.0),
            utm,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        let bounds = Bounds3::from_corners(
            utm - Vec3::new(5.0, 5.0, 0.0),
            utm + Vec3::new(5.0, 5.0, 5.0),
        );
        let c = compute_cascades(
            &cam,
            Vec2::new(800.0, 600.0),
            Vec3::new(-0.5, 0.5, -0.7),
            bounds,
            ShadowConfig::enabled(),
        );
        assert!(c.splits[0] < c.splits[1] && c.splits[1] < c.splits[2]);
        assert!(c.texel_world_sizes[0] < c.texel_world_sizes[1]);
        for m in &c.light_vp {
            for col in m {
                for &v in col {
                    assert!(v.is_finite());
                }
            }
        }
    }
}
