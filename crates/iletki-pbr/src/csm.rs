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
    /// Conservative receiver-projected light-NDC XY bounds `[min_x, max_x, min_y, max_y]` per
    /// cascade, padded for normal-offset bias and 3x3 PCF filtering.
    pub(crate) cull_xy: [[f32; 4]; 3],
    /// Conservative maximum receiver light-NDC Z per cascade (`[0.0, cull_zmax]`). Casters
    /// strictly farther from the light than every receiver in the cascade cannot cast onto it.
    pub(crate) cull_zmax: [f32; 3],
    /// Bitmask (`0..=7`) of cascades whose camera view-depth interval can be sampled by at least
    /// one visible receiver inside the scene bounds.
    pub(crate) active_mask: u8,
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
            cull_xy: [[-1.0, 1.0, -1.0, 1.0]; 3],
            cull_zmax: [1.0; 3],
            active_mask: 0b111,
        }
    }
}

/// Computes the exact conservative bitmask of cascades reachable by `eval_shadow` for any receiver
/// inside `scene_bounds`.
pub(crate) fn compute_active_cascade_mask(
    camera: &Camera,
    scene_bounds: Bounds3,
    has_unbounded_receivers: bool,
    splits: [f32; 3],
) -> u8 {
    let cam_pos = camera.position_3d();
    let fwd = camera.forward_3d().normalized().unwrap_or(-Vec3::Z);
    if has_unbounded_receivers
        || scene_bounds.is_empty()
        || !cam_pos.is_finite()
        || !fwd.is_finite()
    {
        return 0b111;
    }
    let is_persp = matches!(camera.projection, Projection::Perspective3D { .. });
    let mut vd_lo = f64::INFINITY;
    let mut vd_hi = f64::NEG_INFINITY;
    for x in [scene_bounds.min.x, scene_bounds.max.x] {
        for y in [scene_bounds.min.y, scene_bounds.max.y] {
            for z in [scene_bounds.min.z, scene_bounds.max.z] {
                let d = (Vec3::new(x, y, z) - cam_pos).dot(fwd);
                if !d.is_finite() {
                    return 0b111;
                }
                vd_lo = vd_lo.min(d);
                vd_hi = vd_hi.max(d);
            }
        }
    }
    let eps = vd_lo.abs().max(vd_hi.abs()) * 1e-4 + 1e-3;
    // Perspective geometry strictly behind the camera eye is clipped before shading.
    if is_persp && vd_hi + eps < 0.0 {
        return 0;
    }
    // `eval_shadow` clamps `view_depth = max(dot(pos_rel, cam_fwd), 0.0)` before cascade dispatch.
    let min_vd = (vd_lo.max(0.0) - eps).max(0.0);
    let max_vd = vd_hi.max(0.0) + eps;
    let s0 = f64::from(splits[0]);
    let s1 = f64::from(splits[1]);
    let s2 = f64::from(splits[2]);

    let mut mask = 0u8;
    if min_vd <= s0 {
        mask |= 1 << 0;
    }
    if min_vd <= s1 && max_vd >= s0 {
        mask |= 1 << 1;
    }
    if min_vd <= s2 && max_vd >= s1 {
        mask |= 1 << 2;
    }
    mask
}

/// Builds texel-snapped camera-relative orthographic light matrices for 3 cascades covering
/// `camera` and `scene_bounds` with zero jitter even at UTM coordinates.
pub(crate) fn compute_cascades(
    camera: &Camera,
    logical_size: Vec2,
    light_dir: Vec3,
    scene_bounds: Bounds3,
    has_unbounded_receivers: bool,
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

    let mut active_mask = compute_active_cascade_mask(
        camera,
        scene_bounds,
        has_unbounded_receivers,
        cfg.cascade_splits,
    );
    let mut out = CascadeMatrices {
        splits: cfg.cascade_splits,
        active_mask,
        ..CascadeMatrices::default()
    };

    // Precompute camera-relative AABB corners and view depths for exact per-cascade receiver
    // light-space projection (used only to tighten caster culling without changing `light_vp`).
    const BOX_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let can_project_receivers = !has_unbounded_receivers
        && !scene_bounds.is_empty()
        && cam_pos.is_finite()
        && fwd.is_finite();
    let mut rel_corners = [Vec3::ZERO; 8];
    let mut corner_vd = [0.0_f64; 8];
    let mut vd_eps = 1e-3_f64;
    let mut corners_finite = can_project_receivers;
    if corners_finite {
        let xs = [scene_bounds.min.x, scene_bounds.max.x];
        let ys = [scene_bounds.min.y, scene_bounds.max.y];
        let zs = [scene_bounds.min.z, scene_bounds.max.z];
        let mut max_abs_vd = 0.0_f64;
        for (idx, (dst_rel, dst_vd)) in rel_corners.iter_mut().zip(corner_vd.iter_mut()).enumerate()
        {
            let x = if (idx & 1) == 0 { xs[0] } else { xs[1] };
            let y = if ((idx >> 1) & 1) == 0 { ys[0] } else { ys[1] };
            let z = if ((idx >> 2) & 1) == 0 { zs[0] } else { zs[1] };
            let p = Vec3::new(x, y, z);
            let rel = p - cam_pos;
            let vd = rel.dot(fwd);
            if !rel.is_finite() || !vd.is_finite() {
                corners_finite = false;
                break;
            }
            *dst_rel = rel;
            *dst_vd = vd;
            max_abs_vd = max_abs_vd.max(vd.abs());
        }
        vd_eps = max_abs_vd * 1e-4 + 1e-3;
    }

    let mut prev_split = 0.05_f64;
    let res_f = f64::from(cfg.resolution);

    for (ci, ((((split, dst_vp), dst_texel), dst_cull_xy), dst_cull_zmax)) in cfg
        .cascade_splits
        .iter()
        .zip(out.light_vp.iter_mut())
        .zip(out.texel_world_sizes.iter_mut())
        .zip(out.cull_xy.iter_mut())
        .zip(out.cull_zmax.iter_mut())
        .enumerate()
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

        if (active_mask & (1u8 << ci)) != 0 && corners_finite {
            let slab_lo = match ci {
                0 => {
                    if is_persp {
                        -vd_eps
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                1 => f64::from(cfg.cascade_splits[0]) - vd_eps,
                _ => f64::from(cfg.cascade_splits[1]) - vd_eps,
            };
            let slab_hi = f64::from(*split) + vd_eps;

            let mut min_lx = f64::INFINITY;
            let mut max_lx = f64::NEG_INFINITY;
            let mut min_ly = f64::INFINITY;
            let mut max_ly = f64::NEG_INFINITY;
            let mut max_lz = f64::NEG_INFINITY;
            let mut include_pt = |rel: Vec3| {
                let lx = (rel.dot(light_right) - rel_cx) * inv_r;
                let ly = (rel.dot(light_up) - rel_cy) * inv_r;
                let lz = (rel.dot(light_fwd) - z_min) * inv_z;
                if lx.is_finite() && ly.is_finite() && lz.is_finite() {
                    min_lx = min_lx.min(lx);
                    max_lx = max_lx.max(lx);
                    min_ly = min_ly.min(ly);
                    max_ly = max_ly.max(ly);
                    max_lz = max_lz.max(lz);
                }
            };

            for (&rel, &vd) in rel_corners.iter().zip(corner_vd.iter()) {
                if vd >= slab_lo && vd <= slab_hi {
                    include_pt(rel);
                }
            }
            for (a, b) in BOX_EDGES {
                let (Some(&da), Some(&db), Some(&ra), Some(&rb)) = (
                    corner_vd.get(a),
                    corner_vd.get(b),
                    rel_corners.get(a),
                    rel_corners.get(b),
                ) else {
                    continue;
                };
                for plane_d in [slab_lo, slab_hi] {
                    if !plane_d.is_finite() {
                        continue;
                    }
                    if (da < plane_d && db > plane_d) || (db < plane_d && da > plane_d) {
                        let t = (plane_d - da) / (db - da);
                        include_pt(ra + (rb - ra) * t);
                    }
                }
            }

            if min_lx.is_finite() && max_lx.is_finite() && max_lz.is_finite() {
                let margin_xy = (f64::from(cfg.normal_bias) + 2.5) * (2.0 / res_f) + 2e-3;
                let margin_z = f64::from(cfg.normal_bias) * texel_size * inv_z
                    + f64::from(cfg.depth_bias)
                    + 5e-3;
                let cx0 = (min_lx - margin_xy).max(-1.0) as f32;
                let cx1 = (max_lx + margin_xy).min(1.0) as f32;
                let cy0 = (min_ly - margin_xy).max(-1.0) as f32;
                let cy1 = (max_ly + margin_xy).min(1.0) as f32;
                let cz1 = (max_lz + margin_z).min(1.0) as f32;
                if cx0 > cx1 || cy0 > cy1 || cz1 < 0.0 {
                    active_mask &= !(1u8 << ci);
                } else {
                    *dst_cull_xy = [cx0, cx1, cy0, cy1];
                    *dst_cull_zmax = cz1;
                }
            } else {
                active_mask &= !(1u8 << ci);
            }
        }
        prev_split = far_split;
    }
    out.active_mask = active_mask;
    out
}

/// Conservative orthographic light-frustum AABB intersection test matching `pbr_cull.wgsl`.
///
/// `light_vp` is a column-major camera-relative orthographic projection mapping camera-relative
/// positions into `[-1, 1] x [-1, 1] x [0, 1]`. `cull_xy` (`[min_x, max_x, min_y, max_y]`) and
/// `cull_zmax` restrict culling to casters that can project onto visible receivers in this cascade.
#[inline]
pub(crate) fn aabb_intersects_cascade(
    light_vp: &[[f32; 4]; 4],
    cull_xy: [f32; 4],
    cull_zmax: f32,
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

    (lcx + lex + eps_x) >= cull_xy[0]
        && (lcx - lex - eps_x) <= cull_xy[1]
        && (lcy + ley + eps_y) >= cull_xy[2]
        && (lcy - ley - eps_y) <= cull_xy[3]
        && (lcz + lez + eps_z) >= 0.0
        && (lcz - lez - eps_z) <= cull_zmax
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
            false,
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

    #[test]
    fn active_cascade_mask_skips_unreachable_splits_and_handles_ortho_and_hostile_bounds() {
        let splits = [10.0_f32, 40.0, 150.0];
        let bounds = Bounds3::from_corners(Vec3::new(-5.0, -5.0, 0.0), Vec3::new(5.0, 5.0, 5.0));

        // Far perspective camera: closest corner is > 40m -> only cascade 2 is reachable.
        let far_cam = Camera::perspective_3d(
            Vec3::new(0.0, -80.0, 20.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        assert_eq!(
            compute_active_cascade_mask(&far_cam, bounds, false, splits),
            0b100
        );

        // Close perspective camera: farthest corner is < 40m -> only cascades 0 and 1 are reachable.
        let close_cam = Camera::perspective_3d(
            Vec3::new(0.0, -12.0, 3.0),
            Vec3::ZERO,
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        assert_eq!(
            compute_active_cascade_mask(&close_cam, bounds, false, splits),
            0b011
        );

        // Perspective camera looking completely away -> no visible receivers.
        let away_cam = Camera::perspective_3d(
            Vec3::new(0.0, -80.0, 20.0),
            Vec3::new(0.0, -100.0, 20.0),
            Vec3::Z,
            45.0_f64.to_radians(),
            0.1,
        );
        assert_eq!(
            compute_active_cascade_mask(&away_cam, bounds, false, splits),
            0
        );

        // Orthographic camera with geometry behind eye: `eval_shadow` clamps view_depth to 0.0,
        // so cascade 0 must remain active!
        let ortho_behind = Camera::ortho_3d(
            Vec3::new(0.0, 30.0, 2.0),
            Vec3::new(0.0, 50.0, 2.0),
            Vec3::Z,
            20.0,
            -100.0,
            100.0,
        );
        assert_eq!(
            compute_active_cascade_mask(&ortho_behind, bounds, false, splits),
            0b001
        );

        // Unbounded or empty scene bounds conservatively enable all cascades.
        assert_eq!(
            compute_active_cascade_mask(&far_cam, bounds, true, splits),
            0b111
        );
        assert_eq!(
            compute_active_cascade_mask(&far_cam, Bounds3::EMPTY, false, splits),
            0b111
        );
    }

    #[test]
    fn receiver_projected_cull_bounds_reject_behind_receiver_casters_without_dropping_occluders() {
        let cam = Camera::perspective_3d(
            Vec3::new(0.0, -30.0, 12.0),
            Vec3::ZERO,
            Vec3::Z,
            50.0_f64.to_radians(),
            0.1,
        );
        let bounds =
            Bounds3::from_corners(Vec3::new(-25.0, -25.0, 0.0), Vec3::new(25.0, 25.0, 2.0));
        let cfg = ShadowConfig {
            enabled: true,
            resolution: 1024,
            cascade_splits: [5.0, 15.0, 120.0],
            depth_bias: 0.0015,
            normal_bias: 1.5,
        };
        let c = compute_cascades(
            &cam,
            Vec2::new(1920.0, 1080.0),
            Vec3::new(0.0, 0.0, -1.0),
            bounds,
            false,
            cfg,
        );
        // Cascade 0 (< 5m) is unreachable; cascades 1 and 2 are active.
        assert_eq!(c.active_mask, 0b110);
        // Cascade 1 only receives geometry near the front edge of `bounds`, so its light-space
        // cull rect must be strictly tighter than the full [-1, 1] x [-1, 1] tile.
        let r1 = c.cull_xy[1];
        assert!(r1[0] >= -1.0 && r1[1] <= 1.0 && r1[0] < r1[1]);
        assert!(r1[2] >= -1.0 && r1[3] <= 1.0 && r1[2] < r1[3]);
        assert!(
            (r1[1] - r1[0]) < 1.95 || (r1[3] - r1[2]) < 1.95,
            "expected tightened cascade 1 cull rect, got {r1:?}"
        );
        // An overhead occluder directly above the front edge must pass cascade 1 culling.
        let cam_pos = cam.position_3d();
        let occluder_min = (Vec3::new(-1.0, -23.0, 5.0) - cam_pos).to_f32();
        let occluder_max = (Vec3::new(1.0, -21.0, 6.0) - cam_pos).to_f32();
        assert!(aabb_intersects_cascade(
            &c.light_vp[1],
            c.cull_xy[1],
            c.cull_zmax[1],
            occluder_min,
            occluder_max,
        ));
        // Geometry far beneath the floor along light_fwd (-Z) cannot cast upward onto receivers.
        let below_min = (Vec3::new(-1.0, -23.0, -80.0) - cam_pos).to_f32();
        let below_max = (Vec3::new(1.0, -21.0, -70.0) - cam_pos).to_f32();
        assert!(!aabb_intersects_cascade(
            &c.light_vp[1],
            c.cull_xy[1],
            c.cull_zmax[1],
            below_min,
            below_max,
        ));
    }
}
