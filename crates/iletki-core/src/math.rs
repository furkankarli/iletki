//! Double-precision (`f64`) linear algebra, split-precision helpers and spatial primitives.

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2D vector or point in `f64` world coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec2 {
    /// Horizontal component.
    pub x: f64,
    /// Vertical component.
    pub y: f64,
}

impl Vec2 {
    /// The zero vector `(0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    /// Unit X vector `(1, 0)`.
    pub const X: Self = Self { x: 1.0, y: 0.0 };
    /// Unit Y vector `(0, 1)`.
    pub const Y: Self = Self { x: 0.0, y: 1.0 };

    /// Creates a new 2D vector.
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Returns `true` if both components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Dot product of `self` and `other`.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    /// Squared Euclidean length.
    #[must_use]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Euclidean length.
    #[must_use]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    /// Returns a unit vector in the same direction, or `None` if zero or non-finite.
    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        if len.is_finite() && len > 0.0 {
            Some(Self::new(self.x / len, self.y / len))
        } else {
            None
        }
    }

    /// Component-wise minimum.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        Self::new(self.x.min(other.x), self.y.min(other.y))
    }

    /// Component-wise maximum.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self::new(self.x.max(other.x), self.y.max(other.y))
    }

    /// Linearly interpolates between `self` and `other` by `t`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        self + (other - self) * t
    }

    /// Returns `true` if both components are within `tol` of `other`.
    #[must_use]
    pub fn approx_eq(self, other: Self, tol: f64) -> bool {
        (self.x - other.x).abs() <= tol && (self.y - other.y).abs() <= tol
    }

    /// Converts to a single-precision array.
    #[must_use]
    pub fn to_f32(self) -> [f32; 2] {
        [self.x as f32, self.y as f32]
    }
}

impl From<[f64; 2]> for Vec2 {
    fn from([x, y]: [f64; 2]) -> Self {
        Self { x, y }
    }
}

impl From<Vec2> for [f64; 2] {
    fn from(v: Vec2) -> Self {
        [v.x, v.y]
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Neg for Vec2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl MulAssign<f64> for Vec2 {
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl Div<f64> for Vec2 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

/// A 3D vector or point in `f64` world coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
}

impl Vec3 {
    /// The zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit X axis `(1, 0, 0)`.
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit Y axis `(0, 1, 0)`.
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    /// Unit Z axis `(0, 0, 1)`.
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// Creates a new 3D vector.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Creates a 3D vector with all components set to `value`.
    #[must_use]
    pub const fn splat(value: f64) -> Self {
        Self {
            x: value,
            y: value,
            z: value,
        }
    }

    /// Returns `true` if all components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Dot product of `self` and `other`.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product `self × other`.
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    /// Squared Euclidean length.
    #[must_use]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    /// Euclidean length.
    #[must_use]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    /// Returns a unit vector in the same direction, or `None` if zero or non-finite.
    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        if len.is_finite() && len > 0.0 {
            Some(Self::new(self.x / len, self.y / len, self.z / len))
        } else {
            None
        }
    }

    /// Component-wise minimum.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        Self::new(
            self.x.min(other.x),
            self.y.min(other.y),
            self.z.min(other.z),
        )
    }

    /// Component-wise maximum.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self::new(
            self.x.max(other.x),
            self.y.max(other.y),
            self.z.max(other.z),
        )
    }

    /// Linearly interpolates between `self` and `other` by `t`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        self + (other - self) * t
    }

    /// Returns `true` if every component is within `tol` of `other`.
    #[must_use]
    pub fn approx_eq(self, other: Self, tol: f64) -> bool {
        (self.x - other.x).abs() <= tol
            && (self.y - other.y).abs() <= tol
            && (self.z - other.z).abs() <= tol
    }

    /// Converts to a single-precision array.
    #[must_use]
    pub fn to_f32(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
}

impl From<[f64; 3]> for Vec3 {
    fn from([x, y, z]: [f64; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<Vec3> for [f64; 3] {
    fn from(v: Vec3) -> Self {
        [v.x, v.y, v.z]
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl MulAssign<f64> for Vec3 {
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

/// A 4D homogeneous vector in `f64`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec4 {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
    /// W component.
    pub w: f64,
}

impl Vec4 {
    /// Creates a new 4D vector.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// Extends a 3D vector with `w`.
    #[must_use]
    pub const fn from_vec3(v: Vec3, w: f64) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }

    /// Drops `w` to obtain the `(x, y, z)` part.
    #[must_use]
    pub const fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    /// Converts to a single-precision array.
    #[must_use]
    pub fn to_f32(self) -> [f32; 4] {
        [self.x as f32, self.y as f32, self.z as f32, self.w as f32]
    }
}

/// A unit quaternion representing a 3D orientation in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    /// Vector X component.
    pub x: f64,
    /// Vector Y component.
    pub y: f64,
    /// Vector Z component.
    pub z: f64,
    /// Scalar W component.
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    /// Identity rotation.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Creates a rotation of `angle` radians around `axis`.
    ///
    /// Returns [`Quat::IDENTITY`] if `axis` cannot be normalized or `angle` is non-finite.
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> Self {
        let Some(n) = axis.normalized() else {
            return Self::IDENTITY;
        };
        if !angle.is_finite() {
            return Self::IDENTITY;
        }
        let half = 0.5 * angle;
        let (s, c) = half.sin_cos();
        Self {
            x: n.x * s,
            y: n.y * s,
            z: n.z * s,
            w: c,
        }
    }

    /// Normalizes the quaternion, falling back to [`Quat::IDENTITY`] if degenerate.
    #[must_use]
    pub fn normalized(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len.is_finite() && len > 0.0 {
            Self {
                x: self.x / len,
                y: self.y / len,
                z: self.z / len,
                w: self.w / len,
            }
        } else {
            Self::IDENTITY
        }
    }

    /// Conjugate (inverse for a unit quaternion).
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Composes `self` followed by `rhs` (`self * rhs`).
    #[must_use]
    pub fn mul_quat(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
        .normalized()
    }

    /// Rotates vector `v` by this unit quaternion.
    #[inline]
    #[must_use]
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    /// Spherical linear interpolation between two unit quaternions along the shortest arc.
    #[must_use]
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = self.normalized();
        let mut b = other.normalized();
        let mut dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if dot < 0.0 {
            dot = -dot;
            b = Self {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
        }
        if dot > 0.9995 {
            return Self {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t,
                w: a.w + (b.w - a.w) * t,
            }
            .normalized();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        if !sin_theta.is_finite() || sin_theta.abs() < 1e-12 {
            return a;
        }
        let w0 = ((1.0 - t) * theta).sin() / sin_theta;
        let w1 = (t * theta).sin() / sin_theta;
        Self {
            x: a.x * w0 + b.x * w1,
            y: a.y * w0 + b.y * w1,
            z: a.z * w0 + b.z * w1,
            w: a.w * w0 + b.w * w1,
        }
        .normalized()
    }

    /// Builds a right-handed camera orientation looking along `forward` with approximate `up`.
    ///
    /// Camera local axes follow the standard right-handed convention:
    /// `+X` right, `+Y` up, `-Z` forward.
    #[must_use]
    pub fn look_direction(forward: Vec3, up: Vec3) -> Self {
        let Some(f) = forward.normalized() else {
            return Self::IDENTITY;
        };
        let fallback_up = if f.dot(Vec3::Z).abs() < 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let up_ref = up.normalized().unwrap_or(fallback_up);
        let right = f
            .cross(up_ref)
            .normalized()
            .or_else(|| f.cross(fallback_up).normalized())
            .unwrap_or(Vec3::X);
        let true_up = right.cross(f);
        // Columns of rotation matrix M = [right, true_up, -f]
        let back = -f;
        Self::from_basis(right, true_up, back)
    }

    /// Constructs a quaternion from an orthonormal basis `(x_axis, y_axis, z_axis)`.
    #[must_use]
    pub fn from_basis(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3) -> Self {
        let m00 = x_axis.x;
        let m10 = x_axis.y;
        let m20 = x_axis.z;
        let m01 = y_axis.x;
        let m11 = y_axis.y;
        let m21 = y_axis.z;
        let m02 = z_axis.x;
        let m12 = z_axis.y;
        let m22 = z_axis.z;

        let trace = m00 + m11 + m22;
        if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            Self {
                x: (m21 - m12) / s,
                y: (m02 - m20) / s,
                z: (m10 - m01) / s,
                w: 0.25 * s,
            }
            .normalized()
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self {
                x: 0.25 * s,
                y: (m01 + m10) / s,
                z: (m02 + m20) / s,
                w: (m21 - m12) / s,
            }
            .normalized()
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self {
                x: (m01 + m10) / s,
                y: 0.25 * s,
                z: (m12 + m21) / s,
                w: (m02 - m20) / s,
            }
            .normalized()
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self {
                x: (m02 + m20) / s,
                y: (m12 + m21) / s,
                z: 0.25 * s,
                w: (m10 - m01) / s,
            }
            .normalized()
        }
    }
}

/// Proper rigid transform in `f64`: a rotation followed by a translation.
///
/// Maps a local point `p` to `translation + rotation.rotate(p)`. It has no scale and no mirror,
/// so lengths, angles, winding and ray parameters `t` are preserved. Constructors keep the
/// rotation normalized and in canonical form (`w >= 0`), so the identity rotation always compares
/// equal to [`Quat::IDENTITY`] and every identity-rotation operation is bit-exact with plain
/// translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidTransform3 {
    /// Unit rotation quaternion applied first.
    pub rotation: Quat,
    /// `f64` world translation applied after the rotation.
    pub translation: Vec3,
}

impl Default for RigidTransform3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Vec3> for RigidTransform3 {
    fn from(translation: Vec3) -> Self {
        Self::from_translation(translation)
    }
}

impl RigidTransform3 {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        rotation: Quat::IDENTITY,
        translation: Vec3::ZERO,
    };

    /// Creates a transform from `rotation` and `translation`.
    ///
    /// The rotation is normalized and canonicalized (`w >= 0`); a degenerate or non-finite
    /// rotation becomes [`Quat::IDENTITY`]. A non-finite translation becomes [`Vec3::ZERO`].
    #[must_use]
    pub fn new(rotation: Quat, translation: Vec3) -> Self {
        Self {
            rotation: canonical_rotation(rotation),
            translation: if translation.is_finite() {
                translation
            } else {
                Vec3::ZERO
            },
        }
    }

    /// Creates a pure translation.
    #[must_use]
    pub fn from_translation(translation: Vec3) -> Self {
        Self::new(Quat::IDENTITY, translation)
    }

    /// Creates a transform from the images of the local X, Y and Z axes (the columns of a 3×3
    /// rotation matrix) and a translation.
    ///
    /// Returns `None` unless the axes are finite, unit length and mutually orthogonal within
    /// `1e-6`, and form a right-handed basis (no mirror), or if `translation` is not finite.
    #[must_use]
    pub fn from_axes(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3, translation: Vec3) -> Option<Self> {
        const TOL: f64 = 1e-6;
        if !x_axis.is_finite()
            || !y_axis.is_finite()
            || !z_axis.is_finite()
            || !translation.is_finite()
        {
            return None;
        }
        let unit = |v: Vec3| (v.length_squared() - 1.0).abs() <= TOL;
        if !unit(x_axis)
            || !unit(y_axis)
            || !unit(z_axis)
            || x_axis.dot(y_axis).abs() > TOL
            || y_axis.dot(z_axis).abs() > TOL
            || z_axis.dot(x_axis).abs() > TOL
            || x_axis.cross(y_axis).dot(z_axis) <= 0.0
        {
            return None;
        }
        Some(Self::new(
            Quat::from_basis(x_axis, y_axis, z_axis),
            translation,
        ))
    }

    /// Returns `true` if the rotation and translation are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        let q = self.rotation;
        q.x.is_finite()
            && q.y.is_finite()
            && q.z.is_finite()
            && q.w.is_finite()
            && self.translation.is_finite()
    }

    /// Returns `true` if the rotation is not exactly [`Quat::IDENTITY`].
    #[inline]
    #[must_use]
    pub fn has_rotation(&self) -> bool {
        self.rotation != Quat::IDENTITY
    }

    /// Maps local point `p` to world space.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        if self.has_rotation() {
            self.translation + self.rotation.rotate(p)
        } else {
            self.translation + p
        }
    }

    /// Rotates local direction `v` into world space.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        if self.has_rotation() {
            self.rotation.rotate(v)
        } else {
            v
        }
    }

    /// Maps world point `p` to local space (`f64` subtraction first, then the inverse rotation).
    #[inline]
    #[must_use]
    pub fn inverse_transform_point(&self, p: Vec3) -> Vec3 {
        let rel = p - self.translation;
        if self.has_rotation() {
            self.rotation.conjugate().rotate(rel)
        } else {
            rel
        }
    }

    /// Rotates world direction `v` into local space.
    #[inline]
    #[must_use]
    pub fn inverse_transform_vector(&self, v: Vec3) -> Vec3 {
        if self.has_rotation() {
            self.rotation.conjugate().rotate(v)
        } else {
            v
        }
    }

    /// Returns the rotation as a row-major 3×3 matrix.
    #[must_use]
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let ex = self.rotation.rotate(Vec3::X);
        let ey = self.rotation.rotate(Vec3::Y);
        let ez = self.rotation.rotate(Vec3::Z);
        [[ex.x, ey.x, ez.x], [ex.y, ey.y, ez.y], [ex.z, ey.z, ez.z]]
    }

    /// Axis-aligned box, relative to [`Self::translation`], that contains `local` after rotation.
    ///
    /// Equals `local` exactly when there is no rotation. Empty input stays empty.
    #[must_use]
    pub fn rotate_bounds(&self, local: Bounds3) -> Bounds3 {
        if local.is_empty() || !self.has_rotation() {
            return local;
        }
        let m = self.rotation_matrix();
        let center = (local.min + local.max) * 0.5;
        let half = (local.max - local.min) * 0.5;
        let c = self.rotation.rotate(center);
        let row_extent = |row: [f64; 3]| {
            let [a, b, d] = row;
            a.abs() * half.x + b.abs() * half.y + d.abs() * half.z
        };
        let [r0, r1, r2] = m;
        let e = Vec3::new(row_extent(r0), row_extent(r1), row_extent(r2));
        // Pad by a relative epsilon so the rotated box stays conservative after rounding.
        let pad = Vec3::splat((e.length() + c.length()) * 1e-12);
        Bounds3::from_corners(c - e - pad, c + e + pad)
    }

    /// World-space axis-aligned box containing `local` after this transform.
    #[must_use]
    pub fn transform_bounds(&self, local: Bounds3) -> Bounds3 {
        let rotated = self.rotate_bounds(local);
        if rotated.is_empty() || !self.translation.is_finite() {
            return Bounds3::EMPTY;
        }
        Bounds3 {
            min: self.translation + rotated.min,
            max: self.translation + rotated.max,
        }
    }

    /// Composes `self` after `inner`: `self.transform_point(inner.transform_point(p))`.
    #[must_use]
    pub fn mul_transform(&self, inner: &Self) -> Self {
        Self::new(
            self.rotation.mul_quat(inner.rotation),
            self.transform_point(inner.translation),
        )
    }

    /// Inverse transform.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let inv_rot = self.rotation.conjugate();
        Self::new(inv_rot, -inv_rot.rotate(self.translation))
    }
}

fn canonical_rotation(q: Quat) -> Quat {
    if !(q.x.is_finite() && q.y.is_finite() && q.z.is_finite() && q.w.is_finite()) {
        return Quat::IDENTITY;
    }
    if q == Quat::IDENTITY {
        return q;
    }
    let n = q.normalized();
    let n = if n.w < 0.0 {
        Quat {
            x: -n.x,
            y: -n.y,
            z: -n.z,
            w: -n.w,
        }
    } else {
        n
    };
    // Snap rotations that round to the identity, so `has_rotation` stays exact and cheap.
    if n.x == 0.0 && n.y == 0.0 && n.z == 0.0 {
        Quat::IDENTITY
    } else {
        n
    }
}

/// Column-major 4×4 matrix in `f64`, compatible with WGSL column-major layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    /// Column 0.
    pub c0: Vec4,
    /// Column 1.
    pub c1: Vec4,
    /// Column 2.
    pub c2: Vec4,
    /// Column 3.
    pub c3: Vec4,
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    /// Identity 4×4 matrix.
    pub const IDENTITY: Self = Self {
        c0: Vec4::new(1.0, 0.0, 0.0, 0.0),
        c1: Vec4::new(0.0, 1.0, 0.0, 0.0),
        c2: Vec4::new(0.0, 0.0, 1.0, 0.0),
        c3: Vec4::new(0.0, 0.0, 0.0, 1.0),
    };

    /// Constructs a matrix from four columns.
    #[must_use]
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self { c0, c1, c2, c3 }
    }

    /// Converts to column-major `[[f32; 4]; 4]` suitable for GPU uniform buffers.
    #[must_use]
    pub fn to_cols_array_f32(self) -> [[f32; 4]; 4] {
        [
            self.c0.to_f32(),
            self.c1.to_f32(),
            self.c2.to_f32(),
            self.c3.to_f32(),
        ]
    }

    /// Returns row `r` (0..4) as a [`Vec4`].
    #[must_use]
    pub const fn row(self, r: usize) -> Vec4 {
        match r {
            0 => Vec4::new(self.c0.x, self.c1.x, self.c2.x, self.c3.x),
            1 => Vec4::new(self.c0.y, self.c1.y, self.c2.y, self.c3.y),
            2 => Vec4::new(self.c0.z, self.c1.z, self.c2.z, self.c3.z),
            _ => Vec4::new(self.c0.w, self.c1.w, self.c2.w, self.c3.w),
        }
    }

    /// Multiplies `self` by a column vector `v`.
    #[must_use]
    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        Vec4::new(
            self.c0.x * v.x + self.c1.x * v.y + self.c2.x * v.z + self.c3.x * v.w,
            self.c0.y * v.x + self.c1.y * v.y + self.c2.y * v.z + self.c3.y * v.w,
            self.c0.z * v.x + self.c1.z * v.y + self.c2.z * v.z + self.c3.z * v.w,
            self.c0.w * v.x + self.c1.w * v.y + self.c2.w * v.z + self.c3.w * v.w,
        )
    }

    /// Matrix multiplication `self * rhs`.
    #[must_use]
    pub fn mul_mat4(self, rhs: Self) -> Self {
        Self::from_cols(
            self.mul_vec4(rhs.c0),
            self.mul_vec4(rhs.c1),
            self.mul_vec4(rhs.c2),
            self.mul_vec4(rhs.c3),
        )
    }

    /// Right-handed camera-relative view matrix from camera orientation `rotation`.
    ///
    /// Because world coordinates are shifted by `-camera_position` in `f64` before projection,
    /// the camera sits at the origin `(0, 0, 0)` and the view matrix is pure rotation (`R^T`).
    #[must_use]
    pub fn view_relative(rotation: Quat) -> Self {
        let right = rotation.rotate(Vec3::X);
        let up = rotation.rotate(Vec3::Y);
        let back = rotation.rotate(Vec3::Z);
        Self::from_cols(
            Vec4::new(right.x, up.x, back.x, 0.0),
            Vec4::new(right.y, up.y, back.y, 0.0),
            Vec4::new(right.z, up.z, back.z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Right-handed infinite Reversed-Z perspective projection for `wgpu` NDC (`z ∈ [0, 1]`).
    ///
    /// Maps `z = -near` to NDC `1.0` and `z → -∞` to NDC `0.0`.
    /// Pair with `Depth32Float`, clear `0.0`, and `CompareFunction::GreaterEqual`.
    #[must_use]
    pub fn perspective_infinite_reverse_rh(fov_y_rad: f64, aspect: f64, near: f64) -> Self {
        let fov = fov_y_rad.clamp(1e-4, std::f64::consts::PI - 1e-4);
        let aspect = if aspect.is_finite() && aspect > 1e-6 {
            aspect
        } else {
            1.0
        };
        let near = if near.is_finite() && near > 1e-9 {
            near
        } else {
            0.01
        };
        let f = 1.0 / (0.5 * fov).tan();
        Self::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        )
    }

    /// Right-handed Reversed-Z orthographic projection for `wgpu` NDC (`z ∈ [0, 1]`).
    ///
    /// Maps `z = -near` to NDC `1.0` and `z = -far` to NDC `0.0`.
    #[must_use]
    pub fn orthographic_reverse_rh(half_width: f64, half_height: f64, near: f64, far: f64) -> Self {
        let hw = if half_width.is_finite() && half_width > 1e-12 {
            half_width
        } else {
            1.0
        };
        let hh = if half_height.is_finite() && half_height > 1e-12 {
            half_height
        } else {
            1.0
        };
        let span = far - near;
        let inv_span = if span.is_finite() && span.abs() > 1e-12 {
            1.0 / span
        } else {
            1.0
        };
        // z_ndc = (z_eye + far) / (far - near)
        // at z_eye = -near => (far - near)/(far - near) = 1.0
        // at z_eye = -far  => 0.0
        Self::from_cols(
            Vec4::new(1.0 / hw, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / hh, 0.0, 0.0),
            Vec4::new(0.0, 0.0, inv_span, 0.0),
            Vec4::new(0.0, 0.0, far * inv_span, 1.0),
        )
    }

    /// Computes the matrix inverse, or `None` if singular or non-finite.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        let m00 = self.c0.x;
        let m01 = self.c1.x;
        let m02 = self.c2.x;
        let m03 = self.c3.x;
        let m10 = self.c0.y;
        let m11 = self.c1.y;
        let m12 = self.c2.y;
        let m13 = self.c3.y;
        let m20 = self.c0.z;
        let m21 = self.c1.z;
        let m22 = self.c2.z;
        let m23 = self.c3.z;
        let m30 = self.c0.w;
        let m31 = self.c1.w;
        let m32 = self.c2.w;
        let m33 = self.c3.w;

        let s0 = m00 * m11 - m10 * m01;
        let s1 = m00 * m12 - m10 * m02;
        let s2 = m00 * m13 - m10 * m03;
        let s3 = m01 * m12 - m11 * m02;
        let s4 = m01 * m13 - m11 * m03;
        let s5 = m02 * m13 - m12 * m03;

        let c5 = m22 * m33 - m32 * m23;
        let c4 = m21 * m33 - m31 * m23;
        let c3 = m21 * m32 - m31 * m22;
        let c2 = m20 * m33 - m30 * m23;
        let c1 = m20 * m32 - m30 * m22;
        let c0 = m20 * m31 - m30 * m21;

        let det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
        if !det.is_finite() || det.abs() <= 1e-24 {
            return None;
        }
        let inv = 1.0 / det;

        Some(Self::from_cols(
            Vec4::new(
                (m11 * c5 - m12 * c4 + m13 * c3) * inv,
                (-m10 * c5 + m12 * c2 - m13 * c1) * inv,
                (m10 * c4 - m11 * c2 + m13 * c0) * inv,
                (-m10 * c3 + m11 * c1 - m12 * c0) * inv,
            ),
            Vec4::new(
                (-m01 * c5 + m02 * c4 - m03 * c3) * inv,
                (m00 * c5 - m02 * c2 + m03 * c1) * inv,
                (-m00 * c4 + m01 * c2 - m03 * c0) * inv,
                (m00 * c3 - m01 * c1 + m02 * c0) * inv,
            ),
            Vec4::new(
                (m31 * s5 - m32 * s4 + m33 * s3) * inv,
                (-m30 * s5 + m32 * s2 - m33 * s1) * inv,
                (m30 * s4 - m31 * s2 + m33 * s0) * inv,
                (-m30 * s3 + m31 * s1 - m32 * s0) * inv,
            ),
            Vec4::new(
                (-m21 * s5 + m22 * s4 - m23 * s3) * inv,
                (m20 * s5 - m22 * s2 + m23 * s1) * inv,
                (-m20 * s4 + m21 * s2 - m23 * s0) * inv,
                (m20 * s3 - m21 * s1 + m22 * s0) * inv,
            ),
        ))
    }
}

/// Splits an `f64` coordinate into a high `f32` and the `f32` remainder.
///
/// Subtracting `(hi - cam_hi) + (lo - cam_lo)` in a WGSL vertex shader preserves ~48 bits of
/// precision near the camera, eliminating jitter at national grid coordinates (`10^6..10^9`).
#[must_use]
pub fn split(v: f64) -> (f32, f32) {
    if !v.is_finite() {
        return (0.0, 0.0);
    }
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

/// Splits a 2D `f64` point into `([hi_x, hi_y], [lo_x, lo_y])`.
#[must_use]
pub fn split2(p: Vec2) -> ([f32; 2], [f32; 2]) {
    let (hx, lx) = split(p.x);
    let (hy, ly) = split(p.y);
    ([hx, hy], [lx, ly])
}

/// An axis-aligned 2D bounding box in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds2 {
    /// Minimum corner.
    pub min: Vec2,
    /// Maximum corner.
    pub max: Vec2,
}

impl Default for Bounds2 {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bounds2 {
    /// An empty bounding box.
    pub const EMPTY: Self = Self {
        min: Vec2::new(f64::INFINITY, f64::INFINITY),
        max: Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    /// Creates a box containing both corners in any order.
    #[must_use]
    pub fn from_corners(a: Vec2, b: Vec2) -> Self {
        if !a.is_finite() || !b.is_finite() {
            return Self::EMPTY;
        }
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// Returns `true` if the box contains no finite points.
    #[must_use]
    pub fn is_empty(self) -> bool {
        !self.min.is_finite()
            || !self.max.is_finite()
            || self.min.x > self.max.x
            || self.min.y > self.max.y
    }

    /// Expands the box to include `p`.
    pub fn include(&mut self, p: Vec2) {
        if !p.is_finite() {
            return;
        }
        if self.is_empty() {
            self.min = p;
            self.max = p;
        } else {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    /// Center of the box, or `None` if empty.
    #[must_use]
    pub fn center(self) -> Option<Vec2> {
        (!self.is_empty()).then(|| (self.min + self.max) * 0.5)
    }

    /// Extent of the box, or [`Vec2::ZERO`] if empty.
    #[must_use]
    pub fn size(self) -> Vec2 {
        if self.is_empty() {
            Vec2::ZERO
        } else {
            self.max - self.min
        }
    }

    /// Returns `true` if `self` and `other` overlap (touching edges count).
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
    }
}

/// An axis-aligned 3D bounding box in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds3 {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl Default for Bounds3 {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bounds3 {
    /// An empty 3D bounding box.
    pub const EMPTY: Self = Self {
        min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    /// Creates a box containing both corners in any order.
    #[must_use]
    pub fn from_corners(a: Vec3, b: Vec3) -> Self {
        if !a.is_finite() || !b.is_finite() {
            return Self::EMPTY;
        }
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// Returns `true` if the box contains no finite points.
    #[must_use]
    pub fn is_empty(self) -> bool {
        !self.min.is_finite()
            || !self.max.is_finite()
            || self.min.x > self.max.x
            || self.min.y > self.max.y
            || self.min.z > self.max.z
    }

    /// Expands the box to include `p`.
    pub fn include(&mut self, p: Vec3) {
        if !p.is_finite() {
            return;
        }
        if self.is_empty() {
            self.min = p;
            self.max = p;
        } else {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    /// Center of the box, or `None` if empty.
    #[must_use]
    pub fn center(self) -> Option<Vec3> {
        (!self.is_empty()).then(|| (self.min + self.max) * 0.5)
    }

    /// Extent of the box, or [`Vec3::ZERO`] if empty.
    #[must_use]
    pub fn size(self) -> Vec3 {
        if self.is_empty() {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }

    /// Bounding sphere radius around [`Bounds3::center`].
    #[must_use]
    pub fn radius(self) -> f64 {
        self.size().length() * 0.5
    }

    /// Returns the union of two 3D bounding boxes.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            other
        } else if other.is_empty() {
            self
        } else {
            Self {
                min: self.min.min(other.min),
                max: self.max.max(other.max),
            }
        }
    }

    /// Expands `self` to include every point inside `other`.
    pub fn include_bounds(&mut self, other: Self) {
        *self = self.union(other);
    }

    /// Returns `true` if `self` and `other` overlap (touching faces count).
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Surface area of the box (used for SAH BVH splitting), or `0.0` if empty.
    #[must_use]
    pub fn surface_area(self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let s = self.max - self.min;
        2.0 * (s.x * s.y + s.y * s.z + s.z * s.x)
    }

    /// Squared Euclidean distance from `point` to the closest point inside or on the box.
    ///
    /// Returns `f64::INFINITY` if the box is empty or `point` is non-finite.
    #[must_use]
    pub fn distance_sq_to_point(self, point: Vec3) -> f64 {
        if self.is_empty() || !point.is_finite() {
            return f64::INFINITY;
        }
        let dx = if point.x < self.min.x {
            self.min.x - point.x
        } else if point.x > self.max.x {
            point.x - self.max.x
        } else {
            0.0
        };
        let dy = if point.y < self.min.y {
            self.min.y - point.y
        } else if point.y > self.max.y {
            point.y - self.max.y
        } else {
            0.0
        };
        let dz = if point.z < self.min.z {
            self.min.z - point.z
        } else if point.z > self.max.z {
            point.z - self.max.z
        } else {
            0.0
        };
        dx * dx + dy * dy + dz * dz
    }

    /// Slab intersection test against `ray` over `[0.0, t_max]`.
    ///
    /// Returns `Some((t_near, t_far))` when the ray hits the box within `[0.0, t_max]`.
    /// Accepts `t_max = f64::INFINITY` as an unbounded ray while rejecting `NaN` or negative `t_max`.
    #[must_use]
    pub fn intersect_ray(self, ray: Ray, t_max: f64) -> Option<(f64, f64)> {
        if self.is_empty() || t_max.is_nan() || t_max < 0.0 {
            return None;
        }
        let mut tmin = 0.0_f64;
        let mut tmax = t_max;

        let axes = [
            (ray.origin.x, ray.direction.x, self.min.x, self.max.x),
            (ray.origin.y, ray.direction.y, self.min.y, self.max.y),
            (ray.origin.z, ray.direction.z, self.min.z, self.max.z),
        ];
        for (orig, dir, bmin, bmax) in axes {
            if dir.abs() <= 1e-18 {
                if orig < bmin || orig > bmax {
                    return None;
                }
            } else {
                let inv = 1.0 / dir;
                let mut t0 = (bmin - orig) * inv;
                let mut t1 = (bmax - orig) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmax < tmin {
                    return None;
                }
            }
        }
        Some((tmin, tmax))
    }

    /// Slab intersection test using precomputed reciprocal ray direction `inv_dir`.
    ///
    /// Eliminates three `f64` divisions per BVH node during traversal.
    #[inline]
    #[must_use]
    pub(crate) fn intersect_ray_precomputed(
        self,
        origin: Vec3,
        dir: Vec3,
        inv_dir: Vec3,
        t_max: f64,
    ) -> Option<(f64, f64)> {
        let mut tmin = 0.0_f64;
        let mut tmax = t_max;

        if dir.x.abs() <= 1e-18 {
            if origin.x < self.min.x || origin.x > self.max.x {
                return None;
            }
        } else {
            let mut t0 = (self.min.x - origin.x) * inv_dir.x;
            let mut t1 = (self.max.x - origin.x) * inv_dir.x;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
        if dir.y.abs() <= 1e-18 {
            if origin.y < self.min.y || origin.y > self.max.y {
                return None;
            }
        } else {
            let mut t0 = (self.min.y - origin.y) * inv_dir.y;
            let mut t1 = (self.max.y - origin.y) * inv_dir.y;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
        if dir.z.abs() <= 1e-18 {
            if origin.z < self.min.z || origin.z > self.max.z {
                return None;
            }
        } else {
            let mut t0 = (self.min.z - origin.z) * inv_dir.z;
            let mut t1 = (self.max.z - origin.z) * inv_dir.z;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
        Some((tmin, tmax))
    }
}

/// A 3D ray in `f64` world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Origin of the ray.
    pub origin: Vec3,
    /// Unit direction vector.
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray, normalizing `direction`. Returns `None` if invalid.
    #[must_use]
    pub fn new(origin: Vec3, direction: Vec3) -> Option<Self> {
        if !origin.is_finite() {
            return None;
        }
        let dir = direction.normalized()?;
        Some(Self {
            origin,
            direction: dir,
        })
    }

    /// Evaluates the point at distance `t` along the ray.
    #[must_use]
    pub fn at(self, t: f64) -> Vec3 {
        self.origin + self.direction * t
    }

    /// Intersects the ray with `plane`, returning signed parameter `t` (`>= 0` if in front of the
    /// ray origin), or `None` when the ray is parallel to the plane.
    #[must_use]
    pub fn intersect_plane(self, plane: Plane) -> Option<f64> {
        let denom = plane.normal.dot(self.direction);
        if !denom.is_finite() || denom.abs() <= 1e-14 {
            return None;
        }
        let t = -(plane.normal.dot(self.origin) + plane.d) / denom;
        t.is_finite().then_some(t)
    }
}

/// An oriented plane in `f64` world space: `normal · p + d = 0`.
///
/// Points with `signed_distance(p) >= 0` lie on the kept (front) side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// Unit normal pointing toward the kept half-space.
    pub normal: Vec3,
    /// Signed offset `d` such that `normal · p + d = 0`.
    pub d: f64,
}

impl Plane {
    /// Creates a plane from a normal and a point on the plane.
    #[must_use]
    pub fn from_normal_point(normal: Vec3, point: Vec3) -> Option<Self> {
        if !point.is_finite() {
            return None;
        }
        let n = normal.normalized()?;
        Some(Self {
            normal: n,
            d: -n.dot(point),
        })
    }

    /// Creates a normalized plane from raw coefficients `(a, b, c, d)`.
    #[must_use]
    pub fn from_vec4(v: Vec4) -> Option<Self> {
        let len = v.xyz().length();
        if !len.is_finite() || len <= 0.0 || !v.w.is_finite() {
            return None;
        }
        Some(Self {
            normal: v.xyz() / len,
            d: v.w / len,
        })
    }

    /// Signed distance from `point` to the plane (`>= 0` is inside/front).
    #[must_use]
    pub fn signed_distance(self, point: Vec3) -> f64 {
        self.normal.dot(point) + self.d
    }

    /// Converts the plane to camera-relative `[nx, ny, nz, d_rel]` for GPU clip planes.
    ///
    /// For any camera-relative point `p_rel = p - camera_pos`:
    /// `n · p_rel + d_rel = n · p + d`.
    #[must_use]
    pub fn to_camera_relative_f32(self, camera_pos: Vec3) -> [f32; 4] {
        let d_rel = self.d + self.normal.dot(camera_pos);
        [
            self.normal.x as f32,
            self.normal.y as f32,
            self.normal.z as f32,
            d_rel as f32,
        ]
    }
}

/// Six-plane view frustum in camera-relative space (for fast CPU culling).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frustum {
    /// Left, right, bottom, top, near and (optional) far planes in camera-relative space.
    ///
    /// For an infinite Reversed-Z frustum the far plane is degenerate and represented as `None`.
    pub planes: [Option<Plane>; 6],
}

impl Frustum {
    /// Extracts frustum planes from a `wgpu` NDC (`z ∈ [0, 1]`) Reversed-Z view-projection matrix.
    ///
    /// The returned planes are in the same coordinate space as the matrix input (camera-relative
    /// when built from [`Mat4::view_relative`]).
    #[must_use]
    pub fn from_view_proj_reverse_z(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let add = |a: Vec4, b: Vec4| Vec4::new(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        let sub = |a: Vec4, b: Vec4| Vec4::new(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);

        // wgpu NDC: -w <= x <= w, -w <= y <= w, 0 <= z <= w (Reversed-Z: z=w is near, z=0 is far).
        let left = Plane::from_vec4(add(r3, r0));
        let right = Plane::from_vec4(sub(r3, r0));
        let bottom = Plane::from_vec4(add(r3, r1));
        let top = Plane::from_vec4(sub(r3, r1));
        let near = Plane::from_vec4(sub(r3, r2));
        let far = Plane::from_vec4(r2);

        Self {
            planes: [left, right, bottom, top, near, far],
        }
    }

    /// Returns `true` if a world-space [`Bounds3`] may intersect this camera-relative frustum.
    #[must_use]
    pub fn intersects_bounds_world(&self, bounds: Bounds3, camera_pos: Vec3) -> bool {
        if bounds.is_empty() {
            return false;
        }
        let rel_min = bounds.min - camera_pos;
        let rel_max = bounds.max - camera_pos;
        for plane in self.planes.into_iter().flatten() {
            // Positive vertex (farthest along plane normal).
            let px = if plane.normal.x >= 0.0 {
                rel_max.x
            } else {
                rel_min.x
            };
            let py = if plane.normal.y >= 0.0 {
                rel_max.y
            } else {
                rel_min.y
            };
            let pz = if plane.normal.z >= 0.0 {
                rel_max.z
            } else {
                rel_min.z
            };
            if plane.signed_distance(Vec3::new(px, py, pz)) < 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_preserves_precision_far_from_origin() {
        let x = 4_512_345_678.125_f64;
        let (hi, lo) = split(x);
        assert!((f64::from(hi) + f64::from(lo) - x).abs() < 1e-3);
        assert!((f64::from(x as f32) - x).abs() > 1.0);
    }

    #[test]
    fn split_handles_non_finite_safely() {
        assert_eq!(split(f64::NAN), (0.0, 0.0));
        assert_eq!(split(f64::INFINITY), (0.0, 0.0));
    }

    #[test]
    fn mat4_inverse_round_trips_perspective_reverse_z() {
        let p = Mat4::perspective_infinite_reverse_rh(1.0, 16.0 / 9.0, 0.05);
        let inv = p.inverse().expect("perspective matrix is invertible");
        let prod = p.mul_mat4(inv);
        for r in 0..4 {
            let row = prod.row(r);
            let expected = match r {
                0 => Vec4::new(1.0, 0.0, 0.0, 0.0),
                1 => Vec4::new(0.0, 1.0, 0.0, 0.0),
                2 => Vec4::new(0.0, 0.0, 1.0, 0.0),
                _ => Vec4::new(0.0, 0.0, 0.0, 1.0),
            };
            assert!((row.x - expected.x).abs() < 1e-12);
            assert!((row.y - expected.y).abs() < 1e-12);
            assert!((row.z - expected.z).abs() < 1e-12);
            assert!((row.w - expected.w).abs() < 1e-12);
        }
    }

    #[test]
    fn reverse_z_maps_near_to_one_and_far_to_zero() {
        let near = 0.01;
        let p = Mat4::perspective_infinite_reverse_rh(std::f64::consts::FRAC_PI_3, 1.0, near);
        let clip_near = p.mul_vec4(Vec4::new(0.0, 0.0, -near, 1.0));
        assert!((clip_near.z / clip_near.w - 1.0).abs() < 1e-12);

        let clip_far = p.mul_vec4(Vec4::new(0.0, 0.0, -50_000.0, 1.0));
        let z_far = clip_far.z / clip_far.w;
        assert!(z_far > 0.0 && z_far < 1e-5);
    }

    #[test]
    fn frustum_culls_behind_and_keeps_in_front() {
        let rot = Quat::IDENTITY; // looking along -Z
        let vp = Mat4::perspective_infinite_reverse_rh(std::f64::consts::FRAC_PI_2, 1.0, 0.1)
            .mul_mat4(Mat4::view_relative(rot));
        let frustum = Frustum::from_view_proj_reverse_z(vp);
        let cam = Vec3::new(1_000_000.0, 2_000_000.0, 500.0);

        let in_front = Bounds3::from_corners(
            cam + Vec3::new(-1.0, -1.0, -12.0),
            cam + Vec3::new(1.0, 1.0, -8.0),
        );
        let behind = Bounds3::from_corners(
            cam + Vec3::new(-1.0, -1.0, 5.0),
            cam + Vec3::new(1.0, 1.0, 10.0),
        );
        let far_right = Bounds3::from_corners(
            cam + Vec3::new(50.0, -1.0, -12.0),
            cam + Vec3::new(60.0, 1.0, -8.0),
        );

        assert!(frustum.intersects_bounds_world(in_front, cam));
        assert!(!frustum.intersects_bounds_world(behind, cam));
        assert!(!frustum.intersects_bounds_world(far_right, cam));
    }

    #[test]
    fn rigid_transform_identity_is_bit_exact_and_sanitizes_input() {
        let t = Vec3::new(661_858.125, 4_491_159.875, 120.25);
        let p = Vec3::new(0.1, -0.2, 0.3);
        let place = RigidTransform3::from_translation(t);
        assert!(!place.has_rotation());
        assert_eq!(place.transform_point(p), t + p);
        assert_eq!(place.inverse_transform_point(t + p), (t + p) - t);
        // `-identity` is the identity rotation too.
        let neg = RigidTransform3::new(
            Quat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: -1.0,
            },
            t,
        );
        assert!(!neg.has_rotation());
        let bad = RigidTransform3::new(
            Quat {
                x: f64::NAN,
                y: 0.0,
                z: 0.0,
                w: 1.0,
            },
            Vec3::new(f64::INFINITY, 0.0, 0.0),
        );
        assert_eq!(bad, RigidTransform3::IDENTITY);
        let b = Bounds3::from_corners(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(place.rotate_bounds(b), b);
    }

    #[test]
    fn rigid_transform_rotation_round_trips_and_bounds_are_conservative() {
        let t = RigidTransform3::new(
            Quat::from_axis_angle(Vec3::new(0.3, -1.0, 0.5), 1.1),
            Vec3::new(5_000_000.0, -3.5, 12.0),
        );
        let local = Bounds3::from_corners(Vec3::new(-1.0, -0.5, 0.0), Vec3::new(2.0, 0.5, 4.0));
        let world = t.transform_bounds(local);
        for i in 0..8u32 {
            let corner = Vec3::new(
                if i & 1 == 0 { local.min.x } else { local.max.x },
                if i & 2 == 0 { local.min.y } else { local.max.y },
                if i & 4 == 0 { local.min.z } else { local.max.z },
            );
            let w = t.transform_point(corner);
            assert!(w.x >= world.min.x && w.y >= world.min.y && w.z >= world.min.z);
            assert!(w.x <= world.max.x && w.y <= world.max.y && w.z <= world.max.z);
            assert!(t.inverse_transform_point(w).approx_eq(corner, 1e-9));
            assert!(t.inverse().transform_point(w).approx_eq(corner, 1e-8));
        }
        let m = t.rotation_matrix();
        let ex = t.transform_vector(Vec3::X);
        assert!((m[0][0] - ex.x).abs() < 1e-15 && (m[2][0] - ex.z).abs() < 1e-15);
        let rebuilt = RigidTransform3::from_axes(
            t.transform_vector(Vec3::X),
            t.transform_vector(Vec3::Y),
            t.transform_vector(Vec3::Z),
            t.translation,
        )
        .unwrap();
        assert!(
            rebuilt
                .transform_point(Vec3::splat(1.0))
                .approx_eq(t.transform_point(Vec3::splat(1.0)), 1e-8)
        );
        // Mirrors and scales are rejected.
        assert!(RigidTransform3::from_axes(-Vec3::X, Vec3::Y, Vec3::Z, Vec3::ZERO).is_none());
        assert!(RigidTransform3::from_axes(Vec3::X * 2.0, Vec3::Y, Vec3::Z, Vec3::ZERO).is_none());
        let composed = t.mul_transform(&t.inverse());
        assert!(
            composed
                .transform_point(Vec3::new(1.0, 2.0, 3.0))
                .approx_eq(Vec3::new(1.0, 2.0, 3.0), 1e-8)
        );
    }
}
