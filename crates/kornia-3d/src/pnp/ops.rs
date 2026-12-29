use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec2F64, Vec3AF32, Vec3F64};
use kornia_imgproc::calibration::distortion::{distort_point_polynomial, PolynomialDistortion};
use kornia_imgproc::calibration::CameraIntrinsic;
use nalgebra::{Matrix3, Vector3};

use super::{PnPError, PnPIntrinsics, PnPResult};

/// Whether every component of `v` is finite.
#[inline]
pub(crate) fn vec3_is_finite(v: Vec3AF32) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Whether both components of `v` are finite.
#[inline]
pub(crate) fn vec2_is_finite(v: Vec2F32) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

/// The map from a pixel to its unit ray, `normalize(K⁻¹ [u, v, 1])`, from
/// `fx`, `fy`, `cx` and `cy` (skew is ignored).
#[inline]
pub(super) fn pixel_to_bearing(k: &Mat3AF32) -> impl Fn(Vec2F32) -> Vec3F64 {
    let fx = f64::from(k.x_axis().x);
    let fy = f64::from(k.y_axis().y);
    let cx = f64::from(k.z_axis().x);
    let cy = f64::from(k.z_axis().y);
    move |uv| {
        Vec3F64::new(
            (f64::from(uv.x) - cx) / fx,
            (f64::from(uv.y) - cy) / fy,
            1.0,
        )
        .normalize()
    }
}

/// Columns of an orthonormal frame with the unit vector `e1` as its first axis
/// and its third along `normal` (perpendicular to `e1`).
#[inline]
pub(super) fn orthonormal_frame(e1: Vec3F64, normal: Vec3F64) -> Mat3F64 {
    let e3 = normal.normalize();
    Mat3F64::from_cols(e1, e3.cross(e1), e3)
}

/// The pose of a minimal solver in `f32`, with a zero `rvec`, or `None` when it
/// is not finite.
#[inline]
pub(super) fn minimal_pose(r: Mat3F64, t: Vec3F64) -> Option<PnPResult> {
    // Checked after the f32 cast, which overflows a translation past f32::MAX.
    let translation = Vec3AF32::new(t.x as f32, t.y as f32, t.z as f32);
    (r.is_finite() && vec3_is_finite(translation)).then(|| PnPResult {
        rotation: Mat3AF32::from_cols_array(&r.to_cols_array().map(|v| v as f32)),
        translation,
        rvec: Vec3AF32::ZERO,
        reproj_rmse: None,
        num_iterations: None,
        converged: Some(true),
    })
}

/// Compute the centroid of a set of points.
pub(crate) fn compute_centroid(pts: &[Vec3AF32]) -> Vec3AF32 {
    let n = pts.len() as f32;
    let sum = pts.iter().copied().fold(Vec3AF32::ZERO, |acc, p| acc + p);
    sum / n
}

/// The centroid of `points` and their covariance about it, in `f64`: in `f32` the centroid of 500
/// points 1 km from the origin is off by 0.6 mm.
pub(super) fn centroid_and_covariance<K: PnPIntrinsics>(
    points: &[K::Vec3],
) -> (Vec3F64, Matrix3<f64>) {
    let n = points.len() as f64;
    let sum = points.iter().fold(Vec3F64::ZERO, |sum, &p| sum + p.into());
    let centroid = sum / n;
    let scatter = points.iter().fold(Matrix3::zeros(), |scatter, &p| {
        let d = Vector3::from(p.into() - centroid);
        scatter + d * d.transpose()
    });
    (centroid, scatter / n)
}

/// Root-mean-square reprojection error in pixels over the points in front of the camera, from the
/// points in the camera frame and their pixels.
pub(super) fn compute_rmse_f64(
    matches: impl Iterator<Item = (Vec3F64, Vec2F64)>,
    camera: &CameraIntrinsic,
    distortion: Option<&PolynomialDistortion>,
) -> Result<f64, PnPError> {
    let (mut sum_sq, mut in_front) = (0.0, 0.0);
    for (p, uv) in matches {
        if p.z <= 0.0 {
            continue;
        }
        let inv_z = 1.0 / p.z;
        let u = camera.fx * p.x * inv_z + camera.cx;
        let v = camera.fy * p.y * inv_z + camera.cy;
        let (u, v) = distortion.map_or((u, v), |d| distort_point_polynomial(u, v, camera, d));
        sum_sq += (u - uv.x).powi(2) + (v - uv.y).powi(2);
        in_front += 1.0;
    }
    let rmse = (in_front > 0.0).then_some((sum_sq / in_front).sqrt());
    rmse.ok_or(PnPError::CheiralityCheckFailed)
}

/// Construct compact intrinsics vectors used for fast projection.
pub(crate) fn intrinsics_as_vectors(k: &Mat3AF32) -> (Vec3AF32, Vec3AF32) {
    // For pinhole intrinsics K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    // columns are: x_axis=(fx,0,0), y_axis=(0,fy,0), z_axis=(cx,cy,1).
    let fx = k.x_axis().x;
    let fy = k.y_axis().y;
    let cx = k.z_axis().x;
    let cy = k.z_axis().y;
    (Vec3AF32::new(fx, 0.0, cx), Vec3AF32::new(0.0, fy, cy))
}

/// Compute squared reprojection error for a single correspondence.
/// If `skip_if_behind` is true, returns `None` for points with non-positive depth.
pub(crate) fn project_sq_error(
    world_point: &Vec3AF32,
    image_point: &Vec2F32,
    r_mat: &Mat3AF32,
    t_vec: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    skip_if_behind: bool,
) -> Option<f32> {
    let pc = *r_mat * *world_point + *t_vec;
    if skip_if_behind && pc.z <= 0.0 {
        return None;
    }
    let inv_z = 1.0 / pc.z;
    let u_hat = intr_x.dot(pc) * inv_z;
    let v_hat = intr_y.dot(pc) * inv_z;
    let du = u_hat - image_point.x;
    let dv = v_hat - image_point.y;
    Some(du.mul_add(du, dv * dv))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_centroid() {
        let pts = [
            Vec3AF32::new(1.0, 2.0, 3.0),
            Vec3AF32::new(4.0, 5.0, 6.0),
            Vec3AF32::new(7.0, 8.0, 9.0),
        ];
        let c = compute_centroid(&pts);
        assert_eq!(c, Vec3AF32::new(4.0, 5.0, 6.0));
    }
}
