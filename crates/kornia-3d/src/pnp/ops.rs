use kornia_algebra::{Mat3AF32, Vec2F32, Vec2F64, Vec3AF32};
use kornia_imgproc::calibration::{
    distortion::{
        distort_point_polynomial, undistort_normalized_point_iter, PolynomialDistortion,
        TermCriteria,
    },
    CameraIntrinsic,
};

use super::PnPError;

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

/// Compute the centroid of a set of points.
pub(crate) fn compute_centroid(pts: &[Vec3AF32]) -> Vec3AF32 {
    let n = pts.len() as f32;
    let sum = pts.iter().copied().fold(Vec3AF32::ZERO, |acc, p| acc + p);
    sum / n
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

/// Termination criteria when undistorting image points.
const UNDISTORT_CRITERIA: TermCriteria = TermCriteria {
    max_iter: 20,
    eps: 1e-2,
};

/// Undistorted normalized coordinates of the pixel `(u, v)`, or `None` if
/// inverting `dist` does not converge to a finite point.
pub(crate) fn undistorted_normalized_from_pixel(
    u: f64,
    v: f64,
    intr: &CameraIntrinsic,
    dist: &PolynomialDistortion,
) -> Option<Vec2F64> {
    if intr.fx.abs() < 1e-12 || intr.fy.abs() < 1e-12 {
        return None;
    }
    let x0 = (u - intr.cx) / intr.fx;
    let y0 = (v - intr.cy) / intr.fy;
    if !(x0.is_finite() && y0.is_finite()) {
        return None;
    }
    let res = undistort_normalized_point_iter(x0, y0, u, v, intr, dist, UNDISTORT_CRITERIA);
    (res.converged && res.x.is_finite() && res.y.is_finite()).then(|| Vec2F64::new(res.x, res.y))
}

/// Root-mean-square reprojection error in pixels.
pub(crate) fn rmse_px(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    r: &Mat3AF32,
    t: &Vec3AF32,
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
) -> Result<f32, PnPError> {
    if points_world.len() != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: points_world.len(),
            right_name: "image points",
            right_len: points_image.len(),
        });
    }

    let (intr_x, intr_y) = intrinsics_as_vectors(k);
    let fx = k.x_axis().x;
    let fy = k.y_axis().y;
    let cx = k.z_axis().x;
    let cy = k.z_axis().y;

    let mut sum_sq = 0.0;
    let n = points_world.len() as f32;

    // Prepare camera intrinsic for distortion if needed
    let cam_intr = CameraIntrinsic {
        fx: f64::from(fx),
        fy: f64::from(fy),
        cx: f64::from(cx),
        cy: f64::from(cy),
    };

    for (&pw, &uv) in points_world.iter().zip(points_image.iter()) {
        let pc = *r * pw + *t; // camera-frame point

        let inv_z = 1.0 / pc.z;
        let u_undist = intr_x.dot(pc) * inv_z; // (fx * x + cx * z) / z
        let v_undist = intr_y.dot(pc) * inv_z; // (fy * y + cy * z) / z

        // Apply distortion model if provided
        let (u_hat, v_hat) = if let Some(d) = distortion {
            let (ud, vd) =
                distort_point_polynomial(f64::from(u_undist), f64::from(v_undist), &cam_intr, d);
            (ud as f32, vd as f32)
        } else {
            (u_undist, v_undist)
        };

        let du = u_hat - uv.x;
        let dv = v_hat - uv.y;
        sum_sq += du.mul_add(du, dv * dv); // FMA where available
    }

    Ok((sum_sq / n).sqrt())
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
