use core::f64;

use kiddo::immutable::float::kdtree::ImmutableKdTree;

use super::ops::{find_correspondences, fit_transformation, update_transformation};
use crate::{linalg::transform_points3d, pointcloud::PointCloud};

/// Result of the ICP algorithm.
///
/// The transformation is from the source to the target frame.
#[derive(Debug, Clone)]
pub struct ICPResult {
    /// Estimated rotation matrix.
    pub rotation: [[f64; 3]; 3],
    /// Estimated translation vector.
    pub translation: [f64; 3],
    /// The total number of iterations performed until convergence.
    pub num_iterations: usize,
    /// last computed RMSE.
    pub rmse: f64,
}

/// Structure to define the ICP parameters.
#[derive(Debug, Clone)]
pub struct ICPConvergenceCriteria {
    /// Maximum number of iterations to perform.
    pub max_iterations: usize,
    /// Absolute change in consecutive RMSEs for [`icp_vanilla`], or relative
    /// RMSE decrease on unchanged pairs for [`super::icp_point_to_plane`].
    pub tolerance: f64,
}

/// Iterative Closest Point (ICP) algorithm using point to point distance.
///
/// # Arguments
///
/// * `source` - Source point cloud.
/// * `target` - Target point cloud.
/// * `initial_rot` - Initial rotation matrix. This is the rotation from the source to the target frame.
/// * `initial_trans` - Initial translation vector. This is the translation from the source to the target frame.
/// * `criteria` - Convergence criteria.
///
/// # Returns
///
/// * `result` - Result of the ICP algorithm containing the rotation, translation, and number of iterations.
pub fn icp_vanilla(
    source: &PointCloud,
    target: &PointCloud,
    initial_rot: [[f64; 3]; 3],
    initial_trans: [f64; 3],
    criteria: ICPConvergenceCriteria,
) -> Result<ICPResult, Box<dyn std::error::Error>> {
    // initialize the result structure with the initial transformation given by the user
    let mut result = ICPResult {
        rotation: initial_rot,
        translation: initial_trans,
        num_iterations: 0,
        rmse: f64::INFINITY,
    };

    // build kdtree for target points to speed up the nearest neighbor search
    let kdtree: ImmutableKdTree<f64, u32, 3, 32> = ImmutableKdTree::new_from_slice(target.points());

    // perform transformation using the initial rotation and translation
    let mut transformed_points = vec![[0.0; 3]; source.points().len()];
    transform_points3d(
        source.points(),
        &result.rotation,
        &result.translation,
        &mut transformed_points,
    )?;

    // initialize current source with the initial source point cloud
    let mut current_source = transformed_points;

    // main icp loop
    for i in 0..criteria.max_iterations {
        // NOTE: for debugging purposes, we measure the time taken for each iteration
        log::debug!("Iteration: {i}");
        let now = std::time::Instant::now();

        // find closest points between current source and target
        let (current_source_match, current_target_match, distances) =
            find_correspondences(&current_source, target.points(), &kdtree);

        log::debug!(
            "Num correspondences: {}-{}",
            current_source_match.len(),
            current_target_match.len()
        );

        // compute transformation between current source and closest points
        let mut rr_delta = [[0.0; 3]; 3];
        let mut tt_delta = [0.0; 3];
        fit_transformation(
            &current_source_match,
            &current_target_match,
            &mut rr_delta,
            &mut tt_delta,
        )
        .ok_or("SVD failed in fit_transformation")?;

        // transform current source using the computed transformation
        let mut transformed_points = vec![[0.0; 3]; current_source.len()];
        transform_points3d(
            &current_source,
            &rr_delta,
            &tt_delta,
            &mut transformed_points,
        )?;

        // Compose the incremental transform on the left because it was fitted
        // in the moved cloud's frame: R_new = R_delta * R_old, t_new = R_delta * t_old + t_delta.
        update_transformation(
            &mut result.rotation,
            &mut result.translation,
            &rr_delta,
            &tt_delta,
        );

        // compute error between transformed source and target
        let rmse = (distances.iter().sum::<f64>() / distances.len() as f64).sqrt();

        // update the result structure
        result.num_iterations += 1;

        // check convergence and exit if below tolerance
        if (result.rmse - rmse).abs() < criteria.tolerance {
            log::debug!("ICP converged in {i} iterations with error {rmse}");
            result.rmse = rmse;
            break;
        }

        // update the result structure
        result.rmse = rmse;

        // swap current source with transformed points for the next iteration
        current_source = transformed_points;

        let elapsed = now.elapsed();
        log::debug!("elapsed: {elapsed:?}");
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{icp_vanilla, ICPConvergenceCriteria, ICPResult};
    use crate::{
        linalg::{mat33_mul_vec3, matmul33, transform_points3d, transpose_mat33},
        pointcloud::PointCloud,
        transforms::axis_angle_to_rotation_matrix,
    };
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    fn assert_pose_close(
        points_src: &[[f64; 3]],
        points_dst: &[[f64; 3]],
        dst_r_src: &[[f64; 3]; 3],
        dst_t_src: &[f64; 3],
        result: &ICPResult,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // R_error = R_estimated^T * R_ground_truth
        let mut r_est_t = [[0.0; 3]; 3];
        transpose_mat33(&result.rotation, &mut r_est_t);
        let mut r_error = [[0.0; 3]; 3];
        matmul33(&r_est_t, dst_r_src, &mut r_error);

        let trace = r_error[0][0] + r_error[1][1] + r_error[2][2];
        let angular_error = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
        let translation_error = ((result.translation[0] - dst_t_src[0]).powi(2)
            + (result.translation[1] - dst_t_src[1]).powi(2)
            + (result.translation[2] - dst_t_src[2]).powi(2))
        .sqrt();

        assert!(
            angular_error < 1e-6,
            "Angular rotation error too large: {angular_error} rad (expected < 1e-6 rad)"
        );
        assert!(
            translation_error < 1e-6,
            "Translation error too large: {translation_error} (expected < 1e-6)"
        );

        let mut aligned = vec![[0.0; 3]; points_src.len()];
        transform_points3d(
            points_src,
            &result.rotation,
            &result.translation,
            &mut aligned,
        )?;
        let pose_sq_err: f64 = aligned
            .iter()
            .zip(points_dst.iter())
            .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
            .sum();
        let pose_rmse = (pose_sq_err / points_src.len() as f64).sqrt();
        assert!(
            pose_rmse < 1e-8,
            "Returned pose RMSE too large: {pose_rmse} (moved-cloud RMSE = {})",
            result.rmse
        );
        assert!(
            result.rmse < 1e-8,
            "ICP did not converge to low error: RMSE = {}",
            result.rmse
        );
        Ok(())
    }

    #[test]
    fn test_icp_vanilla() -> Result<(), Box<dyn std::error::Error>> {
        let num_points = 100;
        let mut rng = StdRng::seed_from_u64(0x5EED_1C90);
        let points_src = (0..num_points)
            .map(|_| {
                [
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                ]
            })
            .collect::<Vec<_>>();

        let dst_r_src = axis_angle_to_rotation_matrix(&[1.0, 0.0, 0.0], 0.1)?;
        let dst_t_src = [0.1, 0.1, 0.1];

        let mut points_dst = vec![[0.0; 3]; points_src.len()];
        transform_points3d(&points_src, &dst_r_src, &dst_t_src, &mut points_dst)?;

        let src_pcl = PointCloud::new(points_src.clone(), None, None);
        let dst_pcl = PointCloud::new(points_dst.clone(), None, None);

        let initial_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let initial_trans = [0.0, 0.0, 0.0];

        let result = icp_vanilla(
            &src_pcl,
            &dst_pcl,
            initial_rot,
            initial_trans,
            ICPConvergenceCriteria {
                max_iterations: 100,
                tolerance: 1e-6,
            },
        )?;

        assert!(
            result.num_iterations > 1,
            "expected multi-step pose accumulation, got {} iteration(s)",
            result.num_iterations
        );
        assert_pose_close(&points_src, &points_dst, &dst_r_src, &dst_t_src, &result)
    }

    #[test]
    fn test_icp_vanilla_non_identity_initial_pose() -> Result<(), Box<dyn std::error::Error>> {
        let mut rng = StdRng::seed_from_u64(0x5EED_1C91);
        let points_src = (0..120)
            .map(|_| {
                [
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                    rng.random::<f64>(),
                ]
            })
            .collect::<Vec<_>>();

        let initial_rot = axis_angle_to_rotation_matrix(&[0.0, 1.0, 0.0], 0.6)?;
        let initial_trans = [1.5, -0.8, 0.4];

        // Ground truth differs from the initial guess by a non-commuting rotation and translation
        // so both `R_delta * R_old` and `R_delta * t_old + t_delta` are exercised.
        let r_residual = axis_angle_to_rotation_matrix(&[0.0, 0.0, 1.0], 0.08)?;
        let t_residual = [0.03, -0.02, 0.04];
        let mut dst_r_src = [[0.0; 3]; 3];
        matmul33(&r_residual, &initial_rot, &mut dst_r_src);
        let mut init_moved = vec![[0.0; 3]; points_src.len()];
        transform_points3d(&points_src, &initial_rot, &initial_trans, &mut init_moved)?;
        let mut points_dst = vec![[0.0; 3]; points_src.len()];
        transform_points3d(&init_moved, &r_residual, &t_residual, &mut points_dst)?;
        let mut dst_t_src = [0.0; 3];
        mat33_mul_vec3(&r_residual, &initial_trans, &mut dst_t_src);
        for (dst, delta) in dst_t_src.iter_mut().zip(t_residual) {
            *dst += delta;
        }

        let src_pcl = PointCloud::new(points_src.clone(), None, None);
        let dst_pcl = PointCloud::new(points_dst.clone(), None, None);

        let result = icp_vanilla(
            &src_pcl,
            &dst_pcl,
            initial_rot,
            initial_trans,
            ICPConvergenceCriteria {
                max_iterations: 100,
                tolerance: 1e-8,
            },
        )?;

        assert_pose_close(&points_src, &points_dst, &dst_r_src, &dst_t_src, &result)
    }
}
