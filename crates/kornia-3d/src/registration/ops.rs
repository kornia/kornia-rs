use crate::linalg;
use kiddo::immutable::float::kdtree::ImmutableKdTree;

/// Compute the transformation between two point clouds.
pub(crate) fn fit_transformation(
    points_in_src: &[[f64; 3]],
    points_in_dst: &[[f64; 3]],
    dst_r_src: &mut [[f64; 3]; 3],
    dst_t_src: &mut [f64; 3],
) -> Option<()> {
    assert_eq!(points_in_src.len(), points_in_dst.len());

    // compute centroids
    let (src_centroid, dst_centroid) = compute_centroids(points_in_src, points_in_dst);

    // compute covariance matrix
    let mut hh = faer::Mat::<f64>::zeros(3, 3);
    for (p_in_src, p_in_dst) in points_in_src.iter().zip(points_in_dst.iter()) {
        let p_src = faer::col![p_in_src[0], p_in_src[1], p_in_src[2]] - &src_centroid;
        let p_dst = faer::col![p_in_dst[0], p_in_dst[1], p_in_dst[2]] - &dst_centroid;
        hh += p_src * p_dst.transpose();
    }

    // solve the linear system H * x = 0 to find the rotation
    let svd = hh.svd().ok()?;
    let (u_t, v) = (svd.U().transpose(), svd.V());

    // compute rotation matrix R = V * U^T
    let mut rr = v * u_t;

    // fix the determinant of R in case it is negative as it's a reflection matrix
    if rr.determinant() < 0.0 {
        log::warn!("WARNING: det(R) < 0.0, fixing it...");
        let v_neg = {
            let mut v_neg = v.to_owned();
            v_neg.col_mut(2).copy_from(-v.col(2));
            v_neg
        };
        // TODO: improve performance by using matmul33
        faer::linalg::matmul::matmul(
            &mut rr,
            faer::Accum::Replace,
            &v_neg,
            u_t,
            1.0_f64,
            faer::Par::Seq,
        );
    }

    // compute translation vector t = C_dst - R * C_src
    let t = dst_centroid - &rr * src_centroid;

    // copy results back to output
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            dst_r_src[i][j] = rr[(i, j)];
        }
        dst_t_src[i] = t[i];
    }
    Some(())
}

/// Compute the centroids of two sets of points.
///
/// # Arguments
///
/// * `points1` - A set of points.
/// * `points2` - Another set of points.
///
/// # Returns
///
/// The centroids of the two sets of points.
pub(crate) fn compute_centroids(
    points1: &[[f64; 3]],
    points2: &[[f64; 3]],
) -> (faer::Col<f64>, faer::Col<f64>) {
    let mut centroid1 = faer::Col::zeros(3);
    let mut centroid2 = faer::Col::zeros(3);

    for (p1, p2) in points1.iter().zip(points2.iter()) {
        centroid1 += faer::col![p1[0], p1[1], p1[2]];
        centroid2 += faer::col![p2[0], p2[1], p2[2]];
    }

    centroid1 /= points1.len() as f64;
    centroid2 /= points2.len() as f64;

    (centroid1, centroid2)
}

/// Upper median plus three robust standard deviations of nonempty squared distances.
pub(super) fn distance_cutoff(distances: &mut [f64]) -> f64 {
    let mid = distances.len() / 2;
    let (_, &mut median, _) = distances.select_nth_unstable_by(mid, f64::total_cmp);
    for d in distances.iter_mut() {
        *d = (*d - median).abs();
    }
    let (_, &mut mad, _) = distances.select_nth_unstable_by(mid, f64::total_cmp);
    median + 3.0 * (1.4826 * mad)
}

pub(crate) fn find_correspondences(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    kdtree: &ImmutableKdTree<f64, u32, 3, 32>,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>) {
    // find nearest neighbors for each point in source
    let nn_results = source
        .iter()
        .map(|p| kdtree.nearest_one::<kiddo::SquaredEuclidean>(p))
        .collect::<Vec<_>>();

    let mut distances = nn_results.iter().map(|nn| nn.distance).collect::<Vec<_>>();
    if distances.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    let threshold = distance_cutoff(&mut distances);

    let res = nn_results
        .iter()
        .enumerate()
        .filter(|(_, nn)| nn.distance <= threshold)
        .map(|(i, nn)| (source[i], target[nn.item as usize], nn.distance))
        .collect::<Vec<_>>();

    let mut points_in_src = Vec::with_capacity(res.len());
    let mut points_in_dst = Vec::with_capacity(res.len());
    let mut distances_vec = Vec::with_capacity(res.len());

    for (src, dst, dist) in res {
        points_in_src.push(src);
        points_in_dst.push(dst);
        distances_vec.push(dist);
    }

    (points_in_src, points_in_dst, distances_vec)
}

/// Accumulate an incremental rigid transform fitted in the current moved frame.
///
/// Because `p_next = R_delta * (R * p + t) + t_delta`, the composed transform
/// updates on the left as `R ← R_delta * R` and `t ← R_delta * t + t_delta`.
///
/// # Arguments
///
/// * `rr` - Accumulated 3x3 rotation matrix, updated in place.
/// * `tt` - Accumulated 3D translation vector, updated in place.
/// * `rr_delta` - Incremental 3x3 rotation applied to the moved points.
/// * `tt_delta` - Incremental 3D translation applied after `rr_delta`.
pub(crate) fn update_transformation(
    rr: &mut [[f64; 3]; 3],
    tt: &mut [f64; 3],
    rr_delta: &[[f64; 3]; 3],
    tt_delta: &[f64; 3],
) {
    let r_prev = *rr;
    linalg::matmul33(rr_delta, &r_prev, rr);

    let t_prev = *tt;
    linalg::mat33_mul_vec3(rr_delta, &t_prev, tt);
    for (dst, delta) in tt.iter_mut().zip(tt_delta) {
        *dst += delta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linalg::transform_points3d, transforms::axis_angle_to_rotation_matrix};
    use approx::assert_relative_eq;
    use kiddo::immutable::float::kdtree::ImmutableKdTree;

    fn create_random_points(num_points: usize) -> Vec<[f64; 3]> {
        (0..num_points)
            .map(|_| {
                [
                    rand::random::<f64>(),
                    rand::random::<f64>(),
                    rand::random::<f64>(),
                ]
            })
            .collect()
    }

    fn create_random_rotation(factor: f64) -> Result<[[f64; 3]; 3], &'static str> {
        let (axis, angle) = (
            [
                rand::random::<f64>(),
                rand::random::<f64>(),
                rand::random::<f64>(),
            ],
            rand::random::<f64>() * factor,
        );
        axis_angle_to_rotation_matrix(&axis, angle)
    }

    fn create_random_translation(factor: f64) -> [f64; 3] {
        [
            rand::random::<f64>() * factor,
            rand::random::<f64>() * factor,
            rand::random::<f64>() * factor,
        ]
    }

    #[test]
    fn test_compute_centroids() {
        let points1 = vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let points2 = vec![[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]];
        let (centroid1, centroid2) = compute_centroids(&points1, &points2);
        let c1: Vec<f64> = centroid1.as_ref().iter().copied().collect();
        let c2: Vec<f64> = centroid2.as_ref().iter().copied().collect();
        assert_eq!(c1, vec![2.5, 3.5, 4.5]);
        assert_eq!(c2, vec![8.5, 9.5, 10.5]);
    }

    #[test]
    fn test_fit_transformation_identity() -> Result<(), &'static str> {
        let num_points = 30;
        let points_src = create_random_points(num_points);
        let points_dst = points_src.clone();

        let expected_rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let expected_translation = [0.0, 0.0, 0.0];

        let mut rotation = [[0.0; 3]; 3];
        let mut translation = [0.0; 3];

        fit_transformation(&points_src, &points_dst, &mut rotation, &mut translation)
            .ok_or("SVD failed")?;

        for (res, exp) in rotation.iter().zip(expected_rotation.iter()) {
            for (r, e) in res.iter().zip(exp.iter()) {
                assert_relative_eq!(r, e, epsilon = 1e-6);
            }
        }
        for (res, exp) in translation.iter().zip(expected_translation.iter()) {
            assert_relative_eq!(res, exp, epsilon = 1e-6);
        }
        Ok(())
    }

    #[test]
    fn test_fit_transformation_rotation() -> Result<(), Box<dyn std::error::Error>> {
        let num_points = 30;
        let points_src = create_random_points(num_points);

        let expected_rotation =
            axis_angle_to_rotation_matrix(&[1.0, 0.0, 0.0], std::f64::consts::PI / 2.0)?;
        let expected_translation = [0.0, 0.0, 0.0];

        let mut points_dst = vec![[0.0; 3]; points_src.len()];
        transform_points3d(
            &points_src,
            &expected_rotation,
            &expected_translation,
            &mut points_dst,
        )?;

        let mut rotation = [[0.0; 3]; 3];
        let mut translation = [0.0; 3];

        fit_transformation(&points_src, &points_dst, &mut rotation, &mut translation)
            .ok_or("SVD failed")?;

        for (res, exp) in rotation.iter().zip(expected_rotation.iter()) {
            for (r, e) in res.iter().zip(exp.iter()) {
                assert_relative_eq!(r, e, epsilon = 1e-6);
            }
        }
        for (res, exp) in translation.iter().zip(expected_translation.iter()) {
            assert_relative_eq!(res, exp, epsilon = 1e-6);
        }

        Ok(())
    }

    #[test]
    fn test_fit_transformation_random() -> Result<(), Box<dyn std::error::Error>> {
        let num_test = 10;
        let num_points = 30;
        let translation_factor = 0.1;
        let rotation_factor = 0.1;

        let points_src = create_random_points(num_points);

        for _ in 0..num_test {
            // create random rotation and translation
            let expected_rotation = create_random_rotation(rotation_factor)?;
            let expected_translation = create_random_translation(translation_factor);

            // transform points
            let mut points_dst = vec![[0.0; 3]; num_points];
            transform_points3d(
                &points_src,
                &expected_rotation,
                &expected_translation,
                &mut points_dst,
            )?;

            let mut rotation = [[0.0; 3]; 3];
            let mut translation = [0.0; 3];

            fit_transformation(&points_src, &points_dst, &mut rotation, &mut translation)
                .ok_or("SVD failed")?;

            let mut points_src_fit = vec![[0.0; 3]; num_points];
            transform_points3d(&points_src, &rotation, &translation, &mut points_src_fit)?;

            for (res, exp) in points_src_fit.iter().zip(points_dst.iter()) {
                for (r, e) in res.iter().zip(exp.iter()) {
                    assert_relative_eq!(r, e, epsilon = 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_find_correspondences() -> Result<(), Box<dyn std::error::Error>> {
        let points_src = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let points_dst = vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];

        let kdtree = ImmutableKdTree::new_from_slice(&points_dst);

        let (points_in_src, points_in_dst, distances) =
            find_correspondences(&points_src, &points_dst, &kdtree);

        assert_eq!(points_in_src.len(), points_in_dst.len());
        assert_eq!(points_in_src.len(), 4);
        assert_eq!(distances[0], 1.0);
        assert_eq!(distances[1], 0.0);
        assert_eq!(distances[2], 1.0);
        assert_eq!(distances[3], 0.0);

        Ok(())
    }

    /// The gate keeps squared distances up to `median + 3 · 1.4826 · MAD`.
    /// With squared distances {4, 5, 8, 9, 10, 13, 16, 32, 34} (integer
    /// coordinates, so exact): median 10, MAD 5, threshold 32.24. 32 stays
    /// and 34 goes; without the 1.4826 factor (25), at 2σ (24.8) or at
    /// 3.5σ (35.9) one of them flips.
    #[test]
    fn test_find_correspondences_mad_gate() {
        let points_src = [
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [5.0, 3.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [4.0, 4.0, 0.0],
            [3.0, 2.0, 0.0],
            [4.0, 0.0, 0.0],
        ];
        let points_dst = [[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]];
        let kdtree = ImmutableKdTree::new_from_slice(&points_dst);

        let (points_in_src, points_in_dst, distances) =
            find_correspondences(&points_src, &points_dst, &kdtree);

        let kept: Vec<[f64; 3]> = points_src.iter().filter(|p| p[0] != 5.0).copied().collect();
        assert_eq!(points_in_src, kept);
        assert_eq!(points_in_dst, vec![[0.0, 0.0, 0.0]; kept.len()]);
        assert_eq!(distances, [4.0, 5.0, 8.0, 9.0, 10.0, 32.0, 13.0, 16.0]);
    }

    #[test]
    fn test_update_transformation_composes_on_left() -> Result<(), Box<dyn std::error::Error>> {
        let mut rr = axis_angle_to_rotation_matrix(&[0.0, 1.0, 0.0], 0.7)?;
        let mut tt = [1.2, -0.5, 0.3];
        let rr_delta = axis_angle_to_rotation_matrix(&[0.0, 0.0, 1.0], 0.4)?;
        let tt_delta = [-0.2, 0.8, 0.1];

        let pts = vec![[1.0, -2.0, 0.5], [-0.3, 0.7, 1.4], [2.1, 0.0, -1.2]];
        let mut moved_once = vec![[0.0; 3]; pts.len()];
        let mut moved_twice = vec![[0.0; 3]; pts.len()];
        transform_points3d(&pts, &rr, &tt, &mut moved_once)?;
        transform_points3d(&moved_once, &rr_delta, &tt_delta, &mut moved_twice)?;

        update_transformation(&mut rr, &mut tt, &rr_delta, &tt_delta);

        let mut moved_composed = vec![[0.0; 3]; pts.len()];
        transform_points3d(&pts, &rr, &tt, &mut moved_composed)?;
        for (composed, sequential) in moved_composed.iter().zip(moved_twice.iter()) {
            for (a, b) in composed.iter().zip(sequential.iter()) {
                assert_relative_eq!(a, b, epsilon = 1e-12);
            }
        }
        Ok(())
    }
}
