//! Point-to-plane registration of unorganized scans.

use super::icp::{cholesky_step, plane_jacobian, MIN_INLIERS, ROTATION_TOL};
use super::{ICPConvergenceCriteria, ICPResult};
use crate::pointcloud::{filter::FilterError, PointCloud};
use kiddo::SquaredEuclidean;
use kornia_algebra::{Mat3F64, Mat6F64, SVecF64, Vec3F64, Vec6F64, SE3F64, SO3F64};

/// Errors from [`icp_point_to_plane`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PointToPlaneError {
    /// Invalid target geometry or attributes.
    #[error(transparent)]
    Target(#[from] FilterError),
    /// The target does not contain normals.
    #[error("supply target normals or estimate them before registration")]
    MissingNormals,
    /// Too few source points matched a target with a defined normal.
    #[error("{0} point-to-plane correspondences, need at least {min}", min = MIN_INLIERS)]
    TooFewCorrespondences(usize),
    /// The initial transform is not a finite rigid motion.
    #[error("invalid initial rotation or translation")]
    InvalidPose,
    /// The radius is nonpositive or its square is outside the normal range.
    #[error("max_distance must be positive, and its square neither underflow nor overflow")]
    InvalidDistance,
    /// An invalid stopping rule was supplied.
    #[error("the iteration limit must be positive and tolerance finite and non-negative")]
    InvalidCriteria,
    /// A point, normal or computed distance is not finite.
    #[error("non-finite point, normal or distance in registration")]
    NonFinite,
}

/// Align a source cloud to a target by Chen and Medioni point-to-plane ICP.
///
/// Each transformed source point matches its nearest target within `max_distance`.
/// A zero target normal skips the match (see [`PointCloud::estimate_normals`]).
/// Other normals are normalized and may have either sign.
///
/// Each damped step must reduce the current pairs' squared error. A relative RMSE
/// drop of at most `tolerance` stops iteration only if the pairs stay the same.
/// Changing pairs can cause oscillation until `max_iterations`.
///
/// # Arguments
///
/// * `source` - The cloud to align.
/// * `target` - The reference cloud, with normals.
/// * `initial_rot` - Initial rotation from source to target, row-major.
/// * `initial_trans` - Initial translation from source to target.
/// * `max_distance` - Euclidean search radius in cloud units. Cover the initial
///   alignment error while excluding unrelated surfaces.
/// * `criteria` - The iteration limit and the relative RMSE `tolerance`.
///
/// # Returns
///
/// The source-to-target pose and [`ICPResult::rmse`], the RMS distance to matched
/// tangent planes at that pose in cloud units. `Ok` guarantees neither convergence
/// nor a unique pose: a single plane leaves in-plane translation and rotation about
/// its normal unconstrained.
///
/// # Errors
///
/// Returns [`PointToPlaneError`] for invalid inputs, missing target normals,
/// non-finite coordinates or normals, or fewer than 6 matches in any iteration.
///
/// # Example
///
/// ```
/// use kornia_3d::{pointcloud::PointCloud, registration::{icp_point_to_plane, ICPConvergenceCriteria}};
/// let grid = (0..9).map(|i| [(i % 3) as f64, (i / 3) as f64, 0.]).collect();
/// let mut target = PointCloud::new(grid, None, None);
/// target.estimate_normals(4)?;
/// let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
/// let criteria = ICPConvergenceCriteria { max_iterations: 10, tolerance: 1e-8 };
/// let fit = icp_point_to_plane(&target, &target, identity, [0., 0., 0.1], 0.2, criteria)?;
/// assert!(fit.rmse < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn icp_point_to_plane(
    source: &PointCloud,
    target: &PointCloud,
    initial_rot: [[f64; 3]; 3],
    initial_trans: [f64; 3],
    max_distance: f64,
    criteria: ICPConvergenceCriteria,
) -> Result<ICPResult, PointToPlaneError> {
    let max_squared = max_distance * max_distance;
    if max_distance <= 0. || !max_squared.is_normal() {
        return Err(PointToPlaneError::InvalidDistance);
    }
    if criteria.max_iterations == 0 || !criteria.tolerance.is_finite() || criteria.tolerance < 0. {
        return Err(PointToPlaneError::InvalidCriteria);
    }
    let [a, b, c] = initial_rot.map(Vec3F64::from);
    let rot = SO3F64::try_from_matrix(&Mat3F64::from_cols(a, b, c).transpose(), ROTATION_TOL)
        .map_err(|_| PointToPlaneError::InvalidPose)?;
    if !initial_trans.iter().all(|x| x.is_finite()) {
        return Err(PointToPlaneError::InvalidPose);
    }
    let mut pose = SE3F64::new(rot, initial_trans.into());
    if source.is_empty() || target.is_empty() {
        return Err(PointToPlaneError::TooFewCorrespondences(0));
    }
    let normals = target.normals().ok_or(PointToPlaneError::MissingNormals)?;
    let tree = target.search_tree()?;
    if !normals.iter().flatten().all(|x| x.is_finite()) {
        return Err(PointToPlaneError::NonFinite);
    }

    let mut matches = Vec::with_capacity(source.len());
    let mut partners = vec![None; source.len()];
    let mut small_step = false;
    let mut iterations = 0;
    let mut damping = 1e-6_f64;
    loop {
        matches.clear();
        let mut converged = small_step;
        let mut lo = SVecF64::<3>::from([f64::INFINITY; 3]);
        let mut hi = -lo;
        for (&s, partner) in source.points().iter().zip(&mut partners) {
            let p = pose * Vec3F64::from(s);
            if !p.to_array().iter().all(|x| x.is_finite()) {
                return Err(PointToPlaneError::NonFinite);
            }
            let hit = tree.nearest_one::<SquaredEuclidean>(&p.to_array());
            let i = hit.item as usize;
            let scale = normals[i].map(f64::abs).into_iter().fold(0., f64::max);
            // Even a tiny step can switch partners or move a point through the gate.
            let current = (hit.distance <= max_squared && scale > 0.).then_some(hit.item);
            converged &= *partner == current;
            *partner = current;
            if current.is_none() {
                continue;
            }
            let n = (Vec3F64::from(normals[i]) / scale).normalize();
            let q = Vec3F64::from(target.points()[i]);
            matches.push((Vec3F64::from(s), q, n));
            lo = lo.inf(&p.to_array().into());
            hi = hi.sup(&p.to_array().into());
        }
        if matches.len() < MIN_INLIERS {
            return Err(PointToPlaneError::TooFewCorrespondences(matches.len()));
        }
        // Express rotation about the centre of the matched points, in units of
        // arc length at their radius. Damping then depends on neither the map
        // origin, the length unit nor points without a match.
        let pivot = Vec3F64::from_array((lo * 0.5 + hi * 0.5).into());
        let radius = (hi - lo).norm() * 0.5;
        let radius = if radius > 0. { radius } else { 1. };
        let (mut h, mut g, mut cost) = (Mat6F64::zeros(), Vec6F64::zeros(), 0.);
        for &(s, q, n) in &matches {
            let p = pose * s;
            let r = n.dot(p - q);
            let j = plane_jacobian((p - pivot) / radius, n);
            h += j * j.transpose();
            g += j * r;
            cost += r * r;
        }
        if !cost.is_finite() {
            return Err(PointToPlaneError::NonFinite);
        }
        let rmse = (cost / matches.len() as f64).sqrt();
        let result = || ICPResult {
            rotation: pose.r.matrix().transpose().to_cols_array_2d(),
            translation: pose.t.to_array(),
            num_iterations: iterations,
            rmse,
        };
        if converged || iterations == criteria.max_iterations || rmse == 0. {
            return Ok(result());
        }
        // Levenberg damping on every axis, including an unobservable one
        // with zero diagonal. Keep the associations fixed across retries.
        loop {
            let regularized = h + Mat6F64::identity() * (damping * (h.trace() / 6.));
            if let Some(dx) = cholesky_step(&regularized, &g) {
                let mut step = SE3F64::exp(
                    Vec3F64::new(dx[3], dx[4], dx[5]),
                    Vec3F64::new(dx[0], dx[1], dx[2]) / radius,
                );
                step.t += pivot - step.r * pivot;
                // Evaluate the pose to be returned, not the step on moved
                // points: rounding there looks like progress near zero error.
                let next = step * pose;
                let trial = matches
                    .iter()
                    .map(|&(s, q, n)| n.dot(next * s - q).powi(2))
                    .sum::<f64>();
                if trial < cost {
                    small_step = 1. - (trial / cost).sqrt() <= criteria.tolerance;
                    pose = next;
                    damping = (damping / 10.).max(1e-12);
                    break;
                }
            }
            if damping >= 1e6 {
                return Ok(result());
            }
            damping *= 10.;
        }
        iterations += 1;
    }
}

#[cfg(test)]
mod tests;
