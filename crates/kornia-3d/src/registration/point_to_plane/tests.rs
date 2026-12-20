use super::*;
use approx::assert_relative_eq;

type TestResult = Result<(), Box<dyn std::error::Error>>;
const I: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

fn criteria() -> ICPConvergenceCriteria {
    ICPConvergenceCriteria {
        max_iterations: 30,
        tolerance: 1e-12,
    }
}

#[test]
fn local_pca_matches_reference_and_preserves_attributes() -> TestResult {
    let points = vec![
        [0., 0., 0.1],
        [0., 2., 0.3],
        [3., 0., 0.2],
        [1., 1., 0.4],
        [2., 2., 0.8],
        [2.2, 1., 0.3],
        [6., 1., 3.],
    ];
    let colors = vec![[21, 83, 45]; points.len()];
    let mut cloud = PointCloud::new(points.clone(), Some(colors.clone()), None);
    cloud.estimate_normals(5)?;
    assert_eq!(cloud.points(), &points);
    assert_eq!(cloud.colors(), Some(&colors));
    let normals = cloud.normals().ok_or("missing normals")?;
    // Least eigenvectors of cov(X) on the five closest points including the query.
    for (i, expected) in [
        (0, [-0.113130212651, -0.182244234756, 0.976723396814]),
        (6, [0.443656220223, 0.517083547891, -0.731979345855]),
    ] {
        let n = Vec3F64::from(normals[i]);
        assert_relative_eq!(n.length(), 1., epsilon = 1e-12);
        assert_relative_eq!(n.dot(expected.into()).abs(), 1., epsilon = 1e-11);
    }
    Ok(())
}

#[test]
fn already_aligned_and_one_plane() -> TestResult {
    let mut target = PointCloud::new(
        vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
        None,
        None,
    );
    target.estimate_normals(4)?;
    let aligned = icp_point_to_plane(&target, &target, I, [0.; 3], 1., criteria())?;
    assert_eq!(aligned.rmse, 0.);
    assert_eq!(aligned.num_iterations, 0);
    let pose = icp_point_to_plane(&target, &target, I, [0.25, 0., 0.5], 1., criteria())?;
    assert!(pose.rmse < 1e-10);
    assert_relative_eq!(pose.translation[0], 0.25, epsilon = 1e-9);
    assert!(pose.translation[2].abs() < 1e-9);
    Ok(())
}

#[test]
fn nonzero_pose_left_update_matches_all_six_derivatives() {
    let n = Vec3F64::new(2., -1., 4.).normalize();
    let moved = SE3F64::exp(Vec3F64::new(1., 2., 0.), Vec3F64::new(0.05, -0.1, 0.3))
        * Vec3F64::new(-2., 0.4, 0.6);
    let q = Vec3F64::new(0.1, 1.0, -0.2);
    let analytic = plane_jacobian(moved, n);
    for col in 0..6 {
        let residual = |h| {
            let mut d = [0.; 6];
            d[col] = h;
            let step = SE3F64::exp(
                Vec3F64::new(d[3], d[4], d[5]),
                Vec3F64::new(d[0], d[1], d[2]),
            );
            n.dot(step * moved - q)
        };
        let numeric = (residual(1e-6) - residual(-1e-6)) / 2e-6;
        assert_relative_eq!(analytic[col], numeric, epsilon = 1e-9);
    }
}

fn corner(translation: [f64; 3], size: f64) -> (PointCloud, PointCloud) {
    let mut src = Vec::new();
    let mut dst = Vec::new();
    let mut normals = Vec::new();
    for (i, axis) in I.into_iter().enumerate() {
        for a in 1..=5 {
            for b in 1..=5 {
                let mut p = [0.; 3];
                p[(i + 1) % 3] = a as f64;
                p[(i + 2) % 3] = b as f64;
                let q = std::array::from_fn(|d| size * p[d] + translation[d]);
                src.push([q[0] + size * 0.06, q[1] - size * 0.08, q[2] - size * 0.09]);
                dst.push(q);
                normals.push(axis.map(|n| if a % 2 == 0 { -2.0 * n } else { n }));
            }
        }
    }
    (
        PointCloud::new(src, None, None),
        PointCloud::new(dst, None, Some(normals)),
    )
}

#[test]
fn translation_survives_units_and_offset() -> TestResult {
    for (size, center) in [
        (1., [0.; 3]),
        (1e-5, [0.; 3]),
        (1., [450_000., 80_000., 20.]),
        (1e4, [0.; 3]),
    ] {
        let (source, target) = corner(center, size);
        let mut options = criteria();
        // Switching units must not turn the first non-zero step into convergence.
        options.tolerance = 1e-4;
        let result = icp_point_to_plane(&source, &target, I, [0.; 3], 0.5 * size, options)?;
        assert!(
            result.rmse / size < 1e-8,
            "scale {size}, centre {center:?}: {result:?}"
        );
        let mut points = vec![[0.; 3]; source.len()];
        crate::linalg::transform_points3d(
            source.points(),
            &result.rotation,
            &result.translation,
            &mut points,
        )?;
        for (p, q) in points.iter().zip(target.points()) {
            assert!((Vec3F64::from(*p) - Vec3F64::from(*q)).length() < size * 1e-7);
        }
    }
    Ok(())
}

#[test]
fn degenerate_neighbourhoods_are_local_and_scale_independent() -> TestResult {
    for size in [1e-7, 1., 1e7] {
        let triangle = [[0., 0., 0.], [size, 0., 0.], [0., size, size]];
        let mut p = triangle.to_vec();
        p.extend([[4. * size; 3]; 80]);
        p.extend((0..6).map(|i| [i as f64 * size, 9. * size, 0.]));
        let mut cloud = PointCloud::new(p, None, None);
        cloud.estimate_normals(3)?;
        let normals = cloud.normals().ok_or("missing normals")?;
        for n in &normals[..3] {
            assert_relative_eq!(n[1].abs(), std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-10);
            assert_relative_eq!(n[1], -n[2], epsilon = 1e-10);
        }
        assert!(normals[3..].iter().all(|n| *n == [0.; 3]));
        let source = PointCloud::new(triangle.to_vec(), None, None);
        assert!(icp_point_to_plane(&source, &cloud, I, [0.; 3], size, criteria())?.rmse < 1e-12);
    }
    Ok(())
}

#[test]
fn subnormal_covariance_does_not_define_a_plane() -> TestResult {
    let d = 11. * 2_f64.powi(-538);
    let points = vec![[0.; 3], [d, 2. * d, 3. * d], [2. * d, 4. * d, 6. * d]];
    let mut cloud = PointCloud::new(points, None, None);
    cloud.estimate_normals(3)?;
    assert_eq!(cloud.normals().ok_or("missing normals")?, &[[0.; 3]; 3]);
    Ok(())
}

// Reference pose from an independent point-to-plane solver on the same points.
#[test]
fn noisy_walls_match_reference() -> TestResult {
    let (mut p, mut q, mut n) = (vec![], vec![], vec![]);
    for i in 0..27 {
        let mut wall = [0.; 3];
        wall[(i / 9 + 1) % 3] = (i % 3 + 1) as f64;
        wall[(i / 9 + 2) % 3] = (i / 3 % 3 + 1) as f64;
        let shift = [0.05, -0.03, 0.04];
        p.push(std::array::from_fn(|d| {
            wall[d] + shift[d] + 0.02 * ((3 * i + d) as f64).sin()
        }));
        q.push(wall);
        n.push(I[i / 9]);
    }
    let source = PointCloud::new(p, None, None);
    let target = PointCloud::new(q, None, Some(n));
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 0.4, criteria())?;
    let rotation = [
        [9.999983714182e-01, 1.437388636591e-03, 1.091363771820e-03],
        [-1.436679305724e-03, 9.999987564296e-01, -6.504550916307e-04],
        [-1.092297371389e-03, 6.488860925654e-04, 9.999991929163e-01],
    ];
    let translation = [-5.410014844518e-02, 3.294012581864e-02, -3.743022777181e-02];
    let got = fit.rotation.iter().flatten().chain(&fit.translation);
    for (got, want) in got.zip(rotation.iter().flatten().chain(&translation)) {
        assert_relative_eq!(got, want, epsilon = 1e-9);
    }
    Ok(())
}

// The two walls parallel to the motion can match one grid step sideways.
// Their closer matches must not hide the only wall that constrains x.
#[test]
fn tangential_matches_do_not_discard_the_third_wall() -> TestResult {
    let mut points = Vec::new();
    for axis in 0..3 {
        for a in 3..8 {
            for b in 3..8 {
                let mut p = [0., a as f64, b as f64];
                p.rotate_right(axis);
                points.push(p);
            }
        }
    }
    let shifted = points.iter().map(|&[x, y, z]| [x + 0.75, y, z]).collect();
    let source = PointCloud::new(shifted, None, None);
    let mut target = PointCloud::new(points, None, None);
    target.estimate_normals(5)?;
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 1., criteria())?;
    for (got, want) in fit.translation.into_iter().zip([-0.75, 0., 0.]) {
        assert_relative_eq!(got, want, epsilon = 1e-10);
    }
    Ok(())
}

#[test]
fn partial_overlap_does_not_pull_the_plane_towards_a_second_surface() -> TestResult {
    let plane = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let mut source = plane.clone();
    source.push([0., 0., 2.]);
    let target = PointCloud::new(plane, None, Some(vec![I[2]; 4]));
    let source = PointCloud::new(source, None, None);
    let pose = icp_point_to_plane(&source, &target, I, [0., 0., 0.05], 0.25, criteria())?;
    assert!(
        pose.rmse < 1e-9 && pose.translation[2].abs() < 1e-9,
        "{pose:?}"
    );
    Ok(())
}

fn grid(height: f64) -> Vec<[f64; 3]> {
    (0..9)
        .map(|i| [(i % 3) as f64 - 1., (i / 3) as f64 - 1., height])
        .collect()
}

// A far point without a match must not scale the rotation of the others.
#[test]
fn unmatched_points_do_not_change_the_solution() -> TestResult {
    let target = PointCloud::new(grid(0.), None, Some(vec![I[2]; 9]));
    let (s, c) = 0.12_f64.sin_cos();
    let tilt = [[c, 0., s], [0., 1., 0.], [-s, 0., c]];
    let solve = |points| {
        let source = PointCloud::new(points, None, None);
        icp_point_to_plane(&source, &target, tilt, [0.; 3], 0.25, criteria())
    };
    let mut outlier = grid(0.);
    outlier.push([50., 0., 0.]);
    let fit = solve(outlier)?;
    assert!(fit.rmse < 1e-9, "{fit:?}");
    assert_eq!(fit.translation, solve(grid(0.))?.translation);
    Ok(())
}

// The first step lands on z=0, where every point finds a closer partner on
// an x wall. Both sets have nine pairs and an RMSE of 0.1.
#[test]
fn new_partners_with_an_equal_error_are_not_convergence() -> TestResult {
    let shift = |height, dx| {
        grid(height)
            .into_iter()
            .map(move |[x, y, z]| [x + dx, y, z])
    };
    let points = shift(0., 0.2).chain(shift(-0.13, 0.1)).collect();
    let normals = [vec![I[2]; 9], vec![I[0]; 9]].concat();
    let target = PointCloud::new(points, None, Some(normals));
    let source = PointCloud::new(grid(0.1), None, None);
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 0.4, criteria())?;
    assert!(fit.rmse < 1e-9, "{fit:?}");
    Ok(())
}

// A step that lowers the RMSE by 5e-13 of its value moves half of the points
// onto closer partners, which allow the full translation.
#[test]
fn one_small_step_is_not_convergence() -> TestResult {
    let near = 1e-7_f64;
    let (mut source, mut points, mut normals) = (vec![], vec![], vec![]);
    for axis in 0..3 {
        for (other, sign) in [(1, -1.), (1, 1.), (2, -1.), (2, 1.)] {
            let mut p = [0.; 3];
            p[(axis + other) % 3] = sign * (axis + 1) as f64;
            source.push(p);
            p[axis] = 0.1 + near;
            points.push(p);
            normals.push(I[axis]);
            if other == 1 {
                p[axis] = near - 0.1;
                p[(axis + 2) % 3] = (0.1 * near).sqrt();
                points.push(p);
                normals.push(I[axis]);
            }
        }
    }
    let source = PointCloud::new(source, None, None);
    let target = PointCloud::new(points, None, Some(normals));
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 0.2, criteria())?;
    for t in fit.translation {
        assert_relative_eq!(t, 0.1 + near, epsilon = 1e-9);
    }
    Ok(())
}

// Each of the first two steps changes six partners without changing the
// match count. Only then do all three axes allow the full translation.
#[test]
fn consecutive_small_steps_can_change_partners() -> TestResult {
    let d = 1e-7;
    let (mut source, mut points, mut normals) = (vec![], vec![], vec![]);
    for (axis, normal) in I.into_iter().enumerate() {
        for sign in [-1., 1.] {
            for (distance, offsets) in [
                (1., &[0.1][..]),
                (2., &[-0.1 + 2. * d, 0.1]),
                (3., &[0., 1.2 * d, 0.1]),
            ] {
                let mut p = [0.; 3];
                p[(axis + 1) % 3] = sign * distance;
                source.push(p);
                for &offset in offsets {
                    p[axis] = offset;
                    points.push(p);
                    normals.push(normal);
                }
            }
        }
    }
    let source = PointCloud::new(source, None, None);
    let target = PointCloud::new(points, None, Some(normals));
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 0.2, criteria())?;
    for t in fit.translation {
        assert_relative_eq!(t, 0.1, epsilon = 1e-9);
    }
    assert!(fit.rmse < 1e-9);
    Ok(())
}

// The first step brings the outer two points inside the gate. A loose
// tolerance may stop the next step, once all four pairs remain in place.
#[test]
fn tolerance_requires_stable_gate_membership() -> TestResult {
    let xs = [-2_f64, -1., 1., 2.];
    let source = xs.map(|x| [x, 0., 0.]);
    let target = xs.map(|x| [x, 0., if x.abs() == 1. { 0.1 } else { 0.21 }]);
    let source = PointCloud::new(source.to_vec(), None, None);
    let target = PointCloud::new(target.to_vec(), None, Some(vec![I[2]; 4]));
    let options = ICPConvergenceCriteria {
        tolerance: 1.,
        ..criteria()
    };
    let fit = icp_point_to_plane(&source, &target, I, [0.; 3], 0.2, options)?;
    assert_eq!(fit.num_iterations, 2);
    assert_relative_eq!(fit.translation[2], 0.155, epsilon = 1e-7);
    Ok(())
}

// Each step fits one set of planes but puts the points closer to the other.
#[test]
fn alternating_partners_stop_at_the_iteration_limit() -> TestResult {
    let (mut source, mut points, mut normals) = (vec![], vec![], vec![]);
    let x_axis = Vec3F64::from(I[0]);
    for axis in [1, 2] {
        for sign in [-1., 1.] {
            let p = Vec3F64::from(I[axis]) * sign;
            source.push(p.to_array());
            for side in [-1., 1.] {
                points.push((p * 1.06 + x_axis * (side * 0.02)).to_array());
                normals.push((x_axis - p * side).to_array());
            }
            let anchor = (Vec3F64::from(I[3 - axis]) * (2. * sign)).to_array();
            source.push(anchor);
            points.push(anchor);
            normals.push(I[axis]);
        }
    }
    let source = PointCloud::new(source, None, None);
    let target = PointCloud::new(points, None, Some(normals));
    for (limit, x) in [(5, 0.04), (6, -0.04)] {
        let options = ICPConvergenceCriteria {
            max_iterations: limit,
            tolerance: 1.,
        };
        let fit = icp_point_to_plane(&source, &target, I, [-0.04, 0., 0.], 0.2, options)?;
        assert_eq!(fit.num_iterations, limit);
        assert_relative_eq!(fit.translation[0], x, epsilon = 1e-9);
        assert_relative_eq!(fit.rmse, 0.04, epsilon = 1e-9);
    }
    Ok(())
}

#[test]
fn left_update_composes_with_a_non_identity_guess() -> TestResult {
    let (_, target) = corner([0.; 3], 1.);
    // q = Rz(90 degrees) p + [2, -3, 4]. Start with a two-degree tilt about x.
    let source = PointCloud::new(
        target
            .points()
            .iter()
            .map(|&[x, y, z]| [y + 3., 2. - x, z - 4.])
            .collect(),
        None,
        None,
    );
    let (s, c) = 2_f64.to_radians().sin_cos();
    let guess = [[0., -1., 0.], [c, 0., -s], [s, 0., c]];
    let pose = icp_point_to_plane(&source, &target, guess, [2.05, -3.1, 4.12], 1., criteria())?;
    for (got, want) in pose
        .rotation
        .into_iter()
        .flatten()
        .chain(pose.translation)
        .zip([0., -1., 0., 1., 0., 0., 0., 0., 1., 2., -3., 4.])
    {
        assert_relative_eq!(got, want, epsilon = 1e-9);
    }
    Ok(())
}

#[test]
fn returned_error_is_recomputed_at_the_last_pose() -> TestResult {
    let (source, target) = corner([0.; 3], 1.);
    let mut options = criteria();
    options.max_iterations = 1;
    let (s, c) = 0.08_f64.sin_cos();
    let pose = icp_point_to_plane(
        &source,
        &target,
        [[c, -s, 0.], [s, c, 0.], I[2]],
        [0.; 3],
        1.,
        options,
    )?;
    assert_eq!(pose.num_iterations, 1);
    // Every point is now within 1 cm of its original partner on one of x=0, y=0, z=0.
    let mut cost = 0.;
    for (&p, &q) in source.points().iter().zip(target.points()) {
        let x = Vec3F64::from(p);
        let moved = pose.rotation.map(|r| Vec3F64::from(r).dot(x));
        let y = Vec3F64::from(moved) + Vec3F64::from(pose.translation);
        let dist = (y - Vec3F64::from(q)).length().powi(2);
        assert!(dist < 1e-4);
        let axis = q.iter().position(|v| *v == 0.).ok_or("off plane")?;
        cost += y.to_array()[axis].powi(2);
    }
    let rmse = (cost / source.len() as f64).sqrt();
    assert!(rmse > 1e-8 && rmse < 0.01);
    assert_relative_eq!(rmse, pose.rmse, epsilon = 1e-12);
    Ok(())
}

#[test]
fn invalid_neighbourhoods_leave_existing_normals_alone() {
    let mut cloud = PointCloud::new(I.to_vec(), None, Some(I.to_vec()));
    for k in [0, 1, 2, 4, usize::MAX] {
        assert!(matches!(
            cloud.estimate_normals(k),
            Err(FilterError::InvalidNormalNeighbourhood(_, 3))
        ));
    }
    assert_eq!(cloud.normals().map(Vec::as_slice), Some(I.as_slice()));
    let mut points = I;
    points[1][1] = f64::NAN;
    let mut invalid = PointCloud::new(points.to_vec(), None, Some(I.to_vec()));
    assert!(matches!(
        invalid.estimate_normals(3),
        Err(FilterError::NonFinitePoint(1))
    ));
    assert_eq!(invalid.normals().map(Vec::as_slice), Some(I.as_slice()));
}

#[test]
fn requires_finite_data_and_at_least_one_usable_match() {
    use PointToPlaneError::*;
    let make = |ns| PointCloud::new(I.to_vec(), None, ns);
    let points = make(None);
    let target = make(Some(I.to_vec()));
    let empty = PointCloud::new(vec![], None, None);
    let solve =
        |a: &PointCloud, b: &PointCloud| icp_point_to_plane(a, b, I, [0.; 3], 1., criteria());
    assert!(matches!(solve(&empty, &target), Err(NoCorrespondences)));
    assert!(matches!(solve(&points, &empty), Err(NoCorrespondences)));
    assert!(matches!(solve(&points, &points), Err(MissingNormals)));
    assert!(matches!(
        solve(&points, &make(Some(vec![[0.; 3]; 3]))),
        Err(NoCorrespondences)
    ));
    assert!(matches!(
        solve(&points, &make(Some(vec![I[0]; 2]))),
        Err(Target(FilterError::AttributeLengthMismatch { .. }))
    ));
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = I;
        bad[1][2] = v;
        let invalid = PointCloud::new(bad.to_vec(), None, Some(I.to_vec()));
        assert!(matches!(solve(&invalid, &target), Err(NonFinite)));
        assert!(matches!(
            solve(&points, &invalid),
            Err(Target(FilterError::NonFinitePoint(1)))
        ));
        assert!(matches!(
            solve(&points, &make(Some(bad.to_vec()))),
            Err(NonFinite)
        ));
    }
}

#[test]
fn distance_gate_is_given_in_cloud_units() -> TestResult {
    let p = PointCloud::new(vec![[0.; 3]], None, Some(vec![I[2]]));
    let fit = |radius| icp_point_to_plane(&p, &p, I, [0., 0., 0.5], radius, criteria());
    for bad in [0., -1., 1e-200, 1e200, f64::INFINITY, f64::NAN] {
        assert!(matches!(fit(bad), Err(PointToPlaneError::InvalidDistance)));
    }
    assert!(matches!(
        fit(0.4),
        Err(PointToPlaneError::NoCorrespondences)
    ));
    assert!(fit(0.5)?.rmse < 1e-10);
    Ok(())
}

#[test]
fn rejects_invalid_pose_and_stopping_rule() {
    let (a, b) = corner([0.; 3], 1.);
    let solve = |r, t, params| icp_point_to_plane(&a, &b, r, t, 1., params);
    for r in [[I[1], I[0], I[2]], [[0.; 3]; 3], [[f64::NAN; 3]; 3]] {
        assert!(matches!(
            solve(r, [0.; 3], criteria()),
            Err(PointToPlaneError::InvalidPose)
        ));
    }
    assert!(matches!(
        solve(I, [f64::INFINITY; 3], criteria()),
        Err(PointToPlaneError::InvalidPose)
    ));
    for (max_iterations, tolerance) in [(0, 0.), (1, -1.), (1, f64::NAN), (1, f64::INFINITY)] {
        let options = ICPConvergenceCriteria {
            max_iterations,
            tolerance,
        };
        assert!(matches!(
            solve(I, [0.; 3], options),
            Err(PointToPlaneError::InvalidCriteria)
        ));
    }
}

#[test]
fn curved_surface_recovers_translation_in_the_presence_of_noise() -> TestResult {
    // A unit sphere fixes the centre, but leaves the rotation unobservable.
    let shift = [0.018, -0.031, 0.012];
    let mut q = Vec::new();
    let mut p = Vec::new();
    for i in 0..512 {
        let z = (i as f64 + 0.5) / 256.0 - 1.0;
        let r = (1. - z * z).sqrt();
        let (s, c) = (i as f64 * 2.399963229728653).sin_cos();
        let n = [r * c, r * s, z];
        q.push(n);
        // Alternating radial noise of 0.1 mm on a sphere of radius 1 m.
        let scale = if i % 2 == 0 { 1.0001 } else { 0.9999 };
        p.push(std::array::from_fn(|axis| n[axis] * scale - shift[axis]));
    }
    let mut target = PointCloud::new(q, None, None);
    target.estimate_normals(12)?;
    for (&n, &point) in target
        .normals()
        .ok_or("missing normals")?
        .iter()
        .zip(target.points())
    {
        assert!(Vec3F64::from(n).dot(point.into()).abs() > 0.995);
    }
    let source = PointCloud::new(p, None, None);
    let pose = icp_point_to_plane(&source, &target, I, [0.; 3], 1., criteria())?;
    assert!(pose.rmse < 0.00015 && pose.num_iterations < 30, "{pose:?}");
    let centre = pose
        .rotation
        .map(|row| Vec3F64::from(row).dot(shift.into()));
    assert!(
        (Vec3F64::from(centre) - Vec3F64::from(pose.translation)).length() < 1e-4,
        "{pose:?}"
    );
    Ok(())
}

#[test]
fn scales_and_signs_of_supplied_normals_are_irrelevant() -> TestResult {
    let (source, target) = corner([0.; 3], 1.);
    let mut ns = target.normals().ok_or("missing normals")?.clone();
    for (i, n) in ns.iter_mut().enumerate() {
        *n = n.map(|x| x * [0., -1e220, 1e-240][i % 3]);
    }
    let scaled = PointCloud::new(target.points().clone(), None, Some(ns));
    let fit = icp_point_to_plane(&source, &scaled, I, [0.; 3], 1., criteria())?;
    for (got, want) in fit.translation.into_iter().zip([-0.06, 0.08, 0.09]) {
        assert_relative_eq!(got, want, epsilon = 1e-9);
    }
    Ok(())
}
