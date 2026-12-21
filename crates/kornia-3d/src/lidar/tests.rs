use super::*;
use kornia_algebra::SO3F64;

fn v(p: [f64; 3]) -> Vec3F64 {
    Vec3F64::from_array(p)
}

fn assert_pts(a: &[[f64; 3]], b: &[[f64; 3]], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        for k in 0..3 {
            assert!((p[k] - q[k]).abs() <= tol, "point {i}: {p:?} vs {q:?}");
        }
    }
}

#[test]
fn scan_new_checks_lengths() {
    let pts = vec![[0.0; 3]; 3];
    assert_eq!(
        Scan::new(pts.clone(), vec![0.0; 2], None),
        Err(LidarError::LengthMismatch {
            name: "times",
            expected: 3,
            got: 2
        })
    );
    assert_eq!(
        Scan::new(pts.clone(), vec![0.0; 3], Some(vec![1.0; 4])).map(|s| s.len()),
        Err(LidarError::LengthMismatch {
            name: "intensities",
            expected: 3,
            got: 4
        })
    );
    let s = Scan::new(pts, vec![0.3, -0.1, 0.2], None).unwrap();
    assert_eq!(s.time_span(), Some((-0.1, 0.3)));
    assert_eq!(Scan::default().time_span(), None);
}

/// A sensor moving with a constant twist sees world points at different
/// poses; deskewing to `t_ref` must give the rigid scan taken at `t_ref`.
#[test]
fn deskew_recovers_the_rigid_scan() {
    let delta = SE3F64::exp(v([1.2, -0.3, 0.1]), v([0.05, -0.02, 0.4]));
    let pose_at = constant_velocity(delta, 0.0, 0.1);
    let world: Vec<[f64; 3]> = (0..500)
        .map(|i| {
            let a = i as f64 * 0.0126;
            [10.0 * a.cos(), 8.0 * a.sin(), (i % 7) as f64 - 3.0]
        })
        .collect();
    let times: Vec<f64> = (0..world.len()).map(|i| 0.1 * i as f64 / 499.0).collect();
    let seen: Vec<[f64; 3]> = world
        .iter()
        .zip(&times)
        .map(|(w, &t)| {
            let q = pose_at(t).inverse() * v(*w);
            [q.x, q.y, q.z]
        })
        .collect();
    let scan = Scan::new(seen, times, None).unwrap();
    for t_ref in [0.0, 0.05, 0.1] {
        let inv = pose_at(t_ref).inverse();
        let expected: Vec<[f64; 3]> = world
            .iter()
            .map(|w| {
                let q = inv * v(*w);
                [q.x, q.y, q.z]
            })
            .collect();
        assert_pts(scan.deskew(t_ref, &pose_at).points(), &expected, 1e-9);
        assert_eq!(scan.deskew(t_ref, &pose_at).times(), scan.times());
    }
    // A static sensor changes nothing.
    assert_pts(
        scan.deskew(0.05, |_| SE3F64::IDENTITY).points(),
        scan.points(),
        0.0,
    );
}

#[test]
fn constant_velocity_endpoints() {
    let delta = SE3F64::exp(v([0.4, 0.1, -0.2]), v([0.1, 0.2, -0.3]));
    let f = constant_velocity(delta, 2.0, 2.5);
    let m0 = f(2.0).matrix().to_cols_array();
    let m1 = f(2.5).matrix().to_cols_array();
    let id = SE3F64::IDENTITY.matrix().to_cols_array();
    let d = delta.matrix().to_cols_array();
    // The midpoint composed with itself is `delta` (on the geodesic).
    let mid = f(2.25);
    let m2 = (mid * mid).matrix().to_cols_array();
    for k in 0..16 {
        assert!((m0[k] - id[k]).abs() < 1e-12);
        assert!((m1[k] - d[k]).abs() < 1e-12);
        assert!((m2[k] - d[k]).abs() < 1e-12);
    }
    // No time span: no motion.
    let still = constant_velocity(delta, 1.0, 1.0)(7.0)
        .matrix()
        .to_cols_array();
    assert_eq!(still, id);
}

#[test]
fn constant_velocity_handles_reciprocal_overflow() {
    let delta = SE3F64::exp(v([2.0, 0.0, 0.0]), v([0.0; 3]));
    let point = v([0.0; 3]);
    let duration = 1e-320;
    let pose_at = constant_velocity(delta, 0.0, duration);

    assert_eq!((pose_at(0.0) * point).to_array(), [0.0; 3]);
    assert_eq!(
        (pose_at(duration / 2.0) * point).to_array(),
        [1.0, 0.0, 0.0]
    );
    assert_eq!((pose_at(duration) * point).to_array(), [2.0, 0.0, 0.0]);
}

#[test]
fn constant_velocity_invalid_span_is_identity() {
    let delta = SE3F64::exp(v([0.4, 0.1, -0.2]), v([0.1, 0.2, -0.3]));
    let identity = SE3F64::IDENTITY.matrix().to_cols_array();
    for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (start, end) in [(time, 1.0), (0.0, time)] {
            let pose = constant_velocity(delta, start, end)(0.5);
            assert_eq!(
                pose.matrix().to_cols_array(),
                identity,
                "span {start}..{end}"
            );
        }
    }
    let reversed = constant_velocity(delta, 1.0, 0.0)(0.5);
    assert_eq!(reversed.matrix().to_cols_array(), identity);
}

#[test]
fn merge_maps_each_sensor_and_keeps_times() {
    let a = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.01], Some(vec![5.0])).unwrap();
    let b = Scan::new(
        vec![[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        vec![0.02, 0.03],
        Some(vec![6.0, 7.0]),
    )
    .unwrap();
    let ta = SE3F64::new(SO3F64::IDENTITY, v([0.5, 0.0, 0.0]));
    let tb = SE3F64::new(
        SO3F64::exp(v([0.0, 0.0, std::f64::consts::FRAC_PI_2])),
        v([0.0; 3]),
    );
    let m = Scan::merge(&[(&a, ta), (&b, tb)]);
    assert_pts(
        m.points(),
        &[[1.5, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
        1e-12,
    );
    assert_eq!(m.times(), &[0.01, 0.02, 0.03]);
    assert_eq!(m.intensities(), Some(&[5.0, 6.0, 7.0][..]));

    let no_i = Scan::new(vec![[0.0; 3]], vec![0.0], None).unwrap();
    assert_eq!(Scan::merge(&[(&a, ta), (&no_i, ta)]).intensities(), None);
    // An empty scan without intensities does not drop the others'.
    let empty = Scan::default();
    assert_eq!(
        Scan::merge(&[(&a, ta), (&empty, ta)]).intensities(),
        Some(&[5.0][..])
    );
    assert_eq!(Scan::merge(&[]), Scan::default());
}

#[test]
fn scan_new_rejects_non_finite_times() {
    assert_eq!(
        Scan::new(vec![[0.0; 3]; 3], vec![0.0, f64::NAN, 1.0], None),
        Err(LidarError::NonFiniteTime { index: 1 })
    );
}

fn laser(ranges: Vec<f32>, intensities: Vec<f32>) -> LaserScan {
    let n = ranges.len() as f32;
    LaserScan {
        angle_min: -std::f32::consts::PI,
        angle_increment: 2.0 * std::f32::consts::PI / n,
        time_increment: 1e-3,
        range_min: 0.1,
        range_max: 30.0,
        ranges,
        intensities,
    }
}

#[test]
fn laser_scan_drops_invalid_beams_and_times_the_rest() {
    let ranges = vec![1.0, f32::NAN, 0.05, 2.0, f32::INFINITY, 40.0, 3.0, 4.0];
    let s = laser(ranges, (0..8).map(|i| i as f32).collect())
        .to_scan()
        .unwrap();
    // Beams 0, 3, 6, 7 survive; beam i is at -π + i·π/4.
    let at = |i: usize, r: f64| {
        let a = -std::f64::consts::PI + i as f64 * std::f64::consts::FRAC_PI_4;
        [r * a.cos(), r * a.sin(), 0.0]
    };
    assert_pts(
        s.points(),
        &[at(0, 1.0), at(3, 2.0), at(6, 3.0), at(7, 4.0)],
        1e-6,
    );
    let t: Vec<f64> = s.times().iter().map(|t| (t * 1e6).round()).collect();
    assert_eq!(t, vec![0.0, 3000.0, 6000.0, 7000.0]);
    assert_eq!(s.intensities(), Some(&[0.0, 3.0, 6.0, 7.0][..]));
}

#[test]
fn laser_scan_checks_intensities() {
    assert_eq!(
        laser(vec![1.0; 4], vec![1.0; 3]).to_scan(),
        Err(LidarError::LengthMismatch {
            name: "intensities",
            expected: 4,
            got: 3
        })
    );
    assert_eq!(
        laser(vec![1.0; 4], vec![]).to_scan().unwrap().intensities(),
        None
    );
}

/// Planar motion keeps a planar scan at z = 0 after deskew.
#[test]
fn planar_deskew_stays_planar() {
    let s = laser(vec![5.0; 360], vec![]).to_scan().unwrap();
    let delta = SE3F64::exp(v([0.3, 0.1, 0.0]), v([0.0, 0.0, 0.5]));
    let (t0, t1) = s.time_span().unwrap();
    let out = s.deskew(t1, constant_velocity(delta, t0, t1));
    let out = out.points();
    assert!(out.iter().all(|p| p[2].abs() < 1e-12));
    assert!(out
        .iter()
        .zip(s.points())
        .any(|(p, q)| (p[0] - q[0]).abs() > 1e-3));
}

/// The closed form equals the generic deskew with [`constant_velocity`] for
/// any reference time, crops on the deskewed range and keeps attributes.
/// 10k points span 3 parallel chunks, so the per-chunk stitching is covered.
#[test]
fn constant_velocity_closed_form_matches_generic() {
    let pts: Vec<[f64; 3]> = (0..10_000)
        .map(|i| {
            let a = i as f64 * 0.002;
            [
                (3.0 + a) * a.cos(),
                (2.0 + a) * a.sin(),
                (i % 5) as f64 - 2.0,
            ]
        })
        .collect();
    let n = pts.len();
    let times: Vec<f64> = (0..n)
        .map(|i| 0.3 + 0.1 * i as f64 / (n - 1) as f64)
        .collect();
    let intens: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let scan = Scan::new(pts, times, Some(intens)).unwrap();
    let (t0, t1) = scan.time_span().unwrap();
    for (u, w) in [
        ([1.2, -0.3, 0.1], [0.05, -0.02, 0.4]),
        ([0.8, 0.0, 0.0], [0.0; 3]),
        ([0.0; 3], [1e-6, 0.0, 2e-6]),
        ([0.3, 0.1, 0.0], [0.0, 0.0, 2.5]),
    ] {
        let delta = SE3F64::exp(v(u), v(w));
        for t_ref in [t0, 0.5 * (t0 + t1), t1, t1 + 0.07] {
            let generic = scan.deskew(t_ref, constant_velocity(delta, t0, t1));
            let closed = scan.deskew_constant_velocity(delta, t1 - t0, t_ref, 0.0..=f64::INFINITY);
            assert_pts(closed.points(), generic.points(), 1e-12);
            assert_eq!(closed.times(), scan.times());
            let cropped = scan.deskew_constant_velocity(delta, t1 - t0, t_ref, 4.0..=15.0);
            let keep: Vec<usize> = (0..n)
                .filter(|&i| {
                    let p = generic.points()[i];
                    let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                    (16.0..=225.0).contains(&r2)
                })
                .collect();
            assert!(!keep.is_empty() && keep.len() < n);
            let want: Vec<[f64; 3]> = keep.iter().map(|&i| generic.points()[i]).collect();
            assert_pts(cropped.points(), &want, 1e-12);
            let want_t: Vec<f64> = keep.iter().map(|&i| scan.times()[i]).collect();
            assert_eq!(cropped.times(), &want_t[..]);
            let want_i: Vec<f32> = keep.iter().map(|&i| i as f32).collect();
            assert_eq!(cropped.intensities(), Some(&want_i[..]));
        }
    }
}

/// No sweep duration (e.g. a laser scan with `time_increment = 0`): no motion,
/// not NaN or an empty scan. A negative `min_range` means no minimum.
#[test]
fn closed_form_without_duration_is_identity() {
    // Times differ from t_ref, so only the duration guard keeps points still.
    let scan = Scan::new(vec![[1.0, 2.0, 3.0], [0.1, 0.0, 0.0]], vec![0.0, 0.1], None).unwrap();
    let delta = SE3F64::exp(v([1.0, 0.0, 0.0]), v([0.0, 0.0, 0.3]));
    for d in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let out = scan.deskew_constant_velocity(delta, d, 0.05, -1.0..=100.0);
        assert_eq!(out.points(), scan.points(), "duration {d}");
    }
}

/// A reversed or empty span means no motion in both deskew paths.
#[test]
fn reversed_span_is_no_motion_in_both_paths() {
    let scan = Scan::new(vec![[1.0, 2.0, 3.0], [4.0, 0.0, 1.0]], vec![0.0, 0.1], None).unwrap();
    let delta = SE3F64::exp(v([1.0, 0.0, 0.0]), v([0.0, 0.0, 0.3]));
    let generic = scan.deskew(0.0, constant_velocity(delta, 0.1, 0.0));
    let closed = scan.deskew_constant_velocity(delta, -0.1, 0.0, 0.0..=f64::INFINITY);
    assert_eq!(generic.points(), scan.points());
    assert_eq!(closed.points(), scan.points());
}

#[test]
fn into_pointcloud_moves_the_points() {
    let scan = Scan::new(vec![[1.0, 2.0, 3.0]], vec![0.0], None).unwrap();
    let pts = scan.points().to_vec();
    assert_eq!(scan.into_pointcloud().points(), &pts);
}

#[test]
fn series_matches_closed_form() {
    for th in [1e-9, 1e-4, 0.01, 0.1, 0.2, 0.2499] {
        let th2: f64 = th * th;
        let (s, c) = th.sin_cos();
        let (a, b, cc) = series_abc(th2);
        assert!((a - s / th).abs() < 1e-15, "{th}");
        if th > 1e-3 {
            assert!((b - (1.0 - c) / th2).abs() < 1e-12, "{th}");
            assert!((cc - (th - s) / (th2 * th)).abs() < 1e-9, "{th}");
        } else {
            let t4 = th2 * th2;
            assert!((b - (0.5 - th2 / 24.0 + t4 / 720.0)).abs() < 1e-15);
            assert!((cc - (1.0 / 6.0 - th2 / 120.0 + t4 / 5040.0)).abs() < 1e-15);
        }
    }
}

/// Pinned to KISS-ICP 1.3.0's `Preprocessor.preprocess` (times normalised to
/// [0, 1], deskew to the end): yaw 0.3 rad, t = (1.5, 0.2, 0.05). Generated
/// with `kiss_icp.preprocess.Preprocessor(1e9, 0.0, True, 1).preprocess(pts,
/// times, delta)`, `delta` the 4x4 of that motion (script in PR #1635).
#[test]
fn closed_form_matches_kiss_icp_preprocess() {
    let pts = vec![
        [10.0, 0.0, 0.5],
        [0.0, 8.0, -1.0],
        [-6.0, -3.0, 2.0],
        [4.0, -9.0, 0.0],
        [1.0, 1.0, 1.0],
    ];
    let scan = Scan::new(pts, vec![0.0, 0.25, 0.5, 0.75, 1.0], None).unwrap();
    let delta = SE3F64::new(SO3F64::exp(v([0.0, 0.0, 0.3])), v([1.5, 0.2, 0.05]));
    let kiss = [
        [8.061256116235382, -2.702989054446507, 0.45],
        [0.6576142254402508, 7.945665674184893, -1.0375],
        [-7.136471014223006, -1.9996371624395548, 1.975],
        [2.935308829969899, -9.25356738827364, -0.0125],
        [1.0, 1.0, 1.0],
    ];
    let out = scan.deskew_constant_velocity(delta, 1.0, 1.0, 0.0..=f64::INFINITY);
    assert_pts(out.points(), &kiss, 1e-12);
}

#[test]
fn closed_form_nan_bound_keeps_nothing() {
    let scan = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.0], None).unwrap();
    for r in [f64::NAN..=10.0, 0.0..=f64::NAN] {
        assert!(scan
            .deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 0.0, r)
            .is_empty());
    }
}

#[test]
fn laser_scan_rejects_non_finite_angles() {
    let scan = laser(vec![1.0, 2.0], vec![]);
    let points = scan.to_scan().unwrap();
    assert_eq!(points.len(), 2);
    assert!(points.points().iter().flatten().all(|x| x.is_finite()));

    for angle in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut invalid = scan.clone();
        invalid.angle_min = angle;
        assert_eq!(
            invalid.to_scan(),
            Err(LidarError::NonFiniteAngle { field: "angle_min" })
        );

        let mut invalid = scan.clone();
        invalid.angle_increment = angle;
        assert_eq!(
            invalid.to_scan(),
            Err(LidarError::NonFiniteAngle {
                field: "angle_increment"
            })
        );
    }
}

#[test]
fn laser_scan_validates_header_angles_on_empty_scans() {
    let empty = LaserScan::default();
    assert!(empty.to_scan().unwrap().is_empty());

    let empty = LaserScan {
        time_increment: f32::NAN,
        ..empty
    };
    assert!(empty.to_scan().unwrap().is_empty());

    let invalid_min = LaserScan {
        angle_min: f32::NAN,
        ..empty.clone()
    };
    assert_eq!(
        invalid_min.to_scan(),
        Err(LidarError::NonFiniteAngle { field: "angle_min" })
    );

    let invalid_increment = LaserScan {
        angle_increment: f32::INFINITY,
        ..empty
    };
    assert_eq!(
        invalid_increment.to_scan(),
        Err(LidarError::NonFiniteAngle {
            field: "angle_increment"
        })
    );
}

#[test]
fn laser_scan_rejects_non_finite_time_increment() {
    for dt in [f32::NAN, f32::INFINITY] {
        let mut l = laser(vec![1.0; 4], vec![]);
        l.time_increment = dt;
        assert_eq!(l.to_scan(), Err(LidarError::NonFiniteTime { index: 0 }));
    }
    assert_eq!(laser(vec![1.0; 4], vec![]).to_scan().unwrap().len(), 4);
}

#[test]
fn closed_form_empty_or_negative_end_keeps_nothing() {
    let scan = Scan::new(vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], vec![0.0; 2], None).unwrap();
    for r in [0.0..=-5.0, 2.0..=1.0, -3.0..=-1.0] {
        let out = scan.deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 0.0, r.clone());
        assert!(out.is_empty(), "{r:?}");
    }
    let out = scan.deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 0.0, 3.0..=3.0);
    assert_eq!(out.points(), &[[3.0, 0.0, 0.0]]);
}

/// The `_into` forms equal the owned ones and reuse a dirty `dst`.
#[test]
fn into_forms_reuse_dst() {
    let scan = Scan::new(
        vec![
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.1, 0.0, 0.0],
            [5.0, 5.0, 1.0],
        ],
        vec![0.0, 0.03, 0.06, 0.1],
        Some(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();
    let delta = SE3F64::exp(v([1.0, 0.2, 0.0]), v([0.0, 0.0, 0.3]));
    let mut dst = Scan::new(vec![[9.0; 3]; 7], vec![1.0; 7], None).unwrap();
    scan.deskew_constant_velocity_into(delta, 0.1, 0.1, 0.5..=100.0, &mut dst);
    assert_eq!(
        dst,
        scan.deskew_constant_velocity(delta, 0.1, 0.1, 0.5..=100.0)
    );
    assert_eq!(dst.len(), 3);
    let cap = dst.points.capacity();
    scan.deskew_into(0.1, constant_velocity(delta, 0.0, 0.1), &mut dst);
    assert_eq!(dst, scan.deskew(0.1, constant_velocity(delta, 0.0, 0.1)));
    assert_eq!(dst.points.capacity(), cap);
    let plain = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.0], None).unwrap();
    plain.deskew_into(0.0, |_| SE3F64::IDENTITY, &mut dst);
    assert_eq!(dst, plain);
}

/// Points exactly on either bound are kept (KISS-ICP drops them).
#[test]
fn closed_form_keeps_points_on_bounds() {
    let scan = Scan::new(vec![[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]], vec![0.0; 2], None).unwrap();
    let out = scan.deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 0.0, 1.0..=4.0);
    assert_eq!(out.len(), 2);
}

/// `deskew_first_per_voxel` against deskew then `first_per_voxel`.
fn assert_fused(scan: &Scan, delta: SE3F64, range: RangeInclusive<f64>, voxel: f64, tag: &str) {
    let frame = scan.deskew_constant_velocity(delta, 1.0, 1.0, range.clone());
    assert_eq!(
        scan.deskew_first_per_voxel(delta, 1.0, 1.0, range, voxel)
            .unwrap(),
        crate::voxel::first_per_voxel(frame.points(), voxel).unwrap(),
        "{tag}"
    );
}

/// The fused pass equals the two passes on random sweeps: one point, many
/// chunks, runs within a voxel, a voxel repeated in a later chunk, NaN
/// points, small and large rotations, crops; both table branches.
#[test]
fn deskew_first_per_voxel_matches_the_two_passes() {
    let mut s = 3u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    // (points, extent): 20000 points in 6 m reach the sparse branch at 1 m
    // voxels (few candidates), 20000 in 40 m the dense one at 0.25 m.
    for (len, extent) in [(1, 5.0), (5000, 3.0), (20000, 40.0), (20000, 6.0)] {
        let mut pts: Vec<[f64; 3]> = (0..len)
            .map(|_| {
                [
                    rnd() * extent - extent / 2.0 + 1.0,
                    rnd() * extent - extent / 2.0,
                    rnd() * 2.0,
                ]
            })
            .collect();
        let mut times: Vec<f64> = (0..len).map(|i| i as f64 / len as f64).collect();
        for i in (1..len).step_by(4) {
            pts[i] = pts[i - 1];
            times[i] = times[i - 1];
        }
        if len > 1 {
            pts[len / 2] = [f64::NAN, 0.0, 0.0];
        }
        // Same point, same time: the same voxel after deskew, in another chunk.
        if len > PAR_CHUNK {
            pts[len - 1] = pts[0];
            times[len - 1] = times[0];
        }
        let scan = Scan::new(pts, times, None).unwrap();
        for (w, range) in [
            (1e-9, 0.0..=100.0),
            (0.3, 0.5..=10.0),
            (2.0, 0.0..=f64::INFINITY),
            (0.3, 5.0..=1.0),
            (0.3, f64::NAN..=10.0),
        ] {
            let delta = SE3F64::exp(v([0.4, -0.1, 0.05]), v([0.01, -0.02, w]));
            for voxel in [0.25, 1.0] {
                assert_fused(
                    &scan,
                    delta,
                    range.clone(),
                    voxel,
                    &format!("{len} {extent} {w} {range:?} {voxel}"),
                );
            }
        }
    }
    let scan = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.0], None).unwrap();
    assert!(scan
        .deskew_first_per_voxel(SE3F64::IDENTITY, 1.0, 0.0, 0.0..=1.0, 0.0)
        .is_err());
}

/// A point the crop keeps but with no voxel key still sizes the table: 4097
/// kept points need 16384 slots, 4096 only 8192, and the order differs.
#[test]
fn deskew_first_per_voxel_counts_keyless_points() {
    let mut pts: Vec<[f64; 3]> = (0..4096)
        .map(|i| {
            [
                1.0 + (i % 64) as f64 * 0.7,
                1.0 + (i / 64) as f64 * 0.7,
                0.0,
            ]
        })
        .collect();
    pts.push([1e7, 0.0, 0.0]);
    let times = vec![0.0; pts.len()];
    let scan = Scan::new(pts, times, None).unwrap();
    assert_fused(&scan, SE3F64::IDENTITY, 0.0..=f64::INFINITY, 0.5, "keyless");
    let frame = scan.deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 1.0, 0.0..=f64::INFINITY);
    assert_eq!(frame.len(), 4097);
}

/// The sparse branch with colliding home slots: 12 voxels whose keys share
/// two home slots of the 1024-slot table, 40 points each, in one chunk.
#[test]
fn deskew_first_per_voxel_sparse_replays_collisions() {
    let (len, log2): (usize, u32) = (480, 10);
    assert_eq!((2 * len).next_power_of_two(), 1 << log2);
    let home = |c: [i32; 3]| tc::hash_slot(tc::pack_block_key(c), log2);
    let target = home([1, 1, 1]);
    let mut voxels = Vec::new();
    for x in 1..2000 {
        for y in 1..64 {
            let c = [x, y, 1];
            let h = home(c);
            if (h == target || h == (target + 1) % 1024) && voxels.len() < 12 {
                voxels.push(c);
            }
        }
    }
    assert_eq!(voxels.len(), 12);
    assert!(SPARSE_RATIO * voxels.len() <= 1 << log2);
    // Interleave the voxels so later points repeat earlier keys.
    let pts: Vec<[f64; 3]> = (0..len)
        .map(|i| {
            let c = voxels[(i * 7) % 12];
            let f = (i / 12) as f64 / 41.0;
            [
                c[0] as f64 + 0.1 + 0.8 * f,
                c[1] as f64 + 0.5,
                c[2] as f64 + 0.5,
            ]
        })
        .collect();
    let scan = Scan::new(pts, vec![0.0; len], None).unwrap();
    assert_fused(&scan, SE3F64::IDENTITY, 0.0..=f64::INFINITY, 1.0, "sparse");
}
