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
    let pose_at = constant_velocity(&delta, 0.0, 0.1);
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
        assert_pts(&scan.deskew(t_ref, &pose_at), &expected, 1e-9);
    }
    // A static sensor changes nothing.
    assert_pts(&scan.deskew(0.05, |_| SE3F64::IDENTITY), scan.points(), 0.0);
}

#[test]
fn constant_velocity_endpoints() {
    let delta = SE3F64::exp(v([0.4, 0.1, -0.2]), v([0.1, 0.2, -0.3]));
    let f = constant_velocity(&delta, 2.0, 2.5);
    let m0 = f(2.0).matrix().to_cols_array();
    let m1 = f(2.5).matrix().to_cols_array();
    let id = SE3F64::IDENTITY.matrix().to_cols_array();
    let d = delta.matrix().to_cols_array();
    for k in 0..16 {
        assert!((m0[k] - id[k]).abs() < 1e-12);
        assert!((m1[k] - d[k]).abs() < 1e-12);
    }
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
    let out = s.deskew(t1, constant_velocity(&delta, t0, t1));
    assert!(out.iter().all(|p| p[2].abs() < 1e-12));
    assert!(out
        .iter()
        .zip(s.points())
        .any(|(p, q)| (p[0] - q[0]).abs() > 1e-3));
}

/// The closed form equals the generic deskew with [`constant_velocity`],
/// and crops on the deskewed range.
#[test]
fn constant_velocity_closed_form_matches_generic() {
    let pts: Vec<[f64; 3]> = (0..2000)
        .map(|i| {
            let a = i as f64 * 0.01;
            [
                (3.0 + a) * a.cos(),
                (2.0 + a) * a.sin(),
                (i % 5) as f64 - 2.0,
            ]
        })
        .collect();
    let times: Vec<f64> = (0..pts.len())
        .map(|i| 0.3 + 0.1 * i as f64 / 1999.0)
        .collect();
    let scan = Scan::new(pts, times, None).unwrap();
    let (t0, t1) = scan.time_span().unwrap();
    for (u, w) in [
        ([1.2, -0.3, 0.1], [0.05, -0.02, 0.4]),
        ([0.8, 0.0, 0.0], [0.0; 3]),
        ([0.0; 3], [1e-6, 0.0, 2e-6]),
    ] {
        let delta = SE3F64::exp(v(u), v(w));
        let generic = scan.deskew(t1, constant_velocity(&delta, t0, t1));
        let closed = scan.deskew_constant_velocity(&delta, t0, t1, t1, 0.0, f64::INFINITY);
        assert_pts(&closed, &generic, 1e-12);
        let cropped = scan.deskew_constant_velocity(&delta, t0, t1, t1, 4.0, 15.0);
        let want: Vec<[f64; 3]> = generic
            .into_iter()
            .filter(|p| {
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                r > 4.0 && r < 15.0
            })
            .collect();
        assert!(!want.is_empty() && want.len() < scan.len());
        assert_pts(&cropped, &want, 1e-12);
    }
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
            assert!((b - 0.5).abs() < 1e-6 && (cc - 1.0 / 6.0).abs() < 1e-6);
        }
    }
}
