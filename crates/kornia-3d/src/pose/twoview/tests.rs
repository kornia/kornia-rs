use super::ransac::*;
use super::*;
use crate::ransac::engine::plan::SamplerPlan;
use crate::ransac::engine::Termination;
use crate::ransac::residuals::{coeffs, sampson, split_xy, transfer, Soa};
use crate::ransac::test_rng::XorShift;
use crate::ransac::{Guidance, GuidanceError, ProsacParams, Sampling, Scores};
use rand::{
    rngs::{ChaCha12Rng, StdRng},
    SeedableRng,
};

// Adapters from the former two-view kernel names to the shared residual
// kernels, so the scenario tests below keep their original form.
fn score_inliers_f(
    f: &Mat3F64,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    t: f64,
    mask: &mut [bool],
) -> (usize, f64) {
    sampson::score_inclusive(&coeffs(f), Soa::new(a, b, c, d), t, mask)
}

fn score_inliers_h(
    h: &Mat3F64,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    t: f64,
    mask: &mut [bool],
) -> (usize, f64) {
    transfer::score_inclusive(&coeffs(h), Soa::new(a, b, c, d), t, mask)
}

fn score_inliers_f_upper_bound(
    f: &Mat3F64,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    t: f64,
    prune_at: usize,
) -> Option<usize> {
    sampson::support_upper_bound(&coeffs(f), Soa::new(a, b, c, d), t, prune_at)
}

#[allow(clippy::too_many_arguments)]
fn score_inliers_f_bounded_masked(
    f: &Mat3F64,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    t: f64,
    mask: &mut [bool],
    best_count: usize,
    best_sum: f64,
) -> Option<(usize, f64)> {
    sampson::score_inclusive_bounded(
        &coeffs(f),
        Soa::new(a, b, c, d),
        t,
        mask,
        best_count,
        best_sum,
    )
}

/// Next value in `[0, 1)` of the tests' 64-bit LCG (Knuth's MMIX constants),
/// for deterministic data without extra RNG dependencies.
fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as f64 / 4_294_967_296.0
}

/// Correspondences and the ground truth that generated them: a point `p1` in
/// the first camera's frame is `r * p1 + t` in the second's.
struct Ry5Scene {
    x1: Vec<Vec2F64>,
    x2: Vec<Vec2F64>,
    r: Mat3F64,
    t: Vec3F64,
    /// Intrinsics shared by both cameras.
    k: Mat3F64,
}

/// The `R = Ry(5°)`, `t = (0.5, 0, 0)` scene seen through `f = 500`,
/// `c = (320, 240)`: 100 inliers 2–5 m in front with ±0.25 px noise, then 20
/// uniformly random outliers.
fn ry5_scene_with_outliers() -> Ry5Scene {
    let (s, c) = 5.0_f64.to_radians().sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let t = Vec3F64::new(0.5, 0.0, 0.0);
    let (fx, cx, cy, noise_px) = (500.0_f64, 320.0_f64, 240.0_f64, 0.5_f64);
    let mut lcg: u64 = 12345678901234567;
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for _ in 0..100 {
        let xc = (lcg_next(&mut lcg) - 0.5) * 4.0;
        let yc = (lcg_next(&mut lcg) - 0.5) * 2.0;
        let zc = lcg_next(&mut lcg) * 3.0 + 2.0;
        let p1 = Vec3F64::new(xc, yc, zc);
        let p2 = r * p1 + t;
        let u1 = p1.x / p1.z * fx + cx + (lcg_next(&mut lcg) - 0.5) * noise_px;
        let v1 = p1.y / p1.z * fx + cy + (lcg_next(&mut lcg) - 0.5) * noise_px;
        let u2 = p2.x / p2.z * fx + cx + (lcg_next(&mut lcg) - 0.5) * noise_px;
        let v2 = p2.y / p2.z * fx + cy + (lcg_next(&mut lcg) - 0.5) * noise_px;
        x1.push(Vec2F64::new(u1, v1));
        x2.push(Vec2F64::new(u2, v2));
    }
    for _ in 0..20 {
        let u1 = lcg_next(&mut lcg) * 640.0;
        let v1 = lcg_next(&mut lcg) * 480.0;
        let u2 = lcg_next(&mut lcg) * 640.0;
        let v2 = lcg_next(&mut lcg) * 480.0;
        x1.push(Vec2F64::new(u1, v1));
        x2.push(Vec2F64::new(u2, v2));
    }
    let k = Mat3F64::from_cols(
        Vec3F64::new(fx, 0.0, 0.0),
        Vec3F64::new(0.0, fx, 0.0),
        Vec3F64::new(cx, cy, 1.0),
    );
    Ry5Scene { x1, x2, r, t, k }
}

/// The two-view scorers reuse one mask across candidates. Scoring a weak
/// model after a strong one, without clearing, must leave exactly the weak
/// model's inliers marked: no stale `true` from the previous candidate.
#[test]
fn reused_mask_carries_no_stale_inliers() {
    let scene = ry5_scene_with_outliers();
    let k_inv = scene.k.inverse();
    let strong =
        crate::pose::lm_pose::fundamental_from_rt(&scene.r, &scene.t, &k_inv, &k_inv.transpose());
    let weak = crate::pose::lm_pose::fundamental_from_rt(
        &scene.r,
        &Vec3F64::new(0.0, 0.5, 0.0),
        &k_inv,
        &k_inv.transpose(),
    );
    let points = PointPairs::new(&scene.x1, &scene.x2);
    let thresh_sq = 1.0;
    let mut mask = vec![false; points.len()];
    let (strong_count, _) = points.sampson(&strong, thresh_sq, &mut mask);
    let (weak_count, _) = points.sampson(&weak, thresh_sq, &mut mask);
    let expect: Vec<bool> = scene
        .x1
        .iter()
        .zip(&scene.x2)
        .map(|(a, b)| crate::pose::sampson_distance(&weak, a, b) <= thresh_sq)
        .collect();
    assert!(strong_count > weak_count, "{strong_count} vs {weak_count}");
    assert_eq!(mask, expect);
    assert_eq!(weak_count, expect.iter().filter(|&&k| k).count());
    // The same reuse through the transfer scorer, with H = I.
    let h = Mat3F64::IDENTITY;
    let _ = points.transfer(&h, 4.0, &mut mask);
    let expect: Vec<bool> = scene
        .x1
        .iter()
        .zip(&scene.x2)
        .map(|(a, b)| (a.x - b.x).powi(2) + (a.y - b.y).powi(2) <= 4.0)
        .collect();
    assert_eq!(mask, expect);
}

#[test]
fn test_ransac_fundamental_basic() {
    let (x1, x2, _, _, _) = synthetic_two_view(50, 0.0, 0);

    let params = RansacParams {
        max_iterations: 200,
        threshold: 1.0,
        min_inliers: 10,
        random_seed: Some(0),
        refit: false,
        ..Default::default()
    };
    let res = ransac_fundamental(&x1, &x2, &params).unwrap();
    assert!(res.inlier_count >= params.min_inliers);
}

#[test]
fn test_ransac_fundamental_seven_matches_and_all_roots() -> Result<(), TwoViewError> {
    let (x1, x2, _, _, _) = synthetic_two_view(40, 0.0, 42);
    let params = RansacParams {
        max_iterations: 1,
        threshold: 1e-4,
        min_inliers: 7,
        random_seed: Some(0),
        refit: true,
        ..Default::default()
    };
    let minimal = ransac_fundamental(&x1[..7], &x2[..7], &params)?;
    assert_eq!(minimal.inlier_count, 7);
    assert!(matches!(
        ransac_fundamental_8point(&x1[..7], &x2[..7], &params),
        Err(TwoViewError::InvalidInput { required: 8 })
    ));
    let full = ransac_fundamental(&x1, &x2, &params)?;
    assert_eq!(
        full.inlier_count,
        x1.len(),
        "all roots of the sample must be scored"
    );
    assert!(full.residual_sum.is_finite());
    Ok(())
}

/// Verify that enabling the LO-refit step either matches or improves the
/// plain-RANSAC result (more inliers *or* a lower Sampson score on ties).
///
/// Synthetic scene: pinhole camera, 100 noisy correspondences + 20
/// outliers with fixed seed so the test is fully deterministic.
#[test]
fn test_ransac_fundamental_refit_improves_accuracy() {
    use crate::pose::fundamental::sampson_distance;

    let Ry5Scene { x1, x2, .. } = ry5_scene_with_outliers();

    let base_params = RansacParams {
        max_iterations: 500,
        threshold: 2.0,
        min_inliers: 15,
        random_seed: Some(42),
        refit: false,
        ..Default::default()
    };
    let refit_params = RansacParams {
        refit: true,
        ..base_params
    };

    let res_base = ransac_fundamental(&x1, &x2, &base_params).unwrap();
    let res_refit = ransac_fundamental(&x1, &x2, &refit_params).unwrap();

    // Compute per-inlier Sampson score for each result to compare quality.
    let sampson_score = |res: &RansacResult<Mat3F64>| -> f64 {
        x1.iter()
            .zip(x2.iter())
            .zip(res.inliers.iter())
            .filter(|&(_, &inl)| inl)
            .map(|((p1, p2), _)| sampson_distance(&res.model, p1, p2))
            .sum::<f64>()
    };

    let score_base = sampson_score(&res_base);
    let score_refit = sampson_score(&res_refit);

    // Refit must not regress: at least as many inliers, and if equal then
    // a lower or equal Sampson score.
    assert!(
        res_refit.inlier_count > res_base.inlier_count
            || (res_refit.inlier_count == res_base.inlier_count && score_refit <= score_base),
        "refit regressed: base inliers={} score={:.4}, refit inliers={} score={:.4}",
        res_base.inlier_count,
        score_base,
        res_refit.inlier_count,
        score_refit,
    );
}

/// Basic happy-path: known (R, t), pinhole intrinsics, 100 inliers + 20
/// outliers in pixel space. RANSAC with 5pt must (a) flag ≥ 95% of the
/// inliers, and (b) recover an E close to the ground-truth E (up to sign
/// and overall scale, since both are unobservable from epipolar
/// constraints alone).
#[test]
fn test_ransac_essential_5pt_recovers_known_e() {
    let Ry5Scene { x1, x2, r, t, k } = ry5_scene_with_outliers();
    let tx = Mat3F64::from_cols(
        Vec3F64::new(0.0, t.z, -t.y),
        Vec3F64::new(-t.z, 0.0, t.x),
        Vec3F64::new(t.y, -t.x, 0.0),
    );
    let e_true = tx * r;

    let params = RansacParams {
        max_iterations: 500,
        threshold: 2.0,
        min_inliers: 30,
        random_seed: Some(42),
        refit: false,
        ..Default::default()
    };
    let res = ransac_essential_5pt(&x1, &x2, &k, &k, &params).unwrap();
    // First 100 are inliers; we expect to flag the vast majority.
    let inl_in_first_100 = res.inliers[..100].iter().filter(|&&b| b).count();
    assert!(
        inl_in_first_100 >= 90,
        "expected ≥90/100 true inliers flagged, got {inl_in_first_100}"
    );

    // Compare recovered E to ground truth up to sign/scale (Frobenius dist
    // on unit-normalized matrices).
    let flat_true = e_true.to_cols_array();
    let norm_true: f64 = flat_true.iter().map(|v| v * v).sum::<f64>().sqrt();
    let e_true_unit: [f64; 9] = core::array::from_fn(|k| flat_true[k] / norm_true);
    let flat_est = res.model.to_cols_array();
    let norm_est: f64 = flat_est.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut err_pos = 0.0f64;
    let mut err_neg = 0.0f64;
    for k in 0..9 {
        let u = flat_est[k] / norm_est;
        err_pos += (u - e_true_unit[k]).powi(2);
        err_neg += (u + e_true_unit[k]).powi(2);
    }
    let dist = err_pos.min(err_neg).sqrt();
    // 0.5 px noise + 17% outliers — relax vs the synthetic-clean test.
    assert!(
        dist < 0.05,
        "recovered E far from ground truth: Frobenius dist (unit, ±sign) = {dist:.4e}"
    );
}

#[test]
fn test_ransac_essential_5pt_invalid_input() {
    let x1 = vec![Vec2F64::new(0.0, 0.0); 4];
    let x2 = vec![Vec2F64::new(0.0, 0.0); 4];
    let k = Mat3F64::IDENTITY;
    let params = RansacParams::default();
    let err = ransac_essential_5pt(&x1, &x2, &k, &k, &params).unwrap_err();
    match err {
        TwoViewError::InvalidInput { required } => assert_eq!(required, 5),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn test_ransac_fundamental_invalid_input() {
    let x1 = vec![Vec2F64::new(0.0, 0.0); 6];
    let x2 = vec![Vec2F64::new(0.0, 0.0); 6];
    let params = RansacParams::default();
    let err = ransac_fundamental(&x1, &x2, &params).unwrap_err();
    match err {
        TwoViewError::InvalidInput { required } => assert_eq!(required, 7),
        other => panic!("unexpected error: {other:?}"),
    }

    let x2 = vec![Vec2F64::new(0.0, 0.0); 8];
    let err = ransac_fundamental(&x1, &x2, &params).unwrap_err();
    match err {
        TwoViewError::InvalidInput { required } => assert_eq!(required, 7),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn test_ransac_confidence_validation_and_defaults() {
    let (x1, x2, _, _, _) = synthetic_two_view(20, 0.0, 0);
    // Epipolar presets stop later than the textbook 0.9999 (#1463); the
    // homography presets keep their own budget and confidence.
    let d = RansacParams::default();
    assert_eq!((d.confidence, d.max_iterations), (0.999999, 1000));
    assert_eq!(d.threshold, 0.5);
    let es = RansacParams::DEFAULT_ESSENTIAL;
    assert_eq!(
        (es.confidence, es.max_iterations, es.threshold),
        (0.999999, 1000, 0.75)
    );
    assert_eq!(RansacParams::DEFAULT_NORMALIZED.threshold, 7.5e-4);
    let h = RansacParams::DEFAULT_HOMOGRAPHY;
    assert_eq!(
        (h.confidence, h.max_iterations, h.threshold),
        (0.9999, 2000, 16.0)
    );
    let e = TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC;
    assert_eq!((e.confidence, e.max_iterations), (0.99, 2000));

    for confidence in [0.0, 1.0, f64::NAN, f64::INFINITY] {
        let params = RansacParams {
            confidence,
            ..Default::default()
        };
        assert!(matches!(
            ransac_fundamental(&x1, &x2, &params),
            Err(TwoViewError::InvalidConfidence { .. })
        ));
    }
    for threshold in [-1.0, f64::NAN, f64::INFINITY] {
        let params = RansacParams {
            threshold,
            ..Default::default()
        };
        assert!(matches!(
            ransac_fundamental(&x1, &x2, &params),
            Err(TwoViewError::InvalidThreshold { .. })
        ));
    }
}

#[test]
fn test_ransac_essential_5pt_normalized_recovers_known_e() {
    let Ry5Scene { x1, x2, r, t, k } = ry5_scene_with_outliers();
    let k_inv = k.inverse();
    let norm = |pts: &[Vec2F64]| -> Vec<Vec2F64> {
        pts.iter()
            .map(|p| {
                let h = k_inv * Vec3F64::new(p.x, p.y, 1.0);
                Vec2F64::new(h.x / h.z, h.y / h.z)
            })
            .collect()
    };
    let x1n = norm(&x1);
    let x2n = norm(&x2);
    let tx = Mat3F64::from_cols(
        Vec3F64::new(0.0, t.z, -t.y),
        Vec3F64::new(-t.z, 0.0, t.x),
        Vec3F64::new(t.y, -t.x, 0.0),
    );
    let e_true = tx * r;

    let params = RansacParams {
        max_iterations: 500,
        threshold: 2.0 / 500.0,
        min_inliers: 30,
        random_seed: Some(42),
        ..RansacParams::DEFAULT_NORMALIZED
    };
    let res = ransac_essential_5pt_normalized(&x1n, &x2n, &params).unwrap();
    let inl_in_first_100 = res.inliers[..100].iter().filter(|&&b| b).count();
    assert!(
        inl_in_first_100 >= 90,
        "expected >=90/100 true inliers, got {inl_in_first_100}"
    );
    let flat_true = e_true.to_cols_array();
    let norm_true: f64 = flat_true.iter().map(|v| v * v).sum::<f64>().sqrt();
    let flat_est = res.model.to_cols_array();
    let norm_est: f64 = flat_est.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cos: f64 = flat_true
        .iter()
        .zip(&flat_est)
        .map(|(a, b)| (a / norm_true) * (b / norm_est))
        .sum::<f64>()
        .abs();
    assert!(cos > 0.99, "essential matrix cosine similarity {cos}");
}

/// A rectified stereo pair: every match keeps its row exactly, so
/// `E = [t]×` with `t` along x. Every sample is a pure sideways motion.
#[test]
fn test_ransac_essential_5pt_normalized_rectified_pair() {
    let (left, right): (Vec<_>, Vec<_>) = (0..100)
        .map(|i| {
            let (x, y) = ((i % 10) as f64 * 0.12 - 0.54, (i / 10) as f64 * 0.09 - 0.4);
            let depth = 2.0 + (i * 37 % 60) as f64 * 0.1;
            (Vec2F64::new(x, y), Vec2F64::new(x - 0.3 / depth, y))
        })
        .unzip();
    let params = RansacParams {
        threshold: 0.002,
        random_seed: Some(42),
        ..RansacParams::DEFAULT_NORMALIZED
    };
    let res = ransac_essential_5pt_normalized(&left, &right, &params).unwrap();
    assert!(res.inliers.iter().all(|&inlier| inlier));

    // Column-major [x]×, scaled to a unit norm; the sign of E is free.
    let e = res.model.to_cols_array();
    let scale = e.iter().map(|v| v * v).sum::<f64>().sqrt().copysign(e[5]);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    for (got, want) in e.iter().zip([0.0, 0.0, 0.0, 0.0, 0.0, h, 0.0, -h, 0.0]) {
        assert!((got / scale - want).abs() < 1e-6, "{e:?}");
    }
}

#[test]
fn test_ransac_confidence_monotonically_increases_adaptive_cap() {
    let low = crate::ransac::engine::adaptive_max_iters(25, 100, 7, 0.99, 1_000_000, 1.0);
    let high = crate::ransac::engine::adaptive_max_iters(25, 100, 7, 0.999_999, 1_000_000, 1.0);
    assert!(high > low, "high-confidence cap {high} must exceed {low}");
}

#[test]
fn test_sample_degenerate_collinear_rejected() {
    // Four points on a line — every 3-subset is collinear → reject.
    let collinear = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    assert!(sample_is_degenerate(&collinear));

    // Three collinear + one off-line — still has a collinear triple → reject.
    let mixed = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.5, 5.0]];
    assert!(sample_is_degenerate(&mixed));
}

#[test]
fn test_sample_non_degenerate_accepted() {
    // A proper quadrilateral — no collinear triples → accept.
    let quad = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    assert!(!sample_is_degenerate(&quad));

    // Points from the `_make_known_homography_pair` region in the Python tests.
    let normal = [
        [120.0, 180.0],
        [340.0, 150.0],
        [280.0, 420.0],
        [410.0, 370.0],
    ];
    assert!(!sample_is_degenerate(&normal));
}

#[test]
fn test_score_inliers_h_matches_scalar() {
    use crate::pose::fundamental::sampson_distance;
    let h = Mat3F64::from_cols(
        Vec3F64::new(1.25, 0.03, 0.0012),
        Vec3F64::new(-0.08, 0.95, -0.0008),
        Vec3F64::new(2.4, -1.7, 1.0),
    );
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for i in 0..47 {
        let xi = (i as f64 * 0.73 - 12.5).sin() * 100.0;
        let yi = (i as f64 * 1.11 + 3.0).cos() * 80.0;
        let p = Vec3F64::new(xi, yi, 1.0);
        let hp = h * p;
        let jitter = (i as f64 * 0.2).sin() * 0.01;
        x1.push(Vec2F64::new(xi, yi));
        x2.push(Vec2F64::new(hp.x / hp.z + jitter, hp.y / hp.z - jitter));
    }
    let thresh_sq = 0.04f64;

    let mut inl_ref = vec![false; x1.len()];
    let mut count_ref = 0usize;
    let mut score_ref = 0.0f64;
    for i in 0..x1.len() {
        let d = transfer::transfer(&coeffs(&h), x1[i], x2[i]);
        if d <= thresh_sq {
            inl_ref[i] = true;
            count_ref += 1;
            score_ref += d;
        }
    }

    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);
    let mut inl = vec![false; x1.len()];
    let (count, score) = score_inliers_h(&h, &x1_x, &x1_y, &x2_x, &x2_y, thresh_sq, &mut inl);

    assert_eq!(count, count_ref);
    assert_eq!(inl, inl_ref);
    assert!((score - score_ref).abs() < 1e-10);

    // keep sampson_distance import live for symmetry across test changes
    let _ = sampson_distance;
}

#[test]
fn test_score_inliers_f_matches_scalar() {
    use crate::pose::fundamental::sampson_distance;
    let f_mat = Mat3F64::from_cols(
        Vec3F64::new(0.0, -0.0012, 0.011),
        Vec3F64::new(0.0014, 0.0, -0.021),
        Vec3F64::new(-0.012, 0.018, 1.0),
    );
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for i in 0..53 {
        let xi = i as f64 * 1.33 - 20.0;
        let yi = (i as f64 * 0.7).sin() * 50.0 - 10.0;
        let x = Vec3F64::new(xi, yi, 1.0);
        let l = f_mat * x;
        let xp = if l.x.abs() > 1e-10 { -l.z / l.x } else { 0.0 };
        x1.push(Vec2F64::new(xi, yi));
        x2.push(Vec2F64::new(xp, (i as f64 * 0.05).cos() * 0.5));
    }
    let thresh_sq = 0.25f64;

    let mut inl_ref = vec![false; x1.len()];
    let mut count_ref = 0usize;
    let mut score_ref = 0.0f64;
    for i in 0..x1.len() {
        let d = sampson_distance(&f_mat, &x1[i], &x2[i]);
        if d <= thresh_sq {
            inl_ref[i] = true;
            count_ref += 1;
            score_ref += d;
        }
    }

    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);
    let mut inl = vec![false; x1.len()];
    let (count, score) = score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, thresh_sq, &mut inl);

    assert_eq!(count, count_ref);
    assert_eq!(inl, inl_ref);
    assert!((score - score_ref).abs() < 1e-9);
}

/// The safe scorers index every SoA slice and the mask by `x1_x.len()` in
/// their SIMD kernels; mismatched input must score only the common prefix
/// instead of reading or writing past the shortest slice.
#[test]
fn test_scorers_clamp_mismatched_slices_to_common_prefix() {
    let x1: Vec<_> = (0..37)
        .map(|i| Vec2F64::new(i as f64 * 0.5 - 9.0, (i as f64 * 0.3).sin() * 4.0))
        .collect();
    let x2: Vec<_> = x1
        .iter()
        .enumerate()
        .map(|(i, p)| *p + Vec2F64::new((i as f64).sin() * 0.1, (i as f64).cos() * 0.1))
        .collect();
    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);
    // Not a multiple of either SIMD width, so the scalar tail runs too.
    let n = 13;
    let h = Mat3F64::IDENTITY;
    // Pure x-translation: F = [e]ₓ with e = (1, 0, 0).
    let f_mat = Mat3F64::from_cols(
        Vec3F64::new(0.0, 0.0, 0.0),
        Vec3F64::new(0.0, 0.0, 1.0),
        Vec3F64::new(0.0, -1.0, 0.0),
    );
    let thresh_sq = 1.0;

    let mut h_mask = vec![false; n];
    let h_ref = score_inliers_h(
        &h,
        &x1_x[..n],
        &x1_y[..n],
        &x2_x[..n],
        &x2_y[..n],
        thresh_sq,
        &mut h_mask,
    );
    let mut f_mask = vec![false; n];
    let f_ref = score_inliers_f(
        &f_mat,
        &x1_x[..n],
        &x1_y[..n],
        &x2_x[..n],
        &x2_y[..n],
        thresh_sq,
        &mut f_mask,
    );
    assert!(h_ref.0 > 0 && h_ref.1 > 0.0 && f_ref.0 > 0 && f_ref.1 > 0.0);

    // One short coordinate slice.
    let mut mask = vec![false; x1.len()];
    let h_short = score_inliers_h(&h, &x1_x, &x1_y[..n], &x2_x, &x2_y, thresh_sq, &mut mask);
    assert_eq!(h_short, h_ref);
    assert_eq!(&mask[..n], &h_mask[..]);
    assert!(mask[n..].iter().all(|&m| !m));

    let mut mask = vec![false; x1.len()];
    let f_short = score_inliers_f(
        &f_mat,
        &x1_x,
        &x1_y,
        &x2_x[..n],
        &x2_y,
        thresh_sq,
        &mut mask,
    );
    assert_eq!(f_short, f_ref);
    assert_eq!(&mask[..n], &f_mask[..]);
    assert!(mask[n..].iter().all(|&m| !m));

    // A short mask.
    let mut mask = vec![false; n];
    let h_short = score_inliers_h(&h, &x1_x, &x1_y, &x2_x, &x2_y, thresh_sq, &mut mask);
    assert_eq!((h_short, mask), (h_ref, h_mask));
    let mut mask = vec![false; n];
    let f_short = score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, thresh_sq, &mut mask);
    assert_eq!((f_short, mask), (f_ref, f_mask));

    // The count-only bound reads no mask, but still stops at the shortest slice.
    assert_eq!(
        score_inliers_f_upper_bound(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y[..n], thresh_sq, 0),
        score_inliers_f_upper_bound(
            &f_mat,
            &x1_x[..n],
            &x1_y[..n],
            &x2_x[..n],
            &x2_y[..n],
            thresh_sq,
            0
        )
    );
}

#[test]
fn test_bounded_f_scorer_matches_full_winner_and_zero_denominator() {
    let f_mat = Mat3F64::ZERO;
    let x1: Vec<_> = (0..131)
        .map(|i| Vec2F64::new(i as f64 * 0.25, -(i as f64)))
        .collect();
    let x2: Vec<_> = (0..131)
        .map(|i| Vec2F64::new(-(i as f64), i as f64 * 0.5))
        .collect();
    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);

    let mut full_mask = vec![false; x1.len()];
    let full = score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 0.0, &mut full_mask);
    assert_eq!(full.0, x1.len());
    assert_eq!(full.1, 0.0);
    // Zero denominators fall back to err² in the exact scorer; the
    // bound must count every one of them.
    assert_eq!(
        score_inliers_f_upper_bound(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 0.0, 0),
        Some(x1.len())
    );

    // A non-zero score catches accidental reassociation at chunk borders.
    let finite_f = Mat3F64::from_cols(
        Vec3F64::new(0.0, -0.001, 0.02),
        Vec3F64::new(0.0015, 0.0, -0.01),
        Vec3F64::new(-0.03, 0.04, 1.0),
    );
    let mut finite_full_mask = vec![false; x1.len()];
    let finite_full = score_inliers_f(
        &finite_f,
        &x1_x,
        &x1_y,
        &x2_x,
        &x2_y,
        1e20,
        &mut finite_full_mask,
    );
    let finite_bound =
        score_inliers_f_upper_bound(&finite_f, &x1_x, &x1_y, &x2_x, &x2_y, 1e20, 0).unwrap();
    assert!(finite_bound >= finite_full.0);

    let mut masked_mask = vec![false; x1.len()];
    let masked = score_inliers_f_bounded_masked(
        &finite_f,
        &x1_x,
        &x1_y,
        &x2_x,
        &x2_y,
        1e20,
        &mut masked_mask,
        0,
        f64::INFINITY,
    )
    .unwrap();
    assert_eq!(masked.0, finite_full.0);
    assert_eq!(masked.1.to_bits(), finite_full.1.to_bits());
    assert_eq!(masked_mask, finite_full_mask);
}

#[test]
fn test_bounded_f_scorer_rejects_count_and_score_ties() {
    let f_mat = Mat3F64::ZERO;
    let x1: Vec<_> = (0..128).map(|i| Vec2F64::new(i as f64, 1.0)).collect();
    let x2: Vec<_> = (0..128).map(|i| Vec2F64::new(2.0, i as f64)).collect();
    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);

    let mut full_mask = vec![false; x1.len()];
    let full = score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 0.0, &mut full_mask);
    assert_eq!(full, (128, 0.0));

    // A count tie can still win on score, so the support bound keeps it...
    assert_eq!(
        score_inliers_f_upper_bound(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 0.0, full.0 - 1),
        Some(full.0)
    );
    // ...and the exact scorer rejects it once the score cannot improve.
    let mut mask = vec![false; x1.len()];
    assert!(score_inliers_f_bounded_masked(
        &f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 0.0, &mut mask, full.0, full.1,
    )
    .is_none());
}

#[test]
fn test_bounded_f_scorer_rejects_when_count_cannot_catch_up() {
    let f_mat = Mat3F64::from_cols(
        Vec3F64::new(0.0, -0.001, 0.02),
        Vec3F64::new(0.0015, 0.0, -0.01),
        Vec3F64::new(-0.03, 0.04, 1.0),
    );
    let x1: Vec<_> = (0..130).map(|i| Vec2F64::new(i as f64, 1.0)).collect();
    let x2: Vec<_> = (0..130).map(|i| Vec2F64::new(2.0, i as f64)).collect();
    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);

    let mut full_mask = vec![false; x1.len()];
    let full = score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 1e-30, &mut full_mask);
    assert_eq!(full, (0, 0.0));

    assert!(score_inliers_f_upper_bound(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, 1e-30, 100).is_none());
}

/// The support bound must never undercount the exact scorer, including at
/// thresholds equal to a residual, across SIMD tails and with degenerate
/// or non-finite correspondences; pruning must imply a losing count.
#[test]
fn test_f_upper_bound_never_undercounts_exact_scorer() {
    let mut state = 0x5eed_1234_u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    };
    for trial in 0..60 {
        let n = 1 + trial * 7 % 97;
        let f_mat = Mat3F64::from_cols(
            Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
            Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
            Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
        ) * 1e-3;
        let mut x1: Vec<_> = (0..n)
            .map(|_| Vec2F64::new(640.0 * uniform(), 480.0 * uniform()))
            .collect();
        let x2: Vec<_> = (0..n)
            .map(|_| Vec2F64::new(640.0 * uniform(), 480.0 * uniform()))
            .collect();
        if trial % 5 == 0 {
            x1[n / 2] = Vec2F64::new(f64::NAN, 1.0);
        }
        let (x1_x, x1_y) = split_xy(&x1);
        let (x2_x, x2_y) = split_xy(&x2);
        let mut residuals = vec![0.0; n];
        for (i, residual) in residuals.iter_mut().enumerate() {
            let mut one = [false];
            *residual = score_inliers_f(
                &f_mat,
                &x1_x[i..=i],
                &x1_y[i..=i],
                &x2_x[i..=i],
                &x2_y[i..=i],
                f64::INFINITY,
                &mut one,
            )
            .1;
        }
        let mut thresholds: Vec<f64> = residuals
            .iter()
            .copied()
            .filter(|r| r.is_finite())
            .collect();
        thresholds.extend([0.0, 1e-6, 1.0, 1e6]);
        for threshold in thresholds {
            let mut mask = vec![false; n];
            let (exact, _) =
                score_inliers_f(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, threshold, &mut mask);
            let bound = |prune_at| {
                score_inliers_f_upper_bound(&f_mat, &x1_x, &x1_y, &x2_x, &x2_y, threshold, prune_at)
            };
            assert!(bound(0).unwrap_or(0) >= exact, "n={n} t={threshold}");
            for prune_at in [exact.saturating_sub(1), exact, exact + 1] {
                if bound(prune_at).is_none() {
                    assert!(exact <= prune_at, "pruned a winner: n={n} t={threshold}");
                }
            }
        }
    }
}

#[test]
fn test_ransac_homography_adaptive_stops_early_on_clean_data() {
    // All-inlier data should stop in O(10) iterations, not 2000. We can't
    // observe the iteration count directly, but we can verify it runs
    // quickly and converges; the adaptive bound at w=1 triggers the
    // `best_count == n` early-exit immediately.
    let h_true = Mat3F64::from_cols(
        Vec3F64::new(1.2, 0.0, 0.001),
        Vec3F64::new(0.1, 0.9, 0.002),
        Vec3F64::new(5.0, -3.0, 1.0),
    );
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for i in 0..30 {
        let xi = (i % 6) as f64 * 5.0;
        let yi = (i / 6) as f64 * 7.0;
        let p = Vec3F64::new(xi, yi, 1.0);
        let hp = h_true * p;
        x1.push(Vec2F64::new(xi, yi));
        x2.push(Vec2F64::new(hp.x / hp.z, hp.y / hp.z));
    }
    let params = RansacParams {
        max_iterations: 2000,
        threshold: 0.1,
        min_inliers: 25,
        random_seed: Some(42),
        refit: false,
        ..Default::default()
    };
    let res = ransac_homography(&x1, &x2, &params).unwrap();
    assert_eq!(res.inlier_count, x1.len(), "should find all inliers");
    assert_eq!(
        res.termination_reason,
        crate::ransac::TerminationReason::FullSupport
    );
    // Clean data must hit full support in a handful of draws rather than
    // burning through the 2000-draw budget.
    assert!(
        res.num_iterations < 50,
        "adaptive termination should stop early on clean data, ran {} draws",
        res.num_iterations
    );
}

#[test]
fn test_ransac_homography_basic() {
    let h_true = Mat3F64::from_cols(
        Vec3F64::new(1.2, 0.0, 0.001),
        Vec3F64::new(0.1, 0.9, 0.002),
        Vec3F64::new(5.0, -3.0, 1.0),
    );

    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for i in 0..25 {
        let xi = (i % 5) as f64 * 2.0 - 4.0;
        let yi = (i / 5) as f64 * 1.5 - 3.0;
        let p = Vec3F64::new(xi, yi, 1.0);
        let hp = h_true * p;
        let u = hp.x / hp.z;
        let v = hp.y / hp.z;
        x1.push(Vec2F64::new(xi, yi));
        x2.push(Vec2F64::new(u, v));
    }

    let params = RansacParams {
        max_iterations: 100,
        threshold: 1e-6,
        min_inliers: 12,
        random_seed: Some(0),
        refit: false,
        ..Default::default()
    };
    let res = ransac_homography(&x1, &x2, &params).unwrap();
    assert!(res.inlier_count >= params.min_inliers);
}

#[test]
fn test_ransac_homography_invalid_input() {
    let x1 = vec![Vec2F64::new(0.0, 0.0); 3];
    let x2 = vec![Vec2F64::new(0.0, 0.0); 3];
    let params = RansacParams::default();
    let err = ransac_homography(&x1, &x2, &params).unwrap_err();
    match err {
        TwoViewError::InvalidInput { required } => assert_eq!(required, 4),
        other => panic!("unexpected error: {other:?}"),
    }

    let x2 = vec![Vec2F64::new(0.0, 0.0); 4];
    let err = ransac_homography(&x1, &x2, &params).unwrap_err();
    match err {
        TwoViewError::InvalidInput { required } => assert_eq!(required, 4),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn test_default_triangulation_config_values() {
    // Defaults the builder will pick up unless overridden via
    // `TwoViewEstimatorBuilder::triangulation`.
    let tri = TriangulationConfig::default();
    assert_eq!(tri.min_parallax_deg, 1.0);
    assert_eq!(tri.max_midpoint_gap, 1.0);
    assert_eq!(tri.max_reprojection_error, 2.0);
    assert_eq!(tri.min_cheirality_count, 1);
    assert_eq!(tri.cheirality_ambiguity_max, 0.7);
}

/// The ORB matches of the EuRoC MH_01_easy pair, as `[x1, y1, x2, y2]` pixels.
///
/// Frozen from [`mh01_orb_matches`] (kornia-imgproc's ORB on `tests/data/mh01_frame{1,2}.png`)
/// on aarch64: detecting cost seconds in a debug build and tested nothing of the pose. The live
/// matches still run through the same checks in `test_two_view_euroc_mh01_orb`, release only;
/// they are not compared with these, since ORB's `f32` SIMD paths may differ across targets.
const MH01_ORB_MATCHES: [[f32; 4]; 38] = [
    [92.0, 402.0, 31.0, 458.0],
    [410.0, 373.0, 403.2, 396.00003],
    [540.0, 299.0, 545.0, 294.0],
    [616.0, 237.0, 624.0, 224.40001],
    [618.0, 126.0, 618.0, 106.0],
    [498.0, 425.0, 505.2, 440.40002],
    [384.0, 203.0, 357.6, 207.6],
    [698.0, 94.0, 701.0, 70.0],
    [244.8, 104.4, 180.0, 99.36],
    [357.6, 164.40001, 330.04803, 162.43202],
    [540.0, 298.80002, 544.80005, 294.0],
    [520.80005, 177.6, 518.4, 163.20001],
    [568.80005, 205.20001, 571.2, 192.0],
    [399.6, 81.600006, 384.0, 66.0],
    [188.64001, 264.96002, 120.960014, 298.94403],
    [457.92, 407.52002, 457.92004, 426.81604],
    [273.6, 210.24, 226.36803, 224.64001],
    [470.88, 253.44, 468.28806, 255.74402],
    [540.0, 298.08002, 544.32, 293.76],
    [548.64, 220.32, 551.52, 210.24],
    [616.32, 126.72, 617.76, 106.560005],
    [561.60004, 198.72, 563.32806, 184.89601],
    [540.0, 397.44, 549.504, 409.53604],
    [456.19205, 407.80804, 458.26563, 425.088],
    [549.504, 221.18402, 551.23206, 210.81602],
    [437.5296, 149.29921, 424.00974, 137.35527],
    [549.504, 219.8016, 551.57764, 209.43361],
    [642.81604, 157.5936, 644.8896, 138.9312],
    [456.19202, 406.4256, 457.8509, 427.99106],
    [475.26913, 149.29921, 468.7995, 137.35527],
    [674.3348, 126.90433, 677.81836, 107.49543],
    [634.5216, 174.1824, 637.00995, 156.76416],
    [232.90675, 101.52346, 164.82634, 96.74589],
    [594.2108, 86.59354, 591.22485, 65.69165],
    [671.84644, 128.39731, 677.81836, 107.49543],
    [465.8135, 394.1499, 465.81354, 408.48264],
    [652.139, 121.828156, 652.139, 100.32907],
    [472.97992, 146.91043, 465.81354, 136.16089],
];

/// The fixture printed and checked by `kornia-py/scripts/derive_mh01_gt.py`.
/// The first three rows hold the rotation in the estimator's `X_cam2 = R · X_cam1 + t`
/// convention. The last row holds the camera 2 centre direction in camera 1.
fn mh01_gt_pose() -> (Mat3F64, Vec3F64) {
    let values = include_str!("../../../tests/data/mh01_gt_pose.txt")
        .split_ascii_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f64>, _>>()
        .expect("MH01 pose fixture must contain numbers");
    let [r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz] =
        <[f64; 12]>::try_from(values).expect("MH01 pose fixture must contain 12 values");
    (
        Mat3F64::from_cols_array(&[r00, r10, r20, r01, r11, r21, r02, r12, r22]),
        Vec3F64::new(tx, ty, tz).normalize(),
    )
}

/// Checks the two-view pose of the EuRoC MH_01_easy pair estimated from `pts1` ↔ `pts2` against
/// ground truth.
///
/// Frame pair: 1403636633263555584 → 1403636634263555584 (20 frames apart).
/// Post-processed EuRoC ground-truth estimate (from `state_groundtruth_estimate0`; see
/// `kornia-py/scripts/derive_mh01_gt.py` — Δ=0 ns match at both frames), as camera 2 in camera 1:
///   - Rotation: 2.7021° about [-0.419, 0.014, 0.908]; [`mh01_gt_pose`] loads its transpose,
///     the estimator's convention
///   - Translation: 658.5mm, direction [0.2422, -0.2330, 0.9418]
///
/// The inverse pose fails both checks: its rotation is 5.40° from the GT, and its camera centre
/// points the other way.
fn assert_mh01_pose(pts1: &[Vec2F64], pts2: &[Vec2F64]) {
    // EuRoC MH_01_easy cam0 intrinsics.
    let k = Mat3F64::from_cols(
        Vec3F64::new(458.654, 0.0, 0.0),
        Vec3F64::new(0.0, 457.296, 0.0),
        Vec3F64::new(367.215, 248.375, 1.0),
    );

    let est = TwoViewEstimator::builder()
        .epipolar_solver(Fundamental8ptSolver {
            ransac: RansacParams {
                max_iterations: 2000,
                threshold: 1.0,
                min_inliers: 15,
                random_seed: Some(42),
                refit: true,
                ..Default::default()
            },
        })
        .homography_ransac(RansacParams {
            max_iterations: 2000,
            threshold: 1.0,
            min_inliers: 8,
            random_seed: Some(42),
            refit: false,
            ..TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
        })
        .triangulation(TriangulationConfig {
            min_parallax_deg: 0.5,
            ..TriangulationConfig::default()
        })
        .build();

    let result = est
        .estimate(pts1, pts2, &k, &k)
        .unwrap_or_else(|e| panic!("MH01 estimate on {} matches failed: {e:?}", pts1.len()));

    // Should select fundamental model (general motion, not planar).
    assert!(
        matches!(result.model, TwoViewModel::Fundamental(_)),
        "expected fundamental model"
    );

    // Geodesic rotation error against the GT rotation, axis included. The estimate is 0.17° off
    // (frozen and live ORB matches alike); the inverse pose is 5.40° off, and a 2.70° rotation
    // about an axis more than about 10.6° from the GT one is over the bound.
    let (gt_rotation, gt_centre_dir) = mh01_gt_pose();
    let rot_err = rot_err_deg(&result.rotation, &gt_rotation);
    assert!(
        rot_err < 0.5,
        "rotation error too large: {rot_err:.2}° from the GT rotation"
    );

    // Check the direction to camera 2's centre in camera 1, `-Rᵀ t` in the estimate's
    // `X_cam2 = R · X_cam1 + t` convention: GT is [0.242, -0.233, 0.942]. Signed, so the inverse
    // pose, whose centre points the other way, fails it. Pre-LM the error was ~8°; post-LM
    // Sampson refinement pulls it under 5° on this pair.
    let centre = -(result.rotation.transpose() * result.translation).normalize();
    let t_err_deg = centre
        .dot(gt_centre_dir)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    assert!(
        t_err_deg < 5.0,
        "camera-centre direction error too large: {t_err_deg:.2}°"
    );

    // Should have triangulated some points.
    assert!(
        !result.points3d.is_empty(),
        "expected triangulated 3D points"
    );
}

/// End-to-end two-view pose estimation on real EuRoC MH_01_easy matches: [`MH01_ORB_MATCHES`].
#[test]
fn test_two_view_euroc_mh01() {
    let pts1: Vec<Vec2F64> = MH01_ORB_MATCHES
        .iter()
        .map(|m| Vec2F64::new(m[0] as f64, m[1] as f64))
        .collect();
    let pts2: Vec<Vec2F64> = MH01_ORB_MATCHES
        .iter()
        .map(|m| Vec2F64::new(m[2] as f64, m[3] as f64))
        .collect();
    assert_mh01_pose(&pts1, &pts2);
}

/// The same check on matches ORB computes now, from the two frames.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "about 4 s of ORB in a debug build; runs in the release test job"
)]
fn test_two_view_euroc_mh01_orb() {
    let (pts1, pts2) = mh01_orb_matches();
    assert_mh01_pose(&pts1, &pts2);
}

/// ORB detection and matching on `tests/data/mh01_frame{1,2}.png`, as pixel pairs (x = col,
/// y = row): `OrbDetector::default()` on the frames scaled to 0..1, border-masked descriptors, and
/// `match_orb_descriptors` with `nn_ratio: 0.6, th_low: 50, check_orientation: true,
/// histo_length: 30`.
fn mh01_orb_matches() -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    use kornia_imgproc::features::{match_orb_descriptors, OrbDetector, OrbMatchConfig};

    // Load images.
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data_dir = manifest
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/data");

    let img1_u8 = kornia_io::png::read_image_png_mono8(data_dir.join("mh01_frame1.png")).unwrap();
    let img2_u8 = kornia_io::png::read_image_png_mono8(data_dir.join("mh01_frame2.png")).unwrap();

    let img1 = u8_to_f32_image(&img1_u8);
    let img2 = u8_to_f32_image(&img2_u8);

    // ORB detect + extract.
    let orb = OrbDetector::default();
    let (kps1, scales1, ori1, _) = orb.detect(&img1).unwrap();
    let (desc1, mask1) = orb.extract(&img1, &kps1, &scales1, &ori1).unwrap();
    let (kps2, scales2, ori2, _) = orb.detect(&img2).unwrap();
    let (desc2, mask2) = orb.extract(&img2, &kps2, &scales2, &ori2).unwrap();

    // Filter by valid descriptors (border mask).
    let (valid_kps1, valid_ori1, valid_desc1) = filter_by_mask(&kps1, &ori1, &desc1, &mask1);
    let (valid_kps2, valid_ori2, valid_desc2) = filter_by_mask(&kps2, &ori2, &desc2, &mask2);

    // Match descriptors.
    let match_config = OrbMatchConfig {
        nn_ratio: 0.6,
        th_low: 50,
        check_orientation: true,
        histo_length: 30,
    };
    let matches = match_orb_descriptors(
        &valid_ori1,
        &valid_desc1,
        &valid_ori2,
        &valid_desc2,
        match_config,
    );
    assert!(
        matches.len() >= 15,
        "too few ORB matches: {} (need >= 15)",
        matches.len()
    );

    // Convert matched keypoints to Vec2F64 (x=col, y=row).
    let pts1: Vec<Vec2F64> = matches
        .iter()
        .map(|&(i, _)| {
            let (row, col) = valid_kps1[i];
            Vec2F64::new(col as f64, row as f64)
        })
        .collect();
    let pts2: Vec<Vec2F64> = matches
        .iter()
        .map(|&(_, j)| {
            let (row, col) = valid_kps2[j];
            Vec2F64::new(col as f64, row as f64)
        })
        .collect();
    (pts1, pts2)
}

/// Plugging in [`EssentialNister5ptSolver`] via the builder must:
/// the returned model variant is `Essential`, the recovered (R, t) hits
/// ground truth, and triangulation produces points. The 5pt path skips
/// the F→E SVD round-trip (since 5pt builds E on-manifold), so for the
/// same RANSAC budget it's expected to match or beat the F path on
/// small-motion synthetic scenes.
#[test]
fn test_two_view_estimate_with_5pt_essential() {
    let Ry5Scene {
        x1,
        x2,
        r: r_true,
        t: t_true,
        k,
    } = ry5_scene_with_outliers();

    let est = TwoViewEstimator::builder()
        .epipolar_solver(EssentialNister5ptSolver {
            ransac: RansacParams {
                max_iterations: 500,
                threshold: 2.0,
                min_inliers: 30,
                random_seed: Some(42),
                refit: false,
                ..Default::default()
            },
        })
        .homography_ransac(RansacParams {
            max_iterations: 500,
            threshold: 2.0,
            min_inliers: 8,
            random_seed: Some(42),
            refit: false,
            ..TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
        })
        // Force the epipolar branch even if H scores comparably.
        .homography_inlier_ratio(1.5)
        .triangulation(TriangulationConfig {
            min_parallax_deg: 0.1,
            ..TriangulationConfig::default()
        })
        .build();

    let result = est.estimate(&x1, &x2, &k, &k).unwrap();

    assert!(
        matches!(result.model, TwoViewModel::Essential(_)),
        "expected Essential model, got {:?}",
        result.model
    );

    // Rotation error.
    let r_est = result.rotation;
    let rt_r = r_est.transpose() * r_true;
    let trace = rt_r.col(0).x + rt_r.col(1).y + rt_r.col(2).z;
    let rot_err_deg = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(
        rot_err_deg < 0.5,
        "rotation error too large: {rot_err_deg:.4}°"
    );

    // Translation direction (recoverable up to sign).
    let t_dir = result.translation.normalize();
    let t_gt = t_true.normalize();
    let t_err_deg = t_dir.dot(t_gt).clamp(-1.0, 1.0).abs().acos().to_degrees();
    assert!(
        t_err_deg < 5.0,
        "translation direction error too large: {t_err_deg:.2}°"
    );

    assert!(
        !result.points3d.is_empty(),
        "expected triangulated 3D points"
    );
}

/// Guard should NOT fire on a well-conditioned general-motion scene.
/// The synthetic_two_view helper uses t=(0.5, 0.1, 0.2) at Z∈[3,6] — a
/// baseline/depth ratio around 0.1 that can be borderline. Here we
/// hand-build a wider-baseline scene (t magnitude ~1 m, depth ~5 m)
/// where one E candidate dominates cheirality decisively, so the
/// default 0.7 threshold must accept it.
#[test]
fn test_cheirality_ambiguity_guard_permissive_default() {
    let k = Mat3F64::from_cols(
        Vec3F64::new(500.0, 0.0, 0.0),
        Vec3F64::new(0.0, 500.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );
    let angle = 6.0_f64.to_radians();
    let (s, c) = angle.sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let t = Vec3F64::new(1.0, 0.0, 0.1);

    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for i in 0..50usize {
        let fi = i as f64;
        // Spread over a cube: x,y ∈ [-1.5, 1.5], z ∈ [4, 6].
        let xc = (fi * 0.37).sin() * 1.5;
        let yc = (fi * 0.53).cos() * 1.0;
        let zc = 4.0 + (fi * 0.11).sin().abs() * 2.0;
        let p1 = Vec3F64::new(xc, yc, zc);
        let p2 = r * p1 + t;
        x1.push(Vec2F64::new(
            500.0 * p1.x / p1.z + 320.0,
            500.0 * p1.y / p1.z + 240.0,
        ));
        x2.push(Vec2F64::new(
            500.0 * p2.x / p2.z + 320.0,
            500.0 * p2.y / p2.z + 240.0,
        ));
    }

    TwoViewEstimator::default()
        .estimate(&x1, &x2, &k, &k)
        .expect("default 0.7 ambiguity threshold must accept well-conditioned motion");
}

/// Forward motion towards a dominant plane is the textbook pose ambiguity:
/// two decompositions of its homography put nearly every plane point in front
/// of both cameras. 40 points on a tilted plane plus 6 off it: the off-plane
/// points let the 8-point F-RANSAC pass its rank check (a purely planar scene
/// fails there with `RansacFailure`, before the guard runs), and H still holds
/// 40/46 > 0.8 of F's inliers, so the homography wins the model selection. Its
/// two decompositions then pass 37 and 36 of the 40 plane points, and the 37 is
/// the wrong one (3.3° off the true rotation): without the guard this scene
/// returns that pose. The guard rejects it, and the estimator falls back to the
/// epipolar pose, which is the true one.
#[test]
fn test_cheirality_ambiguity_guard_fires_on_dominant_plane() {
    let k = Mat3F64::from_cols(
        Vec3F64::new(500.0, 0.0, 0.0),
        Vec3F64::new(0.0, 500.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );
    let angle = 3.0_f64.to_radians();
    let (s, c) = angle.sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let t = Vec3F64::new(0.0, 0.0, 1.0);

    let mut points = Vec::new();
    // Plane z = 5 + 0.3 x - 0.2 y over a 4 x 3 m patch.
    for i in 0..40 {
        let x = -2.0 + 4.0 * ((i * 7) % 40) as f64 / 40.0;
        let y = -1.5 + 3.0 * ((i * 13) % 40) as f64 / 40.0;
        points.push(Vec3F64::new(x, y, 5.0 + 0.3 * x - 0.2 * y));
    }
    // Off-plane points, 1-2 m in front of or behind the plane.
    for (x, y, dz) in [
        (-1.5, -1.0, -1.5),
        (1.2, -0.8, 1.8),
        (-0.7, 1.1, 1.2),
        (1.6, 1.0, -1.1),
        (0.2, -0.3, 2.0),
        (-1.9, 0.4, -1.7),
    ] {
        points.push(Vec3F64::new(x, y, 5.0 + 0.3 * x - 0.2 * y + dz));
    }
    let project = |p: Vec3F64| Vec2F64::new(500.0 * p.x / p.z + 320.0, 500.0 * p.y / p.z + 240.0);
    let x1: Vec<Vec2F64> = points.iter().map(|&p| project(p)).collect();
    let x2: Vec<Vec2F64> = points.iter().map(|&p| project(r * p + t)).collect();

    let seeded = RansacParams {
        random_seed: Some(0),
        ..RansacParams::default()
    };
    let est = TwoViewEstimator::builder()
        .epipolar_solver(Fundamental8ptSolver { ransac: seeded })
        .homography_ransac(seeded)
        .build();

    let result = est
        .estimate(&x1, &x2, &k, &k)
        .expect("the epipolar pose after the ambiguous homography");
    assert!(
        matches!(result.model, TwoViewModel::Fundamental(_)),
        "the ambiguous homography pose must not be returned"
    );
    let rot_err = rot_err_deg(&result.rotation, &r);
    // Signed: the opposite translation is a different pose.
    let t_err = result
        .translation
        .normalize()
        .dot(t.normalize())
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    assert!(rot_err < 0.5, "rotation error {rot_err} deg");
    assert!(t_err < 2.0, "translation direction error {t_err} deg");
}

// -------- LM refinement tests --------

/// Construct a synthetic two-view setup: N 3D points in front of both
/// cameras, projected (with optional Gaussian-ish noise) into both views
/// through a shared K. Uses a deterministic LCG so tests are reproducible
/// without extra RNG dependencies.
///
/// Returns (x1, x2, R_true, t_true_unit, K).
fn synthetic_two_view(
    n_pts: usize,
    noise_px: f64,
    seed: u64,
) -> (Vec<Vec2F64>, Vec<Vec2F64>, Mat3F64, Vec3F64, Mat3F64) {
    // Fixed GT pose: small rotation about y-axis, translation mostly along x.
    let angle = 5.0_f64.to_radians();
    let (s, c) = angle.sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let t = Vec3F64::new(0.5, 0.1, 0.2);
    let t_unit = t.normalize();

    // Intrinsics: 640x480, fx=fy=500, principal point at center.
    let k = Mat3F64::from_cols(
        Vec3F64::new(500.0, 0.0, 0.0),
        Vec3F64::new(0.0, 500.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );

    let mut lcg = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || lcg_next(&mut lcg);

    let mut x1 = Vec::with_capacity(n_pts);
    let mut x2 = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        let xc = (next() - 0.5) * 3.0;
        let yc = (next() - 0.5) * 2.0;
        let zc = next() * 3.0 + 3.0; // 3-6 m depth
        let p1 = Vec3F64::new(xc, yc, zc);
        let p2_cam = r * p1 + t;
        // Project through K.
        let u1 = 500.0 * p1.x / p1.z + 320.0 + (next() - 0.5) * 2.0 * noise_px;
        let v1 = 500.0 * p1.y / p1.z + 240.0 + (next() - 0.5) * 2.0 * noise_px;
        let u2 = 500.0 * p2_cam.x / p2_cam.z + 320.0 + (next() - 0.5) * 2.0 * noise_px;
        let v2 = 500.0 * p2_cam.y / p2_cam.z + 240.0 + (next() - 0.5) * 2.0 * noise_px;
        x1.push(Vec2F64::new(u1, v1));
        x2.push(Vec2F64::new(u2, v2));
    }
    (x1, x2, r, t_unit, k)
}

/// Sum of Sampson distances for F = K2^-T [t]x R K1^-1 over all pairs.
fn sampson_cost_rt(
    r: &Mat3F64,
    t: &Vec3F64,
    k1: &Mat3F64,
    k2: &Mat3F64,
    x1: &[Vec2F64],
    x2: &[Vec2F64],
) -> f64 {
    use crate::pose::fundamental::sampson_distance;
    let skew = Mat3F64::from_cols(
        Vec3F64::new(0.0, t.z, -t.y),
        Vec3F64::new(-t.z, 0.0, t.x),
        Vec3F64::new(t.y, -t.x, 0.0),
    );
    let e = skew * *r;
    let f = k2.inverse().transpose() * e * k1.inverse();
    x1.iter()
        .zip(x2.iter())
        .map(|(p1, p2)| sampson_distance(&f, p1, p2))
        .sum()
}

fn rot_angle_deg(r_rel: &Mat3F64) -> f64 {
    let tr = r_rel.col(0).x + r_rel.col(1).y + r_rel.col(2).z;
    ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
}

fn rot_err_deg(r_est: &Mat3F64, r_gt: &Mat3F64) -> f64 {
    let r_diff = r_est.transpose() * *r_gt;
    rot_angle_deg(&r_diff)
}

fn t_err_deg(t_est: &Vec3F64, t_gt: &Vec3F64) -> f64 {
    let te = t_est.normalize();
    let tg = t_gt.normalize();
    te.dot(tg).abs().clamp(0.0, 1.0).acos().to_degrees()
}

/// Small rotation (~1°) + small translation-direction perturbation applied
/// to a GT pose, used to seed LM.
fn perturb_pose(r: Mat3F64, t: Vec3F64, rot_deg: f64, t_dir_deg: f64) -> (Mat3F64, Vec3F64) {
    // Rotation perturbation: axis = Y (normalized), angle = rot_deg.
    let angle = rot_deg.to_radians();
    let (s, c) = angle.sin_cos();
    let r_pert = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let r_new = r * r_pert;

    // Translation-direction perturbation: rotate t by t_dir_deg about an
    // axis orthogonal to t. Pick e.g. world-X (unless t is near-parallel to
    // it, then world-Y).
    let t_u = t.normalize();
    let seed_axis = if t_u.x.abs() < 0.9 {
        Vec3F64::new(1.0, 0.0, 0.0)
    } else {
        Vec3F64::new(0.0, 1.0, 0.0)
    };
    let axis = Vec3F64::new(
        t_u.y * seed_axis.z - t_u.z * seed_axis.y,
        t_u.z * seed_axis.x - t_u.x * seed_axis.z,
        t_u.x * seed_axis.y - t_u.y * seed_axis.x,
    )
    .normalize();
    let ang = t_dir_deg.to_radians();
    let (ss, cc) = ang.sin_cos();
    // Rodrigues: v' = v cos + (k × v) sin + k (k·v)(1 - cos)
    let kxv = Vec3F64::new(
        axis.y * t_u.z - axis.z * t_u.y,
        axis.z * t_u.x - axis.x * t_u.z,
        axis.x * t_u.y - axis.y * t_u.x,
    );
    let kdotv = axis.dot(t_u);
    let t_new = Vec3F64::new(
        t_u.x * cc + kxv.x * ss + axis.x * kdotv * (1.0 - cc),
        t_u.y * cc + kxv.y * ss + axis.y * kdotv * (1.0 - cc),
        t_u.z * cc + kxv.z * ss + axis.z * kdotv * (1.0 - cc),
    )
    .normalize();
    (r_new, t_new)
}

/// Noise-free synthetic setup: with perfect correspondences and a small
/// perturbation of GT pose, LM must recover the GT to numerical
/// precision.
#[test]
fn test_lm_pose_refine_synthetic_perfect() {
    let (x1, x2, r_gt, t_gt, k) = synthetic_two_view(60, 0.0, 7);
    let (r0, t0) = perturb_pose(r_gt, t_gt, 1.0, 5.0);

    let cfg = LmPoseConfig::default();
    let (r_ref, t_ref) = refine_pose_lm(r0, t0, &x1, &x2, &k, &k, &cfg);

    let r_err = rot_err_deg(&r_ref, &r_gt);
    let t_err = t_err_deg(&t_ref, &t_gt);
    // With a finite-difference Jacobian the residual of LM is bounded by
    // O(h²) ≈ 1e-12 on cost, but Sampson is scale-invariant in F; 1e-2° is
    // the effective noise floor on R/t from numerical error.
    assert!(
        r_err < 1e-2,
        "perfect-noise LM should recover R to ≤1e-2°, got {r_err:.6}°"
    );
    assert!(
        t_err < 1e-2,
        "perfect-noise LM should recover t_dir to ≤1e-2°, got {t_err:.6}°"
    );
}

#[test]
fn test_lm_pose_refine_skips_nan_scale_for_active_kernel() {
    use crate::ransac::RobustKernelKind;

    let (x1, x2, r_gt, t_gt, k) = synthetic_two_view(60, 0.0, 7);
    let (r0, t0) = perturb_pose(r_gt, t_gt, 1.0, 5.0);
    let refine = |cfg| refine_pose_lm(r0, t0, &x1, &x2, &k, &k, &cfg);

    let least_squares = refine(LmPoseConfig::default());
    assert_ne!(least_squares, (r0, t0));
    for robust in [
        RobustKernelKind::Huber,
        RobustKernelKind::Cauchy,
        RobustKernelKind::Tukey,
    ] {
        let cfg = LmPoseConfig {
            robust,
            robust_scale_sq: f64::NAN,
            ..LmPoseConfig::default()
        };
        assert_eq!(refine(cfg), (r0, t0));
        assert_eq!(
            refine(LmPoseConfig {
                robust_scale_sq: f64::INFINITY,
                ..cfg
            }),
            least_squares
        );
    }
    assert_eq!(
        refine(LmPoseConfig {
            robust_scale_sq: f64::NAN,
            ..LmPoseConfig::default()
        }),
        least_squares
    );
}

/// Noisy synthetic setup: LM must strictly reduce the Sampson cost and
/// never regress the rotation / translation error.
#[test]
fn test_lm_pose_refine_noisy_improves() {
    let (x1, x2, r_gt, t_gt, k) = synthetic_two_view(120, 0.5, 42);
    // Perturb GT by a non-trivial amount to ensure LM has work to do.
    let (r0, t0) = perturb_pose(r_gt, t_gt, 2.0, 8.0);

    let cost_before = sampson_cost_rt(&r0, &t0, &k, &k, &x1, &x2);
    let r_err_before = rot_err_deg(&r0, &r_gt);
    let t_err_before = t_err_deg(&t0, &t_gt);

    let cfg = LmPoseConfig::default();
    let (r1, t1) = refine_pose_lm(r0, t0, &x1, &x2, &k, &k, &cfg);

    let cost_after = sampson_cost_rt(&r1, &t1, &k, &k, &x1, &x2);
    let r_err_after = rot_err_deg(&r1, &r_gt);
    let t_err_after = t_err_deg(&t1, &t_gt);

    assert!(
        cost_after < cost_before,
        "Sampson cost did not decrease: before={cost_before:.6e}, after={cost_after:.6e}"
    );
    // With a finite-DoF linearized fit on noisy data we don't expect
    // monotone improvement of the *pose errors* in general, but on this
    // setup (large perturbation, low noise) they must not regress by more
    // than a small margin.
    assert!(
        r_err_after <= r_err_before + 0.05,
        "rotation error regressed: before={r_err_before:.4}°, after={r_err_after:.4}°"
    );
    assert!(
        t_err_after <= t_err_before + 0.05,
        "translation error regressed: before={t_err_before:.4}°, after={t_err_after:.4}°"
    );
}

/// If we start from GT pose, LM must stay there (within numerical
/// tolerance) — an idempotency / no-harm guarantee.
#[test]
fn test_lm_pose_refine_does_no_harm_when_already_optimal() {
    let (x1, x2, r_gt, t_gt, k) = synthetic_two_view(60, 0.0, 99);
    let cfg = LmPoseConfig::default();
    let (r_out, t_out) = refine_pose_lm(r_gt, t_gt, &x1, &x2, &k, &k, &cfg);
    let r_err = rot_err_deg(&r_out, &r_gt);
    let t_err = t_err_deg(&t_out, &t_gt);
    assert!(r_err < 1e-4, "LM drifted from optimal R: err={r_err:.6}°");
    assert!(t_err < 1e-4, "LM drifted from optimal t: err={t_err:.6}°");
}

/// Helper to build a minimal TwoViewResult with given inlier_indices.
fn stub_result(inlier_indices: Vec<usize>) -> TwoViewResult {
    TwoViewResult {
        model: TwoViewModel::Fundamental(Mat3F64::IDENTITY),
        rotation: Mat3F64::IDENTITY,
        translation: Vec3F64::new(0.0, 0.0, 1.0),
        points3d: Vec::new(),
        inlier_indices,
        inliers: Vec::new(),
    }
}

fn test_camera() -> crate::camera::PinholeCamera {
    crate::camera::PinholeCamera {
        fx: 500.0,
        fy: 500.0,
        cx: 320.0,
        cy: 240.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

#[test]
fn test_median_parallax_empty_inliers() {
    let result = stub_result(vec![]);
    let cam = test_camera();
    let x1 = vec![Vec2F64::new(320.0, 240.0)];
    let x2 = vec![Vec2F64::new(330.0, 240.0)];
    assert_eq!(result.median_parallax_deg(&x1, &x2, &cam), 0.0);
}

#[test]
fn test_median_parallax_identical_points() {
    // Same pixel in both views → zero parallax.
    let result = stub_result(vec![0]);
    let cam = test_camera();
    let x1 = vec![Vec2F64::new(400.0, 300.0)];
    let x2 = vec![Vec2F64::new(400.0, 300.0)];
    let angle = result.median_parallax_deg(&x1, &x2, &cam);
    assert!(
        angle.abs() < 1e-4,
        "expected ~0 parallax for identical points, got {angle}"
    );
}

#[test]
fn test_median_parallax_known_angle() {
    // Construct a case where bearing vectors differ by a known angle.
    // Camera: fx=fy=500, cx=320, cy=240.
    // Point 1: at principal point → bearing (0, 0, 1).
    // Point 2: shifted 500px in x → bearing (1, 0, 1)/sqrt(2).
    // Angle = acos( (0*1 + 0*0 + 1*1) / (1 * sqrt(2)) ) = acos(1/sqrt(2)) = 45°.
    let cam = test_camera();
    let result = stub_result(vec![0]);
    let x1 = vec![Vec2F64::new(320.0, 240.0)]; // principal point
    let x2 = vec![Vec2F64::new(820.0, 240.0)]; // 500px right
    let angle = result.median_parallax_deg(&x1, &x2, &cam);
    assert!(
        (angle - 45.0).abs() < 0.01,
        "expected ~45° parallax, got {angle}"
    );
}

#[test]
fn test_median_parallax_unprojects_through_distortion() {
    use crate::camera::CameraModel;
    let cam = crate::camera::PinholeCamera {
        k1: -0.28,
        k2: 0.07,
        ..test_camera()
    };
    let result = stub_result(vec![0]);
    let x1 = vec![Vec2F64::new(cam.cx, cam.cy)];
    let x2 = vec![cam.project(&Vec3F64::new(0.5, 0.0, 1.0)).unwrap()];
    let angle = result.median_parallax_deg(&x1, &x2, &cam);
    let expected = 0.5f64.atan().to_degrees();
    assert!(
        (angle - expected).abs() < 1e-6,
        "expected {expected}°, got {angle}"
    );
}

#[test]
fn test_median_parallax_multiple_inliers() {
    // 3 inliers: angles 0°, 45°, 45° → sorted [0, 45, 45], median = 45°.
    let cam = test_camera();
    let result = stub_result(vec![0, 1, 2]);
    let x1 = vec![
        Vec2F64::new(320.0, 240.0), // pp
        Vec2F64::new(320.0, 240.0), // pp
        Vec2F64::new(320.0, 240.0), // pp
    ];
    let x2 = vec![
        Vec2F64::new(320.0, 240.0), // same → 0°
        Vec2F64::new(820.0, 240.0), // +500px → 45°
        Vec2F64::new(820.0, 240.0), // +500px → 45°
    ];
    let angle = result.median_parallax_deg(&x1, &x2, &cam);
    assert!(
        (angle - 45.0).abs() < 0.01,
        "expected median ~45°, got {angle}"
    );
}

#[test]
fn test_median_parallax_out_of_bounds_indices_ignored() {
    // Inlier indices beyond x1/x2 length are filtered out.
    let cam = test_camera();
    let result = stub_result(vec![0, 99]); // index 99 doesn't exist
    let x1 = vec![Vec2F64::new(320.0, 240.0)];
    let x2 = vec![Vec2F64::new(820.0, 240.0)];
    let angle = result.median_parallax_deg(&x1, &x2, &cam);
    assert!(
        (angle - 45.0).abs() < 0.01,
        "expected ~45° (out-of-bounds index skipped), got {angle}"
    );
}

fn u8_to_f32_image(src: &kornia_image::Image<u8, 1>) -> kornia_image::Image<f32, 1> {
    let mut dst = kornia_image::Image::from_size_val(src.size(), 0.0).unwrap();
    src.as_slice()
        .iter()
        .zip(dst.as_slice_mut())
        .for_each(|(&s, d)| *d = s as f32 / 255.0);
    dst
}

type OrbFiltered = (Vec<(f32, f32)>, Vec<f32>, Vec<[u8; 32]>);

fn filter_by_mask(
    kps: &[(f32, f32)],
    ori: &[f32],
    desc: &[[u8; 32]],
    mask: &[bool],
) -> OrbFiltered {
    let mut out_kps = Vec::new();
    let mut out_ori = Vec::new();
    let mut out_desc = Vec::new();
    let mut desc_idx = 0;
    for (i, &valid) in mask.iter().enumerate() {
        if valid {
            out_kps.push(kps[i]);
            out_ori.push(ori[i]);
            out_desc.push(desc[desc_idx]);
            desc_idx += 1;
        }
    }
    (out_kps, out_ori, out_desc)
}

/// `synthetic_two_view` inliers followed by uniformly random outliers.
fn two_view_with_outliers(
    n_inliers: usize,
    n_outliers: usize,
    noise_px: f64,
    seed: u64,
) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let (mut x1, mut x2, _, _, _) = synthetic_two_view(n_inliers, noise_px, seed);
    let mut lcg = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || lcg_next(&mut lcg);
    for _ in 0..n_outliers {
        x1.push(Vec2F64::new(next() * 640.0, next() * 480.0));
        x2.push(Vec2F64::new(next() * 640.0, next() * 480.0));
    }
    (x1, x2)
}

/// With `refit`, LO-RANSAC and DEGENSAC only replace the winner through the
/// incumbent, so the returned mask, count and score are exactly those of the
/// returned model.
#[test]
fn fundamental_refit_returns_the_mask_of_its_model() -> Result<(), TwoViewError> {
    let (x1, x2) = two_view_with_outliers(150, 100, 0.8, 0xF17);
    let (x1_x, x1_y) = split_xy(&x1);
    let (x2_x, x2_y) = split_xy(&x2);
    let params = RansacParams {
        threshold: 1.5,
        refit: true,
        ..Default::default()
    };
    let plain = RansacParams {
        refit: false,
        ..params
    };
    for (res, plain) in [
        (
            ransac_fundamental(&x1, &x2, &params)?,
            ransac_fundamental(&x1, &x2, &plain)?,
        ),
        (
            ransac_fundamental_8point(&x1, &x2, &params)?,
            ransac_fundamental_8point(&x1, &x2, &plain)?,
        ),
    ] {
        // The refit replaced the minimal-sample winner...
        assert_ne!(res.model, plain.model);
        // ...and its mask, count and score are recomputed for it.
        let mut mask = vec![false; x1.len()];
        let (count, score) = score_inliers_f(
            &res.model,
            &x1_x,
            &x1_y,
            &x2_x,
            &x2_y,
            params.threshold * params.threshold,
            &mut mask,
        );
        assert_eq!(res.inliers, mask);
        assert_eq!(res.inlier_count, count);
        assert_eq!(res.residual_sum.to_bits(), score.to_bits());
    }
    Ok(())
}

/// A homography local optimization is kept when it beats the four-point winner on all
/// matches, and the result describes it: mask, count and residual sum are the refit's.
#[test]
fn homography_refit_returns_its_own_mask() -> Result<(), TwoViewError> {
    let h_true = Mat3F64::from_cols(
        Vec3F64::new(1.1, 0.05, 1e-4),
        Vec3F64::new(-0.04, 0.95, 2e-4),
        Vec3F64::new(12.0, -7.0, 1.0),
    );
    let mut lcg: u64 = 0x4844_4C54;
    let mut next = || lcg_next(&mut lcg);
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for i in 0..120 {
        let p = Vec3F64::new(
            (i % 12) as f64 * 40.0 + 30.0,
            (i / 12) as f64 * 35.0 + 40.0,
            1.0,
        );
        let hp = h_true * p;
        x1.push(Vec2F64::new(p.x, p.y));
        x2.push(Vec2F64::new(
            hp.x / hp.z + (next() - 0.5) * 1.6,
            hp.y / hp.z + (next() - 0.5) * 1.6,
        ));
    }
    for _ in 0..60 {
        x1.push(Vec2F64::new(next() * 640.0, next() * 480.0));
        x2.push(Vec2F64::new(next() * 640.0, next() * 480.0));
    }

    let plain_params = RansacParams {
        threshold: 2.0,
        refit: false,
        ..Default::default()
    };
    let refit_params = RansacParams {
        refit: true,
        ..plain_params
    };
    let plain = ransac_homography(&x1, &x2, &plain_params)?;
    let refit = ransac_homography(&x1, &x2, &refit_params)?;
    // The noisy minimal fit leaves room for the refits (annealed DLT local
    // optimization, then the final DLT on the tight set, which is returned
    // whether or not it scores better); on these matches the result beats
    // the four-point winner (more inliers, or as many with a lower residual
    // sum).
    assert_ne!(refit.model, plain.model, "DLT refit was not kept");
    assert!(
        refit.inlier_count > plain.inlier_count
            || (refit.inlier_count == plain.inlier_count
                && refit.residual_sum < plain.residual_sum)
    );
    // The mask, count and residual sum are the refit's own, at the inclusive threshold.
    let thresh_sq = plain_params.threshold * plain_params.threshold;
    let errors: Vec<f64> = x1
        .iter()
        .zip(&x2)
        .map(|(p, q)| {
            let h = refit.model * Vec3F64::new(p.x, p.y, 1.0);
            (h.x / h.z - q.x).powi(2) + (h.y / h.z - q.y).powi(2)
        })
        .collect();
    let mask: Vec<bool> = errors.iter().map(|&e| e <= thresh_sq).collect();
    assert_eq!(refit.inliers, mask);
    assert_eq!(refit.inlier_count, mask.iter().filter(|&&b| b).count());
    let residual: f64 = errors.iter().filter(|&&e| e <= thresh_sq).sum();
    assert!((refit.residual_sum - residual).abs() <= 1e-9 * residual.max(1.0));
    Ok(())
}

/// Standalone `ransac_homography` does not apply `TwoViewEstimator`'s 200-draw
/// stagnation cutoff, so on low-inlier data it keeps sampling up to its budget.
#[test]
fn standalone_homography_does_not_apply_model_selection_stagnation() {
    let mut lcg: u64 = 0x57A6_4A71;
    let mut next = || lcg_next(&mut lcg);
    // 25 exact planar inliers (shift by (10, -5)) + 75 random outliers: the
    // exact H is found well before draw 200 and cannot be beaten, while the
    // adaptive without-replacement cap for 25/100 at 0.999 is > 2000 draws.
    let mut x1 = Vec::with_capacity(100);
    let mut x2 = Vec::with_capacity(100);
    for _ in 0..25 {
        let p = Vec2F64::new(50.0 + next() * 540.0, 50.0 + next() * 380.0);
        x1.push(p);
        x2.push(Vec2F64::new(p.x + 10.0, p.y - 5.0));
    }
    for _ in 0..75 {
        x1.push(Vec2F64::new(next() * 640.0, next() * 480.0));
        x2.push(Vec2F64::new(next() * 640.0, next() * 480.0));
    }
    let params = RansacParams {
        max_iterations: 1000,
        threshold: 1.0,
        min_inliers: 4,
        random_seed: Some(0),
        ..Default::default()
    };
    let standalone = ransac_homography(&x1, &x2, &params).unwrap();
    assert_eq!(standalone.num_iterations, 1000);
    assert_eq!(
        standalone.termination_reason,
        crate::ransac::TerminationReason::MaxIterations
    );

    let model_sel = ransac::ransac_homography_for_model_selection(&x1, &x2, &params).unwrap();
    assert!(model_sel.num_iterations < 1000);
    assert_eq!(
        model_sel.termination_reason,
        crate::ransac::TerminationReason::Stagnation
    );
}

/// Every sample of a collinear input is rejected before fitting, so no draw
/// ever improves: the loop ends at the stagnation exit and reports failure.
#[test]
fn homography_on_collinear_points_fails() {
    let x1: Vec<Vec2F64> = (0..40)
        .map(|i| Vec2F64::new(i as f64 * 7.0, 3.0 + i as f64))
        .collect();
    let x2: Vec<Vec2F64> = x1
        .iter()
        .map(|p| Vec2F64::new(p.x + 5.0, p.y - 2.0))
        .collect();
    let params = RansacParams {
        max_iterations: 500,
        min_inliers: 0,
        ..Default::default()
    };
    assert!(matches!(
        ransac_homography(&x1, &x2, &params),
        Err(TwoViewError::RansacFailure)
    ));
}

/// A homography RANSAC that finds no model only means the homography cannot
/// win: the estimate returns the epipolar pose instead of failing (#1203). The
/// scene is the issue's: 60 noise-free matches at depths of 4–12 m and a
/// 0.7 m baseline, where no plane holds the homography arm's 15 inliers.
#[test]
fn two_view_uses_the_epipolar_pose_when_homography_ransac_fails() {
    let (f, cx, cy) = (800.0, 320.0, 240.0);
    let (s, c) = 0.1f64.sin_cos();
    let t = [-0.7, 0.0, 0.05];
    let mut state = 7u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    while x1.len() < 60 {
        let (u, v, z) = (
            20.0 + 600.0 * uniform(),
            20.0 + 440.0 * uniform(),
            4.0 + 8.0 * uniform(),
        );
        let p = [(u - cx) / f * z, (v - cy) / f * z, z];
        let q = [
            c * p[0] + s * p[2] + t[0],
            p[1] + t[1],
            -s * p[0] + c * p[2] + t[2],
        ];
        let (u2, v2) = (f * q[0] / q[2] + cx, f * q[1] / q[2] + cy);
        if (0.0..640.0).contains(&u2) && (0.0..480.0).contains(&v2) {
            x1.push(Vec2F64::new(u, v));
            x2.push(Vec2F64::new(u2, v2));
        }
    }
    let k = Mat3F64::from_cols_array(&[f, 0.0, 0.0, 0.0, f, 0.0, cx, cy, 1.0]);
    let r_gt = Mat3F64::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c]);

    // The estimator's own homography arm finds no model on this scene.
    assert!(matches!(
        ransac_homography_for_model_selection(
            &x1,
            &x2,
            &TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
        ),
        Err(TwoViewError::RansacFailure)
    ));
    let result = TwoViewEstimator::default()
        .estimate(&x1, &x2, &k, &k)
        .expect("epipolar pose");
    assert!(matches!(result.model, TwoViewModel::Fundamental(_)));
    let rot_err = rot_err_deg(&result.rotation, &r_gt);
    assert!(rot_err < 0.5, "rotation error {rot_err} deg");
}

/// When the homography wins but none of its poses is unambiguous, the estimate
/// returns the epipolar pose if a tied one is close to it. On the MH01 matches
/// the homography of seed 5, forced to win, ends in `AmbiguousCheirality`, 1°
/// and 14° from the epipolar pose.
#[test]
fn two_view_falls_back_to_the_epipolar_pose_when_the_homography_is_ambiguous() {
    let pts1: Vec<Vec2F64> = MH01_ORB_MATCHES
        .iter()
        .map(|m| Vec2F64::new(m[0] as f64, m[1] as f64))
        .collect();
    let pts2: Vec<Vec2F64> = MH01_ORB_MATCHES
        .iter()
        .map(|m| Vec2F64::new(m[2] as f64, m[3] as f64))
        .collect();
    let k = Mat3F64::from_cols(
        Vec3F64::new(458.654, 0.0, 0.0),
        Vec3F64::new(0.0, 457.296, 0.0),
        Vec3F64::new(367.215, 248.375, 1.0),
    );
    let estimator = |homography_inlier_ratio: f64| {
        TwoViewEstimator::builder()
            .homography_ransac(RansacParams {
                min_inliers: 8,
                random_seed: Some(5),
                ..TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
            })
            .homography_inlier_ratio(homography_inlier_ratio)
            .build()
    };
    let forced_h = estimator(0.0)
        .estimate(&pts1, &pts2, &k, &k)
        .expect("fallback pose");
    let forced_f = estimator(f64::INFINITY)
        .estimate(&pts1, &pts2, &k, &k)
        .expect("epipolar pose");
    assert!(matches!(forced_h.model, TwoViewModel::Fundamental(_)));
    assert_eq!(forced_h.rotation, forced_f.rotation);
    assert_eq!(forced_h.translation, forced_f.translation);
    assert_eq!(forced_h.inliers, forced_f.inliers);
}

/// Two views of a tilted plane 5 m away (camera 2 turned 4° about y and moved
/// 0.4 m along x), 160 inliers with ±0.5 px noise and 40 random outliers.
fn noisy_plane_scene(lcg: u64) -> Ry5Scene {
    plane_scene(lcg, 4.0, Vec3F64::new(-0.4, 0.05, 0.02), 0.5)
}

/// Two views of the plane z = 5 + 0.2x + 0.1y: camera 2 turned `turn_deg`
/// about y and moved by `t`, 160 inliers with ±`noise_px` noise and 40 random
/// outliers.
fn plane_scene(mut lcg: u64, turn_deg: f64, t: Vec3F64, noise_px: f64) -> Ry5Scene {
    let (s, c) = turn_deg.to_radians().sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let k = Mat3F64::from_cols(
        Vec3F64::new(1000.0, 0.0, 0.0),
        Vec3F64::new(0.0, 1000.0, 0.0),
        Vec3F64::new(500.0, 400.0, 1.0),
    );
    let project = |p: Vec3F64| {
        let q = k * p;
        Vec2F64::new(q.x / q.z, q.y / q.z)
    };
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for i in 0..200 {
        let (u, v) = (
            lcg_next(&mut lcg) * 4.0 - 2.0,
            lcg_next(&mut lcg) * 3.0 - 1.5,
        );
        let p = Vec3F64::new(u, v, 5.0 + 0.2 * u + 0.1 * v);
        let mut a = project(p);
        let mut b = project(r * p + t);
        if i % 5 == 0 {
            b = Vec2F64::new(lcg_next(&mut lcg) * 1000.0, lcg_next(&mut lcg) * 800.0);
        } else {
            let mut jitter = |x: f64| x + lcg_next(&mut lcg) * 2.0 * noise_px - noise_px;
            a = Vec2F64::new(jitter(a.x), jitter(a.y));
            b = Vec2F64::new(jitter(b.x), jitter(b.y));
        }
        x1.push(a);
        x2.push(b);
    }
    Ry5Scene { x1, x2, r, t, k }
}

/// The default estimator refits the homography arm. Without the refit the
/// four-point homography counts too few of this plane's inliers, F wins and
/// comes back turned 180°; with it the homography wins and is within 0.1°.
#[test]
fn default_estimator_picks_the_homography_on_a_noisy_plane() {
    let s = noisy_plane_scene(2);
    let result = TwoViewEstimator::default()
        .estimate(&s.x1, &s.x2, &s.k, &s.k)
        .expect("planar pose");
    assert!(matches!(result.model, TwoViewModel::Homography(_)));
    let rot_err = rot_err_deg(&result.rotation, &s.r);
    assert!(rot_err < 0.5, "rotation error {rot_err} deg");
}

/// On a plane seen with almost no parallax (2 cm of baseline at 5 m) no
/// homography pose has points clearly in front of both cameras. The estimate
/// fails, as it did before the fallback, instead of returning the epipolar
/// pose, which here comes back turned 180°.
#[test]
fn two_view_fails_on_a_plane_without_parallax() {
    let s = plane_scene(2, 2.0, Vec3F64::new(0.02, 0.0, 0.0), 0.2);
    let result = TwoViewEstimator::default().estimate(&s.x1, &s.x2, &s.k, &s.k);
    assert!(result.is_err(), "expected an error, got a pose");
}

/// Forward motion towards a plane: the homography wins and its two best poses
/// tie, and no epipolar inlier lies off the plane, so there is no epipolar
/// pose to fall back to. The estimate reports the homography's ambiguity.
///
/// - At ±0.3 px, falling back returns a pose 8.4° off in rotation and 61° in
///   translation direction.
/// - At ±0.7 px, many plane points miss the 1 px homography threshold while
///   staying epipolar inliers. Counting them as off the plane (a factor of 1
///   instead of [`OFF_PLANE_THRESHOLD_FACTOR`]) would fall back to a pose 25°
///   off in translation direction.
#[test]
fn two_view_on_a_plane_reports_the_ambiguous_homography() {
    for (seed, noise_px) in [(2, 0.3), (21, 0.7)] {
        let s = plane_scene(seed, 3.0, Vec3F64::new(0.0, 0.0, 0.4), noise_px);
        let result = TwoViewEstimator::default().estimate(&s.x1, &s.x2, &s.k, &s.k);
        assert!(
            matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
            "±{noise_px} px: expected AmbiguousCheirality, got {result:?}"
        );
    }
}

/// Angle in degrees between two translation directions. Unlike [`t_err_deg`], an
/// opposite direction counts as 180°: the cheirality vote decides the sign.
fn signed_t_err_deg(t_est: &Vec3F64, t_gt: &Vec3F64) -> f64 {
    let cos = t_est.normalize().dot(t_gt.normalize());
    cos.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Two views of one plane with ±1.7 px noise (σ = 1 px), camera 2 moved by `t`:
/// 320 matches on the plane and 80 random outliers.
fn very_noisy_plane_scene(seed: u64, t: Vec3F64) -> Ry5Scene {
    let scene = |lcg| plane_scene(lcg, 4.0, t, 1.7);
    let (mut s, more) = (scene(seed), scene(seed + 1000));
    s.x1.extend(more.x1);
    s.x2.extend(more.x2);
    s
}

/// With σ = 1 px the homography of a plane has only about half as many inliers
/// as F and loses the inlier vote, but its pose explains more matches than F's,
/// which is 66° to 81° off in translation direction. An infinite inlier ratio
/// turns the homography off and returns that pose.
#[test]
fn two_view_picks_the_homography_pose_that_explains_more_matches() {
    for seed in [20, 21, 22, 23, 27] {
        let s = very_noisy_plane_scene(seed, Vec3F64::new(-0.4, 0.05, 0.02));
        let h_inliers = ransac_homography_for_model_selection(
            &s.x1,
            &s.x2,
            &TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC,
        )
        .expect("homography")
        .inlier_count;
        let without_h = TwoViewEstimator::builder()
            .homography_inlier_ratio(f64::INFINITY)
            .build()
            .estimate(&s.x1, &s.x2, &s.k, &s.k)
            .expect("epipolar pose");
        let f_inliers = without_h.inliers.iter().filter(|&&inlier| inlier).count();
        assert!((h_inliers as f64) < 0.7 * f_inliers as f64);
        assert!(t_err_deg(&without_h.translation, &s.t) > 60.0);

        let result = TwoViewEstimator::default()
            .estimate(&s.x1, &s.x2, &s.k, &s.k)
            .expect("planar pose");
        assert!(matches!(result.model, TwoViewModel::Homography(_)));
        let rot_err = rot_err_deg(&result.rotation, &s.r);
        let t_err = signed_t_err_deg(&result.translation, &s.t);
        assert!(
            rot_err < 1.0 && t_err < 10.0,
            "seed {seed}: {rot_err} deg, {t_err} deg"
        );
    }
}

/// The same with 100 matches, 20 of them wrong: F has about 43 inliers, the
/// homography about 22.
#[test]
fn two_view_picks_the_homography_pose_with_few_matches() {
    for seed in [2, 4, 6, 9, 10] {
        let mut s = plane_scene(seed, 4.0, Vec3F64::new(-0.4, 0.05, 0.02), 1.7);
        s.x1.truncate(100);
        s.x2.truncate(100);
        let result = TwoViewEstimator::default()
            .estimate(&s.x1, &s.x2, &s.k, &s.k)
            .expect("planar pose");
        let rot_err = rot_err_deg(&result.rotation, &s.r);
        let t_err = signed_t_err_deg(&result.translation, &s.t);
        assert!(
            rot_err < 1.0 && t_err < 10.0,
            "seed {seed}: {rot_err} deg, {t_err} deg"
        );
    }
}

/// The same noise on a general scene leaves the choice alone: F's pose explains
/// F's inliers when they lie at depths of 3–6 m.
#[test]
fn two_view_keeps_the_fundamental_matrix_on_a_very_noisy_general_scene() {
    for seed in 0..5 {
        let (x1, x2, _, _, k) = synthetic_two_view(300, 1.7, seed);
        let result = TwoViewEstimator::default()
            .estimate(&x1, &x2, &k, &k)
            .expect("epipolar pose");
        assert!(matches!(result.model, TwoViewModel::Fundamental(_)));
    }
}

/// Diagonal motion towards a plane: the homography wins, and both of its valid
/// poses explain the plane's matches. Their counts differ by chance, on these
/// scenes by more than 5 % and mostly in favour of the wrong pose, 28° off in
/// translation direction. The estimate reports the ambiguity.
#[test]
fn two_view_does_not_break_a_tie_by_chance() {
    for seed in [0, 1, 7, 14, 15, 16] {
        let s = plane_scene(seed, 3.0, Vec3F64::new(0.15, 0.0, 0.4), 0.7);
        let result = TwoViewEstimator::default().estimate(&s.x1, &s.x2, &s.k, &s.k);
        assert!(
            matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
            "seed {seed}: expected AmbiguousCheirality, got {result:?}"
        );
    }
}

/// A wall with some relief (a share of its distance), seen by a camera that
/// moves mostly towards it: 480 matches with ±0.2 px of noise.
fn relief_scene(mut lcg: u64, relief: f64) -> Ry5Scene {
    let t = Vec3F64::new(0.15, 0.0, 0.4);
    let Ry5Scene { r, k, .. } = plane_scene(0, 3.0, t, 0.0);
    let k_inv = k.inverse();
    let mut noise = |size: f64| size * (2.0 * lcg_next(&mut lcg) - 1.0);
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for _ in 0..480 {
        let ray = k_inv * Vec3F64::new(500.0 + noise(400.0), 400.0 + noise(300.0), 1.0);
        let depth = 5.0 / (1.0 - 0.2 * ray.x - 0.1 * ray.y) * (1.0 + noise(relief));
        for (p, x) in [(ray, &mut x1), (r * (ray * depth) + t, &mut x2)] {
            let q = k * p;
            x.push(Vec2F64::new(q.x / q.z + noise(0.2), q.y / q.z + noise(0.2)));
        }
    }
    Ry5Scene { x1, x2, r, t, k }
}

/// With 2.5 % of relief all matches stay within 2 px of the homography, so the
/// epipolar pose cannot stand in, but only the right one of the two valid poses
/// explains the outer ones. It is returned, and the epipolar pose, which is close
/// and explains as many, does not veto it.
#[test]
fn two_view_breaks_a_tie_the_matches_decide() {
    for seed in 0..4 {
        let s = relief_scene(seed, 0.025);
        let result = TwoViewEstimator::default()
            .estimate(&s.x1, &s.x2, &s.k, &s.k)
            .expect("planar pose");
        assert!(matches!(result.model, TwoViewModel::Homography(_)));
        let t_err = signed_t_err_deg(&result.translation, &s.t);
        assert!(t_err < 2.0, "seed {seed}: {t_err} deg");
    }
}

/// A camera drives towards a wall with some posts in front of it, and a truck
/// crosses. The homography follows the wall and wins; its two valid poses tie,
/// and the posts decide between them. But the truck's pose explains more matches
/// than the wall's and is another one, so the estimate reports the ambiguity.
fn assert_truck_is_ambiguous(truck_turn_deg: f64, truck_t: Vec3F64) {
    let motion = |turn_deg: f64, t: Vec3F64| {
        let (s, c) = turn_deg.to_radians().sin_cos();
        let r = Mat3F64::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c]);
        (r, t)
    };
    let camera = motion(3.0, Vec3F64::new(0.15, 0.0, -0.4));
    let truck = motion(truck_turn_deg, truck_t);
    let k = Mat3F64::from_cols_array(&[1000.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 500.0, 400.0, 1.0]);
    let mut lcg = 1;
    let mut noise = |size: f64| size * (2.0 * lcg_next(&mut lcg) - 1.0);
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for i in 0..910 {
        let (u, v) = (noise(1.0), noise(1.0));
        let (p, (r, t)) = match i {
            0..400 => (
                Vec3F64::new(2.0 * u, 1.5 * v, 5.0 + 0.4 * u + 0.15 * v),
                camera,
            ),
            400..440 => (Vec3F64::new(1.4 * u, v, 3.5 + noise(0.3)), camera),
            _ => (Vec3F64::new(u, 0.8 * v, 3.0 + noise(0.5)), truck),
        };
        for (p, x) in [(p, &mut x1), (r * p + t, &mut x2)] {
            let q = k * p;
            x.push(Vec2F64::new(q.x / q.z + noise(0.2), q.y / q.z + noise(0.2)));
        }
    }
    let result = TwoViewEstimator::builder()
        .epipolar_solver(EssentialNister5ptSolver::default())
        .homography_inlier_ratio(0.7)
        .build()
        .estimate(&x1, &x2, &k, &k);
    assert!(
        matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
        "expected AmbiguousCheirality, got {result:?}"
    );
}

#[test]
fn two_view_reports_two_different_poses_that_explain_as_many_matches() {
    assert_truck_is_ambiguous(-2.0, Vec3F64::new(-0.4, 0.1, 0.0));
}

/// The truck moves nearly as the wall's other, trailing pose says: the epipolar
/// pose is within 5° and 20° of that one, but not of the leading one.
#[test]
fn two_view_reports_an_epipolar_pose_close_to_the_trailing_pose_only() {
    assert_truck_is_ambiguous(4.5, Vec3F64::new(-0.03, 0.08, -0.4));
}

/// A camera that only turns has its own error. At σ = 1 px F has a pose, but
/// every translation explains the matches as well. Without noise the homography
/// wins and has no pose at all.
#[test]
fn two_view_reports_a_camera_that_only_turns() {
    let still = Vec3F64::new(0.0, 0.0, 0.0);
    let assert_turn = |s: &Ry5Scene| {
        let result = TwoViewEstimator::default().estimate(&s.x1, &s.x2, &s.k, &s.k);
        assert!(
            matches!(result, Err(TwoViewError::PureRotation)),
            "expected PureRotation, got {result:?}"
        );
    };
    for seed in [1, 4, 12, 22] {
        let s = very_noisy_plane_scene(seed, still);
        let without_h = TwoViewEstimator::builder()
            .homography_inlier_ratio(f64::INFINITY)
            .build()
            .estimate(&s.x1, &s.x2, &s.k, &s.k);
        assert!(without_h.is_ok(), "seed {seed}: expected F's pose");
        assert_turn(&s);
    }
    assert_turn(&plane_scene(0, 4.0, still, 0.0));
}

/// Eight exact matches of a camera that moves: no lead can reach three standard
/// deviations, but the pose explains all of them and a turn at most one.
#[test]
fn two_view_keeps_the_pose_of_a_few_exact_matches() {
    let ransac = RansacParams {
        min_inliers: 8,
        ..RansacParams::default()
    };
    for seed in 0..5 {
        let (x1, x2, r, t, k) = synthetic_two_view(8, 0.0, seed);
        // The test for a turn needs a homography, whatever it explains.
        let result = TwoViewEstimator::builder()
            .epipolar_solver(Fundamental7ptSolver { ransac })
            .homography_ransac(RansacParams {
                min_inliers: 4,
                ..TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
            })
            .build()
            .estimate(&x1, &x2, &k, &k)
            .expect("exact pose");
        assert!(rot_err_deg(&result.rotation, &r) < 0.1, "seed {seed}");
        assert!(
            signed_t_err_deg(&result.translation, &t) < 0.1,
            "seed {seed}"
        );
    }
}

/// Two different cameras and thresholds of 0.9 px and 1.8 px instead of 0.5 px
/// and 1 px: the comparison of the poses and the test for a turn need the right
/// camera for each view and the epipolar solver's threshold.
#[test]
fn two_view_compares_poses_of_two_different_cameras() {
    let k2 = Mat3F64::from_cols_array(&[1500.0, 0.0, 0.0, 0.0, 1400.0, 0.0, 700.0, 500.0, 1.0]);
    let estimate = |s: &Ry5Scene| {
        let to_camera_2 =
            |p: &Vec2F64| Vec2F64::new(1.5 * (p.x - 500.0) + 700.0, 1.4 * (p.y - 400.0) + 500.0);
        let x2: Vec<_> = s.x2.iter().map(to_camera_2).collect();
        let ransac = RansacParams {
            threshold: 0.9,
            ..RansacParams::default()
        };
        TwoViewEstimator::builder()
            .epipolar_solver(Fundamental7ptSolver { ransac })
            .homography_ransac(RansacParams {
                threshold: 1.8,
                ..TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC
            })
            .build()
            .estimate(&s.x1, &x2, &s.k, &k2)
    };

    // Much noise: the homography's pose explains more matches than F's.
    let t = Vec3F64::new(-0.4, 0.05, 0.02);
    for seed in [2, 13, 20, 22] {
        let mut s = plane_scene(seed, 4.0, t, 2.5);
        let more = plane_scene(seed + 1000, 4.0, t, 2.5);
        s.x1.extend(more.x1);
        s.x2.extend(more.x2);
        let result = estimate(&s).expect("planar pose");
        assert!(matches!(result.model, TwoViewModel::Homography(_)));
        let rot_err = rot_err_deg(&result.rotation, &s.r);
        let t_err = signed_t_err_deg(&result.translation, &s.t);
        assert!(
            rot_err < 1.0 && t_err < 10.0,
            "seed {seed}: {rot_err} deg, {t_err} deg"
        );
    }

    // Both valid poses explain all matches within 0.9 px. Within 0.5 px one of
    // them would have a clear lead.
    for seed in 0..4 {
        let result = estimate(&relief_scene(seed, 0.02));
        assert!(
            matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
            "seed {seed}: expected AmbiguousCheirality, got {result:?}"
        );
    }

    // After 3 cm of motion a turn explains the matches within 0.9 px, but not
    // within 0.5 px.
    for seed in 0..4 {
        let t = Vec3F64::new(-0.03, 0.0, 0.0);
        let result = estimate(&plane_scene(seed, 4.0, t, 0.0));
        assert!(
            matches!(result, Err(TwoViewError::PureRotation)),
            "seed {seed}: expected PureRotation, got {result:?}"
        );
    }
}

/// A camera that moves 0.1 m, 5 m from the plane: F wins the inlier vote, but
/// its pose has no parallax. The estimate fails, although the homography alone
/// has a pose.
#[test]
fn two_view_keeps_the_failure_of_the_fundamental_matrix() {
    for seed in [0, 26, 62, 71, 90] {
        let s = very_noisy_plane_scene(seed, Vec3F64::new(-0.1, 0.02, 0.0));
        let estimate = |ratio: f64| {
            let estimator = TwoViewEstimator::builder().homography_inlier_ratio(ratio);
            estimator.build().estimate(&s.x1, &s.x2, &s.k, &s.k)
        };
        assert!(estimate(0.0).is_ok(), "seed {seed}: expected H's pose");
        let result = estimate(TwoViewEstimator::DEFAULT_HOMOGRAPHY_INLIER_RATIO);
        assert!(
            matches!(result, Err(TwoViewError::RansacFailure)),
            "seed {seed}: expected RansacFailure, got {result:?}"
        );
    }
}

/// The matches two poses explain: `both`, and those that only one of them does.
fn support_masks(both: usize, only_first: usize, only_second: usize) -> (Vec<bool>, Vec<bool>) {
    let mask = |first: bool| {
        let both = std::iter::repeat_n(true, both);
        let first_only = std::iter::repeat_n(first, only_first);
        let second_only = std::iter::repeat_n(!first, only_second);
        both.chain(first_only).chain(second_only).collect()
    };
    (mask(true), mask(false))
}

/// The camera moved if its pose explains more matches than a turn by the sign
/// test, or more than three times as many. 15 against 7 is not enough.
#[test]
fn shows_motion_with_few_matches() {
    let moved = |both, only_pose, only_turn| {
        let (pose, turn) = support_masks(both, only_pose, only_turn);
        shows_motion(&pose, &turn)
    };
    assert!(moved(0, 8, 0));
    assert!(moved(2, 6, 0));
    assert!(!moved(3, 5, 0));
    assert!(!moved(7, 8, 0));
    assert!(moved(50, 9, 0));
    assert!(!moved(50, 8, 0));
    assert!(!moved(0, 0, 0));
}

/// One pose explains more matches than another if the matches that only one of
/// them explains favour it by three standard deviations.
#[test]
fn explains_more_is_a_sign_test() {
    let explains = |only_first, only_second| {
        let (first, second) = support_masks(50, only_first, only_second);
        explains_more(&first, &second)
    };
    assert!(explains(9, 0));
    assert!(!explains(8, 0));
    assert!(explains(33, 12));
    assert!(!explains(32, 13));
    assert!(!explains(12, 33));
    assert!(!explains(0, 0));
}

/// Forward motion towards a plane with 240 wrong matches out of 400: the
/// homography's two best poses tie, and enough wrong matches fit the epipolar
/// model by chance to pass the off-plane count. Its pose is far from both tied
/// poses, so the estimate reports the ambiguity. Falling back returns a pose 118°
/// (seed 6) or 41° (seed 13) off in translation direction.
#[test]
fn two_view_on_a_plane_rejects_an_epipolar_pose_far_from_the_homography_poses() {
    for seed in [6, 13] {
        let mut s = plane_scene(seed, 3.0, Vec3F64::new(0.0, 0.0, 0.4), 0.3);
        let mut lcg = seed;
        let mut random = || Vec2F64::new(1000.0 * lcg_next(&mut lcg), 800.0 * lcg_next(&mut lcg));
        for _ in 0..200 {
            s.x1.push(random());
            s.x2.push(random());
        }
        let result = TwoViewEstimator::default().estimate(&s.x1, &s.x2, &s.k, &s.k);
        assert!(
            matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
            "seed {seed}: expected AmbiguousCheirality, got {result:?}"
        );
    }
}

/// A camera drives towards a wall while the vehicle ahead pulls away and turns by
/// 4°. The homography follows the wall and its two best poses tie; the epipolar
/// model follows the vehicle, whose rotation is close to the wall's and whose
/// translation is the opposite. The estimate reports the ambiguity instead of
/// the vehicle's pose.
///
/// Decomposing the wall's homography also gives that opposite translation, with
/// every point behind the cameras, so only the tied poses may accept a pose.
#[test]
fn two_view_rejects_an_epipolar_pose_with_the_opposite_translation() {
    let motion = |turn_deg: f64, z: f64| {
        let (s, c) = turn_deg.to_radians().sin_cos();
        let r = Mat3F64::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c]);
        (r, Vec3F64::new(0.0, 0.0, z))
    };
    let (wall, vehicle) = (motion(3.0, -0.4), motion(7.0, 0.4));
    let k = Mat3F64::from_cols_array(&[1000.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 500.0, 400.0, 1.0]);
    let mut lcg = 1;
    let mut project = |p: Vec3F64| {
        let q = k * p;
        let mut jitter = |x: f64| x + 0.4 * lcg_next(&mut lcg) - 0.2;
        Vec2F64::new(jitter(q.x / q.z), jitter(q.y / q.z))
    };
    let mut lcg = 2;
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for i in 0..212 {
        let mut uniform = || lcg_next(&mut lcg);
        let (u, v) = (2.0 * uniform() - 1.0, 2.0 * uniform() - 1.0);
        let (p, (r, t)) = if i < 100 {
            (
                Vec3F64::new(2.0 * u, 1.5 * v, 5.0 + 0.4 * u + 0.15 * v),
                wall,
            )
        } else {
            (Vec3F64::new(u, 0.8 * v, 2.5 + uniform()), vehicle)
        };
        x1.push(project(p));
        x2.push(project(r * p + t));
    }

    let builder =
        || TwoViewEstimator::builder().epipolar_solver(EssentialNister5ptSolver::default());
    let epipolar = builder()
        .homography_inlier_ratio(f64::INFINITY)
        .build()
        .estimate(&x1, &x2, &k, &k)
        .expect("the vehicle's pose");
    assert!(poses_agree(
        &epipolar.rotation,
        &epipolar.translation,
        &vehicle.0,
        &vehicle.1
    ));
    assert!(poses_agree(
        &epipolar.rotation,
        &-epipolar.translation,
        &wall.0,
        &wall.1
    ));

    let result = builder().build().estimate(&x1, &x2, &k, &k);
    assert!(
        matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
        "expected AmbiguousCheirality, got {result:?}"
    );
}

/// Poses agree up to 5° of rotation and 20° of translation direction, whatever
/// the translations' lengths. The opposite translation is another pose.
#[test]
fn poses_agree_within_both_limits() {
    let turned = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        let r = Mat3F64::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c]);
        (r, r * Vec3F64::new(0.0, 0.0, 2.0))
    };
    let (r, t) = turned(0.0);
    for (rotation_deg, translation_deg, expected) in [
        (4.9, 19.9, true),
        (-4.9, -19.9, true),
        (5.1, 0.0, false),
        (0.0, 20.1, false),
        (0.0, 180.0, false),
    ] {
        let agree = poses_agree(&r, &t, &turned(rotation_deg).0, &turned(translation_deg).1);
        assert_eq!(agree, expected, "{rotation_deg}°, {translation_deg}°");
    }
}

/// The epipolar pose's runner-up passes nearly as many points as the winner:
/// 60 points lie in front of both cameras and 45 behind both, which the flipped
/// translation puts in front. The estimate reports the ambiguity instead of
/// committing to one; with the guard off it returns the winner.
#[test]
fn two_view_reports_an_ambiguous_epipolar_pose() {
    let (s, c) = 5.0_f64.to_radians().sin_cos();
    let r = Mat3F64::from_cols(
        Vec3F64::new(c, 0.0, -s),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(s, 0.0, c),
    );
    let t = Vec3F64::new(0.5, 0.1, 0.2);
    let k = Mat3F64::from_cols(
        Vec3F64::new(500.0, 0.0, 0.0),
        Vec3F64::new(0.0, 500.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );
    let project = |p: Vec3F64| Vec2F64::new(500.0 * p.x / p.z + 320.0, 500.0 * p.y / p.z + 240.0);
    let mut lcg = 0xA11B_u64;
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for (count, side) in [(60, 1.0), (45, -1.0)] {
        let mut added = 0;
        while added < count {
            let p1 = Vec3F64::new(
                (lcg_next(&mut lcg) - 0.5) * 3.0,
                (lcg_next(&mut lcg) - 0.5) * 2.0,
                side * (3.0 + 3.0 * lcg_next(&mut lcg)),
            );
            let p2 = r * p1 + t;
            if p2.z * side > 0.0 {
                x1.push(project(p1));
                x2.push(project(p2));
                added += 1;
            }
        }
    }

    let result = TwoViewEstimator::default().estimate(&x1, &x2, &k, &k);
    assert!(
        matches!(result, Err(TwoViewError::AmbiguousCheirality { .. })),
        "expected AmbiguousCheirality, got {result:?}"
    );
    let unguarded = TwoViewEstimator::builder()
        .triangulation(TriangulationConfig {
            cheirality_ambiguity_max: 1.0,
            ..TriangulationConfig::default()
        })
        .build()
        .estimate(&x1, &x2, &k, &k)
        .expect("the winning pose without the guard");
    assert!(matches!(unguarded.model, TwoViewModel::Fundamental(_)));
    assert!(rot_err_deg(&unguarded.rotation, &r) < 0.5);
}

/// `TwoViewEstimator::default()` runs the seven-point fundamental solver: it
/// returns exactly the explicit `Fundamental7ptSolver` pose on a scene with
/// outliers where the eight-point solver returns a different one.
/// The scene (seed 2) is one where the two solvers still differ under
/// LO-RANSAC: with local optimization both reach the same pose on many
/// scenes, including the earlier seed 11.
#[test]
fn default_epipolar_solver_is_the_seven_point_solver() -> Result<(), TwoViewError> {
    let (x1, mut x2, _, _, k) = synthetic_two_view(150, 0.5, 2);
    let mut lcg = 0x5EED_u64 ^ 2;
    for p in x2.iter_mut().skip(105) {
        *p = Vec2F64::new(lcg_next(&mut lcg) * 640.0, lcg_next(&mut lcg) * 480.0);
    }
    let run = |est: TwoViewEstimator| est.estimate(&x1, &x2, &k, &k);
    let default = run(TwoViewEstimator::default())?;
    let seven = run(TwoViewEstimator::builder()
        .epipolar_solver(Fundamental7ptSolver::default())
        .build())?;
    let eight = run(TwoViewEstimator::builder()
        .epipolar_solver(Fundamental8ptSolver::default())
        .build())?;
    assert!(matches!(default.model, TwoViewModel::Fundamental(_)));
    assert_eq!(
        default.rotation.to_cols_array(),
        seven.rotation.to_cols_array()
    );
    assert_eq!(default.translation.to_array(), seven.translation.to_array());
    assert_eq!(default.inliers, seven.inliers);
    assert_ne!(
        seven.rotation.to_cols_array(),
        eight.rotation.to_cols_array(),
        "the scene must tell the seven- and eight-point solvers apart"
    );
    Ok(())
}

/// Whether `result`'s mask, count and residual sum are those of its model at
/// the inclusive `thresh_sq`, under `residual`.
fn describes_its_model(
    result: &RansacResult<Mat3F64>,
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    thresh_sq: f64,
    residual: impl Fn(&Mat3F64, Vec2F64, Vec2F64) -> f64,
) -> bool {
    let errors: Vec<f64> = x1
        .iter()
        .zip(x2)
        .map(|(&p, &q)| residual(&result.model, p, q))
        .collect();
    let mask: Vec<bool> = errors.iter().map(|&e| e <= thresh_sq).collect();
    let sum: f64 = errors.iter().filter(|&&e| e <= thresh_sq).sum();
    result.inliers == mask
        && result.inlier_count == mask.iter().filter(|&&b| b).count()
        && (result.residual_sum - sum).abs() <= 1e-9 * sum.max(1.0)
}

/// With `refit`, local optimization runs during sampling: its polished
/// support tightens the adaptive cap, so the run stops earlier than plain
/// RANSAC with the same seed, and returns about as many inliers (the final
/// polish may trade a few marginal ones).
#[test]
fn lo_ransac_polishes_during_sampling_and_stops_earlier() -> Result<(), TwoViewError> {
    let (x1, x2) = two_view_with_outliers(180, 120, 1.0, 7);
    let (_, _, _, _, k) = synthetic_two_view(1, 0.0, 7);
    let base = RansacParams {
        threshold: 1.0,
        min_inliers: 8,
        max_iterations: 20_000,
        confidence: 0.9999,
        random_seed: Some(3),
        refit: false,
        auto_refit: false,
    };
    let lo = RansacParams {
        refit: true,
        ..base
    };
    let sampson_px = |f: &Mat3F64, p: Vec2F64, q: Vec2F64| sampson::sampson(&coeffs(f), p, q);
    let k_inv = k.inverse();
    let sampson_e = |e: &Mat3F64, p: Vec2F64, q: Vec2F64| {
        sampson::sampson(&coeffs(&(k_inv.transpose() * *e * k_inv)), p, q)
    };
    for (name, plain, polished) in [
        (
            "F7",
            ransac_fundamental(&x1, &x2, &base)?,
            ransac_fundamental(&x1, &x2, &lo)?,
        ),
        (
            "F8",
            ransac_fundamental_8point(&x1, &x2, &base)?,
            ransac_fundamental_8point(&x1, &x2, &lo)?,
        ),
    ] {
        assert!(
            plain.num_iterations > 50,
            "{name}: LO must start during sampling"
        );
        assert!(polished.inlier_count >= plain.inlier_count, "{name}");
        assert!(
            polished.num_iterations < plain.num_iterations,
            "{name}: the cap did not see LO ({} vs {} draws)",
            polished.num_iterations,
            plain.num_iterations
        );
        assert!(
            describes_its_model(&polished, &x1, &x2, 1.0, sampson_px),
            "{name}"
        );
    }
    let plain = ransac_essential_5pt(&x1, &x2, &k, &k, &base)?;
    let polished = ransac_essential_5pt(&x1, &x2, &k, &k, &lo)?;
    assert!(
        plain.num_iterations > 50,
        "E: LO must start during sampling"
    );
    // The final Cauchy polish is returned even when a few marginal matches
    // leave the threshold band (here 167 → 164 of 180 inliers).
    assert!(polished.inlier_count * 100 >= plain.inlier_count * 95);
    assert!(
        polished.num_iterations < plain.num_iterations,
        "E: the cap did not see LO"
    );
    assert!(describes_its_model(&polished, &x1, &x2, 1.0, sampson_e));
    Ok(())
}

/// The fundamental and essential presets start local optimization at draw
/// 25: on a scene where plain RANSAC needs more draws, the polished support
/// of that first local optimization is enough for the adaptive stop, so the
/// run with `refit` ends at exactly that draw. With a later start it would
/// end where plain RANSAC does, or at the later start.
#[test]
fn lo_ransac_starts_at_draw_25_for_fundamental_and_essential() -> Result<(), TwoViewError> {
    let start = crate::ransac::engine::lo::EARLY_LO_START_DRAWS;
    let (_, _, _, _, k) = synthetic_two_view(1, 0.0, 7);
    let (f1, f2) = two_view_with_outliers(270, 30, 1.0, 7);
    let (e1, e2) = two_view_with_outliers(240, 60, 1.0, 7);
    for seed in 0..3 {
        let base = RansacParams {
            threshold: 1.0,
            min_inliers: 8,
            max_iterations: 2000,
            confidence: 0.99,
            random_seed: Some(seed),
            refit: false,
            auto_refit: false,
        };
        let lo = RansacParams {
            refit: true,
            ..base
        };
        for (name, plain, polished) in [
            (
                "F",
                ransac_fundamental(&f1, &f2, &base)?.num_iterations,
                ransac_fundamental(&f1, &f2, &lo)?.num_iterations,
            ),
            (
                "E",
                ransac_essential_5pt(&e1, &e2, &k, &k, &base)?.num_iterations,
                ransac_essential_5pt(&e1, &e2, &k, &k, &lo)?.num_iterations,
            ),
        ] {
            assert!(plain > start, "{name} seed {seed}: {plain} draws");
            assert_eq!(polished, start, "{name} seed {seed}");
        }
    }
    Ok(())
}

/// A run that stops before the start draw is polished once, when sampling
/// stops: a short run is never left unpolished. The budget is far above the
/// start draw, so only the adaptive stop ends these runs before LO could run
/// during sampling.
#[test]
fn lo_ransac_polishes_a_short_run_once_sampling_stops() -> Result<(), TwoViewError> {
    let (x1, x2) = two_view_with_outliers(270, 30, 1.0, 7);
    for seed in 0..3 {
        let base = RansacParams {
            // Three times the noise: a minimal model keeps most inliers, so
            // the adaptive stop ends the run before the start draw.
            threshold: 3.0,
            min_inliers: 8,
            max_iterations: 2000,
            confidence: 0.99,
            random_seed: Some(seed),
            refit: false,
            auto_refit: false,
        };
        let plain = ransac_fundamental(&x1, &x2, &base)?;
        let polished = ransac_fundamental(
            &x1,
            &x2,
            &RansacParams {
                refit: true,
                ..base
            },
        )?;
        assert!(
            plain.num_iterations < crate::ransac::engine::lo::EARLY_LO_START_DRAWS,
            "seed {seed}: the run must stop before LO can start ({} draws)",
            plain.num_iterations
        );
        assert_eq!(polished.num_iterations, plain.num_iterations, "seed {seed}");
        assert!(
            polished.inlier_count > plain.inlier_count,
            "seed {seed}: {} vs {}",
            polished.inlier_count,
            plain.inlier_count
        );
    }
    Ok(())
}

fn assert_same_fit(a: &RansacResult<Mat3F64>, b: &RansacResult<Mat3F64>) {
    assert_eq!(
        a.model.to_cols_array().map(f64::to_bits),
        b.model.to_cols_array().map(f64::to_bits)
    );
    assert_eq!(a.inliers, b.inliers);
    assert_eq!(a.residual_sum.to_bits(), b.residual_sum.to_bits());
    assert_eq!(a.num_iterations, b.num_iterations);
    assert_eq!(a.termination_reason, b.termination_reason);
}

/// Each `_with_rng` entry point fed `StdRng::seed_from_u64(s)` returns
/// exactly what its seeded twin returns for `random_seed: Some(s)`.
#[test]
fn with_rng_matches_seeded_two_view() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let k_inv = sc.k.inverse();
    let normalize = |x: &[Vec2F64]| -> Vec<Vec2F64> {
        x.iter()
            .map(|p| {
                let r = k_inv * Vec3F64::new(p.x, p.y, 1.0);
                Vec2F64::new(r.x / r.z, r.y / r.z)
            })
            .collect()
    };
    let (n1, n2) = (normalize(&sc.x1), normalize(&sc.x2));
    let plane = noisy_plane_scene(987_654_321);
    for seed in 0..4u64 {
        let p = RansacParams {
            random_seed: Some(seed),
            ..RansacParams::default()
        };
        let pn = RansacParams {
            threshold: 1.0 / 500.0,
            ..p
        };
        let rng = || StdRng::seed_from_u64(seed);
        assert_same_fit(
            &ransac_fundamental(&sc.x1, &sc.x2, &p)?,
            &ransac_fundamental_with_rng(&sc.x1, &sc.x2, &p, &mut rng())?,
        );
        assert_same_fit(
            &ransac_fundamental_8point(&sc.x1, &sc.x2, &p)?,
            &ransac_fundamental_8point_with_rng(&sc.x1, &sc.x2, &p, &mut rng())?,
        );
        assert_same_fit(
            &ransac_essential_5pt(&sc.x1, &sc.x2, &sc.k, &sc.k, &p)?,
            &ransac_essential_5pt_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &p, &mut rng())?,
        );
        assert_same_fit(
            &ransac_essential_5pt_normalized(&n1, &n2, &pn)?,
            &ransac_essential_5pt_normalized_with_rng(&n1, &n2, &pn, &mut rng())?,
        );
        assert_same_fit(
            &ransac_homography(&plane.x1, &plane.x2, &p)?,
            &ransac_homography_with_rng(&plane.x1, &plane.x2, &p, &mut rng())?,
        );
    }
    Ok(())
}

/// Two exact planar motions: 32 matches shifted by (40, 0) px, then 33 shifted
/// by (-40, 10) px. No match fits both.
fn two_motion_scene() -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let mut lcg = 11u64;
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for i in 0..65 {
        let a = Vec2F64::new(lcg_next(&mut lcg) * 1000.0, lcg_next(&mut lcg) * 800.0);
        let shift = if i < 32 {
            Vec2F64::new(40.0, 0.0)
        } else {
            Vec2F64::new(-40.0, 10.0)
        };
        x1.push(a);
        x2.push(a + shift);
    }
    (x1, x2)
}

/// A model below `min_inliers` does not stop sampling. Here the 32-match
/// motion tightened the cap at confidence 0.5 before the 33-match one was
/// drawn, and 9 of these 24 seeds failed, with `refit` on and off; every
/// seed now finds the 33-match motion.
#[test]
fn homography_keeps_sampling_while_the_best_model_is_below_min_inliers() {
    let (x1, x2) = two_motion_scene();
    for refit in [false, true] {
        for seed in 0..24u64 {
            let params = RansacParams {
                random_seed: Some(seed),
                min_inliers: 33,
                confidence: 0.5,
                threshold: 1.0,
                refit,
                ..RansacParams::DEFAULT_HOMOGRAPHY
            };
            let res = ransac_homography(&x1, &x2, &params)
                .unwrap_or_else(|e| panic!("refit={refit} seed={seed}: {e:?}"));
            assert_eq!(res.inlier_count, 33, "refit={refit} seed={seed}");
            assert!(res.inliers[32..].iter().all(|&b| b));
        }
    }
}

/// `params.random_seed` plays no part once an RNG is injected.
#[test]
fn with_rng_ignores_random_seed_two_view() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let params = RansacParams {
        random_seed: None,
        ..RansacParams::default()
    };
    let run =
        || ransac_fundamental_with_rng(&sc.x1, &sc.x2, &params, &mut StdRng::seed_from_u64(7));
    assert_same_fit(&run()?, &run()?);
    Ok(())
}

#[test]
fn with_rng_accepts_other_rng_two_view() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let res = ransac_fundamental_with_rng(&sc.x1, &sc.x2, &RansacParams::default(), &mut rng)?;
    assert!(res.inlier_count >= 90, "only {} inliers", res.inlier_count);
    assert_ne!(
        rng.0, 0x9E37_79B9_7F4A_7C15,
        "the injected RNG was not used"
    );
    Ok(())
}

/// The same injected seed gives the same pose and mask.
#[test]
fn estimate_with_rng_is_deterministic() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let est = TwoViewEstimator::default();
    let run = || est.estimate_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &mut StdRng::seed_from_u64(3));
    let (a, b) = (run()?, run()?);
    assert_eq!(
        a.rotation.to_cols_array().map(f64::to_bits),
        b.rotation.to_cols_array().map(f64::to_bits)
    );
    assert_eq!(
        a.translation.to_array().map(f64::to_bits),
        b.translation.to_array().map(f64::to_bits)
    );
    assert_eq!(a.inliers, b.inliers);
    Ok(())
}

/// An [`EpipolarSolver`] that implements only `estimate`.
struct CountingSolver {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    inner: Fundamental7ptSolver,
}

impl EpipolarSolver for CountingSolver {
    fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<EpipolarFit, TwoViewError> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.estimate(x1, x2, k1, k2)
    }
}

/// A custom solver without an `estimate_with_rng` override still runs, once,
/// through its own `estimate`.
#[test]
fn estimate_with_rng_falls_back_to_a_custom_solvers_estimate() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let est = TwoViewEstimator::builder()
        .epipolar_solver(CountingSolver {
            calls: calls.clone(),
            inner: Fundamental7ptSolver::default(),
        })
        .build();
    let res = est.estimate_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &mut StdRng::seed_from_u64(3))?;
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert!(res.inliers.iter().filter(|&&b| b).count() >= 90);
    Ok(())
}

/// RANSAC settings with few enough draws that the winning mask depends on the
/// seed, so a test can tell which RNG an estimator drew from. The threshold
/// is fixed at 1 px: at the 0.5 px default every seed finds the same mask on
/// these scenes. The confidence is fixed at 0.9999 so the adaptive bound
/// stops some runs early; at the default 0.999999 both seeds of the essential
/// case run all 30 draws and agree.
fn seed_sensitive(random_seed: Option<u64>) -> RansacParams {
    RansacParams {
        max_iterations: 30,
        threshold: 1.0,
        refit: false,
        random_seed,
        confidence: 0.9999,
        ..RansacParams::default()
    }
}

/// With 15 inliers, inner LO anneals directly (too few to subsample),
/// but DEGENSAC can still draw homographies. The injected RNG therefore
/// detects recovery even when no candidate changes the returned matrix.
#[test]
fn only_full_f_refinement_draws_degensac_samples() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    for solve in [
        ransac_fundamental_with_rng::<ChaCha12Rng>,
        ransac_fundamental_8point_with_rng::<ChaCha12Rng>,
    ] {
        let position = |max_iterations, refit, auto_refit| -> Result<_, TwoViewError> {
            let mut rng = ChaCha12Rng::seed_from_u64(4);
            let params = RansacParams {
                max_iterations,
                threshold: 10.0,
                refit,
                auto_refit,
                ..RansacParams::DEFAULT
            };
            let fit = solve(&sc.x1[..15], &sc.x2[..15], &params, &mut rng)?;
            assert_eq!(fit.inlier_count, 15);
            Ok(rng.get_word_pos())
        };
        for cap in [50, 51, 150, 151] {
            let raw = position(cap, false, false)?;
            let full = position(cap, true, false)?;
            assert!(full > raw);
            assert_eq!(
                position(cap, true, true)?,
                if cap <= 150 { raw } else { full }
            );
        }
    }
    Ok(())
}

/// Each built-in solver's `estimate_with_rng` draws from the injected RNG:
/// it returns what its `_with_rng` RANSAC returns for that RNG, not what its
/// own seed gives.
#[test]
fn built_in_solvers_draw_from_the_injected_rng() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let own = seed_sensitive(Some(99));
    let rng = || StdRng::seed_from_u64(5);
    let cases: [(&dyn EpipolarSolver, Vec<bool>, Vec<bool>); 3] = [
        (
            &Fundamental7ptSolver { ransac: own },
            ransac_fundamental_with_rng(&sc.x1, &sc.x2, &own, &mut rng())?.inliers,
            ransac_fundamental(&sc.x1, &sc.x2, &own)?.inliers,
        ),
        (
            &Fundamental8ptSolver { ransac: own },
            ransac_fundamental_8point_with_rng(&sc.x1, &sc.x2, &own, &mut rng())?.inliers,
            ransac_fundamental_8point(&sc.x1, &sc.x2, &own)?.inliers,
        ),
        (
            &EssentialNister5ptSolver { ransac: own },
            ransac_essential_5pt_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &own, &mut rng())?.inliers,
            ransac_essential_5pt(&sc.x1, &sc.x2, &sc.k, &sc.k, &own)?.inliers,
        ),
    ];
    for (i, (solver, injected, seeded)) in cases.into_iter().enumerate() {
        assert_ne!(
            injected, seeded,
            "solver {i}: the scene does not tell the RNGs apart"
        );
        let fit = solver.estimate_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &mut rng())?;
        assert_eq!(fit.inliers, injected, "solver {i} ignored the injected RNG");
    }
    Ok(())
}

/// `estimate_with_rng` seeds the epipolar arm with the first child
/// `ChaCha12Rng` drawn from the caller's RNG.
#[test]
fn estimate_with_rng_seeds_the_epipolar_arm_from_the_injected_rng() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let own = seed_sensitive(Some(99));
    let est = TwoViewEstimator::builder()
        .epipolar_solver(Fundamental7ptSolver { ransac: own })
        .build();
    let mut parent = StdRng::seed_from_u64(5);
    let mut epipolar = ChaCha12Rng::from_rng(&mut parent);
    let expected = ransac_fundamental_with_rng(&sc.x1, &sc.x2, &own, &mut epipolar)?.inliers;
    assert_ne!(
        expected,
        ransac_fundamental(&sc.x1, &sc.x2, &own)?.inliers,
        "the scene does not tell the RNGs apart"
    );
    let res = est.estimate_with_rng(&sc.x1, &sc.x2, &sc.k, &sc.k, &mut StdRng::seed_from_u64(5))?;
    assert!(matches!(res.model, TwoViewModel::Fundamental(_)));
    assert_eq!(res.inliers, expected);
    Ok(())
}

/// `estimate_with_rng` seeds the homography arm with the second child
/// `ChaCha12Rng` drawn from the caller's RNG, not with the arm's configured
/// seed. With an inlier ratio of 0.5 the homography wins on this plane.
#[test]
fn estimate_with_rng_seeds_the_homography_arm_from_the_injected_rng() -> Result<(), TwoViewError> {
    let s = plane_scene(2, 4.0, Vec3F64::new(-0.4, 0.05, 0.02), 0.2);
    let own = seed_sensitive(Some(99));
    let est = TwoViewEstimator::builder()
        .epipolar_solver(Fundamental7ptSolver { ransac: own })
        .homography_ransac(own)
        .homography_inlier_ratio(0.5)
        .build();
    let mut parent = StdRng::seed_from_u64(5);
    let _epipolar = ChaCha12Rng::from_rng(&mut parent);
    let mut homography = ChaCha12Rng::from_rng(&mut parent);
    let expected =
        ransac_homography_for_model_selection_with_rng(&s.x1, &s.x2, &own, &mut homography)?;
    assert_ne!(
        expected.inliers,
        ransac_homography_for_model_selection(&s.x1, &s.x2, &own)?.inliers,
        "the scene does not tell the RNGs apart"
    );
    let res = est.estimate_with_rng(&s.x1, &s.x2, &s.k, &s.k, &mut StdRng::seed_from_u64(5))?;
    let TwoViewModel::Homography(h) = res.model else {
        panic!("the homography did not win: {:?}", res.model);
    };
    assert_eq!(
        h.to_cols_array().map(f64::to_bits),
        expected.model.to_cols_array().map(f64::to_bits)
    );
    Ok(())
}

/// The Ry5 cameras looking at 100 points of the plane z = 3 (in the first
/// camera's frame), with ±0.25 px noise, then 20 uniformly random outliers.
fn planar_scene_with_outliers() -> Ry5Scene {
    let base = ry5_scene_with_outliers();
    let (fx, cx, cy, noise_px) = (500.0_f64, 320.0_f64, 240.0_f64, 0.5_f64);
    let mut lcg: u64 = 98765432109876543;
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    for _ in 0..100 {
        let p1 = Vec3F64::new(
            (lcg_next(&mut lcg) - 0.5) * 4.0,
            (lcg_next(&mut lcg) - 0.5) * 3.0,
            3.0,
        );
        let p2 = base.r * p1 + base.t;
        let mut jitter = || (lcg_next(&mut lcg) - 0.5) * noise_px;
        x1.push(Vec2F64::new(
            p1.x / p1.z * fx + cx + jitter(),
            p1.y / p1.z * fx + cy + jitter(),
        ));
        x2.push(Vec2F64::new(
            p2.x / p2.z * fx + cx + jitter(),
            p2.y / p2.z * fx + cy + jitter(),
        ));
    }
    for _ in 0..20 {
        x1.push(Vec2F64::new(
            lcg_next(&mut lcg) * 640.0,
            lcg_next(&mut lcg) * 480.0,
        ));
        x2.push(Vec2F64::new(
            lcg_next(&mut lcg) * 640.0,
            lcg_next(&mut lcg) * 480.0,
        ));
    }
    Ry5Scene { x1, x2, ..base }
}

/// `a` and `b` are the same result, bit for bit, or the same error.
fn assert_same_result(
    a: &Result<RansacResult<Mat3F64>, TwoViewError>,
    b: &Result<RansacResult<Mat3F64>, TwoViewError>,
    what: &str,
) {
    match (a, b) {
        (Ok(a), Ok(b)) => {
            let bits = |m: &Mat3F64| m.to_cols_array().map(f64::to_bits);
            assert_eq!(bits(&a.model), bits(&b.model), "{what}: model");
            assert_eq!(a.inliers, b.inliers, "{what}: inliers");
            assert_eq!(a.inlier_count, b.inlier_count, "{what}: inlier_count");
            assert_eq!(
                a.residual_sum.to_bits(),
                b.residual_sum.to_bits(),
                "{what}: residual_sum"
            );
            assert_eq!(a.num_iterations, b.num_iterations, "{what}: iterations");
            assert_eq!(a.termination_reason, b.termination_reason, "{what}: reason");
        }
        (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
        _ => panic!("{what}: {a:?} vs {b:?}"),
    }
}

/// Normalized coordinates `K⁻¹ · [u, v, 1]ᵀ` of pixel points.
fn normalized(points: &[Vec2F64], k: &Mat3F64) -> Vec<Vec2F64> {
    let k_inv = k.inverse();
    points
        .iter()
        .map(|p| {
            let h = k_inv * Vec3F64::new(p.x, p.y, 1.0);
            Vec2F64::new(h.x / h.z, h.y / h.z)
        })
        .collect()
}

fn prosac(scores: &[f64]) -> Guidance<'_> {
    Guidance {
        sampling: Sampling::Prosac(ProsacParams::DEFAULT),
        scores: Some(Scores::LowerIsBetter(scores)),
    }
}

#[test]
fn guided_default_matches_base_for_every_two_view_preset() {
    let s = ry5_scene_with_outliers();
    let plane = planar_scene_with_outliers();
    let (n1, n2) = (normalized(&s.x1, &s.k), normalized(&s.x2, &s.k));
    let g = Guidance::default();
    for seed in 0..3 {
        let with_seed = |p: RansacParams| RansacParams {
            random_seed: Some(seed),
            ..p
        };
        let f = with_seed(RansacParams::DEFAULT);
        assert_same_result(
            &ransac_fundamental(&s.x1, &s.x2, &f),
            &ransac_fundamental_guided(&s.x1, &s.x2, &f, &g),
            "F7",
        );
        assert_same_result(
            &ransac_fundamental_8point(&s.x1, &s.x2, &f),
            &ransac_fundamental_8point_guided(&s.x1, &s.x2, &f, &g),
            "F8",
        );
        let e = with_seed(RansacParams::DEFAULT_ESSENTIAL);
        assert_same_result(
            &ransac_essential_5pt(&s.x1, &s.x2, &s.k, &s.k, &e),
            &ransac_essential_5pt_guided(&s.x1, &s.x2, &s.k, &s.k, &e, &g),
            "E5",
        );
        let en = with_seed(RansacParams::DEFAULT_NORMALIZED);
        assert_same_result(
            &ransac_essential_5pt_normalized(&n1, &n2, &en),
            &ransac_essential_5pt_normalized_guided(&n1, &n2, &en, &g),
            "E5 normalized",
        );
        let h = with_seed(RansacParams::DEFAULT_HOMOGRAPHY);
        let base = ransac_homography(&plane.x1, &plane.x2, &h);
        assert!(
            base.as_ref().is_ok_and(|r| r.inlier_count >= 95),
            "{base:?}"
        );
        assert_same_result(
            &base,
            &ransac_homography_guided(&plane.x1, &plane.x2, &h, &g),
            "H",
        );
    }
}

#[test]
fn only_homography_defaults_to_prosac_with_scores() {
    let plane = planar_scene_with_outliers();
    let scores: Vec<_> = (0..plane.x1.len()).map(|i| i as f64).collect();
    let automatic = Guidance {
        scores: Some(Scores::LowerIsBetter(&scores)),
        ..Guidance::default()
    };
    let (a, b) = (&plane.x1, &plane.x2);
    let fit =
        |g: &Guidance<'_>| ransac_homography_guided(a, b, &RansacParams::DEFAULT_HOMOGRAPHY, g);
    let ranked = fit(&prosac(&scores));
    assert!(ranked.is_ok());
    assert_same_result(&ranked, &fit(&automatic), "scored H");
    let uniform = Guidance {
        sampling: Sampling::Uniform,
        ..automatic
    };
    for result in [
        fit(&uniform),
        ransac_fundamental_guided(a, b, &RansacParams::DEFAULT, &automatic),
        ransac_essential_5pt_normalized_guided(a, b, &RansacParams::DEFAULT_NORMALIZED, &automatic),
    ] {
        assert!(matches!(
            result,
            Err(TwoViewError::Guidance(
                crate::ransac::GuidanceError::UnexpectedScores
            ))
        ));
    }
}

#[test]
fn prosac_ranks_inliers_first_and_recovers_the_scene() {
    let s = ry5_scene_with_outliers();
    let scores: Vec<f64> = (0..s.x1.len()).map(|i| i as f64).collect();
    let budget = |p: RansacParams| RansacParams {
        max_iterations: 50,
        ..p
    };
    let f = ransac_fundamental_guided(
        &s.x1,
        &s.x2,
        &budget(RansacParams::DEFAULT),
        &prosac(&scores),
    )
    .unwrap();
    assert!(f.inlier_count >= 95, "F: {}", f.inlier_count);
    let e = ransac_essential_5pt_guided(
        &s.x1,
        &s.x2,
        &s.k,
        &s.k,
        &budget(RansacParams::DEFAULT_ESSENTIAL),
        &prosac(&scores),
    )
    .unwrap();
    assert!(e.inlier_count >= 95, "E: {}", e.inlier_count);
}

#[test]
fn guided_rng_replays_seeded_prosac() {
    let scene = ry5_scene_with_outliers();
    let plane = planar_scene_with_outliers();
    let g = Guidance {
        sampling: Sampling::Prosac(ProsacParams::DEFAULT),
        scores: None,
    };
    let f = RansacParams::DEFAULT;
    let e = RansacParams::DEFAULT_ESSENTIAL;
    let h = RansacParams::DEFAULT_HOMOGRAPHY;
    let rng = || StdRng::seed_from_u64(0);
    let (a, b, k) = (&scene.x1, &scene.x2, &scene.k);
    let (na, nb) = (normalized(a, k), normalized(b, k));
    let mut supplied = rng();
    let ignored_seed = RansacParams {
        random_seed: Some(100),
        ..f
    };
    assert_same_result(
        &ransac_fundamental_guided(a, b, &f, &g),
        &ransac_fundamental_guided_with_rng(a, b, &ignored_seed, &g, &mut supplied),
        "F7",
    );
    assert_ne!(
        rand::Rng::next_u64(&mut supplied),
        rand::Rng::next_u64(&mut rng())
    );
    assert_same_result(
        &ransac_fundamental_8point_guided(a, b, &f, &g),
        &ransac_fundamental_8point_guided_with_rng(a, b, &f, &g, &mut rng()),
        "F8",
    );
    assert_same_result(
        &ransac_essential_5pt_guided(a, b, k, k, &e, &g),
        &ransac_essential_5pt_guided_with_rng(a, b, k, k, &e, &g, &mut rng()),
        "E",
    );
    assert_same_result(
        &ransac_essential_5pt_normalized_guided(&na, &nb, &e, &g),
        &ransac_essential_5pt_normalized_guided_with_rng(&na, &nb, &e, &g, &mut rng()),
        "normalized E",
    );
    assert_same_result(
        &ransac_homography_guided(&plane.x1, &plane.x2, &h, &g),
        &ransac_homography_guided_with_rng(&plane.x1, &plane.x2, &h, &g, &mut rng()),
        "H",
    );
}

#[test]
fn presorted_prosac_matches_explicit_ranking() {
    let scene = ry5_scene_with_outliers();
    let plane = planar_scene_with_outliers();
    let scores: Vec<_> = (0..scene.x1.len()).map(|i| i as f64).collect();
    let ranked = prosac(&scores);
    let ordered = Guidance {
        scores: None,
        ..ranked
    };
    let f = RansacParams::DEFAULT;
    let e = RansacParams::DEFAULT_ESSENTIAL;
    let h = RansacParams::DEFAULT_HOMOGRAPHY;
    for solve in [ransac_fundamental_guided, ransac_fundamental_8point_guided] {
        assert_same_result(
            &solve(&scene.x1, &scene.x2, &f, &ordered),
            &solve(&scene.x1, &scene.x2, &f, &ranked),
            "F",
        );
    }
    let essential = |g: &Guidance<'_>| {
        ransac_essential_5pt_guided(&scene.x1, &scene.x2, &scene.k, &scene.k, &e, g)
    };
    assert_same_result(&essential(&ordered), &essential(&ranked), "E");
    assert_same_result(
        &ransac_homography_guided(&plane.x1, &plane.x2, &h, &ordered),
        &ransac_homography_guided(&plane.x1, &plane.x2, &h, &ranked),
        "H",
    );
}

#[test]
fn prosac_with_reversed_scores_still_terminates_with_a_result_or_failure() {
    let s = ry5_scene_with_outliers();
    let scores: Vec<f64> = (0..s.x1.len()).map(|i| -(i as f64)).collect();
    for max_iterations in [10, 100, 1000] {
        let params = RansacParams {
            max_iterations,
            ..RansacParams::DEFAULT
        };
        let res = ransac_fundamental_guided(&s.x1, &s.x2, &params, &prosac(&scores));
        assert!(
            matches!(res, Ok(_) | Err(TwoViewError::RansacFailure)),
            "{res:?}"
        );
    }
}

#[test]
fn two_view_cap_takes_lambda_from_the_plan() {
    let scores = vec![0.0; 120];
    let params = RansacParams {
        max_iterations: 10_000,
        confidence: 0.999_999,
        ..RansacParams::DEFAULT
    };
    for (lambda, stop) in [(0.0, 45), (0.25, 199), (1.0, 45)] {
        let guidance = Guidance {
            sampling: Sampling::Prosac(ProsacParams {
                uniform_fraction: lambda,
                ..ProsacParams::DEFAULT
            }),
            scores: Some(Scores::LowerIsBetter(&scores)),
        };
        let plan = SamplerPlan::new(&guidance, 120, 7, None).unwrap();
        let mut cap = two_view_cap(&params, 120, 7, &plan);
        cap.on_new_best(100, 1);
        assert!(!cap.done(stop - 1) && cap.done(stop), "lambda {lambda}");
    }
}

/// A run whose best model never reaches `min_inliers` fails, but it need
/// not have used its whole budget: here full support (all 10 matches) stops
/// the loop after the first draws. Failed runs therefore report no
/// iteration count, rather than the budget.
#[test]
fn failure_can_stop_before_the_budget() {
    let s = ry5_scene_with_outliers();
    let (x1, x2) = (&s.x1[..10], &s.x2[..10]);
    let params = RansacParams {
        max_iterations: 1000,
        min_inliers: 15,
        threshold: 2.0,
        ..RansacParams::DEFAULT
    };
    assert!(matches!(
        ransac_fundamental(x1, x2, &params),
        Err(TwoViewError::RansacFailure)
    ));
}

#[test]
fn guided_rejects_bad_scores() {
    let s = ry5_scene_with_outliers();
    let scores = [0.1, 0.2, 0.3];
    let res = ransac_fundamental_guided(&s.x1, &s.x2, &RansacParams::DEFAULT, &prosac(&scores));
    assert!(
        matches!(
            res,
            Err(TwoViewError::Guidance(
                GuidanceError::ScoresLengthMismatch {
                    expected: 120,
                    got: 3
                }
            ))
        ),
        "{res:?}"
    );
}

#[test]
fn guided_zero_budget_does_not_panic() {
    let s = ry5_scene_with_outliers();
    let scores: Vec<f64> = (0..s.x1.len()).map(|i| i as f64).collect();
    let params = RansacParams {
        max_iterations: 0,
        ..RansacParams::DEFAULT
    };
    let base = ransac_fundamental(&s.x1, &s.x2, &params);
    let guided = ransac_fundamental_guided(&s.x1, &s.x2, &params, &prosac(&scores));
    assert_eq!(
        std::mem::discriminant(&base),
        std::mem::discriminant(&guided)
    );
    assert_eq!(format!("{:?}", base.err()), format!("{:?}", guided.err()));
}

// -------- points3d belong to the returned pose (#1949) --------

/// Mean pixel error of `points` (camera-1 coordinates) projected into both
/// cameras through `k` and the pose `(r, t)`, against the matches at
/// `indices`.
fn mean_reprojection_px(
    points: &[Vec3F64],
    indices: &[usize],
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    k: &Mat3F64,
    r: &Mat3F64,
    t: &Vec3F64,
) -> f64 {
    let project = |p: Vec3F64| {
        let q = *k * p;
        Vec2F64::new(q.x / q.z, q.y / q.z)
    };
    let total: f64 = points
        .iter()
        .zip(indices)
        .map(|(&p, &i)| {
            let e1 = project(p) - x1[i];
            let e2 = project(*r * p + *t) - x2[i];
            0.5 * (e1.length() + e2.length())
        })
        .sum();
    total / points.len() as f64
}

/// Returns its input pose with the translation reversed, which puts every
/// point behind one of the cameras.
struct BehindRefiner;

impl PoseRefiner for BehindRefiner {
    fn refine(&self, r: Mat3F64, t: Vec3F64, _ctx: &RefineContext<'_>) -> (Mat3F64, Vec3F64) {
        (r, -t)
    }
}

/// Each pose a refiner was given, with the pose it returned.
type RefinedPoses = Vec<((Mat3F64, Vec3F64), (Mat3F64, Vec3F64))>;

/// The default refiner, recording each pose it is given (a cheirality vote's
/// pose before refinement) and what it returns.
#[derive(Default)]
struct RecordingRefiner {
    inner: LmRefiner,
    seen: std::sync::Arc<std::sync::Mutex<RefinedPoses>>,
}

impl PoseRefiner for RecordingRefiner {
    fn refine(&self, r: Mat3F64, t: Vec3F64, ctx: &RefineContext<'_>) -> (Mat3F64, Vec3F64) {
        let refined = self.inner.refine(r, t, ctx);
        if let Ok(mut seen) = self.seen.lock() {
            seen.push(((r, t), refined));
        }
        refined
    }
}

/// On noisy scenes the default refiner moves the pose. `points3d` must then be
/// triangulated with the returned pose, not with the vote's pose before
/// refinement: projected through the returned pose, they must not miss their
/// pixels by more than the points the vote's pose gives.
#[test]
fn points3d_are_triangulated_with_the_refined_pose() -> Result<(), TwoViewError> {
    let mut moved = 0;
    for seed in 0..10 {
        let (x1, x2, _, _, k) = synthetic_two_view(200, 1.0, seed);
        let refiner = RecordingRefiner::default();
        let seen = refiner.seen.clone();
        let estimator = TwoViewEstimator::builder().refiner(refiner).build();
        let result =
            estimator.estimate_with_rng(&x1, &x2, &k, &k, &mut ChaCha12Rng::seed_from_u64(seed))?;
        // The vote's pose the returned pose was refined from.
        let seen = seen.lock().map(|poses| poses.clone()).unwrap_or_default();
        let returned = (result.rotation, result.translation);
        let Some(&(vote_pose, _)) = seen.iter().find(|(_, refined)| *refined == returned) else {
            panic!("seed {seed}: the returned pose is none of the refined poses");
        };
        assert!(!result.points3d.is_empty(), "seed {seed}");
        assert_eq!(result.points3d.len(), result.inlier_indices.len());

        // The points `points3d` held before: triangulated with the vote's pose.
        let k_inv = k.inverse();
        let params = TriangulateParams {
            k1_inv: &k_inv,
            k2_inv: &k_inv,
            config: &estimator.triangulation,
        };
        let (_, old_points, old_indices) = triangulate_inliers(
            &x1,
            &x2,
            &result.inliers,
            &vote_pose.0,
            &vote_pose.1,
            &params,
        );

        let (r, t) = (result.rotation, result.translation);
        let now = mean_reprojection_px(
            &result.points3d,
            &result.inlier_indices,
            &x1,
            &x2,
            &k,
            &r,
            &t,
        );
        let before = mean_reprojection_px(&old_points, &old_indices, &x1, &x2, &k, &r, &t);
        // On these scenes the points of the vote's pose miss by 0.5 px or more
        // through the refined pose, those of the refined pose by under 0.2 px.
        assert!(
            now < 0.5 * before,
            "seed {seed}: {now:.4} px with the refined pose, {before:.4} px with the vote's"
        );
        if rot_err_deg(&r, &vote_pose.0) > 1e-6 || t_err_deg(&t, &vote_pose.1) > 1e-6 {
            moved += 1;
        }
    }
    assert!(moved > 0, "refinement never moved the pose");
    Ok(())
}

/// A refined pose that keeps no point falls back to the vote's pose and its
/// points.
#[test]
fn refined_pose_without_points_keeps_the_vote_pose() -> Result<(), TwoViewError> {
    let (x1, x2, _, _, k) = synthetic_two_view(200, 1.0, 7);
    let estimator = TwoViewEstimator::builder().refiner(BehindRefiner).build();
    let result =
        estimator.estimate_with_rng(&x1, &x2, &k, &k, &mut ChaCha12Rng::seed_from_u64(7))?;
    let k_inv = k.inverse();
    let params = TriangulateParams {
        k1_inv: &k_inv,
        k2_inv: &k_inv,
        config: &estimator.triangulation,
    };
    // The reversed translation keeps no point.
    let (_, behind, _) = triangulate_inliers(
        &x1,
        &x2,
        &result.inliers,
        &result.rotation,
        &(-result.translation),
        &params,
    );
    assert!(behind.is_empty());
    // So the result is the vote's pose with its own points.
    let (_, points, indices) = triangulate_inliers(
        &x1,
        &x2,
        &result.inliers,
        &result.rotation,
        &result.translation,
        &params,
    );
    assert!(!result.points3d.is_empty());
    assert_eq!(result.points3d, points);
    assert_eq!(result.inlier_indices, indices);
    Ok(())
}
