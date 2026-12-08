use super::ransac::*;
use super::*;
use crate::ransac::engine::draft::{
    set_draft_for_test, take_last_sprt_stats, DraftFlags, VerifierKind,
};
use crate::ransac::engine::{ChunkWalk, PointResidual, Problem, Scorer, Workspace};
use crate::ransac::residuals::{coeffs, sampson, split_xy, transfer, Coeffs, Soa};
use crate::ransac::test_rng::XorShift;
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

#[test]
fn test_ransac_confidence_monotonically_increases_adaptive_cap() {
    let low = crate::ransac::engine::adaptive_max_iters(25, 100, 7, 0.99, 1_000_000);
    let high = crate::ransac::engine::adaptive_max_iters(25, 100, 7, 0.999_999, 1_000_000);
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
/// returns the epipolar pose. On the MH01 matches the minimal-sample
/// homography of seed 2, forced to win, ends in `AmbiguousCheirality`.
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
                threshold: 4.0,
                random_seed: Some(2),
                refit: false,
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

/// The draft verifier arms, in the order the knob lists them.
const VERIFIER_KINDS: [VerifierKind; 5] = [
    VerifierKind::None,
    VerifierKind::Wald,
    VerifierKind::ChumMatas,
    VerifierKind::Adaptive,
    VerifierKind::AdaptiveTimed,
];

/// Draft flags selecting `verifier`, with or without the corrected stop.
fn draft(verifier: VerifierKind, corrected_termination: bool) -> Option<DraftFlags> {
    Some(DraftFlags {
        verifier,
        corrected_termination,
        fixed_draws: false,
    })
}

/// `n_inliers` matches under a fixed homography with uniform ±`noise_px`
/// noise, then `n_outliers` uniformly random matches.
fn homography_with_outliers(
    n_inliers: usize,
    n_outliers: usize,
    noise_px: f64,
    seed: u64,
) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let h = Mat3F64::from_cols(
        Vec3F64::new(1.1, 0.05, 1e-4),
        Vec3F64::new(-0.04, 0.95, 2e-4),
        Vec3F64::new(12.0, -7.0, 1.0),
    );
    let mut lcg = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || lcg_next(&mut lcg);
    let (mut x1, mut x2) = (Vec::new(), Vec::new());
    for _ in 0..n_inliers {
        let p = Vec3F64::new(next() * 640.0, next() * 480.0, 1.0);
        let q = h * p;
        x1.push(Vec2F64::new(p.x, p.y));
        x2.push(Vec2F64::new(
            q.x / q.z + (next() - 0.5) * 2.0 * noise_px,
            q.y / q.z + (next() - 0.5) * 2.0 * noise_px,
        ));
    }
    for _ in 0..n_outliers {
        x1.push(Vec2F64::new(next() * 640.0, next() * 480.0));
        x2.push(Vec2F64::new(next() * 640.0, next() * 480.0));
    }
    (x1, x2)
}

/// Intersection over union of two inlier masks.
fn mask_overlap(a: &[bool], b: &[bool]) -> f64 {
    let both = a.iter().zip(b).filter(|&(&x, &y)| x && y).count();
    let either = a.iter().zip(b).filter(|&(&x, &y)| x || y).count();
    both as f64 / either.max(1) as f64
}

/// `(residual support, scorer support)` of `models` candidates of minimal
/// fits; every second sample is drawn from the first `inliers` matches only,
/// so strong models are compared as well as random ones.
fn residual_and_scorer_supports<P, Sc>(
    problem: &mut P,
    scorer: &mut Sc,
    thresh_sq: f64,
    inliers: usize,
    models: usize,
) -> Vec<(usize, usize)>
where
    P: PointResidual<Model = Mat3F64>,
    Sc: Scorer<P>,
{
    let n = problem.num_observations();
    let mut rng = StdRng::seed_from_u64(3);
    let mut sample = vec![0; problem.sample_size()];
    let mut ws = Workspace::new(vec![false; n]);
    let mut supports = Vec::with_capacity(models);
    let mut draws = 0usize;
    while supports.len() < models {
        let population = if draws.is_multiple_of(2) { inliers } else { n };
        draws += 1;
        crate::ransac::sample_distinct_indices(&mut rng, population, &mut sample);
        if !problem.check_sample(&sample) {
            continue;
        }
        problem.fit_minimal(&sample);
        for model in problem.candidates() {
            if supports.len() == models {
                break;
            }
            let residual_of = problem.residual_fn(model);
            for i in 0..n {
                assert_eq!(
                    residual_of(i).to_bits(),
                    problem.residual(model, i).to_bits()
                );
            }
            let by_residual = (0..n)
                .filter(|&i| problem.residual(model, i) <= thresh_sq)
                .count();
            let by_scorer = scorer.score_full(problem, model, &mut ws).support;
            supports.push((by_residual, by_scorer));
        }
    }
    supports
}

/// Each preset's per-point residual is the quantity its scorer compares with
/// `thresh_sq`: on 50 minimal-fit candidates of a half-outlier scene, the
/// inclusive residual test counts exactly the scorer's support.
#[test]
fn point_residual_matches_scorer_support() -> Result<(), TwoViewError> {
    const N: usize = 400;
    const MODELS: usize = 50;
    let (x1, x2) = two_view_with_outliers(N / 2, N / 2, 0.3, 21);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N / 2, 0.5, 22);
    let (threshold, h_threshold) = (1.0, 2.0);

    let mut f7 = FundamentalProblem::<7>::new(&x1, &x2, threshold);
    let f7 = residual_and_scorer_supports(
        &mut f7,
        &mut SampsonScorer,
        threshold * threshold,
        N / 2,
        MODELS,
    );
    let mut e = EssentialProblem::new_pixel(&x1, &x2, &k, &k, threshold)?;
    let e = residual_and_scorer_supports(
        &mut e,
        &mut EssentialSampsonScorer,
        threshold * threshold,
        N / 2,
        MODELS,
    );
    let mut h = HomographyProblem::new(&h1, &h2, h_threshold);
    let h = residual_and_scorer_supports(
        &mut h,
        &mut TransferScorer,
        h_threshold * h_threshold,
        N / 2,
        MODELS,
    );
    for (name, supports) in [("F7", f7), ("E", e), ("H", h)] {
        assert_eq!(supports.len(), MODELS);
        assert!(
            supports.iter().any(|&(_, s)| s >= N / 4),
            "{name}: no strong model among the candidates"
        );
        for (by_residual, by_scorer) in supports {
            assert_eq!(by_residual, by_scorer, "{name}");
        }
    }
    Ok(())
}

/// Every draft verifier, with and without the corrected stop, recovers the
/// true inliers of a half-outlier scene with F7, E and H. `verifier=none`
/// returns exactly the run without the knob, and the verifiers with an SPRT
/// history record their statistics.
#[test]
fn every_verifier_recovers_the_synthetic_model() -> Result<(), TwoViewError> {
    const N: usize = 400;
    let (x1, x2) = two_view_with_outliers(N / 2, N / 2, 0.3, 31);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N / 2, 0.5, 32);
    let truth: Vec<bool> = (0..N).map(|i| i < N / 2).collect();
    let epipolar = RansacParams {
        threshold: 1.0,
        random_seed: Some(0),
        ..RansacParams::DEFAULT
    };
    let homography = RansacParams {
        threshold: 2.0,
        ..epipolar
    };
    type Run<'a> = &'a dyn Fn() -> Result<RansacResult<Mat3F64>, TwoViewError>;
    let presets: [(&str, Run<'_>); 3] = [
        ("F7", &|| ransac_fundamental(&x1, &x2, &epipolar)),
        ("E", &|| ransac_essential_5pt(&x1, &x2, &k, &k, &epipolar)),
        ("H", &|| ransac_homography(&h1, &h2, &homography)),
    ];
    for (name, run) in presets {
        set_draft_for_test(None);
        let unset = run()?;
        for corrected in [false, true] {
            for kind in VERIFIER_KINDS {
                set_draft_for_test(draft(kind, corrected));
                let fit = run();
                let stats = take_last_sprt_stats();
                set_draft_for_test(None);
                let fit = fit?;
                let overlap = mask_overlap(&fit.inliers, &truth);
                assert!(
                    overlap >= 0.9,
                    "{name} {kind:?} corrected {corrected}: overlap {overlap}"
                );
                match kind {
                    VerifierKind::None => {
                        assert_same_fit(&fit, &unset);
                        assert!(stats.is_none());
                    }
                    VerifierKind::Wald => assert!(stats.is_none()),
                    _ => assert!(
                        stats.is_some_and(|s| s.models_verified > 0),
                        "{name} {kind:?}: {stats:?}"
                    ),
                }
            }
        }
    }
    set_draft_for_test(None);
    Ok(())
}

/// An explicit `verifier=none` returns, field by field, what every two-view
/// preset returns without the draft knob.
#[test]
fn draft_unset_matches_main() -> Result<(), TwoViewError> {
    let sc = ry5_scene_with_outliers();
    let plane = noisy_plane_scene(987_654_321);
    let p = RansacParams::default();
    type Run<'a> = &'a dyn Fn() -> Result<RansacResult<Mat3F64>, TwoViewError>;
    let presets: [Run<'_>; 4] = [
        &|| ransac_fundamental(&sc.x1, &sc.x2, &p),
        &|| ransac_fundamental_8point(&sc.x1, &sc.x2, &p),
        &|| ransac_essential_5pt(&sc.x1, &sc.x2, &sc.k, &sc.k, &p),
        &|| ransac_homography(&plane.x1, &plane.x2, &p),
    ];
    for run in presets {
        set_draft_for_test(None);
        let unset = run()?;
        set_draft_for_test(draft(VerifierKind::None, false));
        let explicit = run();
        set_draft_for_test(None);
        let explicit = explicit?;
        assert_same_fit(&explicit, &unset);
        assert_eq!(explicit.inlier_count, unset.inlier_count);
    }
    Ok(())
}

/// Checks, for 30 candidates of minimal fits (every second sample drawn from
/// the first `inliers` matches), that a full SPRT walk writes exactly
/// `PointResidual::residual`'s bits, through the dispatched walk and the
/// portable loop.
fn assert_walk_writes_point_residuals<P>(name: &str, problem: &mut P, inliers: usize)
where
    P: PointResidual<Model = Mat3F64>,
{
    use crate::ransac::engine::full_walk_residuals;
    let n = problem.num_observations();
    let mut rng = StdRng::seed_from_u64(5);
    let mut sample = vec![0; problem.sample_size()];
    let (mut models, mut draws) = (0usize, 0usize);
    while models < 30 {
        let population = if draws.is_multiple_of(2) { inliers } else { n };
        draws += 1;
        crate::ransac::sample_distinct_indices(&mut rng, population, &mut sample);
        if !problem.check_sample(&sample) {
            continue;
        }
        problem.fit_minimal(&sample);
        for model in problem.candidates() {
            let (dispatched, portable) = full_walk_residuals(&*problem, model);
            for i in 0..n {
                let expected = problem.residual(model, i).to_bits();
                assert_eq!(dispatched[i].to_bits(), expected, "{name} point {i}");
                assert_eq!(portable[i].to_bits(), expected, "{name} point {i}");
            }
            models += 1;
        }
    }
}

/// The SPRT walk's residuals are `PointResidual::residual`'s bit for bit
/// for F7, E (pixel) and H, on whichever walk this CPU dispatches to (the
/// AVX2+FMA instance on such x86_64 CPUs) and on the portable loop.
#[test]
fn sprt_walk_writes_point_residuals() -> Result<(), TwoViewError> {
    const N: usize = 400;
    let (x1, x2) = two_view_with_outliers(N / 2, N / 2, 0.3, 21);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N / 2, 0.5, 22);
    let mut f7 = FundamentalProblem::<7>::new(&x1, &x2, 1.0);
    assert_walk_writes_point_residuals("F7", &mut f7, N / 2);
    let mut e = EssentialProblem::new_pixel(&x1, &x2, &k, &k, 1.0)?;
    assert_walk_writes_point_residuals("E", &mut e, N / 2);
    let mut h = HomographyProblem::new(&h1, &h2, 2.0);
    assert_walk_writes_point_residuals("H", &mut h, N / 2);
    Ok(())
}

/// `count` candidates of minimal fits; every second sample is drawn from the
/// first `inliers` matches only, so strong models are among them.
fn minimal_candidates<P>(problem: &mut P, inliers: usize, count: usize) -> Vec<P::Model>
where
    P: Problem,
{
    let n = problem.num_observations();
    let mut rng = StdRng::seed_from_u64(7);
    let mut sample = vec![0; problem.sample_size()];
    let (mut models, mut draws) = (Vec::with_capacity(count), 0usize);
    while models.len() < count {
        let population = if draws.is_multiple_of(2) { inliers } else { n };
        draws += 1;
        crate::ransac::sample_distinct_indices(&mut rng, population, &mut sample);
        if !problem.check_sample(&sample) {
            continue;
        }
        problem.fit_minimal(&sample);
        models.extend(problem.candidates().iter().cloned());
    }
    models.truncate(count);
    models
}

/// Checks that `chunk_inliers` counts, on every chunk of `layout` (the
/// observations in the order `perm`) and on every single position, the
/// observations `score_full` marks there, and that a full `chunk_walk` from
/// `start` counts `score_full`'s support. Chunks run the kernels' complete
/// lane groups, single positions their remainder path. Returns the support.
fn assert_chunks_decide_like_the_scorer<P, Sc>(
    name: &str,
    problem: &P,
    scorer: &mut Sc,
    model: &P::Model,
    (perm, layout): (&[usize], &P::Layout),
    start: usize,
) -> usize
where
    P: ChunkWalk,
    Sc: Scorer<P>,
{
    use crate::ransac::engine::{chunk_walk, WalkOutcome, CHUNK};
    use crate::ransac::residuals::WalkIsa;
    let n = problem.num_observations();
    let mut ws = Workspace::new(vec![false; n]);
    let support = scorer.score_full(problem, model, &mut ws).support;
    let prepared = problem.prepare(model);
    let isa = WalkIsa::detect();
    let marked = |first: usize, end: usize| (first..end).filter(|&p| ws.mask[perm[p]]).count();
    let mut total = 0;
    for first in (0..n).step_by(CHUNK) {
        let end = (first + CHUNK).min(n);
        let k = problem.chunk_inliers(layout, &prepared, isa, first, end);
        assert_eq!(k, marked(first, end), "{name}: chunk {first}..{end}");
        total += k;
    }
    assert_eq!(total, support, "{name}");
    for p in 0..n {
        let k = problem.chunk_inliers(layout, &prepared, isa, p, p + 1);
        assert_eq!(
            k,
            marked(p, p + 1),
            "{name}: position {p}, observation {}",
            perm[p]
        );
    }
    let mut points = 0;
    let outcome = chunk_walk(problem, layout, &prepared, start, None, 0, &mut points);
    assert_eq!(
        outcome,
        WalkOutcome::Accepted { inliers: support },
        "{name}"
    );
    assert_eq!(points, n as u64, "{name}");
    support
}

/// For F7, E (pixel) and H, on 30 candidates of minimal fits each:
/// `chunk_inliers` counts `score_full`'s inliers on every chunk of the walk
/// layout and on every single position, and a full `chunk_walk` counts its
/// support. 403 matches leave a scalar tail in the scorer's pass and a
/// short last chunk. H's SIMD lanes and scalar tail round the transfer
/// error apart, so H is also checked at thresholds on and just below each
/// match's scalar error; F7 and E at each match's Sampson residual and just
/// below it.
#[test]
fn chunk_inliers_match_scorer_support() -> Result<(), TwoViewError> {
    use crate::ransac::engine::VisitOrder;
    const N: usize = 403;
    const MODELS: usize = 30;
    let (x1, x2) = two_view_with_outliers(N / 2, N - N / 2, 0.3, 21);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N - N / 2, 0.5, 22);
    let mut order = VisitOrder::new(N, 0);
    let perm = order.permutation().to_vec();

    let mut f7 = FundamentalProblem::<7>::new(&x1, &x2, 1.0);
    let mut e = EssentialProblem::new_pixel(&x1, &x2, &k, &k, 1.0)?;
    let mut h = HomographyProblem::new(&h1, &h2, 2.0);
    let mut supports = Vec::new();
    let f7_layout = f7.walk_layout(&perm);
    let f7_models = minimal_candidates(&mut f7, N / 2, MODELS);
    for model in &f7_models {
        let start = order.chunk_start();
        let layout = (&perm[..], &f7_layout);
        supports.push((
            "F7",
            assert_chunks_decide_like_the_scorer(
                "F7",
                &f7,
                &mut SampsonScorer,
                model,
                layout,
                start,
            ),
        ));
    }
    let e_layout = e.walk_layout(&perm);
    let e_models = minimal_candidates(&mut e, N / 2, MODELS);
    for model in &e_models {
        let start = order.chunk_start();
        let layout = (&perm[..], &e_layout);
        supports.push((
            "E",
            assert_chunks_decide_like_the_scorer(
                "E",
                &e,
                &mut EssentialSampsonScorer,
                model,
                layout,
                start,
            ),
        ));
    }
    let layout = h.walk_layout(&perm);
    let models = minimal_candidates(&mut h, N / 2, MODELS);
    for model in &models {
        let start = order.chunk_start();
        let layout = (&perm[..], &layout);
        supports.push((
            "H",
            assert_chunks_decide_like_the_scorer(
                "H",
                &h,
                &mut TransferScorer,
                model,
                layout,
                start,
            ),
        ));
    }
    for name in ["F7", "E", "H"] {
        assert!(
            supports.iter().any(|&(m, s)| m == name && s >= N / 4),
            "{name}: no strong model among the candidates"
        );
    }
    for model in models.iter().take(3) {
        let c = coeffs(model);
        for i in 0..N {
            let r = transfer::transfer(&c, h1[i], h2[i]);
            if !r.is_finite() {
                continue;
            }
            for thresh_sq in [r, r.next_down()] {
                h.thresh_sq = thresh_sq;
                let layout = (&perm[..], &layout);
                assert_chunks_decide_like_the_scorer(
                    "H",
                    &h,
                    &mut TransferScorer,
                    model,
                    layout,
                    0,
                );
            }
        }
    }
    // The Sampson kernels' inclusive comparison and their scalar remainder's
    // rounding, at each match's own residual and just below it.
    for model in f7_models.iter().take(2) {
        let c = f7.prepare(model);
        for i in 0..N {
            let r = sampson::sampson(&c, x1[i], x2[i]);
            for thresh_sq in [r, r.next_down()] {
                f7.thresh_sq = thresh_sq;
                let layout = (&perm[..], &f7_layout);
                assert_chunks_decide_like_the_scorer(
                    "F7",
                    &f7,
                    &mut SampsonScorer,
                    model,
                    layout,
                    0,
                );
            }
        }
    }
    for model in e_models.iter().take(2) {
        let c = e.prepare(model);
        for i in 0..N {
            let r = sampson::sampson(&c, x1[i], x2[i]);
            for thresh_sq in [r, r.next_down()] {
                e.thresh_sq = thresh_sq;
                let layout = (&perm[..], &e_layout);
                assert_chunks_decide_like_the_scorer(
                    "E",
                    &e,
                    &mut EssentialSampsonScorer,
                    model,
                    layout,
                    0,
                );
            }
        }
    }
    Ok(())
}

/// A residual kernel's exhaustive and bounded scores.
type FullScore = fn(&Coeffs, Soa<'_>, f64, &mut [bool]) -> (usize, f64);
type BoundedScore = fn(&Coeffs, Soa<'_>, f64, &mut [bool], usize, f64) -> Option<(usize, f64)>;

/// Checks a branch-free scorer epilogue against its reference at
/// `thresh_sq`: the exhaustive score's mask, count and residual-sum bits,
/// and the bounded score against incumbents below, at and above it (the
/// same `None` or `Some`, the same sum bits, and the same mask from the same
/// patterned start, so the same chunks were scored).
fn assert_epilogue_matches_reference(
    name: &str,
    (full, full_reference): (FullScore, FullScore),
    (bounded, bounded_reference): (BoundedScore, BoundedScore),
    c: &Coeffs,
    pts: Soa<'_>,
    thresh_sq: f64,
) {
    let n = pts.len();
    let (mut mask, mut reference) = (vec![false; n], vec![true; n]);
    let got = full(c, pts, thresh_sq, &mut mask);
    let want = full_reference(c, pts, thresh_sq, &mut reference);
    let bits = |(count, sum): (usize, f64)| (count, sum.to_bits());
    assert_eq!(bits(got), bits(want), "{name} at {thresh_sq}");
    assert_eq!(mask, reference, "{name} at {thresh_sq}");
    let (count, sum) = want;
    for (best_count, best_sum) in [
        (0, f64::INFINITY),
        (count.saturating_sub(1), sum),
        (count, sum),
        (count, sum.next_up()),
        (count + 1, 0.0),
        (n / 2, f64::MAX),
    ] {
        mask = (0..n).map(|i| i % 3 == 0).collect();
        reference.clone_from(&mask);
        let got = bounded(c, pts, thresh_sq, &mut mask, best_count, best_sum);
        let want = bounded_reference(c, pts, thresh_sq, &mut reference, best_count, best_sum);
        let at = format!("{name} at {thresh_sq}, incumbent ({best_count}, {best_sum})");
        assert_eq!(got.map(bits), want.map(bits), "{at}");
        assert_eq!(mask, reference, "{at}");
    }
}

/// One two-view problem of [`scorer_epilogues_match_reference`]: its kernels
/// and references, candidate coefficients, preset squared threshold, the
/// thresholds swept per match, and the matches.
struct EpilogueProblem<'a> {
    name: &'a str,
    kernels: ((FullScore, FullScore), (BoundedScore, BoundedScore)),
    candidates: &'a [Coeffs],
    preset: f64,
    sweep: &'a [Vec<f64>],
    matches: (&'a [Vec2F64], &'a [Vec2F64]),
}

/// The two-view scorers' branch-free epilogues return their references'
/// masks, counts and residual-sum bits, and their bounded variants stop at
/// the same chunks, for F7, E (pixel) and H: on 30 candidates of minimal fits
/// at the preset threshold and at fixed ones (zero, infinite, NaN included),
/// and on one candidate at each match's own residual and just below it (for
/// H both its scalar and its SIMD-lane residual). The cases run on the first
/// 400 to 403 matches, so the scalar tail takes every length below the lane
/// width, and on the first 1 to 8, where the tail's residuals make up most of
/// the sum, so its summation order shows in the sum's bits. Both in input
/// order (outliers last) and in a visit order that interleaves inliers and
/// outliers, so the tail sums inliers at ordinary thresholds. The residual
/// sweep covers every match on all 403 and the last four matches of each
/// shorter prefix.
#[test]
fn scorer_epilogues_match_reference() -> Result<(), TwoViewError> {
    use crate::ransac::engine::VisitOrder;
    const N: usize = 403;
    let (x1, x2) = two_view_with_outliers(N / 2, N - N / 2, 0.3, 21);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N - N / 2, 0.5, 22);
    let input: Vec<usize> = (0..N).collect();
    let visit = VisitOrder::new(N, 0).permutation().to_vec();
    // The matches `order` as SoA columns.
    let columns = |a: &[Vec2F64], b: &[Vec2F64], order: &[usize]| {
        let at = |pts: &[Vec2F64], coord: fn(&Vec2F64) -> f64| {
            order.iter().map(|&i| coord(&pts[i])).collect::<Vec<f64>>()
        };
        [
            at(a, |p| p.x),
            at(a, |p| p.y),
            at(b, |p| p.x),
            at(b, |p| p.y),
        ]
    };
    let sampson_kernels: ((FullScore, FullScore), (BoundedScore, BoundedScore)) = (
        (sampson::score_inclusive, sampson::score_inclusive_reference),
        (
            sampson::score_inclusive_bounded,
            sampson::score_inclusive_bounded_reference,
        ),
    );
    let transfer_kernels: ((FullScore, FullScore), (BoundedScore, BoundedScore)) = (
        (
            transfer::score_inclusive,
            transfer::score_inclusive_reference,
        ),
        (
            transfer::score_inclusive_bounded,
            transfer::score_inclusive_bounded_reference,
        ),
    );
    let fixed = [0.0, 0.25, 9.0, 1e4, f64::INFINITY, f64::NAN];

    let mut f7 = FundamentalProblem::<7>::new(&x1, &x2, 1.0);
    let mut e = EssentialProblem::new_pixel(&x1, &x2, &k, &k, 1.0)?;
    let mut h = HomographyProblem::new(&h1, &h2, 2.0);
    let f7_coeffs: Vec<Coeffs> = minimal_candidates(&mut f7, N / 2, 30)
        .iter()
        .map(|m| f7.prepare(m))
        .collect();
    let e_coeffs: Vec<Coeffs> = minimal_candidates(&mut e, N / 2, 30)
        .iter()
        .map(|m| e.prepare(m))
        .collect();
    let h_coeffs: Vec<Coeffs> = minimal_candidates(&mut h, N / 2, 30)
        .iter()
        .map(coeffs)
        .collect();
    // Each match's own residual and the float below it, for the first
    // candidate; for H both the scalar residual and the SIMD-lane one (the
    // match alone in a NaN-padded lane group).
    let own = |r: f64| vec![r, r.next_down()];
    let f7_sweep: Vec<Vec<f64>> = (0..N)
        .map(|i| own(sampson::sampson(&f7_coeffs[0], x1[i], x2[i])))
        .collect();
    let e_sweep: Vec<Vec<f64>> = (0..N)
        .map(|i| own(sampson::sampson(&e_coeffs[0], x1[i], x2[i])))
        .collect();
    let h_sweep: Vec<Vec<f64>> = (0..N)
        .map(|i| {
            let c = &h_coeffs[0];
            let mut padded = [[f64::NAN; 4]; 4];
            for (lane, v) in padded.iter_mut().zip([h1[i].x, h1[i].y, h2[i].x, h2[i].y]) {
                lane[0] = v;
            }
            let [ax, ay, bx, by] = &padded;
            let (_, lane) = transfer::score_inclusive_reference(
                c,
                Soa::new(ax, ay, bx, by),
                f64::INFINITY,
                &mut [false; 4],
            );
            let mut thresholds = own(transfer::transfer(c, h1[i], h2[i]));
            thresholds.extend(own(lane));
            thresholds
        })
        .collect();

    let problems = [
        EpilogueProblem {
            name: "F7",
            kernels: sampson_kernels,
            candidates: &f7_coeffs,
            preset: 1.0,
            sweep: &f7_sweep,
            matches: (&x1, &x2),
        },
        EpilogueProblem {
            name: "E",
            kernels: sampson_kernels,
            candidates: &e_coeffs,
            preset: 1.0,
            sweep: &e_sweep,
            matches: (&x1, &x2),
        },
        EpilogueProblem {
            name: "H",
            kernels: transfer_kernels,
            candidates: &h_coeffs,
            preset: 4.0,
            sweep: &h_sweep,
            matches: (&h1, &h2),
        },
    ];
    for problem in problems {
        let EpilogueProblem {
            name,
            kernels: (full, bounded),
            candidates: all,
            preset,
            sweep,
            matches: (a, b),
        } = problem;
        for (order_name, order) in [("input order", &input), ("visit order", &visit)] {
            let [ax, ay, bx, by] = columns(a, b, order);
            for n in (1..=8).chain(N - 3..=N) {
                let pts = Soa::new(&ax[..n], &ay[..n], &bx[..n], &by[..n]);
                let tag = format!("{name}, {order_name}, {n} matches");
                for c in all {
                    for t in std::iter::once(preset).chain(fixed) {
                        assert_epilogue_matches_reference(&tag, full, bounded, c, pts, t);
                    }
                }
                let swept = if n == N {
                    &order[..]
                } else {
                    &order[n.saturating_sub(4)..n]
                };
                for &t in swept.iter().flat_map(|&i| &sweep[i]) {
                    assert_epilogue_matches_reference(&tag, full, bounded, &all[0], pts, t);
                }
            }
        }
    }
    Ok(())
}

/// A Chum-Matas verifier that never rejects (every design has `epsilon <=
/// delta`, so `A = inf`) returns, bit for bit, what the run without a
/// verifier returns: its visit order does not draw from the run's RNG, so
/// both draw the same minimal samples.
#[test]
fn never_rejecting_sprt_is_paired_with_none() -> Result<(), TwoViewError> {
    use crate::ransac::engine::{set_cm08_for_test, Cm08Params};
    const N: usize = 400;
    let (x1, x2) = two_view_with_outliers(N / 2, N / 2, 0.3, 51);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N / 2, N / 2, 0.5, 52);
    let epipolar = RansacParams {
        threshold: 1.0,
        random_seed: Some(3),
        ..RansacParams::DEFAULT
    };
    let homography = RansacParams {
        threshold: 2.0,
        ..epipolar
    };
    type Run<'a> = &'a dyn Fn() -> Result<RansacResult<Mat3F64>, TwoViewError>;
    let presets: [(&str, Run<'_>); 3] = [
        ("F7", &|| ransac_fundamental(&x1, &x2, &epipolar)),
        ("E", &|| ransac_essential_5pt(&x1, &x2, &k, &k, &epipolar)),
        ("H", &|| ransac_homography(&h1, &h2, &homography)),
    ];
    for (name, run) in presets {
        set_draft_for_test(None);
        let none = run()?;
        set_cm08_for_test(Some(Cm08Params {
            epsilon0: 1.0,
            delta0: 1.0,
            redesign_tolerance: 0.05,
        }));
        set_draft_for_test(draft(VerifierKind::ChumMatas, false));
        let cm08 = run();
        let stats = take_last_sprt_stats();
        set_draft_for_test(None);
        set_cm08_for_test(None);
        let cm08 = cm08?;
        let stats = stats.ok_or(TwoViewError::RansacFailure)?;
        assert!(stats.models_verified > 0, "{name}: {stats:?}");
        assert_eq!(stats.sprt_rejections, 0, "{name}: {stats:?}");
        assert!(stats.a.is_infinite(), "{name}: {stats:?}");
        assert_same_fit(&cm08, &none);
    }
    Ok(())
}

/// Times the SPRT cost constants of F7, F8, E5 and H4 on 1000 matches, 40 %
/// inliers. Run with `--ignored --nocapture` in release mode.
#[test]
#[ignore]
fn sprt_cost_calibration() -> Result<(), TwoViewError> {
    use crate::ransac::engine::print_cost_calibration;
    const N: usize = 1000;
    let (x1, x2) = two_view_with_outliers(N * 2 / 5, N * 3 / 5, 0.3, 41);
    let (.., k) = synthetic_two_view(0, 0.0, 0);
    let (h1, h2) = homography_with_outliers(N * 2 / 5, N * 3 / 5, 0.5, 42);
    let (threshold, h_threshold) = (1.0, 2.0);
    let mut f7 = FundamentalProblem::<7>::new(&x1, &x2, threshold);
    print_cost_calibration("F7", &mut f7, &mut SampsonScorer, threshold * threshold);
    let mut f8 = FundamentalProblem::<8>::new(&x1, &x2, threshold);
    print_cost_calibration("F8", &mut f8, &mut SampsonScorer, threshold * threshold);
    let mut e5 = EssentialProblem::new_pixel(&x1, &x2, &k, &k, threshold)?;
    print_cost_calibration(
        "E5",
        &mut e5,
        &mut EssentialSampsonScorer,
        threshold * threshold,
    );
    let mut h4 = HomographyProblem::new(&h1, &h2, h_threshold);
    print_cost_calibration(
        "H4",
        &mut h4,
        &mut TransferScorer,
        h_threshold * h_threshold,
    );
    Ok(())
}
