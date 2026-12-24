"""End-to-end SLAM bootstrap test: EuRoC MH_01 frame1 → frame2.

Verifies the full pipeline that ORB-SLAM-style monocular SLAM uses for cold-start
initialization:

    ORB detect+describe → Hamming match → fundamental RANSAC → model selection
    → essential decomposition → cheirality → (R, t)

and checks the recovered relative pose against the EuRoC ground truth:

    Rotation:      2.7021°  (Vicon-derived, allow ≤ 5°)
    Translation:   direction [0.2422, -0.2330, 0.9418]   (allow ≤ 15°)

The same pose check exists Rust-side in `crates/kornia-3d/src/pose/twoview/tests.rs`:
`test_two_view_euroc_mh01` on frozen ORB matches, and `test_two_view_euroc_mh01_orb`
on live ones (release builds only). There the translation check is signed (camera 2's
centre in camera 1), so it also rejects the inverse pose; the one here is not.
"""
import numpy as np
import os
import pytest

import kornia_rs as K

# Pure numerics on objects private to each call: the stress run's 8 threads still
# run every test at once, but 50 iterations each only repeat that work (#1466).
pytestmark = pytest.mark.iterations(1)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, "tests", "data")

# EuRoC MH_01_easy cam0 intrinsics.
K_MH01 = np.array(
    [
        [458.654, 0.0, 367.215],
        [0.0, 457.296, 248.375],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Ground-truth relative pose (frame1 → frame2, camera frame).
GT_ROT_DEG = 2.7021
GT_T_DIR = np.array([0.2422, -0.2330, 0.9418], dtype=np.float64)
GT_T_DIR /= np.linalg.norm(GT_T_DIR)


def _rotation_angle_deg(r: np.ndarray) -> float:
    """Angle of a 3×3 rotation matrix in degrees (axis-angle magnitude)."""
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _translation_direction_error_deg(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    """Angle between unit directions, folded to [0, 90°] (sign ambiguous from F)."""
    t_est = t_est / np.linalg.norm(t_est)
    t_gt = t_gt / np.linalg.norm(t_gt)
    cos_angle = float(np.clip(abs(np.dot(t_est, t_gt)), 0.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


@pytest.fixture(scope="module")
def mh01_matches():
    """Load the two MH_01 frames, run ORB on both, return matched pixel pairs."""
    img1 = K.io.read_image_png_u8(os.path.join(DATA_DIR, "mh01_frame1.png"), "mono")
    img2 = K.io.read_image_png_u8(os.path.join(DATA_DIR, "mh01_frame2.png"), "mono")
    img1 = np.asarray(img1).squeeze()
    img2 = np.asarray(img2).squeeze()

    feat1 = K.features.orb_detect_and_compute(img1)
    feat2 = K.features.orb_detect_and_compute(img2)

    # Lowe ratio test + mutual best; cross_check keeps only symmetric NN pairs.
    matches = K.features.match_descriptors(
        feat1.descriptors,
        feat2.descriptors,
        max_ratio=0.75,
        cross_check=True,
    )
    # A skip here would turn an ORB or matcher regression into five skipped tests.
    assert len(matches) >= 15, f"too few ORB matches on MH01: {len(matches)} (need ≥ 15)"

    pts1 = np.ascontiguousarray(feat1.keypoints_xy[matches[:, 0]], dtype=np.float64)
    pts2 = np.ascontiguousarray(feat2.keypoints_xy[matches[:, 1]], dtype=np.float64)
    return pts1, pts2


def test_two_view_pose_recovers_mh01_ground_truth(mh01_matches):
    """Full F → E → (R, t) decomposition on real SLAM imagery."""
    pts1, pts2 = mh01_matches

    pose = K.k3d.two_view_estimate(
        pts1,
        pts2,
        K_MH01,
        ransac_threshold=1.0,
        max_iterations=2000,
        min_inliers_f=15,
        min_inliers_h=8,
        homography_inlier_ratio=0.8,
        min_parallax_deg=0.5,
        seed=42,
    )

    # Monocular frame-to-frame motion on the MH01 warehouse: general 3D
    # motion, not a planar scene — the epipolar branch (E or F) must win
    # over the homography branch. Default config uses the 7-point fundamental
    # solver so we expect "fundamental"; allow "essential" for callers that
    # pass `solver="essential_5pt"` explicitly.
    assert pose.model_type in ("essential", "fundamental"), (
        f"expected epipolar model, got {pose.model_type}"
    )

    # Rotation angle (axis-angle magnitude) — GT 2.7021°, allow 5°.
    angle_deg = _rotation_angle_deg(pose.rotation)
    assert abs(angle_deg - GT_ROT_DEG) < 5.0, (
        f"rotation error too large: estimated {angle_deg:.2f}°, GT {GT_ROT_DEG}°"
    )

    # Translation direction — GT [0.242, -0.233, 0.942], allow 15°.
    t_err_deg = _translation_direction_error_deg(pose.translation, GT_T_DIR)
    assert t_err_deg < 15.0, f"translation direction error too large: {t_err_deg:.2f}°"

    # Cheirality + triangulation should produce at least a few 3D points.
    assert pose.points3d.shape[1] == 3
    assert pose.points3d.shape[0] >= 10, (
        f"expected ≥ 10 triangulated points, got {pose.points3d.shape[0]}"
    )

    # All triangulated points should be in front of the view-1 camera (Z > 0).
    assert (pose.points3d[:, 2] > 0.0).all(), "triangulated points behind view-1 camera"


def test_two_view_pose_return_shapes(mh01_matches):
    """Pin the public output contract: dtypes and shapes."""
    pts1, pts2 = mh01_matches
    pose = K.k3d.two_view_estimate(pts1, pts2, K_MH01, seed=42)

    assert pose.rotation.shape == (3, 3) and pose.rotation.dtype == np.float64
    assert pose.translation.shape == (3,) and pose.translation.dtype == np.float64
    # Unit-length direction, not metric scale.
    np.testing.assert_allclose(np.linalg.norm(pose.translation), 1.0, atol=1e-9)
    assert pose.model.shape == (3, 3) and pose.model.dtype == np.float64
    assert pose.inliers.shape == (len(pts1),) and pose.inliers.dtype == np.uint8
    assert pose.inlier_count > 0
    assert pose.inlier_indices.dtype == np.int64
    assert pose.points3d.ndim == 2 and pose.points3d.shape[1] == 3
    # Indices must fit within the input correspondence arrays.
    assert (pose.inlier_indices >= 0).all()
    assert (pose.inlier_indices < len(pts1)).all()


def test_two_view_pose_rejects_mismatched_shapes():
    """Shape-validation errors should raise ValueError, not silently produce garbage."""
    pts1 = np.zeros((10, 2), dtype=np.float64)
    pts2 = np.zeros((11, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="matching length"):
        K.k3d.two_view_estimate(pts1, pts2, K_MH01)

    # (N, 3) instead of (N, 2) — also rejected.
    bad = np.zeros((10, 3), dtype=np.float64)
    with pytest.raises(ValueError):
        K.k3d.two_view_estimate(bad, bad, K_MH01)


def test_two_view_pose_rejects_bad_intrinsics():
    """A non-3×3 intrinsics matrix should raise ValueError."""
    pts1 = np.zeros((20, 2), dtype=np.float64)
    pts2 = np.zeros((20, 2), dtype=np.float64)
    bad_k = np.eye(4, dtype=np.float64)
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        K.k3d.two_view_estimate(pts1, pts2, bad_k)


def test_two_view_pose_reports_a_camera_that_only_turns():
    """A turn by 5° without motion raises, and says so, instead of returning a translation."""
    pts1 = np.random.default_rng(0).uniform([50.0, 50.0], [650.0, 450.0], (100, 2))
    a = np.radians(5.0)
    turn = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    rays = np.linalg.solve(K_MH01, np.column_stack([pts1, np.ones(len(pts1))]).T)
    pts2 = K_MH01 @ turn @ rays
    pts2 = (pts2[:2] / pts2[2]).T.copy()
    with pytest.raises(ValueError, match="only turned"):
        K.k3d.two_view_estimate(pts1, pts2, K_MH01)
    with pytest.raises(ValueError, match="only turned"):
        K.k3d.TwoViewEstimator().estimate(pts1, pts2, K_MH01)


# ---------------------------------------------------------------------------
# TwoViewEstimator pyclass — mirrors the Rust trait/builder API.
# ---------------------------------------------------------------------------


def test_estimator_default_matches_convenience_function(mh01_matches):
    """`TwoViewEstimator(solver=Fundamental7ptSolver(seed=X), seed=X)` is the
    same pipeline the convenience wrapper picks by default. The solver kwarg
    seeds the F-arm, the top-level `seed` kwarg seeds the H-arm — both must
    match `seed=X` on the convenience function for bit-equal results."""
    pts1, pts2 = mh01_matches

    via_fn = K.k3d.two_view_estimate(pts1, pts2, K_MH01, seed=42)
    est = K.k3d.TwoViewEstimator(
        solver=K.k3d.Fundamental7ptSolver(seed=42),
        seed=42,
    )
    via_class = est.estimate(pts1, pts2, K_MH01)

    assert via_class.model_type == via_fn.model_type
    np.testing.assert_allclose(via_class.rotation, via_fn.rotation, atol=1e-12)
    np.testing.assert_allclose(via_class.translation, via_fn.translation, atol=1e-12)
    assert via_class.inlier_count == via_fn.inlier_count


def test_estimator_with_essential_5pt_solver(mh01_matches):
    """Plug in the Nistér 5pt solver via the pyclass, verify it still recovers
    a sensible MH01 pose. Cross-check that string-kwarg `solver="essential_5pt"`
    on the convenience wrapper produces the same result with the same seed."""
    pts1, pts2 = mh01_matches

    solver = K.k3d.EssentialNister5ptSolver(
        max_iterations=2000, threshold=0.5, min_inliers=15, seed=42
    )
    est = K.k3d.TwoViewEstimator(solver=solver, seed=42)
    pose = est.estimate(pts1, pts2, K_MH01)

    via_fn = K.k3d.two_view_estimate(
        pts1, pts2, K_MH01, solver="essential_5pt", seed=42
    )
    assert pose.model_type == via_fn.model_type
    np.testing.assert_allclose(pose.rotation, via_fn.rotation, atol=1e-12)
    np.testing.assert_allclose(pose.translation, via_fn.translation, atol=1e-12)

    # Sanity: still close to GT.
    angle_deg = _rotation_angle_deg(pose.rotation)
    assert abs(angle_deg - GT_ROT_DEG) < 5.0


def test_estimator_with_noop_refiner_skips_lm(mh01_matches):
    """`refiner=NoopRefiner()` skips LM polish — pose differs from the
    LM-refined default but is still close to GT (cheirality vote alone)."""
    pts1, pts2 = mh01_matches

    est_lm = K.k3d.TwoViewEstimator(seed=42)
    pose_lm = est_lm.estimate(pts1, pts2, K_MH01)

    est_raw = K.k3d.TwoViewEstimator(refiner=K.k3d.NoopRefiner(), seed=42)
    pose_raw = est_raw.estimate(pts1, pts2, K_MH01)

    # LM should move the rotation by *some* amount on real data — if the two
    # paths produce bit-identical rotations, refiner plumbing is broken.
    assert not np.allclose(pose_lm.rotation, pose_raw.rotation, atol=1e-12)

    # Raw cheirality-vote pose should still be in the right ballpark.
    angle_deg = _rotation_angle_deg(pose_raw.rotation)
    assert abs(angle_deg - GT_ROT_DEG) < 8.0


def test_estimator_rejects_bad_solver_type():
    """Passing a non-solver object as `solver` raises TypeError."""
    with pytest.raises(TypeError, match="must be a Fundamental7ptSolver"):
        K.k3d.TwoViewEstimator(solver="fundamental_8pt")  # str, not a solver

    with pytest.raises(TypeError, match="LmRefiner or NoopRefiner"):
        K.k3d.TwoViewEstimator(refiner=42)


def test_estimator_estimate_validates_input_shapes():
    """Shape validation on `estimate()` mirrors the convenience function."""
    est = K.k3d.TwoViewEstimator(seed=42)
    pts1 = np.zeros((10, 2), dtype=np.float64)
    pts2 = np.zeros((11, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="matching length"):
        est.estimate(pts1, pts2, K_MH01)


def test_solver_repr_round_trips():
    """Smoke-test the pyclass __repr__ — useful for notebook debugging."""
    s = K.k3d.Fundamental8ptSolver(max_iterations=1500, threshold=0.5, seed=7)
    r = repr(s)
    assert "Fundamental8ptSolver" in r
    assert "max_iterations=1500" in r

    f7 = K.k3d.Fundamental7ptSolver(max_iterations=900, seed=None, refit=True)
    assert repr(f7) == (
        "Fundamental7ptSolver(max_iterations=900, threshold=0.5, min_inliers=15, seed=None, refit=True,"
        " confidence=0.999999)"
    )

    e = K.k3d.EssentialNister5ptSolver(seed=99)
    assert "EssentialNister5pt" in repr(e)

    lm = K.k3d.LmRefiner(max_iters=20, anneal_thresholds=[0.4])
    assert "max_iters=20" in repr(lm)
    assert "[0.4]" in repr(lm)

    assert repr(K.k3d.NoopRefiner()) == "NoopRefiner()"


def _planar_pair(seed: int = 0, n: int = 120, n_outliers: int = 20, noise: float = 0.3):
    """Matches on the plane z = 5 m in camera 1, seen from a camera turned 5°
    about y and moved 0.5 m along x, with pixel noise and random outliers."""
    rng = np.random.default_rng(seed)
    world = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), np.full(n, 5.0)])
    a = np.deg2rad(5.0)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t = np.array([0.5, 0.0, 0.0])

    def project(p):
        uv = p[:, :2] / p[:, 2:] * np.array([K_MH01[0, 0], K_MH01[1, 1]]) + K_MH01[:2, 2]
        return uv + rng.normal(scale=noise, size=uv.shape)

    pts1, pts2 = project(world), project(world @ r.T + t)
    out = rng.choice(n, size=n_outliers, replace=False)
    pts2[out] = rng.uniform([0, 0], [752, 480], size=(n_outliers, 2))
    return np.ascontiguousarray(pts1), np.ascontiguousarray(pts2)


def test_two_view_estimate_passes_homography_threshold_through():
    """`homography_threshold` reaches the H arm: the function matches the class
    at the same threshold, and a tight threshold changes the homography."""
    pts1, pts2 = _planar_pair(seed=1, noise=0.1)
    default = K.k3d.two_view_estimate(pts1, pts2, K_MH01)
    tight = K.k3d.two_view_estimate(pts1, pts2, K_MH01, homography_threshold=0.2)
    via_class = K.k3d.TwoViewEstimator(homography_threshold=0.2).estimate(pts1, pts2, K_MH01)
    assert tight.model_type == via_class.model_type
    np.testing.assert_array_equal(tight.model, via_class.model)
    assert tight.model_type != default.model_type or not np.array_equal(tight.model, default.model)


def test_two_view_defaults_are_the_rust_defaults():
    """Python runs the Rust defaults: the homography arm refits its inliers, so
    on a planar scene its H equals `find_homography(method=8)` (which refits)
    at the arm's default settings, 1 px, 2000 iterations, 15 inliers and seed 0; the
    F solver runs LO-RANSAC too (`refit=True`)."""
    pts1, pts2 = _planar_pair(seed=1, noise=0.1)
    h_refit, _ = K.k3d.find_homography(
        pts1, pts2, method=8, ransac_threshold=1.0, max_iterations=2000, min_inliers=15, seed=0
    )
    via_class = K.k3d.TwoViewEstimator().estimate(pts1, pts2, K_MH01)
    via_fn = K.k3d.two_view_estimate(pts1, pts2, K_MH01)
    for pose in (via_class, via_fn):
        assert pose.model_type == "homography"
        np.testing.assert_array_equal(pose.model, h_refit)
    assert repr(K.k3d.Fundamental8ptSolver()) == (
        "Fundamental8ptSolver(max_iterations=1000, threshold=0.5, min_inliers=15, seed=0, refit=True,"
        " confidence=0.999999)"
    )


def test_two_view_signatures_show_the_defaults():
    """`help()` and `inspect` show the same defaults the calls run."""
    import inspect

    def defaults(f):
        return {n: p.default for n, p in inspect.signature(f).parameters.items()
                if p.default is not inspect.Parameter.empty}

    solver = {"max_iterations": 1000, "threshold": 0.5, "min_inliers": 15, "seed": 0, "refit": True,
              "confidence": 0.999999}
    assert defaults(K.k3d.Fundamental7ptSolver) == solver
    assert defaults(K.k3d.Fundamental8ptSolver) == solver
    assert defaults(K.k3d.EssentialNister5ptSolver) == solver
    assert defaults(K.k3d.TwoViewEstimator) == {
        "solver": None, "refiner": None, "homography_max_iterations": 2000,
        "homography_threshold": 1.0, "homography_min_inliers": 15,
        "homography_inlier_ratio": 0.8, "min_parallax_deg": 1.0, "seed": 0,
    }
    assert defaults(K.k3d.two_view_estimate) == {
        "k2": None, "ransac_threshold": 0.5, "homography_threshold": 1.0, "max_iterations": 1000,
        "min_inliers_f": 15,
        "min_inliers_h": 15, "homography_inlier_ratio": 0.8, "min_parallax_deg": 1.0,
        "seed": 0, "solver": "fundamental_7pt", "refine": "lm",
        "homography_max_iterations": 2000, "confidence": 0.999999,
    }


def test_default_epipolar_solver_is_the_seven_point_solver():
    """`TwoViewEstimator()` and `two_view_estimate` run the seven-point F solver
    by default: the same pose as passing it explicitly, on a non-planar scene."""
    rng = np.random.default_rng(3)
    world = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 9.0], (150, 3))
    a = np.deg2rad(4.0)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t = np.array([0.4, 0.05, 0.1])

    def project(p):
        uv = p[:, :2] / p[:, 2:] * np.array([K_MH01[0, 0], K_MH01[1, 1]]) + K_MH01[:2, 2]
        return uv + rng.normal(scale=0.3, size=uv.shape)

    pts1 = np.ascontiguousarray(project(world))
    pts2 = np.ascontiguousarray(project(world @ r.T + t))
    default = K.k3d.TwoViewEstimator().estimate(pts1, pts2, K_MH01)
    explicit = K.k3d.TwoViewEstimator(solver=K.k3d.Fundamental7ptSolver()).estimate(
        pts1, pts2, K_MH01
    )
    via_fn = K.k3d.two_view_estimate(pts1, pts2, K_MH01)
    via_fn_explicit = K.k3d.two_view_estimate(pts1, pts2, K_MH01, solver="fundamental_7pt")
    assert default.model_type == "fundamental"
    for pose in (explicit, via_fn, via_fn_explicit):
        np.testing.assert_array_equal(pose.rotation, default.rotation)
        np.testing.assert_array_equal(pose.translation, default.translation)


def _general_pair(seed: int, n_in: int = 40, n_out: int = 10, noise: float = 1.5):
    """A non-planar scene through `K_MH01` with mostly inliers, so a very low
    confidence stops the epipolar arm after a few draws."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 9.0], (n_in, 3))
    a = 0.08
    rot = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    t = np.array([0.8, 0.05, 0.1])

    def project(p):
        q = (K_MH01 @ p.T).T
        return q[:, :2] / q[:, 2:]

    x1 = project(pts) + rng.normal(0.0, noise, (n_in, 2))
    x2 = project((rot @ pts.T).T + t) + rng.normal(0.0, noise, (n_in, 2))
    out1 = rng.uniform([0.0, 0.0], [752.0, 480.0], (n_out, 2))
    out2 = rng.uniform([0.0, 0.0], [752.0, 480.0], (n_out, 2))
    return (np.ascontiguousarray(np.vstack([x1, out1])),
            np.ascontiguousarray(np.vstack([x2, out2])))


def test_two_view_confidence_and_homography_budget_keywords():
    """`max_iterations` caps the epipolar arm only, `homography_max_iterations`
    the homography arm, and `confidence` reaches the epipolar RANSAC of
    `two_view_estimate` as it does through the solver class."""
    pts1, pts2 = _planar_pair(seed=1, noise=0.1)
    h_refit, _ = K.k3d.find_homography(
        pts1, pts2, method=8, ransac_threshold=1.0, max_iterations=2000, min_inliers=15, seed=0
    )
    for budget in (1, 2):
        # The homography arm keeps its 2000 draws and wins the plane...
        pose = K.k3d.two_view_estimate(pts1, pts2, K_MH01, max_iterations=budget)
        assert pose.model_type == "homography"
        np.testing.assert_array_equal(pose.model, h_refit)
        # ...which a shared cap (the behaviour before) would starve.
        both = K.k3d.two_view_estimate(
            pts1, pts2, K_MH01, max_iterations=budget, homography_max_iterations=budget
        )
        assert both.model_type == "fundamental"

    solver = K.k3d.Fundamental7ptSolver(confidence=0.9999)
    assert "confidence=0.9999)" in repr(solver)
    for bad in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError):
            K.k3d.Fundamental7ptSolver(confidence=bad)
        with pytest.raises(ValueError):
            K.k3d.two_view_estimate(pts1, pts2, K_MH01, confidence=bad)

    gp1, gp2 = _general_pair(seed=8)
    low = K.k3d.two_view_estimate(gp1, gp2, K_MH01, confidence=0.01)
    via_class = K.k3d.TwoViewEstimator(
        solver=K.k3d.Fundamental7ptSolver(confidence=0.01)
    ).estimate(gp1, gp2, K_MH01)
    default = K.k3d.two_view_estimate(gp1, gp2, K_MH01)
    assert low.model_type == via_class.model_type == "fundamental"
    np.testing.assert_array_equal(low.model, via_class.model)
    assert not np.array_equal(low.model, default.model)
