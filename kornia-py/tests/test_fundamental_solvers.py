"""Focused correctness checks for kornia_rs.k3d fundamental and essential RANSAC."""
import numpy as np
import pytest

import kornia_rs as kr

# Pure numerics on objects private to each call: the stress run's 8 threads still
# run every test at once, but 50 iterations each only repeat that work (#1466).
pytestmark = pytest.mark.iterations(1)

K_MAT = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def correspondences(n=80):
    rng = np.random.default_rng(42)
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 8], (n, 3))
    angle = 0.1
    rotation = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    moved = points @ rotation.T + [0.5, 0.1, 0.2]
    a_norm = np.ascontiguousarray(points[:, :2] / points[:, 2:])
    b_norm = np.ascontiguousarray(moved[:, :2] / moved[:, 2:])
    a = np.ascontiguousarray(a_norm * 800 + [320, 240])
    b = np.ascontiguousarray(b_norm * 800 + [320, 240])
    return a, b, a_norm, b_norm


def residuals(f, a, b):
    ah, bh = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    fa, fb = ah @ f.T, bh @ f
    return np.sum(fa * bh, axis=1) ** 2 / (
        np.sum(fa[:, :2] ** 2, axis=1) + np.sum(fb[:, :2] ** 2, axis=1)
    )


@pytest.mark.parametrize("solver", ["7point", "8point"])
def test_recovers_clean_inliers_among_outliers(solver):
    a, b, _, _ = correspondences()
    b[60:] = np.random.default_rng(3).uniform([0, 0], [640, 480], (20, 2))
    f, mask = kr.k3d.find_fundamental(
        a, b, method=8, ransac_threshold=1e-3, max_iterations=1000,
        seed=0, solver=solver,
    )
    assert np.all(np.asarray(mask[:60], bool))
    assert np.count_nonzero(mask[60:]) == 0
    assert np.max(residuals(f, a[:60], b[:60])) < 1e-6
    singular = np.linalg.svd(f, compute_uv=False)
    assert singular[-1] / singular[0] < 1e-10


def test_find_fundamental_defaults_to_ransac_7point():
    a, b, _, _ = correspondences()
    b[60:] = np.random.default_rng(3).uniform([0, 0], [640, 480], (20, 2))
    f_default, mask_default = kr.k3d.find_fundamental(a, b)
    f_explicit, mask_explicit = kr.k3d.find_fundamental(
        a, b, method=8, ransac_threshold=0.5, max_iterations=1000,
        min_inliers=8, seed=0, solver="7point", confidence=0.999999, refit=True,
    )
    np.testing.assert_array_equal(f_default, f_explicit)
    np.testing.assert_array_equal(mask_default, mask_explicit)
    assert np.all(mask_default[:60].astype(bool))
    assert np.count_nonzero(mask_default[60:]) == 0


def test_seven_match_boundary_and_default():
    a, b, _, _ = correspondences(7)
    f, mask = kr.k3d.find_fundamental(
        a, b, method=8, min_inliers=7, ransac_threshold=1e-3, seed=0
    )
    assert np.all(mask)
    assert np.max(residuals(f, a, b)) < 1e-6
    with pytest.raises(ValueError, match="at least 8"):
        kr.k3d.find_fundamental(a, b, method=8, min_inliers=7, solver="8point")


def test_invalid_solver_and_degenerate_input():
    a, b, _, _ = correspondences()
    with pytest.raises(ValueError, match="solver"):
        kr.k3d.find_fundamental(a, b, method=8, solver="unknown")
    with pytest.raises(ValueError, match="RANSAC failed"):
        kr.k3d.find_fundamental(np.zeros((7, 2)), np.zeros((7, 2)), method=8, min_inliers=7)


@pytest.mark.parametrize("solver", ["7point", "8point"])
def test_find_fundamental_accepts_and_validates_confidence(solver):
    a, b, _, _ = correspondences()
    f, mask = kr.k3d.find_fundamental(
        a,
        b,
        method=8,
        ransac_threshold=1e-3,
        max_iterations=1000,
        seed=0,
        solver=solver,
        confidence=0.999999,
    )
    assert np.all(np.isfinite(f))
    assert np.count_nonzero(mask) == len(a)
    for confidence in [0.0, 1.0, -0.5, 1.5, np.nan, np.inf]:
        with pytest.raises(ValueError, match="confidence"):
            kr.k3d.find_fundamental(a, b, method=8, solver=solver, confidence=confidence)


def test_direct_dlt_retains_eight_point_fit():
    a, b, _, _ = correspondences()
    f7, mask7 = kr.k3d.find_fundamental(a, b, method=0, solver="7point")
    f8, mask8 = kr.k3d.find_fundamental(a, b, method=0, solver="8point")
    np.testing.assert_array_equal(f7, f8)
    np.testing.assert_array_equal(mask7, mask8)
    assert np.all(mask7)
    f_unused, mask_unused = kr.k3d.find_fundamental(a, b, method=0, confidence=np.nan)
    np.testing.assert_array_equal(f7, f_unused)
    np.testing.assert_array_equal(mask7, mask_unused)


def test_find_essential_pixel_and_normalized():
    a, b, a_norm, b_norm = correspondences()
    rng = np.random.default_rng(7)
    b[60:] = rng.uniform([0, 0], [640, 480], (20, 2))
    b_norm[60:] = (b[60:] - [320, 240]) / 800.0

    e_px, mask_px = kr.k3d.find_essential(a, b, K_MAT, ransac_threshold=1.0, seed=0)
    e_px_k2, mask_px_k2 = kr.k3d.find_essential(a, b, K_MAT, K_MAT, ransac_threshold=1.0, seed=0)
    np.testing.assert_array_equal(e_px, e_px_k2)
    np.testing.assert_array_equal(mask_px, mask_px_k2)
    assert np.all(mask_px[:60].astype(bool))
    assert np.count_nonzero(mask_px[60:]) == 0
    s_px = np.linalg.svd(e_px, compute_uv=False)
    assert abs(s_px[0] - s_px[1]) / s_px[0] < 1e-4
    assert s_px[2] / s_px[0] < 1e-6

    e_norm, mask_norm = kr.k3d.find_essential_normalized(
        a_norm, b_norm, ransac_threshold=1.0 / 800.0, seed=0
    )
    assert np.all(mask_norm[:60].astype(bool))
    assert np.count_nonzero(mask_norm[60:]) == 0
    s_norm = np.linalg.svd(e_norm, compute_uv=False)
    assert abs(s_norm[0] - s_norm[1]) / s_norm[0] < 1e-4
    assert s_norm[2] / s_norm[0] < 1e-6
    assert np.max(residuals(e_norm, a_norm[:60], b_norm[:60])) < 1e-6


def test_find_essential_distinct_k1_k2():
    _, _, a_norm, b_norm = correspondences()
    k1 = np.array([[650.0, 0.0, 300.0], [0.0, 660.0, 210.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    k2 = np.array([[950.0, 0.0, 410.0], [0.0, 920.0, 290.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    a_px = np.ascontiguousarray(a_norm * [650.0, 660.0] + [300.0, 210.0])
    b_px = np.ascontiguousarray(b_norm * [950.0, 920.0] + [410.0, 290.0])
    # At least 35 px off their epipolar lines: a model bent within the 1 px threshold can reach a closer outlier.
    rng = np.random.default_rng(13)
    b_px[60:, 1] += rng.choice([-1, 1], 20) * rng.uniform(40, 150, 20)

    e, mask = kr.k3d.find_essential(a_px, b_px, k1, k2, ransac_threshold=1.0, seed=0)
    assert np.all(mask[:60].astype(bool))
    assert np.count_nonzero(mask[60:]) == 0
    assert np.max(residuals(e, a_norm[:60], b_norm[:60])) < 1e-6

    # Swapping k1 and k2 must fail to recover all 60 true inliers.
    try:
        _, swapped_mask = kr.k3d.find_essential(a_px, b_px, k2, k1, ransac_threshold=1.0, seed=0)
        assert np.count_nonzero(swapped_mask[:60]) < 60
    except ValueError:
        pass


def test_find_essential_validates_inputs():
    a, b, a_norm, b_norm = correspondences()
    for confidence in [0.0, 1.0, -0.5, np.nan, np.inf]:
        with pytest.raises(ValueError, match="confidence"):
            kr.k3d.find_essential(a, b, K_MAT, confidence=confidence)
        with pytest.raises(ValueError, match="confidence"):
            kr.k3d.find_essential_normalized(a_norm, b_norm, confidence=confidence)
    for bad_thresh in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            kr.k3d.find_essential(a, b, K_MAT, ransac_threshold=bad_thresh)
        with pytest.raises(ValueError):
            kr.k3d.find_essential_normalized(a_norm, b_norm, ransac_threshold=bad_thresh)
    with pytest.raises(ValueError):
        kr.k3d.find_essential(a[:4], b[:4], K_MAT)
    with pytest.raises(ValueError):
        kr.k3d.find_essential_normalized(a_norm[:4], b_norm[:4])
