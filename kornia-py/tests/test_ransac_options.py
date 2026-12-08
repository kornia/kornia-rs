"""Consolidated RANSAC API options, defaults, signatures, and removed duplicates."""
import inspect
import numpy as np
import pytest

import kornia_rs as kr

# Pure numerics on objects private to each call: the stress run's 8 threads still
# run every test at once, but 50 iterations each only repeat that work (#1466).
pytestmark = pytest.mark.iterations(1)

K_MAT = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _noisy_fundamental_scene(n=120, outliers=40, sigma_px=0.5, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 8], (n, 3))
    angle = 0.1
    rotation = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    moved = points @ rotation.T + [0.5, 0.1, 0.2]
    a = points[:, :2] / points[:, 2:] * 800 + [320, 240]
    b = moved[:, :2] / moved[:, 2:] * 800 + [320, 240]
    b += rng.normal(0.0, sigma_px, (n, 2))
    if outliers > 0:
        b[-outliers:] = rng.uniform([0, 0], [640, 480], (outliers, 2))
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def _noisy_planar_scene(n=120, outliers=40, sigma_px=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 640, (n, 2))
    h = np.array([[1.02, 0.03, 5.0], [-0.02, 0.98, -3.0], [1e-5, -2e-5, 1.0]])
    p = np.c_[x1, np.ones(n)] @ h.T
    x2 = p[:, :2] / p[:, 2:] + rng.normal(0.0, sigma_px, (n, 2))
    if outliers > 0:
        x2[-outliers:] = rng.uniform(0, 640, (outliers, 2))
    return np.ascontiguousarray(x1), np.ascontiguousarray(x2)


def test_removed_duplicate_ransac_surfaces_are_absent():
    assert not hasattr(kr, "ransac")
    assert not hasattr(kr.k3d, "ransac_homography")


def test_find_fundamental_refit():
    a, b = _noisy_fundamental_scene()
    f0, mask0 = kr.k3d.find_fundamental(a, b, method=8, ransac_threshold=1.0, seed=0)
    f, mask = kr.k3d.find_fundamental(
        a, b, method=8, ransac_threshold=1.0, seed=0, refit=True
    )
    assert f.shape == (3, 3)
    assert mask.sum() >= 8
    # The default is refit=True (LO-RANSAC).
    np.testing.assert_array_equal(f, f0)
    f_plain, _ = kr.k3d.find_fundamental(
        a, b, method=8, ransac_threshold=1.0, seed=0, refit=False
    )
    # Fails if refit is not passed through: LO-RANSAC moves F on a noisy scene.
    assert not np.array_equal(f, f_plain)
    dlt = kr.k3d.find_fundamental(a, b, method=0)
    dlt_refit = kr.k3d.find_fundamental(a, b, method=0, refit=True)
    np.testing.assert_array_equal(dlt[0], dlt_refit[0])
    np.testing.assert_array_equal(dlt[1], dlt_refit[1])


def test_find_essential_refit_is_passed_through():
    a, b = _noisy_fundamental_scene(sigma_px=0.8)
    e_lo, m_lo = kr.k3d.find_essential(a, b, K_MAT, ransac_threshold=1.0, refit=True)
    e_plain, m_plain = kr.k3d.find_essential(a, b, K_MAT, ransac_threshold=1.0, refit=False)
    assert m_lo.sum() >= m_plain.sum()
    # LO-RANSAC refines E on a noisy scene.
    assert not np.array_equal(e_lo, e_plain)
    a_norm = np.ascontiguousarray((a - [320.0, 240.0]) / 800.0)
    b_norm = np.ascontiguousarray((b - [320.0, 240.0]) / 800.0)
    n_lo, _ = kr.k3d.find_essential_normalized(a_norm, b_norm, ransac_threshold=1e-3, refit=True)
    n_plain, _ = kr.k3d.find_essential_normalized(
        a_norm, b_norm, ransac_threshold=1e-3, refit=False
    )
    assert not np.array_equal(n_lo, n_plain)


def test_find_homography_options_confidence_and_refit():
    x1, x2 = _noisy_planar_scene()
    h_plain, mask_plain = kr.k3d.find_homography(
        x1, x2, method=8, ransac_threshold=2.0, seed=0, refit=False
    )
    h_refit, mask_refit = kr.k3d.find_homography(
        x1, x2, method=8, ransac_threshold=2.0, seed=0, refit=True
    )
    assert mask_plain.sum() >= 60
    assert mask_refit.sum() >= 60
    assert not np.array_equal(h_plain, h_refit)
    for bad_conf in [0.0, 1.0, -0.5, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="confidence"):
            kr.k3d.find_homography(x1, x2, method=8, confidence=bad_conf)


def test_seed_none_is_random_not_zero():
    # All-inlier noisy scene: every 7-point sample fits a valid F, while
    # different random draws pick different 7-point subsets and produce
    # distinct F matrices (with 120 points, collision probability over 25 draws
    # is negligible).
    a, b = _noisy_fundamental_scene(outliers=0, sigma_px=1.0)
    f_zero, _ = kr.k3d.find_fundamental(
        a, b, ransac_threshold=2.0, max_iterations=1, min_inliers=7, seed=0
    )
    f_zero_again, _ = kr.k3d.find_fundamental(
        a, b, ransac_threshold=2.0, max_iterations=1, min_inliers=7, seed=0
    )
    np.testing.assert_array_equal(f_zero, f_zero_again)

    results = []
    for _ in range(25):
        try:
            f_rand, _ = kr.k3d.find_fundamental(
                a, b, ransac_threshold=2.0, max_iterations=1, min_inliers=7, seed=None
            )
            results.append(f_rand)
        except ValueError:
            pass
    assert len(results) >= 10
    assert any(not np.array_equal(f_zero, r) for r in results)


def test_default_calls_match_explicit_defaults():
    # Homography RANSAC defaults
    x1, x2 = _noisy_planar_scene()
    h_def, m_def = kr.k3d.find_homography(x1, x2, method=8)
    h_exp, m_exp = kr.k3d.find_homography(
        x1, x2, method=8, ransac_threshold=16.0, max_iterations=2000,
        min_inliers=4, seed=0, confidence=0.9999, refit=True,
    )
    np.testing.assert_array_equal(h_def, h_exp)
    np.testing.assert_array_equal(m_def, m_exp)
    # Without the final polish the implicit threshold is the tighter 4 px.
    h_nr, m_nr = kr.k3d.find_homography(x1, x2, method=8, refit=False)
    h_nr4, m_nr4 = kr.k3d.find_homography(
        x1, x2, method=8, ransac_threshold=4.0, refit=False
    )
    np.testing.assert_array_equal(h_nr, h_nr4)
    np.testing.assert_array_equal(m_nr, m_nr4)

    # Essential pixel & normalized defaults
    a, b = _noisy_fundamental_scene(sigma_px=0.2)
    a_norm = np.ascontiguousarray((a - [320.0, 240.0]) / 800.0)
    b_norm = np.ascontiguousarray((b - [320.0, 240.0]) / 800.0)
    e_def, me_def = kr.k3d.find_essential(a, b, K_MAT)
    e_exp, me_exp = kr.k3d.find_essential(
        a, b, K_MAT, None, ransac_threshold=0.75, max_iterations=1000,
        min_inliers=5, seed=0, confidence=0.999999, refit=True,
    )
    np.testing.assert_array_equal(e_def, e_exp)
    np.testing.assert_array_equal(me_def, me_exp)

    en_def, men_def = kr.k3d.find_essential_normalized(a_norm, b_norm)
    en_exp, men_exp = kr.k3d.find_essential_normalized(
        a_norm, b_norm, ransac_threshold=0.00075, max_iterations=1000,
        min_inliers=5, seed=0, confidence=0.999999, refit=True,
    )
    np.testing.assert_array_equal(en_def, en_exp)
    np.testing.assert_array_equal(men_def, men_exp)

    # PnP pixel & normalized defaults
    rng = np.random.default_rng(11)
    world = np.ascontiguousarray(rng.uniform([-1.0, -1.0, 3.0], [1.0, 1.0, 7.0], (40, 3)))
    img_norm = np.ascontiguousarray(world[:, :2] / world[:, 2:])
    img_px = np.ascontiguousarray(img_norm * 800.0 + [320.0, 240.0])
    r_def, t_def, mp_def, c_def = kr.k3d.solve_pnp_ransac(world, img_px, K_MAT)
    r_exp, t_exp, mp_exp, c_exp = kr.k3d.solve_pnp_ransac(
        world, img_px, K_MAT, method=kr.k3d.PnPSolverMethod.P3P, threshold=4.0,
        max_iterations=1000, confidence=0.9999, lo_every=0, seed=0,
        use_sprt=False, sprt_epsilon=0.5, sprt_delta=0.01, refit=True,
    )
    np.testing.assert_array_equal(r_def, r_exp)
    np.testing.assert_array_equal(t_def, t_exp)
    np.testing.assert_array_equal(mp_def, mp_exp)
    assert c_def == c_exp

    rn_def, tn_def, mpn_def, cn_def = kr.k3d.solve_pnp_ransac_normalized(world, img_norm)
    rn_exp, tn_exp, mpn_exp, cn_exp = kr.k3d.solve_pnp_ransac_normalized(
        world, img_norm, method=kr.k3d.PnPSolverMethod.P3P, threshold=0.01,
        max_iterations=1000, confidence=0.9999, lo_every=0, seed=0,
        use_sprt=False, sprt_epsilon=0.5, sprt_delta=0.01, refit=True,
    )
    np.testing.assert_array_equal(rn_def, rn_exp)
    np.testing.assert_array_equal(tn_def, tn_exp)
    np.testing.assert_array_equal(mpn_def, mpn_exp)
    assert cn_def == cn_exp


def test_default_pnp_method_is_p3p():
    # P3P needs three correspondences where EPnP needs four, so a three-point
    # default call succeeds only with a three-point default ...
    rng = np.random.default_rng(5)
    world = np.ascontiguousarray(rng.uniform([-1.0, -1.0, 3.0], [1.0, 1.0, 7.0], (3, 3)))
    img_norm = np.ascontiguousarray(world[:, :2] / world[:, 2:])
    img_px = np.ascontiguousarray(img_norm * 800.0 + [320.0, 240.0])
    r, t, mask, count = kr.k3d.solve_pnp_ransac(world, img_px, K_MAT)
    assert count == 3
    *_, count_n = kr.k3d.solve_pnp_ransac_normalized(world, img_norm)
    assert count_n == 3
    # ... and that default is P3P.
    r_p, t_p, mask_p, count_p = kr.k3d.solve_pnp_ransac(
        world, img_px, K_MAT, method=kr.k3d.PnPSolverMethod.P3P
    )
    np.testing.assert_array_equal(r, r_p)
    np.testing.assert_array_equal(t, t_p)
    with pytest.raises(ValueError):
        kr.k3d.solve_pnp_ransac(world, img_px, K_MAT, method=kr.k3d.PnPSolverMethod.EPnP)
    with pytest.raises(ValueError):
        kr.k3d.solve_pnp_ransac_normalized(world, img_norm, method=kr.k3d.PnPSolverMethod.EPnP)


def test_canonical_signatures_expose_shared_defaults():
    def defaults(fn):
        return {
            name: param.default
            for name, param in inspect.signature(fn).parameters.items()
            if param.default is not inspect.Parameter.empty
        }

    assert defaults(kr.k3d.find_fundamental) == {
        "method": 8,
        "ransac_threshold": 0.5,
        "max_iterations": 1000,
        "min_inliers": 8,
        "seed": 0,
        "solver": "7point",
        "confidence": 0.999999,
        "refit": True,
        "auto_refit": False,
    }
    assert defaults(kr.k3d.find_homography) == {
        "method": 0,
        "ransac_threshold": None,
        "max_iterations": 2000,
        "min_inliers": 4,
        "seed": 0,
        "confidence": 0.9999,
        "refit": True,
        "auto_refit": False,
    }
    assert defaults(kr.k3d.find_essential) == {
        "k2": None,
        "ransac_threshold": 0.75,
        "max_iterations": 1000,
        "min_inliers": 5,
        "seed": 0,
        "confidence": 0.999999,
        "refit": True,
        "auto_refit": False,
    }
    assert defaults(kr.k3d.find_essential_normalized) == {
        "ransac_threshold": 0.00075,
        "max_iterations": 1000,
        "min_inliers": 5,
        "seed": 0,
        "confidence": 0.999999,
        "refit": True,
        "auto_refit": False,
    }
    assert defaults(kr.k3d.solve_pnp_ransac) == {
        "method": ...,
        "threshold": 4.0,
        "max_iterations": 1000,
        "confidence": 0.9999,
        "lo_every": 0,
        "seed": 0,
        "use_sprt": False,
        "sprt_epsilon": 0.5,
        "sprt_delta": 0.01,
        "refit": True,
        "auto_refit": False,
    }
    assert defaults(kr.k3d.solve_pnp_ransac_normalized) == {
        "method": ...,
        "threshold": 0.01,
        "max_iterations": 1000,
        "confidence": 0.9999,
        "lo_every": 0,
        "seed": 0,
        "use_sprt": False,
        "sprt_epsilon": 0.5,
        "sprt_delta": 0.01,
        "refit": True,
        "auto_refit": False,
    }


def test_inputs_may_be_strided_views_or_fortran_order():
    # `matches[:, :2]` and `np.asfortranarray(K)` are copied like contiguous
    # arrays by every k3d RANSAC entry point, with identical results.
    a, b = _noisy_fundamental_scene()
    matches = np.hstack([a, b])
    x1, x2 = matches[:, :2], matches[:, 2:]
    assert not x1.flags.c_contiguous and not x2.flags.c_contiguous
    k_f = np.asfortranarray(K_MAT)
    assert not k_f.flags.c_contiguous

    for view, copy in [
        (kr.k3d.find_fundamental(x1, x2), kr.k3d.find_fundamental(a, b)),
        (kr.k3d.find_homography(x1, x2, method=8), kr.k3d.find_homography(a, b, method=8)),
        (kr.k3d.find_essential(x1, x2, k_f), kr.k3d.find_essential(a, b, K_MAT)),
    ]:
        for got, want in zip(view, copy):
            np.testing.assert_array_equal(got, want)

    rng = np.random.default_rng(11)
    world = rng.uniform([-1.0, -1.0, 3.0], [1.0, 1.0, 7.0], (40, 3))
    img = world[:, :2] / world[:, 2:] * 800.0 + [320.0, 240.0]
    packed = np.hstack([world, img])
    world_v, img_v = packed[:, :3], packed[:, 3:]
    assert not world_v.flags.c_contiguous and not img_v.flags.c_contiguous
    got = kr.k3d.solve_pnp_ransac(world_v, img_v, k_f)
    want = kr.k3d.solve_pnp_ransac(
        np.ascontiguousarray(world), np.ascontiguousarray(img), K_MAT
    )
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)

@pytest.mark.parametrize("model", ["f", "e", "en", "h", "pnp", "pnp_normalized"])
def test_auto_refit_is_per_call(model):
    k3d = kr.k3d
    if model == "h":
        solve, args = k3d.find_homography, _noisy_planar_scene(n=300)
    elif model.startswith("pnp"):
        rng = np.random.default_rng(11)
        world = rng.uniform([-1, -1, 3], [1, 1, 7], (300, 3))
        image = world[:, :2] / world[:, 2:] + rng.normal(0, 0.001, (300, 2))
        if model == "pnp":
            solve, args = k3d.solve_pnp_ransac, (world, image * 800 + [320, 240], K_MAT)
        else:
            solve, args = k3d.solve_pnp_ransac_normalized, (world, image)
    else:
        a, b = _noisy_fundamental_scene(n=300, outliers=10)
        if model == "f":
            solve, args = k3d.find_fundamental, (a, b)
        elif model == "e":
            solve, args = k3d.find_essential, (a, b, K_MAT)
        else:
            solve = k3d.find_essential_normalized
            args = ((a - [320, 240]) / 800, (b - [320, 240]) / 800)

    kw = {"method": 8} if model == "h" else {}
    full = solve(*args, max_iterations=10, **kw)
    auto = solve(*args, max_iterations=10, auto_refit=True, **kw)
    assert not np.array_equal(auto[0], full[0])
    for draws, refit in [(10, False), (1001, True)]:
        expected = solve(*args, max_iterations=draws, refit=refit, **kw)
        actual = solve(*args, max_iterations=draws, refit=refit, auto_refit=True, **kw)
        assert len(expected) == len(actual)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)


def _two_view_errors(model, matrix, x, y):
    # All errors below are in pixels, including those for calibrated E.
    a = np.column_stack((x, np.ones(len(x))))
    if model == "h":
        projected = a @ matrix.T
        return np.linalg.norm(projected[:, :2] / projected[:, 2:] - y, axis=1)
    if model == "e":
        inv = np.linalg.inv(K_MAT)
        matrix = inv.T @ matrix @ inv
    b = np.column_stack((y, np.ones(len(y))))
    u, v = a @ matrix.T, b @ matrix
    denom = np.sqrt((u[:, :2] ** 2 + v[:, :2] ** 2).sum(axis=1))
    return np.abs((u * b).sum(axis=1)) / denom


@pytest.mark.parametrize("model,draws", [
    ("7point", 25), ("7point", 100), ("8point", 25), ("8point", 100),
    ("e", 5), ("e", 10), ("h", 50), ("h", 200),
])
def test_auto_two_view_accuracy_and_mask(model, draws):
    scene = _noisy_planar_scene if model == "h" else _noisy_fundamental_scene
    x, y = scene(n=600, outliers=60, sigma_px=0.1)
    opts = dict(max_iterations=draws, auto_refit=True, min_inliers=400, ransac_threshold=1.0)
    if model == "h":
        matrix, mask = kr.k3d.find_homography(x, y, method=8, **opts)
    elif model == "e":
        matrix, mask = kr.k3d.find_essential(x, y, K_MAT, **opts)
    else:
        matrix, mask = kr.k3d.find_fundamental(x, y, solver=model, **opts)

    # New noiseless points from the known camera motion or homography.
    clean = scene(n=200, outliers=0, sigma_px=0.0, seed=19)
    assert np.mean(_two_view_errors(model, matrix, *clean)) < 0.25
    np.testing.assert_array_equal(mask, _two_view_errors(model, matrix, x, y) <= 1.0)
    assert mask.sum() >= opts["min_inliers"]


@pytest.mark.parametrize("method", ["AP3P", "P3P"])
@pytest.mark.parametrize("draws", [25, 100, 250])
def test_auto_ap3p_accuracy_and_mask(draws, method):
    rng = np.random.default_rng(11)
    world = rng.uniform([-1, -1, 3], [1, 1, 7], (650, 3))
    translation = np.array([0.2, -0.1, 0.5])
    camera = world + translation
    image = camera[:, :2] / camera[:, 2:] * 800 + [320, 240]
    image += rng.normal(0, 0.1, image.shape)
    image[::10] += 50
    rotation, t, mask, count = kr.k3d.solve_pnp_ransac(
        world, image, K_MAT, method=getattr(kr.k3d.PnPSolverMethod, method),
        max_iterations=draws, threshold=2.0, auto_refit=True,
    )
    np.testing.assert_allclose(rotation, np.eye(3), atol=0.002)
    np.testing.assert_allclose(t.ravel(), translation, atol=0.01)
    camera = world @ rotation.T + t.ravel()
    projected = camera[:, :2] / camera[:, 2:] * 800 + [320, 240]
    expected = (camera[:, 2] > 0) & (np.linalg.norm(projected - image, axis=1) <= 2.0)
    np.testing.assert_array_equal(mask, expected)
    assert count == mask.sum() == 585
