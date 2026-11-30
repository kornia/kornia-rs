"""Engine options of kornia_rs.ransac.{fundamental, essential, homography}
(SPRT, LO, sigma-consensus scorer) and find_fundamental(refit=)."""
import numpy as np
import pytest

import kornia_rs as kr

FNS = ["fundamental", "essential", "homography"]


def _rigid_scene(n=120, outliers=40, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 8], (n, 3))
    angle = 0.1
    rotation = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    moved = points @ rotation.T + [0.5, 0.1, 0.2]
    a = points[:, :2] / points[:, 2:]
    b = moved[:, :2] / moved[:, 2:]
    a[-outliers:] = rng.uniform(-0.5, 0.5, (outliers, 2))
    return a, b


def scene(fn, seed=0):
    """(matches, threshold, number of true inliers) for each function's units."""
    a, b = _rigid_scene(seed=seed)
    if fn == "essential":  # normalized coordinates, squared normalized threshold
        return np.ascontiguousarray(np.c_[a, b]), (1.0 / 800) ** 2, 80
    if fn == "fundamental":  # pixels, squared-pixel threshold
        m = np.c_[a * 800 + [320, 240], b * 800 + [320, 240]]
        return np.ascontiguousarray(m), 1.0, 80
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 640, (120, 2))
    H = np.array([[1.02, 0.03, 5.0], [-0.02, 0.98, -3.0], [1e-5, -2e-5, 1.0]])
    p = np.c_[x1, np.ones(120)] @ H.T
    x2 = p[:, :2] / p[:, 2:]
    x2[-40:] = rng.uniform(0, 640, (40, 2))
    return np.ascontiguousarray(np.c_[x1, x2]), 4.0, 80


def noisy_scene(fn, sigma_px=0.5, seed=0):
    """`scene` with Gaussian noise on the second view, so refinement options
    have something to change."""
    m, t, true_inliers = scene(fn, seed)
    scale = 1.0 / 800 if fn == "essential" else 1.0
    rng = np.random.default_rng(100 + seed)
    m = m.copy()
    m[:, 2:] += rng.normal(0.0, sigma_px * scale, (len(m), 2))
    return np.ascontiguousarray(m), t, true_inliers


def call(fn, m, t, **kw):
    return getattr(kr.ransac, fn)(m, threshold=t, seed=kw.pop("seed", 0), **kw)


def same(r1, r2):
    return (r1.model == r2.model and list(r1.inliers) == list(r2.inliers)
            and r1.num_iters == r2.num_iters and r1.score == r2.score)


@pytest.mark.parametrize("fn", FNS)
def test_defaults_match_explicit_defaults(fn):
    m, t, _ = scene(fn)
    explicit = call(fn, m, t, lo_every=0, use_sprt=False, sprt_epsilon=0.5,
                    sprt_delta=0.01, scorer="threshold", max_sigma=None)
    assert same(call(fn, m, t), explicit)


@pytest.mark.parametrize("fn, iters, inliers", [
    ("fundamental", 126, 80),
    ("essential", 52, 80),
    ("homography", 33, 80),
])
def test_defaults_pinned(fn, iters, inliers):
    # Pinned from the build that introduced the engine options: the default
    # call must keep drawing the same samples and finding the same inliers.
    m, t, _ = scene(fn)
    r = call(fn, m, t)
    assert (r.num_iters, sum(r.inliers), r.score) == (iters, inliers, float(inliers))


@pytest.mark.parametrize("fn", FNS)
def test_lo_every_runs(fn):
    m, t, true_inliers = scene(fn)
    r = call(fn, m, t, lo_every=1)
    assert r.model is not None
    assert sum(r.inliers) >= 0.9 * true_inliers


@pytest.mark.parametrize("fn", ["fundamental", "homography"])
def test_lo_every_changes_the_result(fn):
    # Fails if lo_every is not passed through. Not for essential: its refit
    # re-solves from the first five inliers and leaves this scene unchanged.
    m, t, _ = noisy_scene(fn)
    plain, lo = call(fn, m, t), call(fn, m, t, lo_every=1)
    assert (lo.model, lo.num_iters) != (plain.model, plain.num_iters)


@pytest.mark.parametrize("fn", FNS)
def test_sprt_recovers_and_is_reproducible(fn):
    m, t, true_inliers = scene(fn)
    r = call(fn, m, t, use_sprt=True, seed=3)
    assert r.model is not None
    assert sum(r.inliers) >= 0.9 * true_inliers
    assert same(r, call(fn, m, t, use_sprt=True, seed=3))
    unseeded = getattr(kr.ransac, fn)(m, threshold=t, use_sprt=True)
    assert same(unseeded, getattr(kr.ransac, fn)(m, threshold=t, use_sprt=True))


@pytest.mark.parametrize("fn, kw", [
    ("fundamental", dict(solver="8point")),
    ("essential", {}),
    ("homography", {}),
])
def test_sprt_changes_the_result(fn, kw):
    # Fails if use_sprt or its parameters are not passed through: a prior far
    # from the data makes SPRT reject hypotheses plain scoring would keep.
    m, t, _ = noisy_scene(fn)
    plain = call(fn, m, t, **kw)
    sprt = call(fn, m, t, use_sprt=True, sprt_epsilon=0.01, sprt_delta=0.99, **kw)
    assert (sprt.num_iters, list(sprt.inliers)) != (plain.num_iters, list(plain.inliers))


@pytest.mark.parametrize("fn", FNS)
def test_magsac_runs(fn):
    m, t, _ = scene(fn)
    for max_sigma in (None, 2.0 * t):
        r = call(fn, m, t, scorer="magsac", max_sigma=max_sigma)
        assert r.model is not None
        assert r.score > 0


@pytest.mark.parametrize("fn", FNS)
@pytest.mark.parametrize("kwargs", [
    dict(sprt_epsilon=0.0),
    dict(sprt_epsilon=1.0),
    dict(sprt_delta=float("nan")),
    dict(scorer="msac"),
    dict(max_sigma=2.0),
    dict(scorer="magsac", max_sigma=0.0),
    dict(scorer="magsac", max_sigma=-1.0),
    dict(scorer="magsac", max_sigma=float("nan")),
    dict(scorer="magsac", max_sigma=float("inf")),
    dict(scorer="magsac", use_sprt=True),
])
def test_invalid_options_raise(fn, kwargs):
    m, t, _ = scene(fn)
    with pytest.raises(ValueError):
        call(fn, m, t, **kwargs)


@pytest.mark.parametrize("fn", FNS)
def test_magsac_default_sigma_rejects_bad_threshold(fn):
    m, _, _ = scene(fn)
    with pytest.raises(ValueError):
        call(fn, m, 0.0, scorer="magsac")


def test_find_fundamental_refit():
    m, _, _ = noisy_scene("fundamental")
    a, b = np.ascontiguousarray(m[:, :2]), np.ascontiguousarray(m[:, 2:])
    f0, mask0 = kr.k3d.find_fundamental(a, b, method=8, ransac_threshold=1.0, seed=0)
    f, mask = kr.k3d.find_fundamental(a, b, method=8, ransac_threshold=1.0, seed=0,
                                      refit=True)
    assert f.shape == (3, 3)
    assert mask.sum() >= 8
    # Fails if refit is not passed through: LO+ moves F on a noisy scene.
    assert not np.array_equal(f, f0)
    dlt = kr.k3d.find_fundamental(a, b, method=0)
    dlt_refit = kr.k3d.find_fundamental(a, b, method=0, refit=True)
    np.testing.assert_array_equal(dlt[0], dlt_refit[0])
    np.testing.assert_array_equal(dlt[1], dlt_refit[1])


@pytest.mark.parametrize("fn", FNS)
def test_new_options_edge_inputs(fn):
    empty = np.zeros((0, 4))
    m, t, _ = scene(fn)
    for kw in (dict(use_sprt=True), dict(lo_every=1)):
        assert call(fn, empty, t, **kw).model is None
        assert call(fn, m, t, max_iters=0, **kw).model is None
