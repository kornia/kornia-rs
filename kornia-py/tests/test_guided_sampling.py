"""Guided RANSAC sampling and the RANSAC statistics of kornia_rs.k3d."""
import numpy as np
import pytest

import kornia_rs as kr
from _ransac_scenes import _noisy_fundamental_scene, _noisy_planar_scene

# Pure numerics on objects private to each call (#1466).
pytestmark = pytest.mark.iterations(1)

k3d = kr.k3d
K_MAT = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
REASONS = {
    "insufficient_samples",
    "full_support",
    "confidence_reached",
    "stagnation",
    "max_iterations",
}


def _pnp_scene(n=60, outliers=15, seed=3):
    """World points in front of the camera, their pixels, then random pixels."""
    rng = np.random.default_rng(seed)
    world = rng.uniform([-1.0, -1.0, 4.0], [1.0, 1.0, 8.0], (n, 3))
    image = world[:, :2] / world[:, 2:] * 800.0 + [320.0, 240.0]
    image[-outliers:] = rng.uniform([0, 0], [640, 480], (outliers, 2))
    return np.ascontiguousarray(world), np.ascontiguousarray(image)


def _calls():
    a, b = _noisy_fundamental_scene()
    x1, x2 = _noisy_planar_scene()
    world, image = _pnp_scene()
    a_n = (a - K_MAT[:2, 2]) / 800.0
    b_n = (b - K_MAT[:2, 2]) / 800.0
    image_n = (image - K_MAT[:2, 2]) / 800.0
    return {
        "F": lambda **kw: k3d.find_fundamental(a, b, ransac_threshold=1.0, **kw),
        "E": lambda **kw: k3d.find_essential(a, b, K_MAT, **kw),
        "E normalized": lambda **kw: k3d.find_essential_normalized(
            np.ascontiguousarray(a_n), np.ascontiguousarray(b_n), **kw
        ),
        "H": lambda **kw: k3d.find_homography(x1, x2, method=8, **kw),
        "PnP": lambda **kw: k3d.solve_pnp_ransac(world, image, K_MAT, **kw),
        "PnP normalized": lambda **kw: k3d.solve_pnp_ransac_normalized(
            world, np.ascontiguousarray(image_n), **kw
        ),
    }


def test_uniform_guidance_matches_the_plain_call():
    for name, call in _calls().items():
        plain = call()
        *guided, stats = call(sampling=k3d.Sampling.uniform(), return_stats=True)
        assert len(guided) == len(plain), name
        for got, want in zip(guided, plain):
            np.testing.assert_array_equal(got, want, err_msg=name)
        assert isinstance(stats, k3d.RansacStats), name
        assert stats.num_iterations >= 1, name
        assert stats.termination_reason in REASONS, (name, stats.termination_reason)
        # The statistics alone, without guidance, change nothing either.
        *again, _ = call(return_stats=True)
        for got, want in zip(again, plain):
            np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("name", ["F", "E", "E normalized", "H", "PnP", "PnP normalized"])
def test_prosac_best_first_matches_explicit_ranking(name):
    call = _calls()[name]
    kwargs = dict(max_iterations=100, sampling=k3d.Sampling.prosac(), return_stats=True)
    *ordered, stats = call(**kwargs)
    mask = ordered[2] if name.startswith("PnP") else ordered[1]
    # The scenes put the 40 two-view or 15 PnP outliers last.
    outliers = 15 if name.startswith("PnP") else 40
    assert mask[:-outliers].mean() > 0.7
    assert mask[-outliers:].mean() < 0.1
    distances = np.arange(len(mask), dtype=np.float64)
    for scores, higher in [(distances, False), (-distances, True)]:
        *ranked, ranked_stats = call(scores=scores, higher_is_better=higher, **kwargs)
        assert len(ranked) == len(ordered)
        for actual, expected in zip(ranked, ordered):
            np.testing.assert_array_equal(actual, expected)
        assert ranked_stats.num_iterations == stats.num_iterations
        assert ranked_stats.termination_reason == stats.termination_reason


def test_scores_need_an_explicit_orientation():
    a, b = _noisy_fundamental_scene()
    scores = np.arange(len(a), dtype=np.float64)
    with pytest.raises(ValueError, match="higher_is_better"):
        k3d.find_fundamental(a, b, sampling=k3d.Sampling.prosac(), scores=scores)
    with pytest.raises(ValueError, match="scores"):
        k3d.find_fundamental(a, b, higher_is_better=True)


@pytest.mark.parametrize("sampling", [None, k3d.Sampling.uniform()])
def test_scores_require_a_ranked_sampler(sampling):
    a, b = _noisy_fundamental_scene()
    with pytest.raises(ValueError, match="PROSAC"):
        k3d.find_fundamental(a, b, sampling=sampling, scores=np.ones(1), higher_is_better=True)


def test_scores_length_mismatch_raises():
    a, b = _noisy_fundamental_scene()
    with pytest.raises(ValueError) as error:
        k3d.find_fundamental(
            a,
            b,
            sampling=k3d.Sampling.prosac(),
            scores=np.zeros(3),
            higher_is_better=False,
        )
    assert not isinstance(error.value, k3d.RansacFailureError)


def test_failed_fit_raises_ransac_failure_error():
    rng = np.random.default_rng(1)
    a = np.ascontiguousarray(rng.uniform(0, 640, (60, 2)))
    b = np.ascontiguousarray(rng.uniform(0, 640, (60, 2)))
    assert issubclass(k3d.RansacFailureError, ValueError)
    with pytest.raises(k3d.RansacFailureError):
        k3d.find_fundamental(a, b, min_inliers=50, return_stats=True)
    # AP3P fits any three points exactly; EPnP's four-point fits of noise
    # keep fewer than the four inliers it needs.
    world, image = _pnp_scene(n=20, outliers=20)
    with pytest.raises(k3d.RansacFailureError):
        k3d.solve_pnp_ransac(
            world,
            image,
            K_MAT,
            method=k3d.PnPSolverMethod.EPnP,
            threshold=0.01,
            return_stats=True,
        )


def test_plain_failure_keeps_the_legacy_value_error():
    rng = np.random.default_rng(1)
    a = np.ascontiguousarray(rng.uniform(0, 640, (60, 2)))
    b = np.ascontiguousarray(rng.uniform(0, 640, (60, 2)))
    with pytest.raises(ValueError) as error:
        k3d.find_fundamental(a, b, min_inliers=50)
    assert not isinstance(error.value, k3d.RansacFailureError)


def test_guidance_rejected_for_the_direct_method():
    x1, x2 = _noisy_planar_scene()
    scores = np.arange(len(x1), dtype=np.float64)
    with pytest.raises(ValueError):
        k3d.find_homography(
            x1, x2, method=0, sampling=k3d.Sampling.prosac(), scores=scores, higher_is_better=False
        )
    with pytest.raises(ValueError):
        k3d.find_homography(x1, x2, method=0, return_stats=True)
    a, b = _noisy_fundamental_scene()
    with pytest.raises(ValueError):
        k3d.find_fundamental(a, b, method=0, return_stats=True)
    # Direct solvers reject the RANSAC-only keywords before inspecting scores.
    with pytest.raises(ValueError, match="RANSAC method"):
        k3d.find_homography(
            x1,
            x2,
            method=0,
            scores=np.zeros(3),
            higher_is_better=False,
        )


def test_scores_may_be_strided_views():
    a, b = _noisy_fundamental_scene()
    strided = np.arange(2 * len(a), dtype=np.float64)[::2]
    assert not strided.flags.c_contiguous
    kwargs = dict(sampling=k3d.Sampling.prosac(), higher_is_better=False, ransac_threshold=1.0)
    got = k3d.find_fundamental(a, b, scores=strided, **kwargs)
    want = k3d.find_fundamental(a, b, scores=np.ascontiguousarray(strided), **kwargs)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


def test_sampling_constructor_validation():
    with pytest.raises(ValueError):
        k3d.Sampling.prosac(max_prosac_draws=0)
    with pytest.raises(ValueError):
        k3d.Sampling.prosac(uniform_fraction=2.0)
    with pytest.raises(ValueError):
        k3d.Sampling.prosac(uniform_fraction=float("nan"))
    assert "Prosac" in repr(k3d.Sampling.prosac(max_prosac_draws=1000))
    assert "Uniform" in repr(k3d.Sampling.uniform())


@pytest.mark.parametrize("first_non_collinear_outlier", [False, True])
def test_prosac_escapes_collinear_prefix(first_non_collinear_outlier):
    rng = np.random.default_rng(42)
    world = rng.uniform([-1, -1, 4], [1, 1, 8], (12, 3))
    world[:6] = np.column_stack([np.linspace(-1, 1, 6), np.zeros(6), np.full(6, 5.0)])
    image = world[:, :2] / world[:, 2:]
    if first_non_collinear_outlier:
        image[6] += [0.35, -0.25]
    _, _, mask, _, stats = k3d.solve_pnp_ransac_normalized(
        world,
        image,
        k3d.PnPSolverMethod.AP3P,
        threshold=0.001,
        max_iterations=25,
        seed=0,
        sampling=k3d.Sampling.prosac(),
        scores=np.arange(len(world), dtype=np.float64),
        higher_is_better=False,
        return_stats=True,
    )
    expected = np.ones(len(world), dtype=bool)
    if first_non_collinear_outlier:
        expected[6] = False
    np.testing.assert_array_equal(mask, expected)
    assert 5 <= stats.num_iterations <= 25


@pytest.mark.parametrize("offset,stride", [(1, 8), (0, 9)])
def test_scores_require_aligned_storage(offset, stride):
    a, b = _noisy_planar_scene()
    scores = np.ndarray(
        len(a), dtype=np.float64, buffer=bytearray(9 * len(a)), offset=offset, strides=(stride,)
    )
    with pytest.raises(ValueError, match="aligned"):
        k3d.find_homography(
            a, b, method=8, sampling=k3d.Sampling.prosac(), scores=scores, higher_is_better=True
        )


def test_short_refit_uses_ranked_sample_in_input_order():
    # The four best matches form a square. All other targets coincide, so
    # one random draw cannot reliably recover the translation.
    rng = np.random.default_rng(42)
    a = rng.uniform(0, 100, (40, 2))
    b = np.zeros_like(a)
    best = [3, 9, 20, 32]
    a[best] = [[0, 0], [100, 0], [0, 100], [100, 100]]
    b[best] = a[best] + [4, -7]
    scores = np.zeros(len(a))
    scores[best] = 1.0
    kwargs = {
        "method": 8,
        "max_iterations": 1,
        "auto_refit": True,
        "ransac_threshold": 0.1,
        "return_stats": True,
    }
    expected, mask, stats = k3d.find_homography(
        a, b, sampling=k3d.Sampling.prosac(), scores=scores, higher_is_better=True, **kwargs
    )
    np.testing.assert_array_equal(np.flatnonzero(mask), best)
    for values, higher in [(scores, True), (-scores, False)]:
        h, actual, info = k3d.find_homography(a, b, scores=values, higher_is_better=higher, **kwargs)
        np.testing.assert_array_equal(h, expected)
        np.testing.assert_array_equal(actual, mask)
        assert info.num_iterations == stats.num_iterations
        assert info.termination_reason == stats.termination_reason


def test_homography_score_defaults_still_validate_guidance():
    call = _calls()["H"]
    with pytest.raises(ValueError, match="higher_is_better"):
        call(scores=np.ones(1))
    with pytest.raises(ValueError, match="PROSAC"):
        call(sampling=k3d.Sampling.uniform(), scores=np.ones(1), higher_is_better=True)
