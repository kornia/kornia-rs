"""What `kornia_rs.k3d.solve_pnp_ransac` and `solve_pnp_ransac_normalized` return.

The bindings route directly to `kornia_3d::pnp::solve_pnp_ransac` and
`solve_pnp_ransac_normalized`: same engine, 4-point EPnP / 3-point AP3P minimal
solvers, adaptive without-replacement cap, optional SPRT/LO, and post-sampling
EPnP refit + incumbent LM polish (disabled when `refit=False`). Both refit and
polish are rescored on all points, so the mask always belongs to the returned
pose.
"""

import numpy as np
import pytest

from kornia_rs.k3d import PnPSolverMethod, solve_pnp_ransac, solve_pnp_ransac_normalized

# Pure numerics on objects private to each call: the stress run's 8 threads still
# run every test at once, but 50 iterations each only repeat that work (#1466).
pytestmark = pytest.mark.iterations(1)

K = np.array([[800.0, 0, 640.0], [0, 800.0, 480.0], [0, 0, 1]], dtype=np.float64)


def _rotate(R, axis, angle):
    k = np.zeros(3)
    k[axis] = 1.0
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx) @ R


def _project(world, R, t):
    pc = world @ R.T + t
    return pc[:, :2] / pc[:, 2:] * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]


_ANGLE = np.deg2rad(12.0)
R_TRUE = np.array(
    [[np.cos(_ANGLE), 0, np.sin(_ANGLE)], [0, 1, 0], [-np.sin(_ANGLE), 0, np.cos(_ANGLE)]]
)
T_TRUE = np.array([0.2, -0.1, 4.0])


def _scene(seed: int, n: int = 80, n_outliers: int = 20, noise: float = 0.7, planar: bool = False):
    rng = np.random.default_rng(seed)
    world = rng.uniform(-1.0, 1.0, size=(n, 3))
    if planar:
        world[:, 2] = 0.0
    image = _project(world, R_TRUE, T_TRUE)
    image += rng.normal(scale=noise, size=image.shape)
    outliers = rng.choice(n, size=n_outliers, replace=False)
    image[outliers] = rng.uniform([0, 0], [1280, 960], size=(n_outliers, 2))
    return world, image


def _reprojection(world, image, R, t):
    return np.linalg.norm(_project(world, R, t) - image, axis=1)


def _cost(world, image, R, t):
    return float(np.sum(_reprojection(world, image, R, t) ** 2))


def _minimum_cost(world, image, R, t, iterations=50):
    """Reprojection cost at the minimum nearest `(R, t)`, by float64 Gauss-Newton."""

    def step(R_, t_, d):
        angle = np.linalg.norm(d[:3])
        if angle > 0:
            k = d[:3] / angle
            kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R_ = (np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx) @ R_
        return R_, t_ + d[3:]

    def residuals(R_, t_):
        return (_project(world, R_, t_) - image).ravel()

    for _ in range(iterations):
        r = residuals(R, t)
        J = np.empty((r.size, 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = 1e-7
            J[:, j] = (residuals(*step(R, t, d)) - residuals(*step(R, t, -d))) / 2e-7
        delta = np.linalg.lstsq(J, -r, rcond=None)[0]
        R, t = step(R, t, delta)
        if np.linalg.norm(delta) < 1e-12:
            break
    return _cost(world, image, R, t)


def _rotation_error_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R @ R_TRUE.T) - 1) / 2, -1, 1))))


def _three_point_scene():
    return _scene(seed=7, n=3, n_outliers=0, noise=0.3)


def _four_point_scene():
    # Too few points for the driver's refit, which needs more than the
    # four-point EPnP sample, but enough for its polish.
    return _scene(seed=1, n=4, n_outliers=0, noise=1.0)


def _planar_scene():
    # 60 inliers on the plane z = 0. Before kornia-rs#1463 the binding's
    # polish moved the pose off its mask here (EPnP: 45 inliers reported, 60
    # under the returned pose).
    return _scene(seed=7, planar=True)


def test_four_point_epnp_pose_is_polished():
    # The minimal EPnP pose costs 1.95x the minimum on this fixture; the
    # polish brings it to within 1.01x.
    world, image = _four_point_scene()
    R, t, mask, count = solve_pnp_ransac(
        world, image, K, method=PnPSolverMethod.EPnP, threshold=20.0, seed=1
    )
    assert count == 4 and mask.all()
    assert _cost(world, image, R, t) <= 1.05 * _minimum_cost(world, image, R, t)


@pytest.mark.parametrize(
    "method",
    [PnPSolverMethod.EPnP, PnPSolverMethod.AP3P, PnPSolverMethod.P3P],
    ids=["epnp", "ap3p", "p3p"],
)
def test_planar_pose_is_polished(method):
    # The driver's refit solves EPnP from scratch, which fails on coplanar
    # points; the polish starts from the RANSAC pose. Without it this scene
    # came back with 45 (EPnP) or 59 (AP3P) inliers and 0.8 or 2.5 degrees of
    # rotation error.
    world, image = _planar_scene()
    R, t, mask, count = solve_pnp_ransac(world, image, K, method=method, threshold=4.0, seed=2)
    assert count == 60
    assert _rotation_error_deg(R) < 0.5


@pytest.mark.parametrize("use_sprt", [False, True])
@pytest.mark.parametrize(
    ("method", "make_scene"),
    [
        (PnPSolverMethod.EPnP, lambda: _scene(seed=5)),
        (PnPSolverMethod.AP3P, lambda: _scene(seed=5)),
        (PnPSolverMethod.EPnP, _planar_scene),
        (PnPSolverMethod.AP3P, _planar_scene),
        (PnPSolverMethod.EPnP, _four_point_scene),
        (PnPSolverMethod.AP3P, _three_point_scene),
        (PnPSolverMethod.P3P, lambda: _scene(seed=5)),
        (PnPSolverMethod.P3P, _planar_scene),
        (PnPSolverMethod.P3P, _three_point_scene),
    ],
    ids=[
        "epnp", "ap3p", "epnp-planar", "ap3p-planar", "epnp-4pt", "ap3p-3pt",
        "p3p", "p3p-planar", "p3p-3pt",
    ],
)
def test_mask_matches_the_returned_pose(method, make_scene, use_sprt):
    world, image = make_scene()
    threshold = 4.0
    R, t, mask, count = solve_pnp_ransac(
        world, image, K, method=method, threshold=threshold, seed=2, use_sprt=use_sprt
    )
    errors = _reprojection(world, image, R, t)
    # The binding classifies in f32; skip only points within 1 % of the threshold.
    clear = np.abs(errors - threshold) > 0.01 * threshold
    assert np.array_equal(mask.astype(bool)[clear], errors[clear] < threshold)
    assert count == int(mask.sum())


@pytest.mark.parametrize(
    "method", [PnPSolverMethod.EPnP, PnPSolverMethod.AP3P, PnPSolverMethod.P3P]
)
def test_returned_pose_is_a_local_minimum_on_its_inliers(method):
    # The driver's refit is an LM minimum over the set it was fit to. On this
    # scene every error is far from the threshold, so that set is the returned
    # inlier set; in general the two can differ.
    world, image = _scene(seed=3)
    threshold = 4.0
    R, t, mask, count = solve_pnp_ransac(world, image, K, method=method, threshold=threshold, seed=11)
    inliers = mask.astype(bool)
    assert count == inliers.sum() >= 50
    errors = _reprojection(world, image, R, t)
    assert np.all(np.abs(errors - threshold) >= 0.25 * threshold)

    def cost(R_, t_):
        return _cost(world[inliers], image[inliers], R_, t_)

    # No small rotation or translation lowers the inliers' reprojection error
    # (the LM runs in f32, hence the relative tolerance).
    base = cost(R, t)
    for axis in range(3):
        for step in (-2e-4, 2e-4):
            assert cost(_rotate(R, axis, step), t) >= base * (1 - 1e-4)
            dt = np.zeros(3)
            dt[axis] = step * 0.1
            assert cost(R, t + dt) >= base * (1 - 1e-4)


def test_solve_pnp_ransac_refit_false_skips_polish():
    world, image = _four_point_scene()
    R_raw, t_raw, _, count_raw = solve_pnp_ransac(
        world, image, K, method=PnPSolverMethod.EPnP, threshold=20.0, seed=1, refit=False
    )
    R_ref, t_ref, _, count_ref = solve_pnp_ransac(
        world, image, K, method=PnPSolverMethod.EPnP, threshold=20.0, seed=1, refit=True
    )
    assert count_raw == 4 and count_ref == 4
    assert _cost(world, image, R_ref, t_ref) < _cost(world, image, R_raw, t_raw)


def test_solve_pnp_ransac_normalized_recovers_pose():
    world, image = _scene(seed=5)
    norm_image = np.ascontiguousarray((image - K[:2, 2]) / np.array([K[0, 0], K[1, 1]]))
    R, t, mask, count = solve_pnp_ransac_normalized(
        world, norm_image, method=PnPSolverMethod.EPnP, threshold=4.0 / 800.0, seed=2
    )
    assert count >= 55
    assert int(mask.sum()) == count
    assert _rotation_error_deg(R) < 0.5
    assert np.linalg.norm(t - T_TRUE) < 0.1
