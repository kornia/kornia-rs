"""Camera models (``PinholeCamera``, ``FisheyeCamera``, ``Camera``), affine BA,
two-view RANSAC, PnP RANSAC, and TSDF types, with a permissive fallback for
other ``kornia_rs.k3d`` APIs.

With ``refit=True`` (the default) every RANSAC entry point runs LO-RANSAC:
each minimal model that beats all earlier minimal models is locally optimized
from draw ``min(25, max_iterations)`` on for fundamental, essential and PnP;
for homography only one with more inliers than any model optimized before,
from draw ``min(50, max_iterations)`` on. The winner is polished once at the
end.
``find_fundamental`` uses least squares on random samples of its inliers with
annealed eight-point refits, then DEGENSAC, then a Cauchy Levenberg-Marquardt
polish within 4x the threshold; ``find_essential`` /
``find_essential_normalized`` inner RANSAC of linear eight-point fits refined
by Levenberg-Marquardt in ``(R, t)``, then a Cauchy LM polish;
``find_homography`` annealed DLT refits, then one DLT on the matches within
half the threshold; ``solve_pnp_ransac`` / ``solve_pnp_ransac_normalized``
Huber Levenberg-Marquardt, then a Huber LM polish within 1.5x the threshold.
Each polished model is returned unless it keeps too few inliers.
``two_view_estimate`` controls final LM pose refinement via ``refine='lm'``.
"""

from typing import Any, Callable, Literal, Optional, Sequence, overload

import numpy as np
import numpy.typing as npt


from .algebra import SE3F64
from .cuda import Stream

def __getattr__(name: str) -> Any: ...


class PinholeCamera:
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float = ...,
        k2: float = ...,
        p1: float = ...,
        p2: float = ...,
    ) -> None: ...

    def project(
        self, points_cam: npt.NDArray[np.float64], *, parallel: bool = False
    ) -> npt.NDArray[np.float64]: ...

    def project_with_jacobian(
        self, points_cam: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def unproject(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def undistort(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


class StereoRectifier:
    def __init__(
        self,
        left_camera: PinholeCamera,
        right_camera: PinholeCamera,
        image_size: tuple[int, int],
        rotation: npt.NDArray[np.float64],
        translation: npt.NDArray[np.float64],
    ) -> None: ...
    @property
    def baseline(self) -> float: ...
    @property
    def rectified_camera(self) -> PinholeCamera: ...
    def rectify_left(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]: ...
    def rectify_right(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]: ...


class FisheyeCamera:
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float = ...,
        k2: float = ...,
        k3: float = ...,
        k4: float = ...,
    ) -> None: ...

    def project(
        self, points_cam: npt.NDArray[np.float64], *, parallel: bool = False
    ) -> npt.NDArray[np.float64]: ...

    def project_with_jacobian(
        self, points_cam: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def unproject(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


class Camera:
    @staticmethod
    def pinhole(
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float = ...,
        k2: float = ...,
        p1: float = ...,
        p2: float = ...,
    ) -> "Camera": ...

    @staticmethod
    def fisheye(
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float = ...,
        k2: float = ...,
        k3: float = ...,
        k4: float = ...,
    ) -> "Camera": ...

    def project(
        self, points_cam: npt.NDArray[np.float64], *, parallel: bool = False
    ) -> npt.NDArray[np.float64]: ...

    def project_with_jacobian(
        self, points_cam: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def unproject(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

class StereoMatches:
    @property
    def u_right(self) -> npt.NDArray[np.float32]: ...
    @property
    def depth(self) -> npt.NDArray[np.float32]: ...
    @property
    def right_idx(self) -> npt.NDArray[np.int32]: ...


class StereoMatcher:
    def __init__(
        self,
        fx: float,
        baseline: float,
        *,
        max_hamming: int = 75,
        row_band: float = 2.0,
        min_disparity: float = 0.0,
        max_disparity: Optional[float] = None,
    ) -> None: ...
    def match(
        self,
        left_xy: npt.NDArray[np.float32],
        left_desc: npt.NDArray[np.uint8],
        right_xy: npt.NDArray[np.float32],
        right_desc: npt.NDArray[np.uint8],
    ) -> StereoMatches: ...


class AffineBaResult:
    @property
    def cameras(self) -> npt.NDArray[np.float64]: ...
    @property
    def points(self) -> npt.NDArray[np.float64]: ...
    @property
    def initial_cost(self) -> float: ...
    @property
    def cost(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def accepted_steps(self) -> int: ...
    @property
    def converged(self) -> bool: ...

def bundle_adjust_affine(
    cameras: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    camera_indices: npt.NDArray[np.int64],
    point_indices: npt.NDArray[np.int64],
    pixels: npt.NDArray[np.float64],
    fixed_point_indices: Sequence[int] | npt.NDArray[np.integer[Any]],
    *,
    max_iterations: int = 100,
    robust_scale: float = 2.0,
    cost_tolerance: float = 1e-7,
    initial_damping: float = 1e-3,
    max_trials: int = 30,
) -> AffineBaResult: ...

class Sampling:
    """How a k3d RANSAC function draws its minimal samples.

    Homography RANSAC (``method=8``) defaults to PROSAC with scores.
    Otherwise the default is uniform and scores require explicit PROSAC.
    PROSAC uses best-first input order without scores. With scores, pass an
    explicit ``higher_is_better`` orientation to the RANSAC call. With
    PROSAC's default ``uniform_fraction=0``, confidence-based stopping is a
    heuristic.
    """
    @staticmethod
    def uniform() -> Sampling: ...
    @staticmethod
    def prosac(
        max_prosac_draws: int = 100000, uniform_fraction: float = 0.0
    ) -> Sampling: ...

class RansacStats:
    """Statistics of one RANSAC run (``return_stats=True``)."""
    @property
    def num_iterations(self) -> int: ...
    @property
    def termination_reason(
        self,
    ) -> Literal[
        "insufficient_samples",
        "full_support",
        "confidence_reached",
        "stagnation",
        "max_iterations",
    ]: ...

class RansacFailureError(ValueError):
    """A guided or ``return_stats`` RANSAC call recovered no model."""

class PnPSolverMethod:
    EPnP: PnPSolverMethod
    AP3P: PnPSolverMethod
    P3P: PnPSolverMethod

_TwoViewResult = tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]
_TwoViewWithStats = tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8], RansacStats]
_PnPResult = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.uint8], int]
_PnPWithStats = tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.uint8], int, RansacStats
]

@overload
def find_homography(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 0,
    ransac_threshold: Optional[float] = None,
    max_iterations: int = 2000,
    min_inliers: int = 4,
    seed: Optional[int] = 0,
    *,
    confidence: float = 0.9999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _TwoViewResult: ...
@overload
def find_homography(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 0,
    ransac_threshold: Optional[float] = None,
    max_iterations: int = 2000,
    min_inliers: int = 4,
    seed: Optional[int] = 0,
    *,
    confidence: float = 0.9999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _TwoViewWithStats: ...
@overload
def find_homography(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 0,
    ransac_threshold: Optional[float] = None,
    max_iterations: int = 2000,
    min_inliers: int = 4,
    seed: Optional[int] = 0,
    *,
    confidence: float = 0.9999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _TwoViewResult | _TwoViewWithStats: ...

@overload
def find_fundamental(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 8,
    ransac_threshold: float = 0.5,
    max_iterations: int = 1000,
    min_inliers: int = 8,
    seed: Optional[int] = 0,
    *,
    solver: Literal["7point", "8point"] = "7point",
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _TwoViewResult: ...
@overload
def find_fundamental(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 8,
    ransac_threshold: float = 0.5,
    max_iterations: int = 1000,
    min_inliers: int = 8,
    seed: Optional[int] = 0,
    *,
    solver: Literal["7point", "8point"] = "7point",
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _TwoViewWithStats: ...
@overload
def find_fundamental(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    method: int = 8,
    ransac_threshold: float = 0.5,
    max_iterations: int = 1000,
    min_inliers: int = 8,
    seed: Optional[int] = 0,
    *,
    solver: Literal["7point", "8point"] = "7point",
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _TwoViewResult | _TwoViewWithStats: ...

@overload
def find_essential(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    k1: npt.NDArray[np.float64],
    k2: Optional[npt.NDArray[np.float64]] = None,
    *,
    ransac_threshold: float = 0.75,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _TwoViewResult: ...
@overload
def find_essential(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    k1: npt.NDArray[np.float64],
    k2: Optional[npt.NDArray[np.float64]] = None,
    *,
    ransac_threshold: float = 0.75,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _TwoViewWithStats: ...
@overload
def find_essential(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    k1: npt.NDArray[np.float64],
    k2: Optional[npt.NDArray[np.float64]] = None,
    *,
    ransac_threshold: float = 0.75,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _TwoViewResult | _TwoViewWithStats: ...

@overload
def find_essential_normalized(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    *,
    ransac_threshold: float = 0.00075,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _TwoViewResult: ...
@overload
def find_essential_normalized(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    *,
    ransac_threshold: float = 0.00075,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _TwoViewWithStats: ...
@overload
def find_essential_normalized(
    pts1: npt.NDArray[np.float64],
    pts2: npt.NDArray[np.float64],
    *,
    ransac_threshold: float = 0.00075,
    max_iterations: int = 1000,
    min_inliers: int = 5,
    seed: Optional[int] = 0,
    confidence: float = 0.999999,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _TwoViewResult | _TwoViewWithStats: ...

@overload
def solve_pnp_ransac(
    world: npt.NDArray[np.float64],
    image: npt.NDArray[np.float64],
    k: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 4.0,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _PnPResult: ...
@overload
def solve_pnp_ransac(
    world: npt.NDArray[np.float64],
    image: npt.NDArray[np.float64],
    k: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 4.0,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _PnPWithStats: ...
@overload
def solve_pnp_ransac(
    world: npt.NDArray[np.float64],
    image: npt.NDArray[np.float64],
    k: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 4.0,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _PnPResult | _PnPWithStats: ...

@overload
def solve_pnp_ransac_normalized(
    world: npt.NDArray[np.float64],
    normalized_image: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 0.01,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[False] = False,
) -> _PnPResult: ...
@overload
def solve_pnp_ransac_normalized(
    world: npt.NDArray[np.float64],
    normalized_image: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 0.01,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: Literal[True],
) -> _PnPWithStats: ...
@overload
def solve_pnp_ransac_normalized(
    world: npt.NDArray[np.float64],
    normalized_image: npt.NDArray[np.float64],
    method: PnPSolverMethod = ...,
    threshold: float = 0.01,
    max_iterations: int = 1000,
    confidence: float = 0.9999,
    lo_every: int = 0,
    seed: Optional[int] = 0,
    *,
    refit: bool = True,
    auto_refit: bool = False,
    sampling: Optional[Sampling] = None,
    scores: Optional[npt.NDArray[np.float64]] = None,
    higher_is_better: Optional[bool] = None,
    return_stats: bool,
) -> _PnPResult | _PnPWithStats: ...

class LidarError(ValueError):
    """Scan data does not fit together."""

class Scan:
    """One lidar sweep: points with a capture time each. Immutable; the
    arrays it returns are read-only views."""

    def __init__(
        self,
        points: npt.NDArray[np.float64],
        times: npt.NDArray[np.float64],
        intensities: Optional[npt.NDArray[np.float32]] = None,
    ) -> None: ...
    def __len__(self) -> int: ...
    @property
    def points(self) -> npt.NDArray[np.float64]: ...
    @property
    def times(self) -> npt.NDArray[np.float64]: ...
    @property
    def intensities(self) -> Optional[npt.NDArray[np.float32]]: ...
    @property
    def time_span(self) -> Optional[tuple[float, float]]: ...
    def deskew(self, t_ref: float, pose_at: Callable[[float], SE3F64]) -> Scan: ...
    def deskew_constant_velocity(
        self,
        delta: SE3F64,
        duration: float,
        t_ref: float,
        *,
        min_range: float = 0.0,
        max_range: float = ...,
    ) -> Scan: ...
    def deskew_first_per_voxel(
        self,
        delta: SE3F64,
        duration: float,
        t_ref: float,
        voxel_size: float,
        *,
        min_range: float = 0.0,
        max_range: float = ...,
    ) -> npt.NDArray[np.float64]: ...
    def transformed(self, base_t_sensor: SE3F64) -> Scan: ...
    @staticmethod
    def merge(scans: Sequence[tuple[Scan, SE3F64]]) -> Scan: ...
    def to_pointcloud(self) -> npt.NDArray[np.float64]: ...

class LaserScan:
    """One sweep of a planar lidar: a range per beam. Immutable; the arrays it
    returns are read-only views."""

    def __init__(
        self,
        ranges: npt.NDArray[np.float32],
        intensities: Optional[npt.NDArray[np.float32]] = None,
        *,
        angle_min: float,
        angle_increment: float,
        time_increment: float,
        range_min: float,
        range_max: float,
    ) -> None: ...
    @property
    def ranges(self) -> npt.NDArray[np.float32]: ...
    @property
    def intensities(self) -> Optional[npt.NDArray[np.float32]]: ...
    @property
    def angle_min(self) -> float: ...
    @property
    def angle_increment(self) -> float: ...
    @property
    def time_increment(self) -> float: ...
    @property
    def range_min(self) -> float: ...
    @property
    def range_max(self) -> float: ...
    def to_scan(self) -> Scan: ...

def constant_velocity(delta: SE3F64, t0: float, t1: float) -> Callable[[float], SE3F64]: ...

def first_per_voxel(
    points: npt.NDArray[np.float64], voxel_size: float
) -> npt.NDArray[np.float64]: ...

class VoxelPointMap:
    """Local map of a lidar odometry: at most ``max_points`` points per voxel,
    none too close to another."""

    def __init__(self, voxel_size: float, max_points: int) -> None: ...
    @property
    def voxel_size(self) -> float: ...
    @property
    def num_points(self) -> int: ...
    @property
    def num_voxels(self) -> int: ...
    def points(self) -> npt.NDArray[np.float64]: ...
    def add_points(self, points: npt.NDArray[np.float64]) -> None: ...
    def remove_far(
        self, origin: Sequence[float] | npt.NDArray[np.float64], max_distance: float
    ) -> None: ...
    def clear(self) -> None: ...

class MapIcpParams:
    """Stopping rule and mode of ``align_to_map``. Immutable."""

    def __init__(
        self,
        *,
        max_iterations: int = 500,
        convergence: float = 1e-4,
        planar: bool = False,
    ) -> None: ...
    @property
    def max_iterations(self) -> int: ...
    @property
    def convergence(self) -> float: ...
    @property
    def planar(self) -> bool: ...

class MapIcpResult:
    """Result of ``align_to_map``. Immutable."""

    @property
    def pose(self) -> SE3F64: ...
    @property
    def iterations(self) -> int: ...
    @property
    def num_correspondences(self) -> int: ...
    @property
    def information(self) -> npt.NDArray[np.float64]: ...

def align_to_map(
    scan: npt.NDArray[np.float64],
    map: VoxelPointMap,
    initial: SE3F64,
    max_distance: float,
    kernel: float,
    params: Optional[MapIcpParams] = None,
) -> MapIcpResult: ...

class AdaptiveThreshold:
    """Correspondence threshold of an odometry, from its prediction errors."""

    def __init__(self, initial: float, min_motion: float, max_range: float) -> None: ...
    @property
    def threshold(self) -> float: ...
    def update(self, deviation: SE3F64) -> None: ...

class CorrelativeError(ValueError):
    """A likelihood grid cannot be built, or a scan cannot be matched against it."""

class LikelihoodGrid2d:
    """Map points of a planar lidar, blurred onto a grid with a cell centre on
    ``anchor``, for ``correlative_match``."""

    def __init__(
        self,
        points: npt.NDArray[np.float64],
        resolution: float,
        sigma: float,
        anchor: Sequence[float] | npt.NDArray[np.float64],
    ) -> None: ...
    def rebuild(
        self,
        points: npt.NDArray[np.float64],
        anchor: Sequence[float] | npt.NDArray[np.float64],
    ) -> None: ...
    def snap(
        self, point: Sequence[float] | npt.NDArray[np.float64]
    ) -> tuple[float, float]: ...

class CorrelativeParams:
    """Search windows and odometry penalty of ``correlative_match``, in metres
    and radians. Immutable."""

    def __init__(
        self,
        *,
        linear_window: float = 0.15,
        angular_window: float = ...,
        coarse_angle_step: float = ...,
        fine_angle_step: float = ...,
        penalize: bool = True,
        distance_variance: float = 0.09,
        angle_variance: float = ...,
        min_distance_penalty: float = 0.5,
        min_angle_penalty: float = 0.9,
        beam_count: Optional[int] = None,
    ) -> None: ...
    @property
    def linear_window(self) -> float: ...
    @property
    def angular_window(self) -> float: ...
    @property
    def coarse_angle_step(self) -> float: ...
    @property
    def fine_angle_step(self) -> float: ...
    @property
    def penalize(self) -> bool: ...
    @property
    def distance_variance(self) -> float: ...
    @property
    def angle_variance(self) -> float: ...
    @property
    def min_distance_penalty(self) -> float: ...
    @property
    def min_angle_penalty(self) -> float: ...
    @property
    def beam_count(self) -> Optional[int]: ...

class CorrelativeResult:
    """Result of ``correlative_match``. Immutable."""

    @property
    def pose(self) -> SE3F64: ...
    @property
    def response(self) -> float: ...
    @property
    def covariance(self) -> npt.NDArray[np.float64]: ...

def correlative_match(
    grid: LikelihoodGrid2d,
    scan: npt.NDArray[np.float64],
    guess: SE3F64,
    params: Optional[CorrelativeParams] = None,
) -> CorrelativeResult: ...

def facing_points(
    points: npt.NDArray[np.float64],
    viewpoint: Sequence[float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]: ...

class TsdfVolume:
    """Sparse TSDF volume (8^3 voxel blocks) fused from pinhole depth images.
    ``stream`` (a ``kornia_rs.cuda.Stream``) runs it on the GPU with the CPU's
    exact results; ``None`` runs on the CPU. A foreign stream only picks the
    device; the work runs on kornia's stream for that device."""

    def __init__(
        self,
        voxel_size: float,
        trunc_voxels: float = 4.0,
        *,
        max_weight: int = 65535,
        max_color_weight: int = 16,
        color: bool = False,
        block_capacity: int = 4096,
        growth: Literal["geometric", "fixed"] = "geometric",
        kernel: Literal["simd", "scalar"] = "simd",
        stream: Optional[Stream] = None,
    ) -> None: ...
    def integrate(
        self,
        depth: npt.NDArray[np.uint16] | npt.NDArray[np.float32],
        k: npt.NDArray[np.float64],
        world_from_camera: npt.NDArray[np.float64],
        *,
        depth_scale: Optional[float] = None,
        rgb: Optional[npt.NDArray[np.uint8]] = None,
        depth_min: float = 0.1,
        depth_max: float = 10.0,
    ) -> dict[str, int]: ...
    def extract_mesh(
        self, *, weight_threshold: int = 1, normals: bool = True, colors: bool = False
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.uint32],
        Optional[npt.NDArray[np.float32]],
        Optional[npt.NDArray[np.uint8]],
    ]: ...
    def raycast(
        self,
        k: npt.NDArray[np.float64],
        world_from_camera: npt.NDArray[np.float64],
        width: int,
        height: int,
        *,
        depth_min: float = 0.1,
        depth_max: float = 10.0,
        weight_threshold: int = 1,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...

class TsdfSensor:
    """One depth camera of a ``SubmapTsdf`` agent's rig."""

    def __init__(
        self,
        sensor_id: int,
        k: npt.NDArray[np.float64],
        width: int,
        height: int,
        body_from_sensor: Optional[npt.NDArray[np.float64]] = None,
        *,
        depth_min: float = 0.1,
        depth_max: float = 10.0,
    ) -> None: ...

class SubmapTsdf:
    """TSDF submaps of several agents; ``set_submap_poses`` moves submaps
    rigidly without re-integrating. Submap ids are ``(agent, seq)``.
    ``stream`` works as in ``TsdfVolume``."""

    def __init__(
        self,
        voxel_size: float,
        trunc_voxels: float = 4.0,
        *,
        max_weight: int = 65535,
        max_color_weight: int = 16,
        color: bool = False,
        block_capacity: int = 1024,
        arena_blocks: int = 16384,
        max_submaps: int = 64,
        growth: Literal["geometric", "fixed"] = "geometric",
        kernel: Literal["simd", "scalar"] = "simd",
        stream: Optional[Stream] = None,
    ) -> None: ...
    def add_agent(
        self,
        agent: int,
        sensors: Sequence[TsdfSensor],
        *,
        max_steps: Optional[int] = None,
        max_translation: Optional[float] = None,
        max_rotation: Optional[float] = None,
        max_blocks: Optional[int] = None,
        frame: Literal["translation", "body"] = "translation",
    ) -> None: ...
    def integrate(
        self,
        agent: int,
        stamp: int,
        world_from_body: npt.NDArray[np.float64],
        depths: dict[int, npt.NDArray[np.uint16] | npt.NDArray[np.float32]],
        *,
        rgbs: Optional[dict[int, npt.NDArray[np.uint8]]] = None,
        depth_scale: Optional[float] = None,
    ) -> dict[str, Any]: ...
    def set_submap_poses(
        self, poses: dict[tuple[int, int], npt.NDArray[np.float64]]
    ) -> None: ...
    def submap_ids(self) -> list[tuple[int, int]]: ...
    def submap_pose(
        self, submap: tuple[int, int]
    ) -> Optional[npt.NDArray[np.float64]]: ...
    def extract_mesh(
        self,
        *,
        agents: Optional[Sequence[int]] = None,
        weight_threshold: int = 1,
        normals: bool = True,
        colors: bool = False,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.uint32],
        Optional[npt.NDArray[np.float32]],
        Optional[npt.NDArray[np.uint8]],
    ]: ...
    def num_blocks(self, agent: Optional[int] = None) -> int: ...
    def memory_bytes(self, agent: Optional[int] = None) -> int: ...
