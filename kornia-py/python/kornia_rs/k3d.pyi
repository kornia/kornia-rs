"""Camera-model and affine bundle-adjustment APIs for ``kornia_rs.k3d``."""

from typing import Any, Sequence

import numpy as np
import numpy.typing as npt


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

    def project(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def project_parallel(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def project_with_jacobian(
        self, points_cam: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def unproject(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def undistort(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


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

    def project(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def project_parallel(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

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

    def project(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def project_parallel(self, points_cam: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    def project_with_jacobian(
        self, points_cam: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

    def unproject(self, pixels: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


def __getattr__(name: str) -> Any: ...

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
