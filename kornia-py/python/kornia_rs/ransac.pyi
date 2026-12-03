"""Type stubs for ``kornia_rs.ransac``: RANSAC for F, E and H on the
crate's staged engine, with optional SPRT, LO and sigma-consensus scoring."""

from typing import Literal, Optional

import numpy as np
import numpy.typing as npt

class RansacTwoViewResult:
    @property
    def model(self) -> Optional[list[float]]:
        """Best 3x3 model, row-major, or None if no model was found."""
    @property
    def inliers(self) -> list[bool]: ...
    @property
    def num_iters(self) -> int: ...
    @property
    def score(self) -> float:
        """Inlier count for scorer="threshold", sigma-weighted sum for "magsac"."""

def fundamental(
    matches: npt.NDArray[np.float64],
    threshold: float = 1.0,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: Optional[int] = None,
    *,
    solver: Literal["7point", "8point"] = "7point",
    lo_every: int = 0,
    use_sprt: bool = False,
    sprt_epsilon: float = 0.5,
    sprt_delta: float = 0.01,
    scorer: Literal["threshold", "magsac"] = "threshold",
    max_sigma: Optional[float] = None,
) -> RansacTwoViewResult: ...
def essential(
    matches: npt.NDArray[np.float64],
    threshold: float = 1e-4,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: Optional[int] = None,
    *,
    lo_every: int = 0,
    use_sprt: bool = False,
    sprt_epsilon: float = 0.5,
    sprt_delta: float = 0.01,
    scorer: Literal["threshold", "magsac"] = "threshold",
    max_sigma: Optional[float] = None,
) -> RansacTwoViewResult: ...
def homography(
    matches: npt.NDArray[np.float64],
    threshold: float = 4.0,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: Optional[int] = None,
    *,
    lo_every: int = 0,
    use_sprt: bool = False,
    sprt_epsilon: float = 0.5,
    sprt_delta: float = 0.01,
    scorer: Literal["threshold", "magsac"] = "threshold",
    max_sigma: Optional[float] = None,
) -> RansacTwoViewResult: ...
