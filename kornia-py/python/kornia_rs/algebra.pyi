"""Type stubs for the ``kornia_rs.algebra`` submodule."""

from typing import Sequence, overload

import numpy as np
import numpy.typing as npt


class Vec3F32:
    def __init__(self, x: float, y: float, z: float) -> None: ...

    @staticmethod
    def from_numpy(values: np.ndarray) -> "Vec3F32": ...

    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...

    @property
    def z(self) -> float: ...

    def as_numpy(self) -> np.ndarray: ...


class Vec3F64:
    def __init__(self, x: float, y: float, z: float) -> None: ...

    @staticmethod
    def from_numpy(values: np.ndarray) -> "Vec3F64": ...

    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...

    @property
    def z(self) -> float: ...

    def as_numpy(self) -> np.ndarray: ...


class Mat3F32:
    @staticmethod
    def identity() -> "Mat3F32": ...

    @staticmethod
    def from_numpy(values: npt.NDArray[np.float32]) -> "Mat3F32": ...

    def as_numpy(self) -> npt.NDArray[np.float32]: ...
    def transpose(self) -> "Mat3F32": ...
    def inverse(self) -> "Mat3F32": ...

    @overload
    def __matmul__(self, other: "Mat3F32") -> "Mat3F32": ...
    @overload
    def __matmul__(self, other: Vec3F32) -> Vec3F32: ...


class Mat3F64:
    @staticmethod
    def identity() -> "Mat3F64": ...

    @staticmethod
    def from_numpy(values: npt.NDArray[np.float64]) -> "Mat3F64": ...

    def as_numpy(self) -> npt.NDArray[np.float64]: ...
    def transpose(self) -> "Mat3F64": ...
    def inverse(self) -> "Mat3F64": ...

    @overload
    def __matmul__(self, other: "Mat3F64") -> "Mat3F64": ...
    @overload
    def __matmul__(self, other: Vec3F64) -> Vec3F64: ...


class QuatF32:
    """Immutable unit float32 quaternion stored in ``[x, y, z, w]`` order."""

    @staticmethod
    def identity() -> "QuatF32": ...

    @staticmethod
    def from_xyzw(x: float, y: float, z: float, w: float) -> "QuatF32": ...

    @staticmethod
    def from_wxyz(w: float, x: float, y: float, z: float) -> "QuatF32":
        """Build from ``(w, x, y, z)``; stored and returned by ``as_numpy()`` in ``[x, y, z, w]`` order."""
        ...

    @staticmethod
    def from_numpy(values: npt.NDArray[np.float32]) -> "QuatF32":
        """Build from a ``(4,)`` float32 array in ``[x, y, z, w]`` order (must be unit length within ``1e-6``)."""
        ...

    def as_numpy(self) -> npt.NDArray[np.float32]:
        """Return a new C-contiguous ``(4,)`` float32 array in ``[x, y, z, w]`` order."""
        ...

    def inverse(self) -> "QuatF32": ...
    def to_matrix(self) -> Mat3F32: ...

    @overload
    def __matmul__(self, other: "QuatF32") -> "QuatF32": ...
    @overload
    def __matmul__(self, other: Vec3F32) -> Vec3F32: ...


class QuatF64:
    """Immutable unit float64 quaternion stored in ``[x, y, z, w]`` order."""

    @staticmethod
    def identity() -> "QuatF64": ...

    @staticmethod
    def from_xyzw(x: float, y: float, z: float, w: float) -> "QuatF64": ...

    @staticmethod
    def from_wxyz(w: float, x: float, y: float, z: float) -> "QuatF64":
        """Build from ``(w, x, y, z)``; stored and returned by ``as_numpy()`` in ``[x, y, z, w]`` order."""
        ...

    @staticmethod
    def from_numpy(values: npt.NDArray[np.float64]) -> "QuatF64":
        """Build from a ``(4,)`` float64 array in ``[x, y, z, w]`` order (must be unit length within ``1e-6``)."""
        ...

    def as_numpy(self) -> npt.NDArray[np.float64]:
        """Return a new C-contiguous ``(4,)`` float64 array in ``[x, y, z, w]`` order."""
        ...

    def inverse(self) -> "QuatF64": ...
    def to_matrix(self) -> Mat3F64: ...

    @overload
    def __matmul__(self, other: "QuatF64") -> "QuatF64": ...
    @overload
    def __matmul__(self, other: Vec3F64) -> Vec3F64: ...


class SO3F64:
    """Immutable float64 three-dimensional rotation."""

    @staticmethod
    def identity() -> "SO3F64": ...

    @staticmethod
    def from_matrix(matrix: npt.NDArray[np.float64]) -> "SO3F64": ...

    @staticmethod
    def from_quaternion(quaternion: QuatF64) -> "SO3F64": ...

    @staticmethod
    def exp(vector: Vec3F64) -> "SO3F64": ...

    def log(self) -> Vec3F64: ...
    def matrix(self) -> npt.NDArray[np.float64]: ...
    def inverse(self) -> "SO3F64": ...

    @overload
    def __matmul__(self, other: "SO3F64") -> "SO3F64": ...
    @overload
    def __matmul__(self, other: Vec3F64) -> Vec3F64: ...


class SE3F64:
    @staticmethod
    def identity() -> "SE3F64": ...

    @staticmethod
    def from_array(values: Sequence[float] | npt.NDArray[np.float64]) -> "SE3F64": ...

    def to_array(self) -> npt.NDArray[np.float64]: ...

    @staticmethod
    def from_matrix(matrix: npt.NDArray[np.float64]) -> "SE3F64": ...

    def matrix(self) -> npt.NDArray[np.float64]: ...
    def inverse(self) -> "SE3F64": ...
    def __matmul__(self, other: "SE3F64") -> "SE3F64": ...


class Sim3F32:
    """Immutable single-precision 3D similarity acting on column vectors."""

    @staticmethod
    def identity() -> Sim3F32:
        """Returns:
            A unit-scale transform that leaves every point unchanged.
        """

    @staticmethod
    def from_scale_rotation_translation(
        scale: float, rotation: QuatF32, translation: Vec3F32
    ) -> Sim3F32:
        """Args:
            scale: Uniform magnification stored as a positive, normal float32.
            rotation: A QuatF32, normalized to remove length drift.
            translation: A finite Vec3F32 added after scaling and rotation.

        Returns:
            The similarity mapping p to scale * rotation(p) + translation.

        Raises:
            ValueError: Invalid components, overflow or a stored scale below 2**-126.
        """

    @staticmethod
    def from_matrix(matrix: npt.NDArray[np.float32]) -> Sim3F32:
        """Args:
            matrix: An aligned (4, 4) float32 array with last row [0, 0, 0, 1].
                Strided and read-only views are accepted.

        Returns:
            A similarity whose upper-left block is a positive multiple of
            a proper rotation, with tolerance 2e-6 after removing scale.

        Raises:
            TypeError: Wrong dtype or number of dimensions.
            ValueError: Invalid shape, alignment, borrow or similarity matrix,
                or a stored scale below 2**-126.
        """

    @staticmethod
    def exp(upsilon: Vec3F32, omega: Vec3F32, sigma: float) -> Sim3F32:
        """Args:
            upsilon: Three translation velocity components, before integration.
            omega: Three rotation velocity components in radians.
            sigma: Natural logarithm of the scale.

        Returns:
            The exponential of these seven tangent coordinates in that order.

        Raises:
            ValueError: Non-finite input or output, or stored scale below 2**-126.
        """

    def log(self) -> tuple[Vec3F32, Vec3F32, float]:
        """Returns:
            (upsilon, omega, sigma) for exp, with the translation velocity,
            rotation velocity in radians and natural log of scale, in that order.

        Raises:
            ValueError: A tangent component exceeds the finite float32 range.
        """

    def scale(self) -> float:
        """Returns:
            The uniform scale encoded by the transform.
        """

    def matrix(self) -> npt.NDArray[np.float32]:
        """Returns:
            An independent C-contiguous (4, 4) float32 matrix for column vectors.
        """

    def inverse(self) -> Sim3F32:
        """Returns:
            The similarity that maps transformed points back to their input frame.

        Raises:
            ValueError: Non-finite inverse or stored scale below 2**-126.
        """

    @overload
    def __matmul__(self, other: Vec3F32) -> Vec3F32:
        """Args:
            other: A point in the input frame.

        Returns:
            The point after rotation, scaling and translation.

        Raises:
            ValueError: A transformed coordinate is non-finite.
        """
    @overload
    def __matmul__(self, other: Sim3F32) -> Sim3F32:
        """Args:
            other: The similarity to apply first.

        Returns:
            A new similarity representing both operations.

        Raises:
            ValueError: The result is non-finite or the product scale is below 1e-6.
        """
