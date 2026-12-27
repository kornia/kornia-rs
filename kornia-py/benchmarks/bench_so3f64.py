"""Measure Python call overhead for the SO3F64 rotation binding.

Run after building the extension::

    python kornia-py/benchmarks/bench_so3f64.py
"""

from statistics import median
from timeit import repeat

from kornia_rs.algebra import SO3F64, QuatF64, Vec3F64


def main() -> None:
    vector = Vec3F64(0.3, -0.5, 0.8)
    rotation = SO3F64.exp(vector)
    matrix = rotation.matrix().as_numpy()
    quaternion = QuatF64.from_xyzw(0.0, 0.0, 0.6, 0.8)
    cases = {
        "identity": SO3F64.identity,
        "from_matrix": lambda: SO3F64.from_matrix(matrix),
        "from_quaternion": lambda: SO3F64.from_quaternion(quaternion),
        "exp": lambda: SO3F64.exp(vector),
        "log": rotation.log,
        "matrix": rotation.matrix,
        "inverse": rotation.inverse,
        "compose": lambda: rotation @ rotation,
        "rotate_vector": lambda: rotation @ vector,
    }
    number = 100_000
    for name, call in cases.items():
        seconds = repeat(call, number=number, repeat=5)
        ns_per_call = median(seconds) * 1e9 / number
        print(f"{name:>16}: {ns_per_call:8.1f} ns/call")


if __name__ == "__main__":
    main()
