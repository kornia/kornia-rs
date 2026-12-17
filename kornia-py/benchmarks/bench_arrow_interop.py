"""Benchmark Arrow C Data Interface zero-copy ingest + NumPy view vs copying ingest + view."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "1")
import kornia_rs
import numpy as np
from _bench import bench
from kornia_rs.image import Image

_P, _I64, _C = ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p
_S = type("_S", (ctypes.Structure,), {"_fields_": [(k, _C if k in ("format", "name", "metadata") else (_I64 if k in ("flags", "n_children") else _P)) for k in ("format", "name", "metadata", "flags", "n_children", "children", "dictionary", "release", "private_data")]})
_A = type("_A", (ctypes.Structure,), {"_fields_": [(k, _I64 if k in ("length", "null_count", "offset", "n_buffers", "n_children") else _P) for k in ("length", "null_count", "offset", "n_buffers", "n_children", "buffers", "children", "dictionary", "release", "private_data")]})
_PyCap = ctypes.pythonapi.PyCapsule_New
_PyCap.restype, _PyCap.argtypes = ctypes.py_object, [_P, _C, _P]
_NOP_S = ctypes.CFUNCTYPE(None, ctypes.POINTER(_S))(lambda p: setattr(p.contents, "release", None) if p else None)
_NOP_A = ctypes.CFUNCTYPE(None, ctypes.POINTER(_A))(lambda p: setattr(p.contents, "release", None) if p else None)
_NS, _NA = ctypes.cast(_NOP_S, _P).value, ctypes.cast(_NOP_A, _P).value


def _make_capsule_factory(arr: np.ndarray):
    h, w, c = arr.shape
    vals = [(ctypes.c_uint32 * 1)(v) for v in (w, h, c)]
    off_buf, root_ptrs = (ctypes.c_int32 * 2)(0, arr.nbytes), (_P * 1)(None)
    bufs = [(_P * 2)(None, ctypes.cast(b, _P)) for b in vals] + [(_P * 3)(None, ctypes.cast(off_buf, _P), arr.ctypes.data)]
    schemas = [_S(f, n, None, 0, 0, None, None, _NS, None) for f, n in ((b"I", b"width"), (b"I", b"height"), (b"I", b"channels"), (b"z", b"data"))]
    arrays = [_A(1, 0, 0, len(b), 0, ctypes.cast(b, _P), None, None, _NA, None) for b in bufs]
    cs, ca = (ctypes.POINTER(_S) * 4)(*(ctypes.pointer(s) for s in schemas)), (ctypes.POINTER(_A) * 4)(*(ctypes.pointer(a) for a in arrays))
    keep = [arr, *vals, off_buf, root_ptrs, *bufs, *schemas, *arrays, cs, ca, None, None]

    def emit():
        rs, ra = _S(b"+s", b"", None, 0, 4, ctypes.cast(cs, _P), None, _NS, None), _A(1, 0, 0, 1, 4, ctypes.cast(root_ptrs, _P), ctypes.cast(ca, _P), None, _NA, None)
        keep[-2:] = [rs, ra]
        return _PyCap(ctypes.addressof(rs), b"arrow_schema", None), _PyCap(ctypes.addressof(ra), b"arrow_array", None)

    return emit, keep


def main() -> None:
    try:
        Image.from_arrow(123)
    except RuntimeError:
        return print("Arrow feature is not compiled in; build kornia-py with --features arrow.")
    except TypeError:
        pass
    ext = Path(getattr(getattr(kornia_rs, "kornia_rs", kornia_rs), "__file__", ""))
    sha = hashlib.sha256(ext.read_bytes()).hexdigest()[:12] if ext.is_file() else "n/a"
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    print(f"git={head} | ext={ext} ({sha}) | py={platform.python_version()} | np={np.__version__} | {platform.machine()}")
    rng = np.random.default_rng(0)
    for label, (h, w, c) in (("1080p RGB", (1080, 1920, 3)), ("4K RGB", (2160, 3840, 3))):
        arr = np.ascontiguousarray(rng.integers(0, 256, (h, w, c), dtype=np.uint8))
        raw_bytes, (emit, _keep) = arr.tobytes(), _make_capsule_factory(arr)
        ra = bench(lambda: Image.from_arrow(emit()).numpy(), name=f"{label} arrow", target_seconds=0.5, min_iters=100)
        rc = bench(lambda: Image.frombytes(raw_bytes, w, h, c).numpy(), name=f"{label} frombytes", target_seconds=0.5, min_iters=20)
        print(f"{label:10s} | arrow={ra.min_ms:.4f} ms (0 B copied) | frombytes={rc.min_ms:.4f} ms ({arr.nbytes / 1e6:.1f} MB copied) | speedup={rc.min_ms / ra.min_ms:.1f}x")


if __name__ == "__main__":
    main()
