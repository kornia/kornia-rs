import os
import subprocess
import sys
import threading
import time

import kornia_rs as K
import numpy as np
import pytest
from kornia_rs.image import Image

pytestmark = [pytest.mark.parallel_threads(1), pytest.mark.iterations(1)]
pytestmark += [pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX pipes and timers")]

# One thread reads a pipe that another fills: a reader that keeps the GIL hangs the process.
PIPE_SCRIPT = """
import os, sys, threading
import kornia_rs as K
payload, pipe, reader, *args = sys.argv[1:]
os.mkfifo(pipe)
thread = threading.Thread(target=lambda: getattr(K.io, reader)(pipe, *args))
thread.start()
with open(payload, "rb") as src, open(pipe, "wb") as dst:
    dst.write(src.read())
thread.join()
"""
READERS = ["read_image png", "read_image tiff", "read_image jpeg", "read_image webp"]
READERS += ["read_image_png_u8 png rgb", "read_image_tiff_u8 tiff rgb", "read_image_rvl rvl"]
READERS += ["read_image_jpeg jpeg rgb", "read_image_jpegturbo jpeg"]


@pytest.mark.parametrize("case", READERS)
def test_file_read_releases_the_gil(tmp_path, case):
    reader, ext, *args = case.split()
    payload, pipe = str(tmp_path / f"payload.{ext}"), str(tmp_path / f"pipe.{ext}")
    if ext == "rvl":
        K.io.write_image_rvl(payload, np.ones((5, 7, 1), np.uint16))
    else:
        Image(np.zeros((5, 7, 3), np.uint8)).save(payload)
    cmd = [sys.executable, "-c", PIPE_SCRIPT, payload, pipe, reader, *args]
    subprocess.run(cmd, check=True, timeout=30)


def _longest_pause(call):
    """Largest share of `call` in which a sleeping thread never woke up."""
    wakeups, stop = [], threading.Event()

    def sleeper():
        while not stop.wait(1e-4):
            wakeups.append(time.perf_counter())

    interval = sys.getswitchinterval()
    thread = threading.Thread(target=sleeper)
    thread.start()
    try:
        sys.setswitchinterval(60)  # the interpreter must not hand over the GIL by itself
        start = time.perf_counter()
        call()
        end = time.perf_counter()
    finally:
        sys.setswitchinterval(interval)
        stop.set()
        thread.join()
    marks = [start, *(t for t in wakeups if start < t < end), end]
    return max(np.diff(marks)) / (end - start)


def test_decode_and_icp_release_the_gil():
    rng = np.random.default_rng(0)
    img = Image(rng.integers(0, 256, (1500, 2000, 3), np.uint8))
    # No TIFF: it decodes in 2 ms, too short to time.
    data = {ext: bytes(img.encode(ext)) for ext in ("jpeg", "png", "webp")}
    rvl = bytes(K.io.encode_image_rvl(rng.integers(0, 65536, (1500, 2000, 1), np.uint16)))
    pts = rng.random((2_000, 3))
    criteria = K.k3d.ICPConvergenceCriteria(max_iterations=5, tolerance=0.0)
    calls = {ext: lambda blob=blob: Image.decode(blob) for ext, blob in data.items()}
    calls["jpeg_rs"] = lambda: K.io.decode_image_jpeg(data["jpeg"])
    calls["ImageDecoder"] = lambda: K.io.ImageDecoder().decode(data["jpeg"])
    calls["rvl"] = lambda: K.io.decode_image_rvl(rvl)
    calls["icp"] = lambda: K.k3d.icp_vanilla(pts, pts + 0.01, np.eye(3), np.zeros(3), criteria)
    # Best of 3, because a busy machine can delay the sleeping thread.
    pauses = {name: min(_longest_pause(call) for _ in range(3)) for name, call in calls.items()}
    assert max(pauses.values()) < 0.5, pauses
