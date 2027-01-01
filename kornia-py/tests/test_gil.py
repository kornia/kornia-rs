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
import os, sys
from concurrent.futures import ThreadPoolExecutor
import kornia_rs as K
payload, pipe, reader, *args = sys.argv[1:]
os.mkfifo(pipe)
with ThreadPoolExecutor(1) as pool:
    result = pool.submit(getattr(K.io, reader), pipe, *args)
    with open(payload, "rb") as src, open(pipe, "wb") as dst:
        dst.write(src.read())
    result.result()
"""
# `open` returns once `save` writes, and the pipe is too small for the file: `save` still runs.
SAVE_SCRIPT = """
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from kornia_rs.image import Image
img, pipe = Image(np.ones((1000, 1000, 3), np.uint8)), sys.argv[1]
os.mkfifo(pipe)
with ThreadPoolExecutor(1) as pool:
    result = pool.submit(img.save, pipe)
    with open(pipe, "rb") as src:
        assert memoryview(img).shape == (1000, 1000, 3)
        assert len(src.read()) > 3_000_000
    result.result()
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


def test_memoryview_during_save(tmp_path):
    cmd = [sys.executable, "-c", SAVE_SCRIPT, str(tmp_path / "pipe.tiff")]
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


@pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(), reason="there is no GIL to release"
)
def test_native_work_releases_the_gil(tmp_path):
    rng = np.random.default_rng(0)
    # The fast calls get the bigger image: a busy machine can pause any thread for 20 ms.
    # No TIFF: it is a plain copy, and as long as the copy between Rust and Python after it.
    full = rng.integers(0, 16, (3000, 4000, 3), np.uint8)
    depth = rng.integers(0, 65536, (3000, 4000, 1), np.uint16)

    # PNG decoding is one of the shortest calls. Keep the original sizes on fast
    # builds. Measure CPU time so a scheduling pause cannot select smaller inputs.
    large = full[:1500, :2000].copy()
    array = large[:750, :1000].copy()
    img = Image(array)
    png = bytes(img.encode("png", compress_level=1))
    start = time.thread_time()
    Image.decode(png)
    if time.thread_time() - start < 0.020:
        large, array = full, large
        img = Image(array)
        png = bytes(img.encode("png", compress_level=1))
    else:
        depth = depth[:1500, :2000].copy()

    full_img = Image(full)
    large_img = full_img if large is full else Image(large)
    jpeg, webp = bytes(large_img.encode("jpeg")), bytes(img.encode("webp"))
    rvl = bytes(K.io.encode_image_rvl(depth))
    pts = rng.random((10_000, 3))
    criteria = K.k3d.ICPConvergenceCriteria(max_iterations=5, tolerance=0.0)
    small, out = array[: array.shape[0] // 3].copy(), str(tmp_path / "out")
    mask = np.ones(full.shape[:2], dtype=np.uint8)
    distance_input = mask[:1000, :1500].astype(np.float32)
    # Two distinct times: deskew holds the GIL only while it asks for the poses.
    n = 2_000_000
    scan = K.k3d.Scan(rng.random((n, 3)) * 50, np.arange(n) % 2 / 2)
    still = K.algebra.SE3F64.identity()
    beams = dict(angle_min=0, angle_increment=1e-6, time_increment=0, range_min=0, range_max=2)
    laser = K.k3d.LaserScan(rng.random(n, np.float32), **beams)
    grid, steps = K.k3d.VoxelPointMap(0.1, 20), K.k3d.MapIcpParams(max_iterations=100, convergence=0)
    grid.add_points(pts)
    # A map of 30 x 30 m: the calls take far longer than the copy of the points before them.
    walls, scan2d = rng.random((20_000, 2)) * 30, rng.random((10_000, 2)) * 15
    blurred = K.k3d.LikelihoodGrid2d(walls, 0.01, 0.03, [0, 0])
    calls = {
        "deskew": lambda: scan.deskew(0.0, lambda t: still),
        "deskew times": lambda: pytest.raises(KeyError, scan.deskew, 0.0, {}.__getitem__),
        "deskew_constant_velocity": lambda: scan.deskew_constant_velocity(still, 1.0, 0.0),
        "deskew_first_per_voxel": lambda: scan.deskew_first_per_voxel(still, 1.0, 0.0, 0.5),
        "transformed": lambda: scan.transformed(still),
        "merge": lambda: K.k3d.Scan.merge([(scan, still), (scan, still)]),
        "to_scan": lambda: laser.to_scan(),
        "align_to_map": lambda: K.k3d.align_to_map(pts + 0.01, grid, still, 0.1, 0.1, steps),
        "LikelihoodGrid2d": lambda: K.k3d.LikelihoodGrid2d(walls, 0.01, 0.03, [0, 0]),
        "rebuild": lambda: blurred.rebuild(walls, [0, 0]),
        "correlative_match": lambda: K.k3d.correlative_match(blurred, scan2d, still),
        "distance_transform": lambda: K.imgproc.distance_transform(distance_input),
        "find_contours": lambda: K.imgproc.find_contours(mask),
        "decode jpeg": lambda: Image.decode(jpeg),
        "decode png": lambda: Image.decode(png),
        "decode webp": lambda: Image.decode(webp),
        "decode_image_jpeg": lambda: K.io.decode_image_jpeg(jpeg),
        "decode_image_rvl": lambda: K.io.decode_image_rvl(rvl),
        "encode jpeg": lambda: large_img.encode("jpeg"),
        "encode png": lambda: img.encode("png", compress_level=1),
        "encode webp": lambda: img.encode("webp"),
        "encode_image_jpeg": lambda: K.io.encode_image_jpeg(array, 90),
        "encode_image_rvl": lambda: K.io.encode_image_rvl(depth),
        "ImageEncoder": lambda: K.io.ImageEncoder().encode(large),
        "write_image_jpeg": lambda: K.io.write_image_jpeg(f"{out}.jpeg", array, "rgb", 90),
        "write_image_jpegturbo": lambda: K.io.write_image_jpegturbo(f"{out}.jpeg", large, 90),
        "write_image_png_u8": lambda: K.io.write_image_png_u8(f"{out}.png", small, "rgb"),
        "write_image_rvl": lambda: K.io.write_image_rvl(f"{out}.rvl", depth),
        "normalize": lambda: full_img.normalize((0.5, 0.5, 0.5), (0.2, 0.2, 0.2)),
        "icp": lambda: K.k3d.icp_vanilla(pts, pts + 0.01, np.eye(3), np.zeros(3), criteria),
    }
    # Up to 3 tries, because a busy machine can delay the sleeping thread.
    held = [n for n, call in calls.items() if all(_longest_pause(call) >= 0.5 for _ in range(3))]
    assert not held
