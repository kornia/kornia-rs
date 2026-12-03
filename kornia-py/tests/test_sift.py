import functools
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import kornia_rs as K

# Each test runs once, on one thread, in the free-threaded stress run too: every
# test builds its own `Sift` (an instance is `unsendable`), so 8 threads x 50
# iterations repeated the same private work and was 289 s of that job (#1466).
# `test_detectors_on_threads_share_an_input` is the explicit concurrency test.
pytestmark = [pytest.mark.parallel_threads(1), pytest.mark.iterations(1)]


def _image(w: int = 96, h: int = 72, seed: int = 0x9E3779B9) -> np.ndarray:
    """Deterministic 0..255 grayscale in the layout Sift expects: (H, W, 1) f32.

    The reference works in 0..255 floats, not 0..1 — normalising changes what
    the contrast threshold means and yields almost no keypoints.

    Returns a fresh copy of a cached image: the LCG below is a pure-Python
    loop, and the threaded CI job would otherwise rerun it on every call (#1456).
    """
    return _lcg_image(w, h, seed).copy()


@functools.lru_cache(maxsize=None)
def _lcg_image(w: int, h: int, seed: int) -> np.ndarray:
    s = seed
    out = np.empty(w * h, dtype=np.float32)
    for i in range(w * h):
        # Plain ints with an explicit mask: numpy's uint32 warns on overflow,
        # which is the intended behaviour of an LCG.
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = float((s >> 16) & 255)
    return np.ascontiguousarray(out.reshape(h, w, 1))


def _cuda_stream():
    """A CUDA stream, or None when this build or host has no device."""
    try:
        return K.cuda.Stream.default()
    except Exception:  # noqa: BLE001 - CPU-only build or no device
        return None


def _device(img: np.ndarray):
    return K.image.Image.from_numpy(img).to_cuda(_cuda_stream())


def _col(kp, name: str) -> np.ndarray:
    """One field of a keypoint list as an array.

    The list is one Python object per keypoint, so bulk assertions build the
    column once here rather than re-walking it per comparison.
    """
    return np.fromiter((getattr(k, name) for k in kp), float, len(kp))


def _kp_block(kp) -> list:
    """A keypoint list flattened to comparable tuples, for equality asserts."""
    return [
        (k.x, k.y, k.size, k.angle, k.response, k.packed_octave) for k in kp
    ]


def _untied_half(kp) -> int:
    """The largest count up to half of `kp` that cuts between two different
    responses. A cut inside a tie keeps the whole tie, as the reference's
    `retainBest` does, and several orientations of one keypoint share a
    response, so a plain half would test the tie rule instead of the cap."""
    r = sorted((k.response for k in kp), reverse=True)
    return max((m for m in range(1, len(r) // 2 + 1) if r[m - 1] > r[m]), default=0)


def _desc_numpy(desc) -> np.ndarray:
    """Descriptors as a host (N, 128) array, whichever container they came in.

    Both containers carry the same shape; the device one just has to come back
    across the bus first.
    """
    if isinstance(desc, np.ndarray):
        return desc
    return desc.numpy()


def _integer_descriptors(n, seed):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 128)).astype(np.float32)


@pytest.fixture(scope="module")
def detection():
    """`Sift().detect_and_compute(_image())`, run once for the tests that only read it."""
    return K.imgproc.Sift().detect_and_compute(_image())


# ── Keypoints ────────────────────────────────────────────────────────────────


def test_detect_and_compute_shapes(detection):
    kp, desc = detection
    assert isinstance(kp, list), "shaped like cv2.SIFT.detectAndCompute"
    assert len(kp) > 8, "test image should yield enough keypoints to be useful"
    assert desc.shape == (len(kp), 128), "one descriptor row per keypoint"
    k = kp[0]
    for name in ("x", "y", "size", "angle", "response", "xi"):
        assert isinstance(getattr(k, name), float)
    for name in ("octave", "layer", "packed_octave"):
        assert isinstance(getattr(k, name), int)


def test_keypoints_are_in_bounds(detection):
    kp, _ = detection
    h, w = _image().shape[:2]
    x, y = _col(kp, "x"), _col(kp, "y")
    assert x.min() >= 0 and x.max() <= w
    assert y.min() >= 0 and y.max() <= h
    assert np.all(_col(kp, "size") > 0)
    angle = _col(kp, "angle")
    assert angle.min() >= 0 and angle.max() < 360


def test_octave_layer_xi_decode_the_packed_field(detection):
    """``packed_octave`` is OpenCV's own three-values-in-an-int32; the decoded
    fields must be exactly ``unpackOctave``, including the sign extension that
    turns the low byte 255 into ``firstOctave = -1``."""
    kp, _ = detection
    for k in kp:
        lo = k.packed_octave & 255
        assert k.octave == (lo if lo < 128 else lo | -128)
        assert k.layer == (k.packed_octave >> 8) & 255
        # In float32, as the decode computes it: Python would otherwise use
        # float64 and disagree in the last bit on ~20% of the values.
        expect_xi = np.float32((k.packed_octave >> 16) & 255) / np.float32(
            255.0
        ) - np.float32(0.5)
        assert np.float32(k.xi) == expect_xi
        assert -0.5 <= k.xi <= 0.5

    # upsample=True is firstOctave=-1, so the finest octave must be present.
    assert min(k.octave for k in kp) == -1


def test_keypoint_repr_is_readable(detection):
    kp, _ = detection
    r = repr(kp[0])
    assert r.startswith("SiftKeypoint(")
    for field in ("x=", "y=", "size=", "angle=", "response=", "octave=", "layer="):
        assert field in r


# ── Detection ────────────────────────────────────────────────────────────────


def test_descriptors_are_quantised_bytes_in_f32(detection):
    """The reference scales to 0..255 and rounds, storing the result as f32."""
    _, desc = detection
    assert desc.dtype == np.float32
    assert desc.min() >= 0.0 and desc.max() <= 255.0
    assert np.all(desc == np.floor(desc)), "values must be integral"


def test_is_deterministic():
    img = _image()
    s = K.imgproc.Sift()
    kp1, d1 = s.detect_and_compute(img)
    kp2, d2 = s.detect_and_compute(img)
    assert _kp_block(kp1) == _kp_block(kp2)
    np.testing.assert_array_equal(d1, d2)


def test_reusing_one_detector_matches_a_fresh_one():
    """The detector owns scratch that is reused across calls; a second frame
    must not be polluted by the first."""
    img = _image()
    reused = K.imgproc.Sift()
    reused.detect_and_compute(_image(seed=12345))
    kp_reused, d_reused = reused.detect_and_compute(img)
    kp_fresh, d_fresh = K.imgproc.Sift().detect_and_compute(img)
    assert _kp_block(kp_reused) == _kp_block(kp_fresh)
    np.testing.assert_array_equal(d_reused, d_fresh)


def test_detectors_on_threads_share_an_input(detection):
    """One detector per thread, all reading the same arrays at once, each get
    the single-threaded detection and match. A `Sift` is `unsendable`, so this
    is the concurrency the bindings support: shared inputs, private detectors.

    Barriers line the threads up before detecting and before matching, so the
    calls overlap rather than run one after another; with fewer workers than
    threads they time out instead of hanging."""
    img = _image()
    kp_want, d_want = detection
    pairs_want = K.imgproc.Sift().match(d_want, d_want)
    assert len(pairs_want) > 0
    threads = 4
    detect_barrier = threading.Barrier(threads, timeout=60)
    match_barrier = threading.Barrier(threads, timeout=60)

    def detect_and_match(_):
        sift = K.imgproc.Sift()
        try:
            detect_barrier.wait()
            runs = [sift.detect_and_compute(img) for _ in range(2)]
            match_barrier.wait()
            return runs, sift.match(d_want, d_want)
        finally:
            # Drop the thread-bound detector on its own thread: a failing
            # worker's traceback would otherwise keep it alive until the main
            # thread frees it.
            del sift

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(detect_and_match, range(threads)))
    for runs, pairs in results:
        for kp, d in runs:
            assert _kp_block(kp) == _kp_block(kp_want)
            np.testing.assert_array_equal(d, d_want)
        np.testing.assert_array_equal(pairs, pairs_want)


def test_n_features_caps_and_keeps_the_strongest(detection):
    """`n_features` is applied before descriptors, as the reference does, so it
    must cap the count AND drop only the weakest keypoints.

    This is the half of the budget contract that is cheapest to get wrong: the
    keypoints kept must be a subset of the unbudgeted run, not a re-detection.
    """
    kp_all, _ = detection
    n = _untied_half(kp_all)
    assert n > 2, (
        f"no cut between two different responses above 2 keypoints in the first "
        f"half of {len(kp_all)}: the fixture no longer has a tie-free cap to test"
    )

    kp_cut, d_cut = K.imgproc.Sift(n_features=n).detect_and_compute(_image())
    assert len(kp_cut) == n
    assert d_cut.shape == (n, 128)

    kept = {(k.x, k.y) for k in kp_cut}
    dropped = [k.response for k in kp_all if (k.x, k.y) not in kept]
    assert len(dropped) == len(kp_all) - n
    if dropped:
        assert max(dropped) <= min(k.response for k in kp_cut)


def test_n_features_above_the_count_is_a_no_op(detection):
    kp_all, d_all = detection
    kp, d = K.imgproc.Sift(n_features=len(kp_all) + 1000).detect_and_compute(_image())
    assert _kp_block(kp) == _kp_block(kp_all)
    np.testing.assert_array_equal(d, d_all)


def test_upsample_false_is_faster_and_finds_fewer_keypoints(detection):
    """`upsample=False` skips the 2x upsample, so every octave is a quarter of
    the pixels and far fewer keypoints survive."""
    many, _ = detection
    few, _ = K.imgproc.Sift(upsample=False).detect_and_compute(_image())
    assert 0 < len(few) < len(many)
    # Without the doubling there is no octave below zero.
    assert min(k.octave for k in few) == 0


def test_rejects_wrong_shapes():
    s = K.imgproc.Sift()
    with pytest.raises(Exception):
        s.detect_and_compute(np.zeros((16, 16), dtype=np.float32))  # missing channel
    with pytest.raises(Exception):
        s.detect_and_compute(np.zeros((16, 16, 3), dtype=np.float32))  # not grayscale


def test_rejects_invalid_config():
    with pytest.raises(Exception):
        K.imgproc.Sift(n_octave_layers=0)
    with pytest.raises(Exception):
        K.imgproc.Sift(sigma=0.0)


# ── Matching ─────────────────────────────────────────────────────────────────


# Synthetic descriptors: matching is brute force over the rows and does not care
# where they came from, so a detection only adds time.


def test_match_takes_descriptors_and_self_matches_identically():
    s = K.imgproc.Sift()
    desc = _integer_descriptors(60, 1)
    pairs = s.match(desc, desc)
    assert pairs.ndim == 2 and pairs.shape[1] == 2
    assert pairs.dtype == np.int32
    # Matching a block against itself must pair every row with itself.
    assert pairs.shape[0] == desc.shape[0]
    assert np.all(pairs[:, 0] == pairs[:, 1])


def test_match_detects_once_and_matches_many():
    """The point of splitting detect from match: one descriptor block feeds
    several matches, which the old image-taking signature could not express."""
    s = K.imgproc.Sift()
    d_ref = _integer_descriptors(60, 1)
    d_a, d_b = _integer_descriptors(50, 2), _integer_descriptors(70, 3)
    before = d_ref.copy()
    assert s.match(d_ref, d_a).shape[1] == 2
    assert s.match(d_ref, d_b).shape[1] == 2
    # d_ref survived both matches unmodified.
    np.testing.assert_array_equal(d_ref, before)


def test_match_ratio_and_cross_check_are_accepted():
    s = K.imgproc.Sift()
    da = _integer_descriptors(60, 1)
    # 30 of db's 70 rows are da plus small noise, so the two ratios keep
    # different pairs (30 and 31 here)
    db = _integer_descriptors(70, 2)
    db[:30] = np.clip(da[:30] + np.random.default_rng(3).integers(-20, 21, size=(30, 128)), 0, 255)
    strict = s.match(da, db, ratio=0.6, cross_check=True)
    loose = s.match(da, db, ratio=0.95, cross_check=True)
    assert strict.shape[0] < loose.shape[0], "the tighter ratio should drop the loose-only pair"


def test_match_rejects_a_wrong_descriptor_width():
    """The matcher derives its row count from the buffer length, so a block with
    the wrong width would be silently read as a different number of rows."""
    s = K.imgproc.Sift()
    d = _integer_descriptors(20, 1)
    with pytest.raises(Exception):
        s.match(d[:, :64], d)


# ── CUDA ─────────────────────────────────────────────────────────────────────


def _cuda_image(seed: int = 0x9E3779B9) -> np.ndarray:
    """The 192x144 image these tests last ran on; the CPU tests above use
    96x72 (#1466), but no CI job has a CUDA device to rerun these at a new size."""
    return _image(192, 144, seed)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_cuda_matches_the_host_path():
    """Residency must change speed and containers, not results.

    The CUDA and CPU paths are separate implementations held to the same
    bitwise contract against `cv::SIFT`, so their output should agree exactly.
    """
    img = _cuda_image()
    kp_h, d_h = K.imgproc.Sift().detect_and_compute(img)
    kp_d, d_d = K.imgproc.Sift().detect_and_compute(_device(img))

    assert len(kp_d) == len(kp_h)
    assert _kp_block(kp_d) == _kp_block(kp_h)
    np.testing.assert_array_equal(_desc_numpy(d_d), d_h)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_cuda_descriptors_stay_on_device():
    """The whole reason the device path returns a Tensor: a 2515x128 block costs
    more to move to the host than the detection that produced it."""
    kp, desc = K.imgproc.Sift().detect_and_compute(_device(_cuda_image()))
    assert not isinstance(desc, np.ndarray)
    assert desc.device.startswith("cuda:")
    assert desc.shape == (len(kp), 128), "one row per keypoint, no padded axes"
    assert desc.dtype == "float32"


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_cuda_descriptors_survive_the_next_detect():
    """They are a fresh allocation, not a view into the plan's single output
    buffer — a view would change under a caller holding two frames, which is
    exactly what frame-to-frame matching does."""
    s = K.imgproc.Sift()
    _, first = s.detect_and_compute(_device(_cuda_image()))
    before = _desc_numpy(first).copy()
    s.detect_and_compute(_device(_cuda_image(seed=4242)))
    np.testing.assert_array_equal(_desc_numpy(first), before)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_cuda_match_agrees_with_the_host_matcher():
    s = K.imgproc.Sift()
    img_a, img_b = _cuda_image(), _cuda_image(seed=4242)
    _, ha = s.detect_and_compute(img_a)
    _, hb = s.detect_and_compute(img_b)
    _, da = s.detect_and_compute(_device(img_a))
    _, db = s.detect_and_compute(_device(img_b))

    host = s.match(ha, hb)
    dev = s.match(da, db)
    np.testing.assert_array_equal(dev, host)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_match_refuses_mixed_residency():
    """Refused rather than silently transferred — the transfer is the expensive
    part, and hiding it is how a frame budget disappears."""
    s = K.imgproc.Sift()
    img = _cuda_image()
    _, host = s.detect_and_compute(img)
    _, dev = s.detect_and_compute(_device(img))
    with pytest.raises(Exception):
        s.match(host, dev)
    with pytest.raises(Exception):
        s.match(dev, host)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_cuda_n_features_caps_the_count():
    """The budget is applied before descriptors on the device path too."""
    dev = _device(_cuda_image())
    kp_all, _ = K.imgproc.Sift().detect_and_compute(dev)
    n = len(kp_all) // 2
    assert n > 2

    kp_cut, d_cut = K.imgproc.Sift(n_features=n).detect_and_compute(dev)
    assert len(kp_cut) == n
    assert d_cut.shape == (n, 128)

    kept = {(k.x, k.y) for k in kp_cut}
    dropped = [k.response for k in kp_all if (k.x, k.y) not in kept]
    if dropped:
        assert max(dropped) <= min(k.response for k in kp_cut)


@pytest.mark.skipif(_cuda_stream() is None, reason="no CUDA device")
def test_fast_descriptor_keeps_the_keypoints_and_the_descriptor_shape():
    """`fast_descriptor` is an opt-in approximation: it samples a rotated frame
    rather than the reference's pixel walk, and its orientation accumulates with
    atomics. Descriptors therefore differ, but the detector is untouched, so the
    keypoint count should be essentially unchanged.
    """
    dev = _device(_cuda_image())
    kp_exact, _ = K.imgproc.Sift().detect_and_compute(dev)
    kp_fast, d_fast = K.imgproc.Sift(fast_descriptor=True).detect_and_compute(dev)

    assert d_fast.shape == (len(kp_fast), 128)
    # Atomic accumulation makes a borderline orientation peak non-deterministic,
    # so allow a small drift rather than requiring an exact count.
    assert abs(len(kp_fast) - len(kp_exact)) <= max(2, len(kp_exact) // 100)


def test_match_smnn_host_equals_the_generic_matcher():
    a, b = _integer_descriptors(90, 1), _integer_descriptors(70, 2)
    b[:40] = np.clip(a[:40] + np.random.default_rng(3).integers(-9, 10, size=(40, 128)), 0, 255)
    dists, idxs = K.imgproc.Sift().match_smnn(a, b, 0.8)
    want_dists, want_idxs = K.features.match_smnn(a, b, 0.8)
    assert len(idxs) > 0
    np.testing.assert_array_equal(idxs, want_idxs)
    np.testing.assert_array_equal(dists, want_dists)


def test_match_smnn_on_device_equals_the_host_bits():
    if _cuda_stream() is None:
        pytest.skip("no CUDA device")
    sift = K.imgproc.Sift()
    _, device_a = sift.detect_and_compute(_device(_cuda_image()))
    _, device_b = sift.detect_and_compute(_device(_cuda_image(seed=4242)))
    dists, idxs = sift.match_smnn(device_a, device_b, 0.95)
    want_dists, want_idxs = sift.match_smnn(_desc_numpy(device_a), _desc_numpy(device_b), 0.95)
    assert idxs.dtype == np.int64 and dists.dtype == np.float32
    np.testing.assert_array_equal(idxs, want_idxs)
    np.testing.assert_array_equal(dists, want_dists)
    self_dists, self_idxs = sift.match_smnn(device_a, device_a, 0.95)
    assert len(self_idxs) > 0
    assert np.all(self_idxs[:, 0] == self_idxs[:, 1])
    assert np.all(self_dists == 0)


def test_match_smnn_refuses_mixed_residency():
    if _cuda_stream() is None:
        pytest.skip("no CUDA device")
    sift = K.imgproc.Sift()
    _, device = sift.detect_and_compute(_device(_cuda_image()))
    _, host = sift.detect_and_compute(_cuda_image())
    with pytest.raises(ValueError, match="residency"):
        sift.match_smnn(device, host)
