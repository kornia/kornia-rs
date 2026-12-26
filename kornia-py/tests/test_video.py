from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import kornia_rs as K
import numpy as np
import pytest

DATA_DIR = Path(__file__).parents[2] / "tests" / "data"
VIDEO_CLIP = DATA_DIR / "video_test.webm"
# `tests/data/video_test.webm` is a 1072-byte 18x16 10fps 20-frame VP8 WebM clip
# generated from solid gray8 frames (`20 + i * 11` for i in 0..20) via:
#   gst-launch-1.0 fdsrc ! rawvideoparse format=gray8 width=18 height=16 framerate=10/1
#     plane-strides=<18> plane-offsets=<0> frame-size=288 ! videoconvert !
#     video/x-raw,format=I420 ! vp8enc keyframe-mode=auto keyframe-max-dist=10 deadline=1 !
#     webmmux ! filesink location=tests/data/video_test.webm
# Mono8 returns the encoded Y plane directly; Rgb8 expands studio-range YUV to full-range RGB.
EXPECTED_MONO8 = [20 + i * 11 for i in range(20)]
EXPECTED_RGB8 = [
    2, 15, 28, 41, 54, 67, 80, 92, 105, 118,
    130, 143, 156, 168, 181, 194, 207, 220, 233, 246,
]

# CI sets this: a missing feature, tool or plugin then fails the tests instead of skipping them.
REQUIRE_GSTREAMER = os.environ.get("KORNIA_REQUIRE_GSTREAMER") == "1"

pytestmark = [
    pytest.mark.skipif(
        not hasattr(K.io, "VideoReader") and not REQUIRE_GSTREAMER,
        reason="kornia-py was built without the `gstreamer` feature",
    ),
    pytest.mark.iterations(1),
]


def _frame_luma(img: K.image.Image) -> int:
    return int(np.asarray(img)[0, 0, 0])


def _skip_or_fail(reason: str) -> None:
    (pytest.fail if REQUIRE_GSTREAMER else pytest.skip)(reason)


def _pause_and_wait(reader: K.io.VideoReader) -> None:
    """Pause and wait for the state change, which GStreamer completes asynchronously."""
    reader.pause()
    deadline = time.monotonic() + 10.0
    while reader.state != K.io.StreamerState.Paused:
        assert time.monotonic() < deadline, f"still {reader.state} 10 s after pause()"
        time.sleep(0.001)


def test_video_enums() -> None:
    assert K.io.ImageFormat.Rgb8 != K.io.ImageFormat.Mono8
    assert K.io.StreamerState.Null != K.io.StreamerState.Playing
    assert K.io.StreamerState.Ready != K.io.StreamerState.Paused


def test_missing_or_directory_path_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.webm"
    with pytest.raises(FileNotFoundError):
        K.io.VideoReader(missing)
    with pytest.raises(FileNotFoundError):
        K.io.VideoReader(str(missing))
    with pytest.raises(ValueError, match="not a file"):
        K.io.VideoReader(tmp_path)


def test_corrupt_file_raises_on_grab(tmp_path: Path) -> None:
    bad = tmp_path / f"corrupt-{uuid.uuid4().hex}.webm"
    bad.write_bytes(b"not a valid media container")
    with K.io.VideoReader(bad) as reader:
        with pytest.raises(Exception) as exc_info:
            reader.grab(timeout_sec=30.0)  # The first grab loads the plugins, slow on a cold cache.
        assert not isinstance(exc_info.value, TimeoutError)
        assert "stream error" in str(exc_info.value).lower()


def test_read_rgb8_frames_and_metadata() -> None:
    # `video_test.webm` is 18x16 (RGB stride 54, not a multiple of 4).
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Rgb8) as reader:
        assert reader.fps is None
        frames = list(reader)

        assert len(frames) == 20
        assert all(isinstance(f, K.image.Image) for f in frames)

        arr0 = np.asarray(frames[0])
        assert arr0.shape == (16, 18, 3)
        assert arr0.dtype == np.uint8
        assert frames[0].mode == "RGB"
        assert frames[0].color_space == K.image.ColorSpace.Rgb

        gray = K.imgproc.gray_from_rgb(frames[0])
        assert gray.shape == (16, 18, 1)

        assert [_frame_luma(f) for f in frames] == EXPECTED_RGB8
        for f in frames:
            arr = np.asarray(f)
            assert np.all(arr == arr[0, 0])
            assert arr[0, 0, 0] == arr[0, 0, 1] == arr[0, 0, 2]
        assert reader.state == K.io.StreamerState.Playing
        assert reader.fps == pytest.approx(10.0)
        assert reader.duration_sec == pytest.approx(2.0, abs=0.05)
        assert reader.position_sec is not None
        assert reader.grab(timeout_sec=None) is None  # EOS strictly returns None

    assert reader.state == K.io.StreamerState.Null
    assert reader.fps is None


def test_read_mono8_frames() -> None:
    # `video_test.webm` width 18 has GRAY8 stride 18 (not a multiple of 4).
    with K.io.VideoReader(str(VIDEO_CLIP), K.io.ImageFormat.Mono8) as reader:
        frames = []
        while (frame := reader.grab(timeout_sec=None)) is not None:
            frames.append(frame)

    assert len(frames) == 20
    arr0 = np.asarray(frames[0])
    assert arr0.shape == (16, 18, 1)
    assert arr0.dtype == np.uint8
    assert frames[0].mode == "L"
    assert frames[0].color_space == K.image.ColorSpace.Gray
    assert [_frame_luma(f) for f in frames] == EXPECTED_MONO8


def test_reset_and_pause() -> None:
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8) as reader:
        first_pass = [_frame_luma(f) for f in reader]
        assert first_pass == EXPECTED_MONO8
        assert reader.grab() is None

        _pause_and_wait(reader)
        reader.start()
        reader.reset()
        second_pass = [_frame_luma(f) for f in reader]
        assert second_pass == EXPECTED_MONO8


def test_null_state_rejected_and_exit_propagates_errors() -> None:
    # Unstarted reader: lifecycle/grab/seek methods fail fast; close() is final.
    reader = K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8)
    assert reader.state == K.io.StreamerState.Null
    for fn in (
        lambda: reader.grab(timeout_sec=None),
        lambda: reader.pause(),
        lambda: reader.reset(),
        lambda: reader.seek_time(0.0),
        lambda: reader.set_playback_speed(1.0),
    ):
        with pytest.raises(RuntimeError):
            fn()
    reader.close()
    reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader.start()

    # Closing inside a `with` block must not fail when `__exit__` closes again,
    # and `start()` / `reset()` / `grab()` after `close()` must all be rejected.
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8) as ctx_reader:
        frame = ctx_reader.grab()
        assert frame is not None
        ctx_reader.close()
        assert ctx_reader.state == K.io.StreamerState.Null
        with pytest.raises(RuntimeError):
            ctx_reader.start()
        with pytest.raises(RuntimeError):
            ctx_reader.reset()
        with pytest.raises(RuntimeError):
            ctx_reader.grab(timeout_sec=None)

    # An exception raised inside `with` must propagate cleanly and close the reader.
    with pytest.raises(KeyError, match="boom"):
        with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8) as err_reader:
            assert err_reader.grab() is not None
            raise KeyError("boom")
    assert err_reader.state == K.io.StreamerState.Null


def test_seek_time_vs_seek_keyframe() -> None:
    # Keyframes are at t=0.0s (frame 0, luma 20) and t=1.0s (frame 10, luma 130).
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8) as reader:
        first = reader.grab()
        assert first is not None
        assert _frame_luma(first) == 20

        reader.seek_time(1.5)
        acc_hi = reader.grab()
        assert acc_hi is not None
        assert _frame_luma(acc_hi) == 185

        reader.seek_keyframe(1.5)
        kf_hi = reader.grab()
        assert kf_hi is not None
        assert _frame_luma(kf_hi) == 130

        reader.seek_time(1.5, accurate=False)
        inacc_hi = reader.grab()
        assert inacc_hi is not None
        assert _frame_luma(inacc_hi) == 130

        reader.seek_time(0.5)
        acc_lo = reader.grab()
        assert acc_lo is not None
        assert _frame_luma(acc_lo) == 75

        reader.seek_keyframe(0.5)
        kf_lo = reader.grab()
        assert kf_lo is not None
        assert _frame_luma(kf_lo) == 20

        # Exhaust to EOS, then seek back to verify recovery from EOS.
        while reader.grab() is not None:
            pass
        reader.seek_time(0.5)
        after_eos = reader.grab()
        assert after_eos is not None
        assert _frame_luma(after_eos) == 75


def test_seek_speed_and_timeout_validation() -> None:
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Mono8) as reader:
        frame = reader.grab()
        assert frame is not None

        for bad_sec in (-0.1, math.nan, math.inf, -math.inf, 1e300):
            with pytest.raises(ValueError):
                reader.seek_time(bad_sec)
            with pytest.raises(ValueError):
                reader.seek_keyframe(bad_sec)
            with pytest.raises(ValueError):
                reader.grab(timeout_sec=bad_sec)

        # Exceeds u64::MAX nanoseconds (~1.84e19 ns) — must reject rather than wrap.
        with pytest.raises(ValueError):
            reader.seek_time(18_446_744_074.0)

        # `accurate` is keyword-only.
        with pytest.raises(TypeError):
            reader.seek_time(0.5, False)  # type: ignore[misc]

        for bad_speed in (0.0, -1.0, math.nan, math.inf):
            with pytest.raises(ValueError):
                reader.set_playback_speed(bad_speed)

        reader.set_playback_speed(2.0)
        next_frame = reader.grab()
        assert next_frame is not None


def test_grab_timeout_raises_timeout_error() -> None:
    # Grab one frame so the pipeline is prerolled, then pause and drain buffered frames.
    with K.io.VideoReader(VIDEO_CLIP, K.io.ImageFormat.Rgb8) as reader:
        first = reader.grab()
        assert first is not None
        _pause_and_wait(reader)
        # A playing reader would reach EOS within this timeout and return None.
        with pytest.raises(TimeoutError):
            while reader.grab(timeout_sec=0.5) is not None:
                pass


# Run in their own process: its timeout ends a hang, even one that keeps the GIL.
DROP_SCRIPT = """
import os, sys, time
import kornia_rs as K
def is_open():
    fds = (f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd"))
    return any(os.path.exists(fd) and os.path.samefile(fd, sys.argv[1]) for fd in fds)
reader = K.io.VideoReader(sys.argv[1])
reader.start()
assert reader.grab(timeout_sec=30.0) is not None
while reader.state != K.io.StreamerState.Playing:  # reached after the first frame
    time.sleep(0.001)
assert is_open()
del reader
assert not is_open(), "the dropped reader still has the file open"
"""
CLOSE_SCRIPT = """
import sys, threading
import kornia_rs as K
reader = K.io.VideoReader(sys.argv[1])
reader.start()
assert reader.grab(timeout_sec=30.0) is not None
reader.pause()
errors = []
started = threading.Event()
def grab_until_closed():
    started.set()
    try:
        while reader.grab(timeout_sec=None) is not None:
            pass
    except RuntimeError as err:
        errors.append(str(err))
grabber = threading.Thread(target=grab_until_closed, daemon=True)
grabber.start()
assert started.wait(10.0)
grabber.join(0.5)  # grabs the decoded frames, then blocks
assert grabber.is_alive(), "grab() did not block on the paused reader"
reader.close()
grabber.join(10.0)
assert not grabber.is_alive(), "close() did not end the blocked grab()"
assert len(errors) == 1 and "closed" in errors[0], errors
"""


@pytest.mark.parallel_threads(1)
@pytest.mark.parametrize(
    "script",
    [
        pytest.param(
            DROP_SCRIPT,
            id="drop_while_playing",
            marks=pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc"),
        ),
        pytest.param(CLOSE_SCRIPT, id="close_during_blocking_grab"),
    ],
)
def test_reader_stops(script: str) -> None:
    subprocess.run([sys.executable, "-c", script, str(VIDEO_CLIP)], check=True, timeout=60)


@pytest.mark.parallel_threads(1)
def test_videotestsrc_roundtrip(tmp_path: Path) -> None:
    gst_launch = shutil.which("gst-launch-1.0")
    if gst_launch is None:
        _skip_or_fail("gst-launch-1.0 not installed")

    clip = tmp_path / "videotestsrc.webm"
    res = subprocess.run(
        [
            gst_launch,
            "-q",
            "videotestsrc",
            "num-buffers=5",
            "!",
            "video/x-raw,format=I420,width=22,height=16,framerate=15/1",
            "!",
            "vp8enc",
            "!",
            "webmmux",
            "!",
            "filesink",
            f"location={clip}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        _skip_or_fail(f"videotestsrc VP8 pipeline unavailable: {res.stderr.strip()}")

    with K.io.VideoReader(clip, K.io.ImageFormat.Rgb8) as reader:
        frames = list(reader)
        assert len(frames) == 5
        arr0 = np.asarray(frames[0])
        assert arr0.shape == (16, 22, 3)
        # SMPTE top color bars are identical across top rows; row-stride shear breaks this.
        assert np.allclose(arr0[0].astype(np.int16), arr0[1].astype(np.int16), atol=3)
        assert reader.fps == pytest.approx(15.0)
