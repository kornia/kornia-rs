"""Type stubs for the ``kornia_rs.io`` submodule."""

from __future__ import annotations

import os
from types import TracebackType
from typing import Any, Optional, Union

from .image import Image

class ImageFormat:
    """Pixel format for frames decoded by :class:`VideoReader` (available when built with ``--features gstreamer``)."""

    Rgb8: ImageFormat
    Mono8: ImageFormat

class StreamerState:
    """GStreamer pipeline state of a :class:`VideoReader` (available when built with ``--features gstreamer``)."""

    Null: StreamerState
    Ready: StreamerState
    Paused: StreamerState
    Playing: StreamerState

class VideoReader:
    """GStreamer-backed video file reader (available when built with ``--features gstreamer``)."""

    def __init__(
        self,
        path: Union[str, os.PathLike[str]],
        format: ImageFormat = ...,
    ) -> None: ...
    def start(self) -> None: ...
    def pause(self) -> None: ...
    def close(self) -> None: ...
    def reset(self) -> None:
        """Seek to the start and set the speed to 1.0 (requires pipeline to be started and prerolled)."""
        ...
    def seek_time(self, sec: float, *, accurate: bool = True) -> None:
        """Seek to ``sec`` seconds (requires pipeline to be started and prerolled).

        Not exact in MPEG-TS files: the seek can land before or after ``sec``.
        """
        ...
    def seek_keyframe(self, sec: float) -> None:
        """Fast seek to nearest keyframe <= ``sec`` (requires pipeline prerolled).

        In MPEG-TS files it can also land after ``sec``.
        """
        ...
    def set_playback_speed(self, speed: float) -> None:
        """Set playback rate > 0 (requires pipeline to be started and prerolled).

        Does not pace ``grab()``; discards buffered frames.
        """
        ...
    @property
    def fps(self) -> Optional[float]:
        """Framerate in fps once the first frame is grabbed, or ``None``."""
        ...
    @property
    def position_sec(self) -> Optional[float]:
        """Pipeline position in seconds once prerolled, or ``None``; can be ahead of the last frame."""
        ...
    @property
    def duration_sec(self) -> Optional[float]:
        """Total duration in seconds once prerolled, or ``None``."""
        ...
    @property
    def state(self) -> StreamerState: ...
    def grab(self, timeout_sec: Optional[float] = 5.0) -> Optional[Image]: ...
    def __iter__(self) -> VideoReader: ...
    def __next__(self) -> Image:
        """Yield next decoded frame (raises ``TimeoutError`` after 5.0s)."""
        ...
    def __enter__(self) -> VideoReader: ...
    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> bool: ...

def __getattr__(name: str) -> Any: ...
