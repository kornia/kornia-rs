//! Python bindings for [`kornia_io::gstreamer::video::VideoReader`].

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use kornia_image::Image;
use kornia_io::gstreamer::capture::{Grab, StreamerState};
use kornia_io::gstreamer::error::VideoReaderError;
use kornia_io::gstreamer::video::{ImageFormat, SeekFlags, VideoReader};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;

use crate::backing::{AlignedBytes, Dtype};
use crate::image::{default_color_space, mode_from_channels, to_pyerr, PyImageApi};

/// Default timeout in seconds when waiting on `Grab::Pending` in `VideoReader.grab()`.
const DEFAULT_GRAB_TIMEOUT_SECS: f64 = 5.0;
/// Sleep interval between polls when waiting for GStreamer to deliver a decoded frame.
const PENDING_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// Expected pixel format for frames produced by `VideoReader`.
#[pyclass(
    name = "ImageFormat",
    frozen,
    eq,
    eq_int,
    from_py_object,
    module = "kornia_rs.io"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyImageFormat {
    /// 8-bit RGB format (`(H, W, 3)`).
    Rgb8,
    /// 8-bit grayscale format (`(H, W, 1)`).
    Mono8,
}

impl From<PyImageFormat> for ImageFormat {
    fn from(fmt: PyImageFormat) -> Self {
        match fmt {
            PyImageFormat::Rgb8 => ImageFormat::Rgb8,
            PyImageFormat::Mono8 => ImageFormat::Mono8,
        }
    }
}

/// Pipeline state of a `VideoReader`.
#[pyclass(
    name = "StreamerState",
    frozen,
    eq,
    eq_int,
    from_py_object,
    module = "kornia_rs.io"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyStreamerState {
    /// Initial stopped state before `start()` or after `close()`.
    Null,
    /// Pipeline resources prepared to transition to `Paused`.
    Ready,
    /// Pipeline is paused.
    Paused,
    /// Pipeline is actively playing and decoding frames.
    Playing,
}

impl From<StreamerState> for PyStreamerState {
    fn from(state: StreamerState) -> Self {
        match state {
            StreamerState::Null => PyStreamerState::Null,
            StreamerState::Ready => PyStreamerState::Ready,
            StreamerState::Paused => PyStreamerState::Paused,
            StreamerState::Playing => PyStreamerState::Playing,
        }
    }
}

struct VideoReaderState {
    reader: VideoReader,
    format: PyImageFormat,
    caps_negotiated: bool,
    closed: bool,
}

impl VideoReaderState {
    fn require_started(&self) -> PyResult<()> {
        if self.closed || matches!(self.reader.get_state(), StreamerState::Null) {
            return Err(PyRuntimeError::new_err(
                "VideoReader is not started or has been closed",
            ));
        }
        Ok(())
    }
}

enum GrabOutcome {
    Rgb(Image<u8, 3>),
    Mono(Image<u8, 1>),
    Eos,
}

fn non_negative_duration(secs: f64, label: &str) -> PyResult<Duration> {
    if !secs.is_finite() || secs < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{label} must be finite and non-negative"
        )));
    }
    Duration::try_from_secs_f64(secs)
        .map_err(|_| PyValueError::new_err(format!("{label} exceeds maximum supported duration")))
}

fn map_grab<const C: usize>(
    res: Result<Grab<C>, VideoReaderError>,
    caps_negotiated: &mut bool,
    wrap: fn(Image<u8, C>) -> GrabOutcome,
) -> PyResult<Option<GrabOutcome>> {
    match res {
        Ok(Grab::Frame { image, .. }) => {
            *caps_negotiated = true;
            Ok(Some(wrap(image)))
        }
        Ok(Grab::Pending) => Ok(None),
        Ok(Grab::Eos) => Ok(Some(GrabOutcome::Eos)),
        Err(err) => Err(to_pyerr(err)),
    }
}

fn image_to_py_api<const C: usize>(img: Image<u8, C>) -> PyResult<PyImageApi> {
    let shape = [img.height(), img.width(), C];
    let bytes = AlignedBytes::from_slice(img.as_slice())?;
    Ok(PyImageApi::from_owned_bytes(
        bytes,
        Dtype::U8,
        shape,
        default_color_space(C),
        mode_from_channels(C, false),
    ))
}

/// GStreamer-backed video file reader returning frames as `kornia_rs.image.Image`.
///
/// Not fork-safe: do not construct or start a `VideoReader` before `os.fork()`
/// (e.g. a PyTorch `DataLoader` with `num_workers > 0`); construct and start the
/// reader inside each worker process instead.
///
/// On NVIDIA Jetson, GStreamer may pick the `nvv4l2decoder` element, whose output this reader
/// cannot convert: `grab()` then raises, or returns `None` without any frame. To decode in
/// software, set `GST_PLUGIN_FEATURE_RANK=nvv4l2decoder:NONE` in the environment before the
/// first `VideoReader` is created.
#[pyclass(name = "VideoReader", frozen, module = "kornia_rs.io")]
pub struct PyVideoReader {
    state: Mutex<VideoReaderState>,
}

impl Drop for PyVideoReader {
    /// Stops the pipeline without the GIL, because that can block for seconds.
    fn drop(&mut self) {
        let Ok(state) = self.state.get_mut() else {
            return;
        };
        if !std::mem::replace(&mut state.closed, true) {
            // Without an attached interpreter (shutdown), the reader's own drop stops it.
            // A destructor cannot raise, so an error from this close is ignored.
            let _ = Python::try_attach(|py| py.detach(|| state.reader.close()));
        }
    }
}

impl PyVideoReader {
    fn lock_state(&self) -> PyResult<std::sync::MutexGuard<'_, VideoReaderState>> {
        self.state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("VideoReader mutex poisoned"))
    }
}

#[pymethods]
impl PyVideoReader {
    /// Open a video file for decoding.
    ///
    /// Args:
    ///     path: Path to the video file (`str` or `pathlib.Path`).
    ///     format: Output pixel format (`ImageFormat.Rgb8` or `ImageFormat.Mono8`).
    ///
    /// Raises:
    ///     FileNotFoundError: If `path` does not exist.
    ///     ValueError: If `path` is not a file.
    ///     Exception: If the GStreamer pipeline cannot be initialized.
    #[new]
    #[pyo3(signature = (path, format = PyImageFormat::Rgb8))]
    fn new(py: Python<'_>, path: PathBuf, format: PyImageFormat) -> PyResult<Self> {
        let reader = py.detach(|| -> PyResult<VideoReader> {
            if !path.exists() {
                return Err(PyFileNotFoundError::new_err(format!(
                    "File does not exist: {}",
                    path.display()
                )));
            }
            if !path.is_file() {
                return Err(PyValueError::new_err(format!(
                    "Path is not a file: {}",
                    path.display()
                )));
            }
            VideoReader::new(&path, format.into()).map_err(to_pyerr)
        })?;
        Ok(Self {
            state: Mutex::new(VideoReaderState {
                reader,
                format,
                caps_negotiated: false,
                closed: false,
            }),
        })
    }

    /// Start the underlying GStreamer decoding pipeline.
    ///
    /// Raises:
    ///     RuntimeError: If the reader has already been closed (create a new
    ///         `VideoReader` after closing; `reset()` only replays while open).
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            if guard.closed {
                return Err(PyRuntimeError::new_err(
                    "VideoReader has been closed; create a new VideoReader (reset() only replays while open)",
                ));
            }
            guard.reader.start().map_err(to_pyerr)
        })
    }

    /// Pause the decoding pipeline.
    ///
    /// Raises:
    ///     RuntimeError: If the reader has not been started or has been closed.
    fn pause(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            guard.require_started()?;
            guard.reader.pause().map_err(to_pyerr)
        })
    }

    /// Stop and close the decoding pipeline, releasing GStreamer resources.
    ///
    /// Closing twice is a no-op. A closed reader cannot be started or reset, even if it was
    /// never started or if `close()` raised; create a new `VideoReader` instead.
    ///
    /// Raises:
    ///     Exception: If the pipeline reports an error or times out while stopping.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            // Mark the reader closed even if the pipeline fails or times out while stopping,
            // so that no later call can use it half-stopped.
            guard.caps_negotiated = false;
            if std::mem::replace(&mut guard.closed, true) {
                return Ok(());
            }
            guard.reader.close().map_err(to_pyerr)
        })
    }

    /// Seek to the start of the video (`t = 0`) and set the playback speed back to `1.0`.
    ///
    /// Requires the pipeline to be started and prerolled (e.g. after grabbing
    /// the first frame). The reader stays paused or playing.
    ///
    /// Raises:
    ///     RuntimeError: If the reader has not been started or has been closed.
    ///     Exception: If the pipeline rejects the seek, e.g. right after `start()`.
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let guard = self.lock_state()?;
            guard.require_started()?;
            guard.reader.reset().map_err(to_pyerr)
        })
    }

    /// Seek to `sec` seconds from the start of the stream.
    ///
    /// Requires the pipeline to be started and prerolled (e.g. after grabbing
    /// the first frame), as `decodebin` transitions asynchronously on `start()`.
    ///
    /// Args:
    ///     sec: Target timestamp in seconds (must be finite and non-negative).
    ///     accurate: If `True` (default), seek frame-accurately; if `False`,
    ///         snap to the nearest keyframe at or before `sec` (`KEY_UNIT`).
    ///
    /// Raises:
    ///     ValueError: If `sec` is negative, non-finite, or out of range.
    ///     RuntimeError: If the reader has not been started or has been closed.
    ///     Exception: If the pipeline rejects the seek.
    #[pyo3(signature = (sec, *, accurate = true))]
    fn seek_time(&self, py: Python<'_>, sec: f64, accurate: bool) -> PyResult<()> {
        let pos = non_negative_duration(sec, "seek position in seconds")?;
        // GStreamer counts nanoseconds in a `u64` and reserves `u64::MAX` for "no time".
        if pos.as_nanos() >= u64::MAX as u128 {
            return Err(PyValueError::new_err(
                "seek position in seconds exceeds maximum supported timestamp",
            ));
        }
        let flags = if accurate {
            SeekFlags::FLUSH | SeekFlags::ACCURATE
        } else {
            SeekFlags::FLUSH | SeekFlags::KEY_UNIT
        };
        py.detach(|| {
            let guard = self.lock_state()?;
            guard.require_started()?;
            guard.reader.seek(flags, pos).map_err(to_pyerr)
        })
    }

    /// Fast seek to the nearest keyframe at or before `sec` seconds.
    ///
    /// Equivalent to `seek_time(sec, accurate=False)`. Requires the pipeline to
    /// be started and prerolled (e.g. after grabbing the first frame).
    ///
    /// Args:
    ///     sec: Target timestamp in seconds (must be finite and non-negative).
    ///
    /// Raises:
    ///     ValueError: If `sec` is negative, non-finite, or out of range.
    ///     RuntimeError: If the reader has not been started or has been closed.
    ///     Exception: If the pipeline rejects the seek.
    fn seek_keyframe(&self, py: Python<'_>, sec: f64) -> PyResult<()> {
        self.seek_time(py, sec, false)
    }

    /// Set the playback speed multiplier (must be finite and greater than zero).
    ///
    /// Frames are decoded as fast as they are grabbed, not in real time, so the speed does not
    /// change how fast `grab()` returns them. The call seeks to `position_sec` and discards the
    /// buffered frames, so the next frames can be skipped.
    ///
    /// Requires the pipeline to be started and prerolled (e.g. after grabbing
    /// the first frame) so the stream position can be queried.
    ///
    /// Args:
    ///     speed: Playback rate factor (`1.0` = normal, `0.5` = half, `2.0` = double).
    ///
    /// Raises:
    ///     ValueError: If `speed` is non-finite or `<= 0`.
    ///     RuntimeError: If the reader has not been started or has been closed.
    ///     Exception: If the pipeline position cannot be queried or the seek fails.
    fn set_playback_speed(&self, py: Python<'_>, speed: f64) -> PyResult<()> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(PyValueError::new_err(
                "playback speed must be finite and greater than zero",
            ));
        }
        py.detach(|| {
            let guard = self.lock_state()?;
            guard.require_started()?;
            guard.reader.set_playback_speed(speed).map_err(to_pyerr)
        })
    }

    /// Stream framerate in frames per second once the first frame is grabbed,
    /// or `None` before then or if the stream is variable framerate.
    #[getter]
    fn fps(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| {
            let guard = self.lock_state()?;
            if !guard.caps_negotiated {
                return Ok(None);
            }
            Ok(guard.reader.get_fps().filter(|&f| f.is_finite() && f > 0.0))
        })
    }

    /// Current pipeline position in seconds once prerolled, or `None` if unavailable.
    /// It can be ahead of the last grabbed frame, because decoded frames are buffered.
    #[getter]
    fn position_sec(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| {
            let guard = self.lock_state()?;
            Ok(guard.reader.get_pos().map(|d| d.as_secs_f64()))
        })
    }

    /// Total video duration in seconds once prerolled, or `None` if unavailable.
    #[getter]
    fn duration_sec(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| {
            let guard = self.lock_state()?;
            Ok(guard.reader.get_duration().map(|d| d.as_secs_f64()))
        })
    }

    /// Current GStreamer pipeline state (`StreamerState`).
    #[getter]
    fn state(&self, py: Python<'_>) -> PyResult<PyStreamerState> {
        py.detach(|| {
            let guard = self.lock_state()?;
            Ok(guard.reader.get_state().into())
        })
    }

    /// Grab the next decoded frame as a `kornia_rs.image.Image`.
    ///
    /// Use `np.asarray(frame)` to obtain a NumPy array view (`(H, W, 3)` for
    /// `Rgb8` or `(H, W, 1)` for `Mono8`, dtype `uint8`).
    ///
    /// Args:
    ///     timeout_sec: Maximum seconds to wait when no frame is buffered yet
    ///         (default `5.0`, or `None` to wait until a frame or EOS arrives).
    ///
    /// Returns:
    ///     The next `Image`, or `None` when end-of-stream (EOS) is reached.
    ///
    /// Raises:
    ///     ValueError: If `timeout_sec` is negative, non-finite, or out of range.
    ///     RuntimeError: If the reader has not been started or has been closed.
    ///     TimeoutError: If no frame arrives before `timeout_sec` elapses.
    ///     Exception: If GStreamer reports a pipeline/decoding error.
    #[pyo3(signature = (timeout_sec = Some(DEFAULT_GRAB_TIMEOUT_SECS)))]
    fn grab(&self, py: Python<'_>, timeout_sec: Option<f64>) -> PyResult<Option<PyImageApi>> {
        let timeout = timeout_sec
            .map(|secs| non_negative_duration(secs, "timeout_sec"))
            .transpose()?;

        let start = Instant::now();
        let outcome = loop {
            let step = py.detach(|| -> PyResult<Option<GrabOutcome>> {
                let mut guard = self.lock_state()?;
                guard.require_started()?;
                let fmt = guard.format;
                let state = &mut *guard;
                match fmt {
                    PyImageFormat::Rgb8 => map_grab(
                        state.reader.try_grab_rgb8(),
                        &mut state.caps_negotiated,
                        GrabOutcome::Rgb,
                    ),
                    PyImageFormat::Mono8 => map_grab(
                        state.reader.try_grab_gray8(),
                        &mut state.caps_negotiated,
                        GrabOutcome::Mono,
                    ),
                }
            })?;

            if let Some(done) = step {
                break done;
            }

            if let Some(limit) = timeout
                && start.elapsed() >= limit
            {
                return Err(PyTimeoutError::new_err(format!(
                    "timed out after {:.3}s waiting for video frame",
                    limit.as_secs_f64()
                )));
            }

            py.check_signals()?;
            py.detach(|| std::thread::sleep(PENDING_POLL_INTERVAL));
        };

        let frame = match outcome {
            GrabOutcome::Rgb(img) => py.detach(|| image_to_py_api(img))?,
            GrabOutcome::Mono(img) => py.detach(|| image_to_py_api(img))?,
            GrabOutcome::Eos => return Ok(None),
        };
        Ok(Some(frame))
    }

    /// Return the frame iterator (`5.0`s per-frame timeout; use `grab(timeout_sec=...)` for slow streams).
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Return the next decoded frame, or raise `StopIteration` at EOS (`TimeoutError` after `5.0`s).
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyImageApi>> {
        self.grab(py, Some(DEFAULT_GRAB_TIMEOUT_SECS))
    }

    fn __enter__<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<PyRef<'py, Self>> {
        slf.start(py)?;
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Bound<'_, PyAny>,
        _exc_value: Bound<'_, PyAny>,
        _traceback: Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        if exc_type.is_none() {
            self.close(py)?;
        } else {
            let _ = self.close(py);
        }
        Ok(false)
    }
}
