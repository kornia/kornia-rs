//! Python bindings for [`kornia_io::gstreamer::video::VideoReader`].

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use kornia_image::{ColorSpace, Image};
use kornia_io::gstreamer::capture::{Grab, StreamerState};
use kornia_io::gstreamer::error::VideoReaderError;
use kornia_io::gstreamer::video::{ImageFormat, VideoReader};
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;

use crate::backing::{AlignedBytes, Dtype};
use crate::image::{to_pyerr, PyImageApi};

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
}

enum GrabOutcome {
    Rgb(Image<u8, 3>),
    Mono(Image<u8, 1>),
    Eos,
}

fn map_grab<const C: usize>(
    res: Result<Grab<C>, VideoReaderError>,
    caps_negotiated: &mut bool,
    wrap: fn(Image<u8, C>) -> GrabOutcome,
) -> PyResult<Option<GrabOutcome>> {
    match res {
        Ok(Grab::Frame(img)) => {
            *caps_negotiated = true;
            Ok(Some(wrap(img)))
        }
        Ok(Grab::Pending) => Ok(None),
        Ok(Grab::Eos) => Ok(Some(GrabOutcome::Eos)),
        Err(err) => Err(to_pyerr(err)),
    }
}

fn image_to_py_api<const C: usize>(img: Image<u8, C>) -> PyResult<PyImageApi> {
    let shape = [img.height(), img.width(), C];
    let bytes = AlignedBytes::from_slice(img.as_slice())?;
    let (cs, mode) = match C {
        1 => (ColorSpace::Gray, "L".to_string()),
        _ => (ColorSpace::Rgb, "RGB".to_string()),
    };
    Ok(PyImageApi::from_owned_bytes(
        bytes,
        Dtype::U8,
        shape,
        cs,
        mode,
    ))
}

/// GStreamer-backed video file reader returning frames as `kornia_rs.image.Image`.
///
/// Not fork-safe: do not share an already-started `VideoReader` across `os.fork()`
/// (e.g. a PyTorch `DataLoader` with `num_workers > 0`); construct and start the
/// reader inside each worker process instead.
#[pyclass(name = "VideoReader", frozen, module = "kornia_rs.io")]
pub struct PyVideoReader {
    state: Mutex<VideoReaderState>,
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
    ///     Exception: If the GStreamer pipeline cannot be initialized.
    #[new]
    #[pyo3(signature = (path, format = PyImageFormat::Rgb8))]
    fn new(py: Python<'_>, path: PathBuf, format: PyImageFormat) -> PyResult<Self> {
        if !path.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "File does not exist: {}",
                path.display()
            )));
        }
        let reader = py
            .detach(|| VideoReader::new(&path, format.into()))
            .map_err(to_pyerr)?;
        Ok(Self {
            state: Mutex::new(VideoReaderState {
                reader,
                format,
                caps_negotiated: false,
            }),
        })
    }

    /// Start the underlying GStreamer decoding pipeline.
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            guard.reader.start().map_err(to_pyerr)
        })
    }

    /// Pause the decoding pipeline.
    fn pause(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            guard.reader.pause().map_err(to_pyerr)
        })
    }

    /// Stop and close the decoding pipeline, releasing GStreamer resources.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.lock_state()?;
            guard.caps_negotiated = false;
            guard.reader.close().map_err(to_pyerr)
        })
    }

    /// Reset playback back to the start of the video (`t = 0`).
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let guard = self.lock_state()?;
            guard.reader.reset().map_err(to_pyerr)
        })
    }

    /// Stream framerate in frames per second once negotiated, or `None` if
    /// caps have not yet been negotiated or the stream is variable framerate.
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

    /// Current pipeline playback position in seconds, or `None` if unavailable.
    #[getter]
    fn position_sec(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| {
            let guard = self.lock_state()?;
            Ok(guard.reader.get_pos().map(|d| d.as_secs_f64()))
        })
    }

    /// Total video duration in seconds, or `None` if unavailable.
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
    ///     ValueError: If `timeout_sec` is negative or non-finite.
    ///     TimeoutError: If no frame arrives before `timeout_sec` elapses.
    ///     Exception: If GStreamer reports a pipeline/decoding error.
    #[pyo3(signature = (timeout_sec = Some(DEFAULT_GRAB_TIMEOUT_SECS)))]
    fn grab(&self, py: Python<'_>, timeout_sec: Option<f64>) -> PyResult<Option<PyImageApi>> {
        let timeout = match timeout_sec {
            Some(secs) => {
                if !secs.is_finite() || secs < 0.0 {
                    return Err(PyValueError::new_err(
                        "timeout_sec must be finite and non-negative",
                    ));
                }
                Some(Duration::from_secs_f64(secs))
            }
            None => None,
        };

        let start = Instant::now();
        let outcome = loop {
            let step = py.detach(|| -> PyResult<Option<GrabOutcome>> {
                let mut guard = self.lock_state()?;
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

        py.detach(|| match outcome {
            GrabOutcome::Rgb(img) => image_to_py_api(img).map(Some),
            GrabOutcome::Mono(img) => image_to_py_api(img).map(Some),
            GrabOutcome::Eos => Ok(None),
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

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
