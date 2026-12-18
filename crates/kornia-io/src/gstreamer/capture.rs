use super::{image_from_gst_buffer, video::detailed_error};
use crate::stream::error::StreamCaptureError;
use gstreamer::prelude::*;
use kornia_image::Image;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
enum GrabFormat {
    Rgb8,
    Gray8,
}

impl From<GrabFormat> for gstreamer_video::VideoFormat {
    fn from(format: GrabFormat) -> Self {
        match format {
            GrabFormat::Rgb8 => Self::Rgb,
            GrabFormat::Gray8 => Self::Gray8,
        }
    }
}

impl std::fmt::Display for GrabFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Rgb8 => "grab_rgb8",
            Self::Gray8 => "grab_gray8",
        })
    }
}

/// The terminal state a capture pipeline reports on its bus.
#[derive(Default)]
struct StreamStatus {
    eos: EosStatus,
    previous_eos: Option<EosStatus>,
    shutdown_interrupted: bool,
    error: Option<gstreamer::glib::Error>,
}

/// EOS belongs to the segment selected by the last seek, not just to the pipeline.
#[derive(Clone, Copy, Default)]
struct EosStatus {
    seqnum: Option<gstreamer::Seqnum>,
    received: bool,
}

impl EosStatus {
    fn record(&mut self, seqnum: gstreamer::Seqnum) {
        if self.seqnum.is_none_or(|expected| expected == seqnum) {
            self.received = true;
        }
    }
}

/// The bus handler publishes a terminal state once. A close waiter and a reader
/// can observe it independently, without competing to pop the same bus message.
#[derive(Default)]
struct Terminal {
    state: Mutex<StreamStatus>,
    changed: Condvar,
}

impl Terminal {
    fn lock(&self) -> Result<MutexGuard<'_, StreamStatus>, StreamCaptureError> {
        self.state
            .lock()
            .map_err(|_| StreamCaptureError::MutexPoisonError)
    }

    fn record(&self, msg: &gstreamer::Message) {
        use gstreamer::MessageView;
        match msg.view() {
            MessageView::Eos(_) => {
                let Ok(mut state) = self.lock() else { return };
                let seq = msg.seqnum();
                state.eos.record(seq);
                // A rejected seek must restore even an EOS posted during send_event.
                if state.eos.seqnum != Some(seq)
                    && let Some(old) = &mut state.previous_eos
                {
                    old.record(seq);
                }
            }
            MessageView::Error(err) => {
                let error = detailed_error(msg, err);
                log::error!("{error}");
                if let Ok(mut state) = self.lock() {
                    state.error.get_or_insert(error);
                }
            }
            _ => return,
        }
        self.changed.notify_all();
    }

    fn wait_for_eos(&self) -> Result<(), StreamCaptureError> {
        // The close caller owns the single timeout. The worker must not start
        // a NULL transition while a stalled sink still needs a downstream flush.
        let state = self
            .changed
            .wait_while(self.lock()?, |s| {
                !s.shutdown_interrupted && !s.eos.received && s.error.is_none()
            })
            .map_err(|_| StreamCaptureError::MutexPoisonError)?;
        if let Some(error) = &state.error {
            return Err(error.clone().into());
        }
        if !state.eos.received {
            return Err(StreamCapture::eos_timeout());
        }
        Ok(())
    }
}

/// The outcome of [`StreamCapture::try_grab_rgb8`] and [`StreamCapture::try_grab_gray8`].
///
/// Unlike [`StreamCapture::grab_rgb8`] and [`StreamCapture::grab_gray8`], which report `None`
/// for a frame that has not arrived yet, the end of the stream and a pipeline error alike, this
/// enum keeps the three cases apart.
pub enum Grab<const C: usize> {
    /// A decoded frame and the timestamp carried by the same GStreamer buffer.
    Frame {
        /// The decoded image.
        image: Image<u8, C>,
        /// Buffer presentation timestamp, or `None` when absent.
        /// It may jump backwards after a seek/reset; it is not a wall-clock timestamp.
        pts: Option<Duration>,
    },
    /// No frame is buffered yet; the stream is still running.
    Pending,
    /// The stream reached end-of-stream and every decoded frame has been grabbed.
    Eos,
}

/// A enum representing the state of [VideoReader] pipeline.
///
/// For more info, refer to <https://gstreamer.freedesktop.org/documentation/additional/design/states.html?gi-language=c>
pub enum StreamerState {
    /// This is the initial state of a pipeline.
    Null,
    /// The element should be prepared to go to [State::Paused]
    Ready,
    /// The video is paused.
    Paused,
    /// The video is playing.
    Playing,
}

impl From<gstreamer::State> for StreamerState {
    fn from(value: gstreamer::State) -> Self {
        match value {
            gstreamer::State::VoidPending => StreamerState::Null,
            gstreamer::State::Null => StreamerState::Null,
            gstreamer::State::Ready => StreamerState::Ready,
            gstreamer::State::Paused => StreamerState::Paused,
            gstreamer::State::Playing => StreamerState::Playing,
        }
    }
}

/// Frames retained when a custom pipeline leaves max-buffers unbounded.
pub(super) const DEFAULT_MAX_BUFFERS: u32 = 5;
const CLOSE_EOS_TIMEOUT: Duration = Duration::from_secs(3);
const CLOSE_PREROLL_TIMEOUT: Duration = Duration::from_secs(1);
const CLOSE_FLUSH_GRACE: Duration = Duration::from_millis(250);

/// Represents a stream capture pipeline using GStreamer.
pub struct StreamCapture {
    pub(crate) pipeline: gstreamer::Pipeline,
    appsink: gstreamer_app::AppSink,
    terminal: Arc<Terminal>,
    /// Serialize start, close and seeks without blocking the bus handler on the status lock.
    lifecycle_lock: Mutex<()>,
    /// Only the worker that dispatched EOS may stop that run.
    shutdown_pending: Arc<AtomicBool>,
}

impl StreamCapture {
    /// Creates a new StreamCapture instance with the given pipeline description.
    ///
    /// Samples are pulled from GStreamer's appsink queue. A zero `max-buffers` is replaced
    /// by five; explicit nonzero bounds and the description's drop/sync settings are kept.
    /// By default the queue applies backpressure. Use `max-buffers=1 drop=true` for live
    /// latest-frame delivery. See <https://gstreamer.freedesktop.org/documentation/app/appsink.html>.
    ///
    /// # Arguments
    ///
    /// * `pipeline_desc` - A string describing the GStreamer pipeline.
    ///
    /// # Returns
    ///
    /// A Result containing the StreamCapture instance or a StreamCaptureError.
    ///
    /// # Errors
    ///
    /// Returns an error if GStreamer initialization or pipeline construction fails, the named
    /// appsink or bus is unavailable.
    pub fn new(pipeline_desc: &str) -> Result<Self, StreamCaptureError> {
        if !gstreamer::INITIALIZED.load(std::sync::atomic::Ordering::Relaxed) {
            gstreamer::init()?;
        }

        let pipeline = gstreamer::parse::launch(pipeline_desc)?
            .dynamic_cast::<gstreamer::Pipeline>()
            .map_err(StreamCaptureError::DowncastPipelineError)?;

        let appsink = pipeline
            .by_name("sink")
            .ok_or_else(|| StreamCaptureError::GetElementByNameError)?
            .dynamic_cast::<gstreamer_app::AppSink>()
            .map_err(StreamCaptureError::DowncastPipelineError)?;

        // A custom pipeline may opt into dropping frames, but never an unlimited backlog.
        if appsink.max_buffers() == 0 {
            appsink.set_max_buffers(DEFAULT_MAX_BUFFERS);
        }
        // The consumer drains the tail after EOS. The sink must not wait for it.
        appsink.set_wait_on_eos(false);

        let terminal = Arc::new(Terminal::default());
        let observer = Arc::clone(&terminal);
        pipeline.set_auto_flush_bus(false);
        pipeline
            .bus()
            .ok_or(StreamCaptureError::BusError)?
            .set_sync_handler(move |_, msg| {
                observer.record(msg);
                // No asynchronous bus consumer. Don't accumulate messages between grabs.
                gstreamer::BusSyncReply::Drop
            });

        Ok(Self {
            pipeline,
            appsink,
            terminal,
            lifecycle_lock: Mutex::new(()),
            shutdown_pending: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Gets the negotiated framerate from the appsink sink-pad caps.
    ///
    /// # Arguments
    ///
    /// * `self` - The stream capture.
    ///
    /// # Returns
    ///
    /// `None` before negotiation or after closing, `Some(0.0)` for an unknown/variable rate,
    /// otherwise the current negotiated FPS. Queued frames may predate a caps change.
    ///
    /// # Errors
    ///
    /// This method does not return errors.
    pub fn get_fps(&self) -> Option<f64> {
        let caps = self.appsink.static_pad("sink")?.current_caps()?;
        let rate = caps.structure(0)?.get::<gstreamer::Fraction>("framerate");
        Some(rate.map_or(0.0, |fps| f64::from(fps.numer()) / f64::from(fps.denom())))
    }

    pub(super) fn set_realtime(&mut self, enabled: bool) {
        self.appsink.set_sync(enabled);
    }

    pub(super) fn set_max_buffers(&mut self, capacity: u32) -> Result<(), StreamCaptureError> {
        if capacity == 0 {
            return Err(StreamCaptureError::InvalidConfig(
                "max_buffers must be greater than zero".into(),
            ));
        }
        let _guard = self.lifecycle()?;
        if !self.stopped() {
            return Err(StreamCaptureError::InvalidConfig(
                "max_buffers must be configured while the pipeline is stopped".into(),
            ));
        }
        self.appsink.set_max_buffers(capacity);
        Ok(())
    }

    fn stopped(&self) -> bool {
        use gstreamer::State;
        matches!(
            self.pipeline.state(gstreamer::ClockTime::ZERO),
            (_, State::Null, State::VoidPending)
        )
    }

    /// Gets the current state of the stream pipeline
    pub fn get_state(&self) -> StreamerState {
        self.pipeline.current_state().into()
    }

    /// Returns whether the stream has reached end-of-stream.
    ///
    /// End-of-stream is read from the pipeline's bus, so it does not depend on the position
    /// reaching the duration or on a timeout. Frames decoded before it are still returned by
    /// [`Self::try_grab_rgb8`] and [`Self::try_grab_gray8`], so this can be `true` while such
    /// frames remain buffered.
    ///
    /// # Arguments
    ///
    /// * `self` - The stream capture.
    ///
    /// # Returns
    ///
    /// `true` once the pipeline has posted end-of-stream; frames decoded before it may still
    /// remain buffered for the `try_grab_*` methods.
    pub fn is_eos(&self) -> bool {
        self.terminal.lock().is_ok_and(|s| s.eos.received)
    }

    /// Returns the first error the pipeline posted on its bus, if any.
    ///
    /// A pipeline that cancels its own stream (an undecodable file, a missing decoder, failed
    /// negotiation) sets this instead of silently delivering no more frames.
    ///
    /// # Arguments
    ///
    /// * `self` - The stream capture.
    ///
    /// # Returns
    ///
    /// The GStreamer error, with the failing element and its debug details, or `None` if the
    /// pipeline has not failed.
    pub fn stream_error(&self) -> Option<gstreamer::glib::Error> {
        self.terminal.lock().ok()?.error.clone()
    }

    /// Starts or resumes capture, serialized with closing and seeking.
    ///
    /// # Arguments
    ///
    /// * `self` - The stream capture.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the pipeline accepts the transition to playing.
    ///
    /// # Errors
    ///
    /// Returns an error if shutdown is pending, a lock is poisoned, or the state change fails.
    pub fn start(&self) -> Result<(), StreamCaptureError> {
        let _guard = self.lifecycle()?;
        // A resume keeps the queued tail and any EOS posted before the pause.
        if matches!(
            self.pipeline.current_state(),
            gstreamer::State::Null | gstreamer::State::Ready
        ) {
            *self.terminal.lock()? = StreamStatus::default();
        }
        self.pipeline.set_state(gstreamer::State::Playing)?;
        Ok(())
    }

    pub(super) fn pause(&self) -> Result<(), StreamCaptureError> {
        let _guard = self.lifecycle()?;
        self.pipeline.set_state(gstreamer::State::Paused)?;
        Ok(())
    }

    /// Grabs the oldest captured frame as an RGB image.
    ///
    /// NOTE: when GStreamer delivers tightly packed rows (`width * 3` divisible by 4, or a
    /// producer-set layout without padding), the image is a read-only view that borrows the
    /// GStreamer buffer without copying, and writing to it (e.g. `as_slice_mut`) panics. Padded
    /// rows are copied into an owned image. Call `.clone()` to get an owned, writable copy in
    /// either case.
    ///
    /// # Returns
    ///
    /// An Option containing the oldest captured Image, or None if no frame is buffered yet.
    ///
    /// `None` cannot distinguish "no frame yet" from end-of-stream or a pipeline error; use
    /// [`Self::try_grab_rgb8`] or [`Self::is_eos`]/[`Self::stream_error`] to tell them apart.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::GetCapsError`] if the sample caps cannot be parsed as video
    /// caps (e.g. audio or arbitrary `application/*` caps),
    /// [`StreamCaptureError::InvalidImageFormat`] if the frames are not `RGB` (e.g. `BGR`,
    /// `RGBx`, or an encoded format such as `image/jpeg`) or their size or layout is invalid,
    /// [`StreamCaptureError::BufferSizeMismatch`] if the buffer is too small for the frame,
    /// [`StreamCaptureError::GetBufferError`] if the sample has no buffer or cannot be mapped.
    pub fn grab_rgb8(&mut self) -> Result<Option<Image<u8, 3>>, StreamCaptureError> {
        self.pull_image(GrabFormat::Rgb8)
    }

    /// Grabs the oldest captured frame as a grayscale image.
    ///
    /// Tightly packed rows are borrowed read-only from the GStreamer buffer. Padded rows are
    /// copied into an owned image. Call `.clone()` for a writable image in either case.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable stream capture.
    ///
    /// # Returns
    ///
    /// The oldest captured image, or `None` if no frame is buffered yet.
    ///
    /// `None` cannot distinguish "no frame yet" from end-of-stream or a pipeline error; use
    /// [`Self::try_grab_gray8`] or [`Self::is_eos`]/[`Self::stream_error`] to tell them apart.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::InvalidImageFormat`] if the frame is not `GRAY8` or its
    /// layout is invalid. Other caps, mapping, buffer size, and lock errors are returned as by
    /// [`Self::grab_rgb8`].
    ///
    /// # Example
    ///
    /// ```no_run
    /// use kornia_io::gstreamer::StreamCapture;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let pipeline = "videotestsrc ! video/x-raw,format=GRAY8 ! appsink name=sink sync=false";
    /// let mut capture = StreamCapture::new(pipeline)?;
    /// capture.start()?;
    /// if let Some(frame) = capture.grab_gray8()? {
    ///     println!("{}x{}", frame.width(), frame.height());
    /// }
    /// capture.close()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn grab_gray8(&mut self) -> Result<Option<Image<u8, 1>>, StreamCaptureError> {
        self.pull_image(GrabFormat::Gray8)
    }

    fn pull_sample(&self) -> Option<gstreamer::Sample> {
        self.appsink.try_pull_sample(gstreamer::ClockTime::ZERO)
    }

    // The image-only API deliberately ignores terminal errors, but still reports
    // malformed samples. It does not need to read or convert a timestamp.
    fn pull_image<const C: usize>(
        &self,
        format: GrabFormat,
    ) -> Result<Option<Image<u8, C>>, StreamCaptureError> {
        self.pull_sample()
            .map(|sample| Self::decode(&sample, format))
            .transpose()
    }

    fn decode<const C: usize>(
        sample: &gstreamer::SampleRef,
        format: GrabFormat,
    ) -> Result<Image<u8, C>, StreamCaptureError> {
        let caps = sample
            .caps()
            .ok_or_else(|| StreamCaptureError::GetCapsError("sample has no caps".into()))?;
        let info = gstreamer_video::VideoInfo::from_caps(caps)
            .map_err(|e| StreamCaptureError::GetCapsError(e.to_string()))?;
        let expected = gstreamer_video::VideoFormat::from(format);
        if info.format() != expected {
            return Err(StreamCaptureError::InvalidImageFormat(format!(
                "{format} needs {expected} frames, but the pipeline produces {} frames",
                info.format()
            )));
        }
        let buffer = sample
            .buffer_owned()
            .ok_or(StreamCaptureError::GetBufferError)?;
        image_from_gst_buffer(buffer, &info)
    }

    /// Tries to grab the oldest captured frame as an RGB image, distinguishing a frame from
    /// "no frame yet", end-of-stream and a pipeline error.
    ///
    /// Grabs do not wait. Samples already queued before pausing remain pullable.
    ///
    /// Frames decoded before end-of-stream or before an error are returned first; the terminal
    /// state is reported once the buffer is empty. A caller can therefore loop on this method
    /// without any timeout: `Grab::Frame` continues, `Grab::Eos` stops, `Grab::Pending` backs
    /// off, and a failed pipeline is returned as `Err`.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable stream capture.
    ///
    /// # Returns
    ///
    /// [`Grab::Frame`] with the oldest buffered frame, [`Grab::Pending`] when none is buffered
    /// yet, or [`Grab::Eos`] once the stream has ended and no frame is left.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::StreamError`] if the pipeline posted an error on its bus
    /// (e.g. a file that cannot be decoded), [`StreamCaptureError::MutexPoisonError`] if the
    /// status lock is poisoned, and any error of [`Self::grab_rgb8`] for the frame itself.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use kornia_io::gstreamer::{Grab, StreamCapture};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut capture = StreamCapture::new(
    ///     "videotestsrc num-buffers=2 ! video/x-raw,format=RGB ! appsink name=sink sync=false",
    /// )?;
    /// capture.start()?;
    /// loop {
    ///     match capture.try_grab_rgb8()? {
    ///         Grab::Frame { image: frame, .. } => println!("{}x{}", frame.width(), frame.height()),
    ///         Grab::Eos => break,
    ///         Grab::Pending => std::thread::sleep(std::time::Duration::from_millis(1)),
    ///     }
    /// }
    /// capture.close()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_grab_rgb8(&mut self) -> Result<Grab<3>, StreamCaptureError> {
        self.try_grab_image::<3>(GrabFormat::Rgb8)
    }

    /// Tries to grab the oldest captured frame as a grayscale image, distinguishing a frame from
    /// "no frame yet", end-of-stream and a pipeline error.
    ///
    /// See [`Self::try_grab_rgb8`] for the loop contract.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable stream capture.
    ///
    /// # Returns
    ///
    /// [`Grab::Frame`] with the oldest buffered frame, [`Grab::Pending`] when none is buffered
    /// yet, or [`Grab::Eos`] once the stream has ended and no frame is left.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::try_grab_rgb8`], with [`Self::grab_gray8`] for the frame itself.
    pub fn try_grab_gray8(&mut self) -> Result<Grab<1>, StreamCaptureError> {
        self.try_grab_image::<1>(GrabFormat::Gray8)
    }

    fn try_grab_image<const C: usize>(
        &self,
        format: GrabFormat,
    ) -> Result<Grab<C>, StreamCaptureError> {
        // Snapshot terminal state before the pull. A frame published before EOS
        // is already visible, and an EOS racing this poll is observed next time.
        let (error, ended) = {
            let state = self.terminal.lock()?;
            (state.error.clone(), state.eos.received)
        };
        if let Some(sample) = self.pull_sample() {
            let image = Self::decode(&sample, format)?;
            let pts = sample
                .buffer()
                .and_then(|buffer| buffer.pts())
                .map(Duration::from);
            return Ok(Grab::Frame { image, pts });
        }
        if let Some(error) = error {
            return Err(StreamCaptureError::StreamError(error));
        }
        Ok(if ended { Grab::Eos } else { Grab::Pending })
    }

    /// Closes capture and lets any recording branches finish writing.
    ///
    /// An active stream is sent EOS with appsink backpressure and clock pacing disabled.
    /// If startup is still in progress, close gives the pipeline up to one second to
    /// finish prerolling within the EOS finalization deadline.
    /// If EOS stalls past the deadline and flush grace period, close returns an error
    /// and the EOS worker stops the pipeline when dispatch returns. Start and seek
    /// return an error while that shutdown is pending.
    /// During that window, grab calls may still return queued frames from the old
    /// run. A sink error posted during deferred shutdown is available through
    /// [`Self::stream_error`] once it is posted.
    ///
    /// # Arguments
    ///
    /// * `self` - The stream capture.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the pipeline is stopped.
    ///
    /// # Errors
    ///
    /// Returns an error if EOS is rejected, finalization times out, a state change fails,
    /// a sink reports an error while stopping, shutdown is already pending, or the
    /// lifecycle lock is poisoned.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use kornia_io::stream::StreamCapture;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let capture = StreamCapture::new("videotestsrc is-live=true ! appsink name=sink")?;
    /// capture.start()?;
    /// capture.close()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn close(&self) -> Result<(), StreamCaptureError> {
        self.close_with_eos(|pipeline| pipeline.send_event(gstreamer::event::Eos::new()))
    }

    fn close_with_eos(
        &self,
        send_eos: impl FnOnce(&gstreamer::Pipeline) -> bool + Send + 'static,
    ) -> Result<(), StreamCaptureError> {
        let _guard = self.lifecycle()?;
        if self.stopped() {
            return Ok(());
        }
        // A completed or failed stream has nothing left to finalize.
        let (ended, had_error) = {
            let state = self.terminal.lock()?;
            (state.eos.received, state.error.is_some())
        };
        if ended || had_error {
            let stopped = self.pipeline.set_state(gstreamer::State::Null);
            if !had_error && let Some(error) = self.stream_error() {
                return Err(error.into());
            }
            stopped?;
            return Ok(());
        }

        let policy = (self.appsink.is_drop(), self.appsink.is_sync());
        self.appsink.set_sync(false);
        self.appsink.set_drop(true);
        // Changing drop does not by itself wake a producer blocked on a full queue.
        drop(self.pull_sample());
        let result = self.finalize(send_eos);
        self.appsink.set_drop(policy.0);
        self.appsink.set_sync(policy.1);
        result
    }

    fn finalize(
        &self,
        send_eos: impl FnOnce(&gstreamer::Pipeline) -> bool + Send + 'static,
    ) -> Result<(), StreamCaptureError> {
        let deadline = Instant::now() + CLOSE_EOS_TIMEOUT;
        // Collect the actual sinks before dispatch can take the state lock.
        // A nested bin need not expose a pad of its own.
        let pads: Vec<_> = self
            .pipeline
            .iterate_recurse()
            .into_iter()
            .flatten()
            .filter(|e| {
                !e.is::<gstreamer::Bin>()
                    && e.element_flags().contains(gstreamer::ElementFlags::SINK)
            })
            .flat_map(|e| e.sink_pads())
            .collect();
        let terminal = Arc::clone(&self.terminal);
        let pending = Arc::clone(&self.shutdown_pending);
        let (tx, rx) = mpsc::channel();
        pending.store(true, Ordering::Release);
        // Dispatch and NULL always have the same owner, including on timeout.
        // This prevents a delayed EOS from crossing into a subsequent start.
        self.pipeline.call_async(move |pipeline| {
            let finished = Self::send_and_wait(pipeline, &terminal, deadline, send_eos);
            let stopped = pipeline.set_state(gstreamer::State::Null);
            let result = terminal.lock().and_then(|state| match &state.error {
                Some(error) => Err(error.clone().into()),
                None => finished.and_then(|()| stopped.map(|_| ()).map_err(Into::into)),
            });
            pending.store(false, Ordering::Release);
            if let Err(mpsc::SendError(Err(err))) = tx.send(result) {
                log::warn!("Deferred capture shutdown failed: {err}");
            }
        });

        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(StreamCaptureError::SendEosError),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // FlushStart is non-serialized. It can release a blocked sink even
                // when EOS dispatch is waiting on that sink's streaming lock.
                for pad in pads {
                    let _ = pad.send_event(gstreamer::event::FlushStart::new());
                }
                self.terminal.lock()?.shutdown_interrupted = true;
                self.terminal.changed.notify_all();
                let _ = rx.recv_timeout(CLOSE_FLUSH_GRACE);
                Err(Self::eos_timeout())
            }
        }
    }

    fn send_and_wait(
        pipeline: &gstreamer::Pipeline,
        terminal: &Terminal,
        deadline: Instant,
        send_eos: impl FnOnce(&gstreamer::Pipeline) -> bool,
    ) -> Result<(), StreamCaptureError> {
        use gstreamer::State;
        // Pipeline EOS is posted only in Playing. Don't interrupt the first
        // buffer during startup, but reserve time for sources that need EOS to preroll.
        let (_, current, pending) = pipeline.state(gstreamer::ClockTime::ZERO);
        if current != State::Playing || pending != State::VoidPending {
            if pending != State::Playing {
                pipeline.set_state(State::Playing)?;
            }
            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(CLOSE_PREROLL_TIMEOUT);
            pipeline
                .state(gstreamer::ClockTime::from_nseconds(wait.as_nanos() as u64))
                .0?;
        }
        {
            let mut state = terminal.lock()?;
            if state.shutdown_interrupted {
                return Err(Self::eos_timeout());
            }
            if state.eos.received || state.error.is_some() {
                return Ok(());
            }
            // A final EOS sent by close has its own seqnum, independent of any seek.
            state.eos.seqnum = None;
        }
        if !send_eos(pipeline) && !terminal.lock()?.eos.received {
            return Err(StreamCaptureError::SendEosError);
        }
        terminal.wait_for_eos()
    }

    fn lifecycle(&self) -> Result<MutexGuard<'_, ()>, StreamCaptureError> {
        let guard = self
            .lifecycle_lock
            .lock()
            .map_err(|_| StreamCaptureError::MutexPoisonError)?;
        if self.shutdown_pending.load(Ordering::Acquire) {
            return Err(gstreamer::glib::Error::new(
                gstreamer::CoreError::StateChange,
                "capture shutdown is still in progress",
            )
            .into());
        }
        Ok(guard)
    }

    fn eos_timeout() -> StreamCaptureError {
        gstreamer::glib::Error::new(
            gstreamer::CoreError::Failed,
            "capture EOS did not reach all sinks within three seconds; recording may be incomplete",
        )
        .into()
    }

    /// Sends a seek while tracking the EOS sequence number of its segment.
    ///
    /// GStreamer propagates the seek seqnum to the segment's EOS message:
    /// <https://gstreamer.freedesktop.org/documentation/additional/design/seqnums.html>.
    /// The status lock must not be held across send_event: its sync bus handler can run there.
    ///
    /// # Arguments
    ///
    /// * `rate` - Playback rate.
    /// * `flags` - Seek flags; only `FLUSH` clears the previous EOS state.
    /// * `position` - Start position in stream time.
    ///
    /// # Returns
    ///
    /// `Ok(())` when the pipeline accepts the seek.
    ///
    /// # Errors
    ///
    /// Returns a seek error if rejected, an invalid-configuration error for a non-flushing
    /// seek on a non-dropping queue, or a capture error if shutdown is pending or a lock is poisoned.
    pub(crate) fn seek(
        &self,
        rate: f64,
        flags: gstreamer::SeekFlags,
        position: gstreamer::ClockTime,
    ) -> Result<(), super::error::VideoReaderError> {
        let _guard = self.lifecycle()?;
        let flushing = flags.contains(gstreamer::SeekFlags::FLUSH);
        // send_event can wait on the producer's stream lock. Only a flush or
        // dropping queue can free it without another grab from this caller.
        if !(flushing || self.appsink.is_drop()) {
            return Err(StreamCaptureError::InvalidConfig(
                "non-flushing seeks on a non-dropping queue can block; use SeekFlags::FLUSH".into(),
            )
            .into());
        }
        let event = gstreamer::event::Seek::new(
            rate,
            flags,
            gstreamer::SeekType::Set,
            position,
            gstreamer::SeekType::None,
            gstreamer::ClockTime::NONE,
        );
        {
            let mut state = self.terminal.lock()?;
            state.previous_eos = Some(state.eos);
            state.eos.seqnum = Some(event.seqnum());
            if flushing {
                state.eos.received = false;
            }
        }
        let accepted = self.pipeline.send_event(event);
        let mut state = self.terminal.lock()?;
        if let Some(previous) = state.previous_eos.take() {
            if !accepted {
                state.eos = previous;
            } else if !flushing {
                state.eos.received |= previous.received;
            }
        }
        accepted
            .then_some(())
            .ok_or(super::error::VideoReaderError::SeekError)
    }
}

impl Drop for StreamCapture {
    /// Ensures that the StreamCapture is properly closed when dropped.
    fn drop(&mut self) {
        if let Err(e) = self.close() {
            log::warn!("Failed to close stream safely on drop: {:?}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Instant};

    const DEADLINE: Duration = Duration::from_secs(5);
    const CAPTURE_PIPELINE: &str = "appsrc name=src format=time ! video/x-raw,format=RGB,width=4,height=1,framerate=1/1 ! appsink name=sink sync=false async=false";

    /// Notify only after appsink has enqueued each sample; never consume it in the callback.
    fn queue_notifications(capture: &StreamCapture) -> mpsc::Receiver<()> {
        let (tx, rx) = mpsc::channel();
        capture.appsink.set_callbacks(
            gstreamer_app::AppSinkCallbacks::builder()
                .new_sample(move |_| {
                    let _ = tx.send(());
                    Ok(gstreamer::FlowSuccess::Ok)
                })
                .build(),
        );
        rx
    }

    fn source(
        capture: &StreamCapture,
    ) -> Result<gstreamer_app::AppSrc, Box<dyn std::error::Error>> {
        Ok(capture
            .pipeline
            .by_name("src")
            .ok_or("missing source")?
            .downcast::<gstreamer_app::AppSrc>()
            .map_err(|_| "not appsrc")?)
    }

    fn push_frame(source: &gstreamer_app::AppSrc, value: u8) -> Result<(), gstreamer::FlowError> {
        let mut buffer = gstreamer::Buffer::from_mut_slice(vec![value; 12]);
        buffer
            .get_mut()
            .unwrap()
            .set_pts(gstreamer::ClockTime::from_seconds(value as u64));
        source.push_buffer(buffer)?;
        Ok(())
    }

    #[test]
    fn bounded_queue_preserves_slow_consumer_frames_and_pts(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut capture =
            StreamCapture::new(&format!("{CAPTURE_PIPELINE} max-buffers=2 drop=false"))?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        let src = source(&capture)?;
        for value in 0..20 {
            push_frame(&src, value)?;
        }
        src.end_of_stream()?;
        queued.recv_timeout(DEADLINE)?;
        queued.recv_timeout(DEADLINE)?;
        // The consumer starts only after the bounded queue is full.
        let mut values = Vec::new();
        let deadline = Instant::now() + DEADLINE;
        loop {
            match capture.try_grab_rgb8()? {
                Grab::Frame { image, pts } => {
                    let value = image.as_slice()[0];
                    assert_eq!(pts, Some(Duration::from_secs(value as u64)));
                    values.push(value);
                }
                Grab::Eos => break,
                Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
            }
            assert!(Instant::now() < deadline, "queue did not drain to EOS");
        }
        capture.close()?;
        assert_eq!(values, (0..20).collect::<Vec<u8>>());
        Ok(())
    }

    #[test]
    fn dropping_queue_keeps_latest_frame_without_a_consumer(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut capture =
            StreamCapture::new(&format!("{CAPTURE_PIPELINE} max-buffers=1 drop=true"))?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        let src = source(&capture)?;
        for value in 0..20 {
            push_frame(&src, value)?;
        }
        for _ in 0..20 {
            queued.recv_timeout(DEADLINE)?;
        }
        let Grab::Frame { image, pts } = capture.try_grab_rgb8()? else {
            panic!("missing frame")
        };
        assert_eq!(image.as_slice(), &[19; 12]);
        assert_eq!(pts, Some(Duration::from_secs(19)));
        capture.close()?;
        Ok(())
    }

    #[test]
    fn flush_discards_queued_frames() -> Result<(), Box<dyn std::error::Error>> {
        let mut capture = StreamCapture::new(CAPTURE_PIPELINE)?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        push_frame(&source(&capture)?, 100)?;
        queued.recv_timeout(DEADLINE)?;
        let pad = capture
            .appsink
            .static_pad("sink")
            .ok_or("missing sink pad")?;
        assert!(pad.send_event(gstreamer::event::FlushStart::new()));
        assert!(pad.send_event(gstreamer::event::FlushStop::new(true)));
        assert!(matches!(capture.try_grab_rgb8()?, Grab::Pending));
        capture.close()?;
        Ok(())
    }

    #[test]
    fn failed_seek_keeps_queued_frames() -> Result<(), Box<dyn std::error::Error>> {
        let mut capture = StreamCapture::new(CAPTURE_PIPELINE)?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        push_frame(&source(&capture)?, 10)?;
        queued.recv_timeout(DEADLINE)?;
        // Appsrc defaults to a non-seekable stream and rejects this seek without flushing.
        assert!(capture
            .seek(1.0, gstreamer::SeekFlags::FLUSH, gstreamer::ClockTime::ZERO)
            .is_err());
        let Grab::Frame { image, .. } = capture.try_grab_rgb8()? else {
            panic!("seek discarded data")
        };
        assert_eq!(image.as_slice(), &[10; 12]);
        capture.close()?;
        Ok(())
    }

    #[test]
    fn fps_comes_from_negotiated_caps() -> Result<(), Box<dyn std::error::Error>> {
        for (rate, expected) in [("1/1", 1.0), ("0/1", 0.0), ("30000/1001", 30000.0 / 1001.0)] {
            let capture = StreamCapture::new(&CAPTURE_PIPELINE.replace("1/1", rate))?;
            assert_eq!(capture.get_fps(), None);
            let queued = queue_notifications(&capture);
            capture.start()?;
            push_frame(&source(&capture)?, 0)?;
            queued.recv_timeout(DEADLINE)?;
            assert_eq!(capture.get_fps(), Some(expected));
            capture.close()?;
        }
        Ok(())
    }

    #[test]
    fn absent_pts_and_pause_resume_keep_queued_frames() -> Result<(), Box<dyn std::error::Error>> {
        let mut capture = StreamCapture::new(CAPTURE_PIPELINE)?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        let src = source(&capture)?;
        // Appsrc may timestamp the first buffer at zero; a later absent PTS must stay absent.
        push_frame(&src, 0)?;
        queued.recv_timeout(DEADLINE)?;
        assert!(matches!(capture.try_grab_rgb8()?, Grab::Frame { .. }));
        src.push_buffer(gstreamer::Buffer::from_mut_slice(vec![7u8; 12]))?;
        queued.recv_timeout(DEADLINE)?;
        capture.pipeline.set_state(gstreamer::State::Paused)?;
        capture
            .pipeline
            .state(gstreamer::ClockTime::from_seconds(5))
            .0?;
        let Grab::Frame { image, pts } = capture.try_grab_rgb8()? else {
            panic!("pause discarded the sample")
        };
        assert_eq!(image.as_slice(), &[7; 12]);
        assert_eq!(pts, None);
        push_frame(&src, 8)?;
        capture.start()?;
        let deadline = Instant::now() + DEADLINE;
        loop {
            match capture.try_grab_rgb8()? {
                Grab::Frame { image, pts } => {
                    assert_eq!(image.as_slice(), &[8; 12]);
                    assert_eq!(pts, Some(Duration::from_secs(8)));
                    break;
                }
                Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
                Grab::Eos => panic!("pause discarded the sample"),
            }
            assert!(Instant::now() < deadline);
        }
        capture.close()?;
        Ok(())
    }

    #[test]
    fn default_bound_preserves_explicit_queue_settings() -> Result<(), Box<dyn std::error::Error>> {
        let default = StreamCapture::new(CAPTURE_PIPELINE)?;
        assert_eq!(default.appsink.max_buffers(), DEFAULT_MAX_BUFFERS);
        assert!(!default.appsink.is_drop());
        let custom = StreamCapture::new(&format!("{CAPTURE_PIPELINE} max-buffers=2 drop=true"))?;
        assert_eq!(custom.appsink.max_buffers(), 2);
        assert!(custom.appsink.is_drop());
        Ok(())
    }

    #[test]
    fn close_and_drop_finalize_recording_with_full_capture_queue(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use super::super::video::{ImageFormat, VideoReader};

        for drop_capture in [false, true] {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("capture.mov");
            // qtmux writes its index at EOS, so successful playback checks actual finalization.
            let capture = StreamCapture::new(
                "appsrc name=src is-live=true format=time ! \
                 video/x-raw,format=RGB,width=64,height=48,framerate=30/1 ! tee name=t \
                 t. ! queue ! appsink name=sink sync=false max-buffers=1 drop=false \
                 t. ! queue ! qtmux ! filesink name=recording",
            )?;
            super::super::set_location_property(&capture.pipeline, "recording", &path)?;
            let queued = queue_notifications(&capture);
            let (blocked_tx, blocked_rx) = mpsc::channel();
            let seen = std::sync::atomic::AtomicBool::new(false);
            capture
                .appsink
                .static_pad("sink")
                .ok_or("missing sink pad")?
                .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                    if seen.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        let _ = blocked_tx.send(());
                    }
                    gstreamer::PadProbeReturn::Ok
                });

            capture.start()?;
            let src = source(&capture)?;
            for (index, value) in [20, 40].into_iter().enumerate() {
                let mut buffer = gstreamer::Buffer::from_mut_slice(vec![value; 64 * 48 * 3]);
                let buffer_mut = buffer.get_mut().ok_or("new buffer is shared")?;
                buffer_mut.set_pts(gstreamer::ClockTime::from_nseconds(
                    index as u64 * 33_333_333,
                ));
                buffer_mut.set_duration(gstreamer::ClockTime::from_nseconds(33_333_333));
                src.push_buffer(buffer)?;
            }
            queued.recv_timeout(DEADLINE)?;
            blocked_rx.recv_timeout(DEADLINE)?;
            if drop_capture {
                drop(capture);
            } else {
                capture.close()?;
                assert!(!capture.appsink.is_drop(), "close changed the queue policy");
            }

            let mut reader = VideoReader::new(path, ImageFormat::Rgb8)?;
            reader.start()?;
            let deadline = Instant::now() + DEADLINE;
            let mut recorded = Vec::new();
            loop {
                match reader.try_grab_rgb8()? {
                    Grab::Frame { image, .. } => recorded.push(image.as_slice()[0]),
                    Grab::Eos => break,
                    Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
                }
                assert!(Instant::now() < deadline, "recorded file did not reach EOS");
            }
            assert_eq!(recorded, [20, 40]);
            reader.close()?;
        }
        Ok(())
    }

    #[test]
    fn close_interrupts_clock_wait_and_restart_receives_frames(
    ) -> Result<(), Box<dyn std::error::Error>> {
        check_clock_wait_recovery(CLOCK_WAIT_PIPELINE)
    }

    const CLOCK_WAIT_PIPELINE: &str =
        "videotestsrc name=src is-live=true timestamp-offset=30000000000 ! \
         video/x-raw,format=RGB,width=4,height=4,framerate=30/1 ! \
         appsink name=sink sync=true async=false max-buffers=1 drop=false";

    #[test]
    fn nested_sink_timeout_flushes_and_restarts_capture() -> Result<(), Box<dyn std::error::Error>>
    {
        check_clock_wait_recovery(&format!("pipeline.( bin.( {CLOCK_WAIT_PIPELINE} ) )"))
    }

    fn check_clock_wait_recovery(pipeline: &str) -> Result<(), Box<dyn std::error::Error>> {
        let capture = StreamCapture::new(pipeline)?;
        let source = capture.pipeline.by_name("src").ok_or("missing source")?;
        let sink = capture
            .appsink
            .static_pad("sink")
            .ok_or("missing sink pad")?;
        let (frame_tx, frame_rx) = mpsc::sync_channel(1);
        let probe = sink
            .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                let _ = frame_tx.try_send(());
                gstreamer::PadProbeReturn::Ok
            })
            .ok_or("missing probe")?;
        capture.start()?;
        frame_rx.recv_timeout(DEADLINE)?;
        // The pad probe precedes the base sink's clock wait.
        std::thread::sleep(Duration::from_millis(100));
        sink.remove_probe(probe);

        // Force the timeout even on a platform where disabling sync releases the
        // pending frame. Downstream flushing must release the in-flight EOS probe.
        let flushed = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let event_probe = sink
            .add_probe(
                gstreamer::PadProbeType::EVENT_DOWNSTREAM | gstreamer::PadProbeType::EVENT_FLUSH,
                move |_, info| {
                    let (lock, changed) = &*flushed;
                    match info.event().map(|event| event.type_()) {
                        Some(gstreamer::EventType::FlushStart) => {
                            *lock.lock().unwrap() = true;
                            changed.notify_all();
                            gstreamer::PadProbeReturn::Ok
                        }
                        Some(gstreamer::EventType::Eos) => {
                            drop(
                                changed
                                    .wait_while(lock.lock().unwrap(), |ready| !*ready)
                                    .unwrap(),
                            );
                            gstreamer::PadProbeReturn::Drop
                        }
                        _ => gstreamer::PadProbeReturn::Ok,
                    }
                },
            )
            .ok_or("missing EOS probe")?;

        let (result_tx, result_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = capture.close();
            let _ = result_tx.send((capture, result));
        });
        let (mut capture, result) = result_rx.recv_timeout(CLOSE_EOS_TIMEOUT + DEADLINE)?;
        worker.join().map_err(|_| "close worker panicked")?;
        assert!(
            matches!(result, Err(StreamCaptureError::GStreamerError(_))),
            "expected EOS timeout, got {result:?}"
        );
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);

        sink.remove_probe(event_probe);
        source.set_property("timestamp-offset", 0i64);
        capture.start()?;
        let deadline = Instant::now() + DEADLINE;
        for _ in 0..3 {
            loop {
                match capture.try_grab_rgb8()? {
                    Grab::Frame { .. } => break,
                    Grab::Eos => return Err("restarted capture inherited EOS".into()),
                    Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
                }
                assert!(
                    Instant::now() < deadline,
                    "restarted capture produced no frames"
                );
            }
        }
        capture.close()?;
        Ok(())
    }

    #[test]
    fn close_after_start_waits_for_async_preroll() -> Result<(), Box<dyn std::error::Error>> {
        let capture = StreamCapture::new(
            "videotestsrc is-live=true ! video/x-raw,format=RGB,width=4,height=4 ! \
             identity sleep-time=100000 ! appsink name=sink sync=false",
        )?;
        capture.start()?;
        capture.close_with_eos(|pipeline| {
            let (_, current, pending) = pipeline.state(gstreamer::ClockTime::ZERO);
            (current, pending) == (gstreamer::State::Playing, gstreamer::State::VoidPending)
                && pipeline.send_event(gstreamer::event::Eos::new())
        })?;
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);
        Ok(())
    }

    #[test]
    fn close_after_start_sends_eos_without_a_first_frame() -> Result<(), Box<dyn std::error::Error>>
    {
        let capture = StreamCapture::new(
            "appsrc name=src is-live=true format=time ! video/x-raw,format=RGB,width=4,height=4 ! \
             appsink name=sink sync=false wait-on-eos=false",
        )?;
        let source = source(&capture)?;
        capture.start()?;
        capture.close_with_eos(move |_| source.end_of_stream().is_ok())?;
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);
        Ok(())
    }

    #[test]
    fn close_returns_while_eos_dispatch_is_stalled() -> Result<(), Box<dyn std::error::Error>> {
        let capture = StreamCapture::new(
            "videotestsrc is-live=true ! video/x-raw,format=RGB,width=4,height=4 ! \
             appsink name=sink sync=true async=false max-buffers=1 drop=false",
        )?;
        capture.start()?;
        let (release, stalled) = mpsc::channel();
        let (closed, outcome) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = capture.close_with_eos(move |pipeline| {
                // Hold the dispatch past FlushStart, then let it finish on the old run.
                stalled.recv_timeout(DEADLINE + CLOSE_EOS_TIMEOUT).is_ok()
                    && pipeline.send_event(gstreamer::event::Eos::new())
            });
            let _ = closed.send((capture, result));
        });
        let (mut capture, result) = outcome.recv_timeout(DEADLINE)?;
        worker.join().map_err(|_| "close worker panicked")?;

        assert!(result.is_err());
        assert!(!capture.appsink.is_drop());
        assert!(capture.appsink.property::<bool>("sync"));
        for result in [capture.start(), capture.close()] {
            let error = result.expect_err("lifecycle call accepted during pending shutdown");
            assert!(error.to_string().contains("shutdown is still in progress"));
        }
        let error = capture
            .seek(1.0, gstreamer::SeekFlags::FLUSH, gstreamer::ClockTime::ZERO)
            .expect_err("seek accepted during pending shutdown");
        assert!(error.to_string().contains("shutdown is still in progress"));

        release.send(())?;
        let deadline = Instant::now() + DEADLINE;
        while capture.shutdown_pending.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "deferred shutdown did not finish"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);
        capture.start()?;
        let deadline = Instant::now() + DEADLINE;
        loop {
            match capture.try_grab_rgb8()? {
                Grab::Frame { .. } => break,
                Grab::Eos => return Err("restarted capture inherited EOS".into()),
                Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
            }
            assert!(
                Instant::now() < deadline,
                "restarted capture produced no frames"
            );
        }
        capture.close()?;
        Ok(())
    }

    #[test]
    fn close_and_drop_release_a_full_queue() -> Result<(), Box<dyn std::error::Error>> {
        for drop_capture in [false, true] {
            let capture =
                StreamCapture::new(&format!("{CAPTURE_PIPELINE} max-buffers=1 drop=false"))?;
            let queued = queue_notifications(&capture);
            let (blocked_tx, blocked_rx) = mpsc::channel();
            let count = std::sync::atomic::AtomicUsize::new(0);
            capture
                .appsink
                .static_pad("sink")
                .ok_or("missing sink pad")?
                .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                    if count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                        let _ = blocked_tx.send(());
                    }
                    gstreamer::PadProbeReturn::Ok
                });
            capture.start()?;
            let src = source(&capture)?;
            push_frame(&src, 0)?;
            push_frame(&src, 1)?;
            queued.recv_timeout(DEADLINE)?;
            blocked_rx.recv_timeout(DEADLINE)?;
            let (done_tx, done_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                if drop_capture {
                    drop(capture);
                } else {
                    capture.close().unwrap();
                }
                let _ = done_tx.send(());
            });
            done_rx.recv_timeout(DEADLINE)?;
            worker.join().map_err(|_| "shutdown panicked")?;
        }
        Ok(())
    }
}
