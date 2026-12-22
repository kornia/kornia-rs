use super::{image_from_gst_buffer, video::detailed_error};
use crate::stream::error::StreamCaptureError;
use gstreamer::prelude::*;
use gstreamer::{ClockTime, State};
use kornia_image::Image;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, MutexGuard,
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
    // Only a successful rate change is inherited by a later seek.
    rate: Option<f64>,
    // Armed only for the terminal message of a closing pipeline.
    closing: Option<mpsc::Sender<()>>,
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

/// The outcome of [`StreamCapture::try_grab_rgb8`] and [`StreamCapture::try_grab_gray8`].
///
/// Unlike [`StreamCapture::grab_rgb8`] and [`StreamCapture::grab_gray8`], which report `None`
/// for a frame that has not arrived yet, the end of the stream and a pipeline error alike, this
/// enum keeps the three cases apart.
pub enum Grab<const C: usize> {
    /// A decoded image together with the timestamp from its buffer.
    Frame {
        /// Pixels in the requested format.
        image: Image<u8, C>,
        /// Presentation time, if provided. It may jump backwards across a seek.
        pts: Option<Duration>,
    },
    /// No frame is buffered yet; the stream is still running.
    Pending,
    /// The stream reached end-of-stream and every decoded frame has been grabbed.
    Eos,
}

/// State of the capture pipeline.
///
/// For more info, refer to <https://gstreamer.freedesktop.org/documentation/additional/design/states.html?gi-language=c>
pub enum StreamerState {
    /// This is the initial state of a pipeline.
    Null,
    /// The element should be prepared to go to `Paused`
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

pub(super) const DEFAULT_MAX_BUFFERS: u32 = 5;
const CLOSE_EOS_TIMEOUT: Duration = Duration::from_secs(3);
const FLUSH_GRACE: Duration = Duration::from_millis(250);

/// The worker and any timeout flush both belong to the old run. Keep the
/// lifecycle gate closed until neither can send another event to the pipeline.
struct Shutdown(Arc<AtomicBool>);

impl Drop for Shutdown {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A capture pipeline with a single bounded sample queue.
pub struct StreamCapture {
    pub(crate) pipeline: gstreamer::Pipeline,
    appsink: gstreamer_app::AppSink,
    status: Arc<Mutex<StreamStatus>>,
    lifecycle: Mutex<()>,
    shutdown_pending: Arc<AtomicBool>,
}

impl StreamStatus {
    fn observe(&mut self, msg: &gstreamer::Message) {
        match msg.view() {
            gstreamer::MessageView::Error(err) => {
                self.error.get_or_insert_with(|| detailed_error(msg, err));
            }
            gstreamer::MessageView::Eos(_) => {
                self.eos.record(msg.seqnum());
                if self.eos.seqnum != Some(msg.seqnum())
                    && let Some(previous) = &mut self.previous_eos
                {
                    previous.record(msg.seqnum());
                }
            }
            _ => return,
        }
        // During shutdown the pipeline posts a new aggregate EOS, which may
        // have a different sequence number from the last file seek.
        if let Some(notify) = self.closing.take() {
            let _ = notify.send(());
        }
    }
}

impl StreamCapture {
    /// Opens a pipeline whose output is an appsink named `sink`.
    ///
    /// An unlimited queue becomes a five-sample queue. Explicit positive
    /// limits, dropping policy and clock synchronization are preserved.
    ///
    /// # Errors
    ///
    /// Returns a capture error for an invalid pipeline, missing bus or sink,
    /// or a failure to initialize the media runtime.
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

        if appsink.max_buffers() == 0 {
            appsink.set_max_buffers(DEFAULT_MAX_BUFFERS);
        }
        // Keep the final samples pullable after EOS without requiring a consumer
        // to drain them before all recording branches can finish.
        appsink.set_wait_on_eos(false);
        let status = Arc::new(Mutex::new(StreamStatus::default()));
        let events = Arc::clone(&status);
        pipeline.set_auto_flush_bus(false);
        let bus = pipeline.bus().ok_or(StreamCaptureError::BusError)?;
        bus.set_sync_handler(move |_, msg| {
            if matches!(
                msg.type_(),
                gstreamer::MessageType::Eos | gstreamer::MessageType::Error
            ) && let Ok(mut state) = events.lock()
            {
                state.observe(msg);
            }
            // There is no second bus consumer to retain a queue of messages for.
            gstreamer::BusSyncReply::Drop
        });

        Ok(Self {
            pipeline,
            appsink,
            status,
            lifecycle: Mutex::new(()),
            shutdown_pending: Arc::new(AtomicBool::new(false)),
        })
    }

    fn enter(&self) -> Result<MutexGuard<'_, ()>, StreamCaptureError> {
        let guard = self
            .lifecycle
            .lock()
            .map_err(|_| StreamCaptureError::MutexPoisonError)?;
        if self.shutdown_pending.load(Ordering::Acquire) {
            return Err(StreamCaptureError::ShutdownPending);
        }
        Ok(guard)
    }

    fn status(&self) -> Result<MutexGuard<'_, StreamStatus>, StreamCaptureError> {
        self.status
            .lock()
            .map_err(|_| StreamCaptureError::MutexPoisonError)
    }

    /// Only a fully stopped reader can change the queue or its clock policy.
    pub(super) fn configure_sink(
        &mut self,
        set: impl FnOnce(&gstreamer_app::AppSink),
    ) -> Result<(), StreamCaptureError> {
        let _guard = self.enter()?;
        if !matches!(
            self.pipeline.state(ClockTime::ZERO),
            (_, State::Null, State::VoidPending)
        ) {
            return Err(StreamCaptureError::InvalidConfig(
                "stop the reader before changing its queue or clock settings".into(),
            ));
        }
        set(&self.appsink);
        Ok(())
    }

    /// Gets the rate negotiated at the sink, even before the first grab.
    ///
    /// Returns `None` without negotiated caps and zero for an unknown or variable rate.
    pub fn get_fps(&self) -> Option<f64> {
        let pad = self.appsink.static_pad("sink")?;
        let caps = pad.current_caps()?;
        let rate = caps.structure(0)?.get::<gstreamer::Fraction>("framerate");
        Some(match rate {
            Ok(f) => f64::from(f.numer()) / f64::from(f.denom()),
            Err(_) => 0.0,
        })
    }

    /// Gets the current state of the stream pipeline
    pub fn get_state(&self) -> StreamerState {
        self.pipeline.current_state().into()
    }

    /// Returns whether the stream has reached end-of-stream.
    ///
    /// A full non-dropping queue blocks decoding, so polling only this method
    /// can wait forever. Keep calling `try_grab_rgb8` or `try_grab_gray8` until
    /// [Grab::Eos] to consume all frames, including the queued tail.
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
        self.status.lock().is_ok_and(|status| status.eos.received)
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
        self.status
            .lock()
            .ok()
            .and_then(|status| status.error.clone())
    }

    /// Starts or resumes delivery without dropping frames retained during pause.
    ///
    /// # Errors
    ///
    /// Returns [StreamCaptureError::ShutdownPending] while a prior close is unfinished,
    /// or a capture error if locking or changing state fails.
    pub fn start(&self) -> Result<(), StreamCaptureError> {
        self.transition(State::Playing)
    }

    pub(super) fn pause(&self) -> Result<(), StreamCaptureError> {
        self.transition(State::Paused)
    }

    fn transition(&self, target: State) -> Result<(), StreamCaptureError> {
        let _guard = self.enter()?;
        // Both PAUSED and PLAYING can be the first state of a new run.
        if matches!(self.pipeline.current_state(), State::Null | State::Ready) {
            *self.status()? = StreamStatus::default();
        }
        self.pipeline.set_state(target)?;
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
    /// [`StreamCaptureError::GetBufferError`] if the buffer is missing or cannot be mapped.
    pub fn grab_rgb8(&mut self) -> Result<Option<Image<u8, 3>>, StreamCaptureError> {
        self.grab_image::<3>(GrabFormat::Rgb8)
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
    /// layout is invalid. Other caps, mapping, and buffer size errors are returned as by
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
        self.grab_image::<1>(GrabFormat::Gray8)
    }

    fn grab_image<const C: usize>(
        &self,
        format: GrabFormat,
    ) -> Result<Option<Image<u8, C>>, StreamCaptureError> {
        self.appsink
            .try_pull_sample(ClockTime::ZERO)
            .map(|sample| Self::image_from_sample(&sample, format))
            .transpose()
    }

    fn image_from_sample<const C: usize>(
        sample: &gstreamer::SampleRef,
        grab_format: GrabFormat,
    ) -> Result<Image<u8, C>, StreamCaptureError> {
        let caps = sample
            .caps()
            .ok_or_else(|| StreamCaptureError::GetCapsError("missing sample caps".into()))?;
        let info = gstreamer_video::VideoInfo::from_caps(caps)
            .map_err(|e| StreamCaptureError::GetCapsError(e.to_string()))?;
        let expected_format: gstreamer_video::VideoFormat = grab_format.into();
        if info.format() != expected_format {
            return Err(StreamCaptureError::InvalidImageFormat(format!(
                "{grab_format} needs {expected_format} frames, but the pipeline produces {} frames",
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
        let pull = || self.appsink.try_pull_sample(ClockTime::ZERO);
        let sample = match pull() {
            Some(sample) => sample,
            None => {
                // No status lock on the common frame path. If the bus won the
                // race after our empty poll, check once more for its final buffer.
                let terminal = {
                    let state = self.status()?;
                    if let Some(err) = &state.error {
                        Err(StreamCaptureError::StreamError(err.clone()))
                    } else if state.eos.received {
                        Ok(Grab::Eos)
                    } else {
                        return Ok(Grab::Pending);
                    }
                };
                let Some(last) = pull() else { return terminal };
                last
            }
        };
        let pts = sample.buffer().and_then(|b| b.pts()).map(Duration::from);
        let image = Self::image_from_sample(&sample, format)?;
        Ok(Grab::Frame { image, pts })
    }

    /// Stops capture, allowing active recording branches to finalize first.
    ///
    /// A lone appsink stops directly, without waiting for a first frame or
    /// the playback clock. With additional sinks, an active recorder still
    /// gets EOS even when another sink is waiting for its first frame.
    ///
    /// A timed-out close can leave old samples or late errors observable until
    /// the background stop and any downstream flush have both finished.
    ///
    /// # Errors
    ///
    /// [StreamCaptureError::CloseTimeout] means a recording may be incomplete.
    /// [StreamCaptureError::ShutdownPending] means a previous close still owns
    /// the pipeline. Lock, EOS dispatch, sink and state failures are also returned.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use kornia_io::gstreamer::StreamCapture;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let capture = StreamCapture::new("videotestsrc is-live=true ! appsink name=sink")?;
    /// capture.start()?;
    /// capture.close()?;
    /// # Ok(()) }
    /// ```
    pub fn close(&self) -> Result<(), StreamCaptureError> {
        self.close_with_eos(|p| p.send_event(gstreamer::event::Eos::new()))
    }

    fn close_with_eos(
        &self,
        send: impl FnOnce(&gstreamer::Pipeline) -> bool + Send + 'static,
    ) -> Result<(), StreamCaptureError> {
        let guard = self.enter()?;
        if matches!(
            self.pipeline.state(ClockTime::ZERO),
            (_, State::Null, State::VoidPending)
        ) {
            return Ok(());
        }

        let status = self.status.clone();
        let had_error = self.status()?.error.is_some();
        let capture_only = self.is_only_sink(self.pipeline.upcast_ref());
        let pads: Vec<_> = Self::outputs(&self.pipeline)
            .flat_map(|sink| sink.sink_pads())
            .collect();
        let dropping = self.appsink.is_drop();
        let paced = self.appsink.is_sync();
        self.appsink.set_drop(true);
        self.appsink.set_sync(false);
        // Wake a producer already asleep on a full non-dropping queue.
        drop(self.appsink.try_pull_sample(ClockTime::ZERO));

        let (done, result) = mpsc::channel();
        let deadline = Instant::now() + CLOSE_EOS_TIMEOUT;
        self.shutdown_pending.store(true, Ordering::Release);
        let shutdown = Arc::new(Shutdown(self.shutdown_pending.clone()));
        let stop = shutdown.clone();
        drop(guard);
        self.pipeline.call_async(move |pipeline| {
            // NULL cancels an in-flight clock wait. Disabling sync alone only
            // affects future buffers, and a reader has no recording to finish.
            let drain = if capture_only {
                Ok(())
            } else {
                Self::drain_recording(pipeline, &status, deadline, send)
            };
            let stopped = pipeline.set_state(State::Null);
            let outcome = match status.lock() {
                Ok(mut state) => {
                    state.closing = None;
                    match &state.error {
                        Some(err) if !had_error => Err(err.clone().into()),
                        _ => drain.and(stopped.map(|_| ()).map_err(Into::into)),
                    }
                }
                Err(_) => Err(StreamCaptureError::MutexPoisonError),
            };
            drop(stop);
            let _ = done.send(outcome);
        });

        let outcome = Self::wait_for_close(result, deadline, |grace| {
            // Even a non-serialized event can block in a third-party sink.
            // Don't run it on the closing thread or hold the lifecycle lock.
            let flushing = shutdown.clone();
            let status = self.status.clone();
            let (flushed, ack) = mpsc::channel();
            self.appsink.call_async(move |_| {
                for pad in pads {
                    let _ = pad.send_event(gstreamer::event::FlushStart::new());
                }
                // A single deadline controls both dispatch and the EOS wait.
                // Disconnect the waiter only after flushing the leaf sinks.
                // Otherwise NULL may race the flush and stall in PAUSED.
                if let Ok(mut state) = status.lock() {
                    state.closing = None;
                }
                drop(flushing);
                let _ = flushed.send(());
            });
            let _ = ack.recv_timeout(grace.saturating_duration_since(Instant::now()));
        });
        self.appsink.set_sync(paced);
        self.appsink.set_drop(dropping);
        drop(shutdown);
        outcome
    }

    fn wait_for_close(
        result: mpsc::Receiver<Result<(), StreamCaptureError>>,
        deadline: Instant,
        flush: impl FnOnce(Instant),
    ) -> Result<(), StreamCaptureError> {
        match result.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(outcome) => outcome,
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(StreamCaptureError::SendEosError),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Flush and shutdown share one grace period. A late EOS or a
                // failure while stopping is more informative than a timeout.
                let grace = Instant::now() + FLUSH_GRACE;
                flush(grace);
                result
                    .recv_timeout(grace.saturating_duration_since(Instant::now()))
                    .unwrap_or(Err(StreamCaptureError::CloseTimeout {
                        timeout: CLOSE_EOS_TIMEOUT,
                    }))
            }
        }
    }

    // Follow a single output through nested bins. Recursing into every
    // element would also count internal RTSP transport sinks as recorders.
    fn is_only_sink(&self, bin: &gstreamer::Bin) -> bool {
        let mut sinks = bin.iterate_sinks().into_iter();
        let (Some(Ok(sink)), None) = (sinks.next(), sinks.next()) else {
            return false;
        };
        &sink == self.appsink.upcast_ref::<gstreamer::Element>()
            || sink
                .downcast_ref::<gstreamer::Bin>()
                .is_some_and(|child| self.is_only_sink(child))
    }

    fn outputs(pipeline: &gstreamer::Pipeline) -> impl Iterator<Item = gstreamer::Element> {
        pipeline
            .iterate_recurse()
            .into_iter()
            .flatten()
            .filter(|element| {
                !element.is::<gstreamer::Bin>()
                    && element
                        .element_flags()
                        .contains(gstreamer::ElementFlags::SINK)
            })
    }

    fn drain_recording(
        pipeline: &gstreamer::Pipeline,
        status: &Mutex<StreamStatus>,
        deadline: Instant,
        send: impl FnOnce(&gstreamer::Pipeline) -> bool,
    ) -> Result<(), StreamCaptureError> {
        let lock = || {
            status
                .lock()
                .map_err(|_| StreamCaptureError::MutexPoisonError)
        };
        {
            let state = lock()?;
            if state.eos.received || state.error.is_some() {
                return Ok(());
            }
        }
        // Dynamic sources (notably RTSP) may accept EOS with no output pad
        // to forward it through. Check the sources, not the linked converter
        // immediately upstream of the appsink.
        let linked = pipeline
            .iterate_recurse()
            .into_iter()
            .flatten()
            .filter(|e| e.element_flags().contains(gstreamer::ElementFlags::SOURCE))
            .any(|element| element.src_pads().iter().any(|pad| pad.is_linked()));
        if !linked {
            return Ok(());
        }

        let (_, current, pending) = pipeline.state(ClockTime::ZERO);
        if current != State::Playing || pending != State::VoidPending {
            if pending != State::Playing {
                pipeline.set_state(State::Playing)?;
            }
            // Allow a start immediately followed by close to finish preroll,
            // without waiting the entire EOS budget for an absent first frame.
            let (change, ready, _) = pipeline.state(ClockTime::SECOND);
            change?;
            // The aggregate state can be held back by a preview while a
            // different branch has already started writing a recording.
            if ready != State::Playing
                && !Self::outputs(pipeline)
                    .any(|sink| matches!(sink.current_state(), State::Paused | State::Playing))
            {
                return Ok(());
            }
        }

        let (notify, terminal) = mpsc::channel();
        {
            let mut state = lock()?;
            if state.eos.received || state.error.is_some() {
                return Ok(());
            }
            // If timeout cleanup already ran, there is nobody left to wake us.
            if Instant::now() >= deadline {
                return Err(StreamCaptureError::CloseTimeout {
                    timeout: CLOSE_EOS_TIMEOUT,
                });
            }
            state.closing = Some(notify);
        }
        if !send(pipeline) && !lock()?.eos.received {
            return Err(StreamCaptureError::SendEosError);
        }
        // The bus sends once on EOS/error. Timeout cleanup drops the sender.
        terminal
            .recv()
            .map_err(|_| StreamCaptureError::CloseTimeout {
                timeout: CLOSE_EOS_TIMEOUT,
            })
    }

    /// Sends a seek while tracking the EOS sequence number of its segment.
    ///
    /// GStreamer propagates the seek seqnum to the segment's EOS message:
    /// <https://gstreamer.freedesktop.org/documentation/additional/design/seqnums.html>.
    /// The status lock must not be held across send_event: its sync bus handler can run there.
    ///
    /// # Arguments
    ///
    /// * `rate` - New playback rate, or `None` to retain the accepted rate.
    /// * `flags` - Seek flags; only `FLUSH` clears the previous EOS state.
    /// * `position` - Start position in stream time.
    ///
    /// # Returns
    ///
    /// `Ok(())` when the pipeline accepts the seek.
    ///
    /// # Errors
    ///
    /// Returns an error on a rejected or potentially blocking seek, pending shutdown or lock failure.
    pub(crate) fn seek(
        &self,
        rate: Option<f64>,
        flags: gstreamer::SeekFlags,
        position: gstreamer::ClockTime,
    ) -> Result<(), super::error::VideoReaderError> {
        let _guard = self.enter()?;
        if !flags.contains(gstreamer::SeekFlags::FLUSH) && !self.appsink.is_drop() {
            return Err(StreamCaptureError::InvalidConfig(
                "a non-dropping queue requires SeekFlags::FLUSH to unblock the decoder".into(),
            )
            .into());
        }
        let rate = rate.or(self.status()?.rate).unwrap_or(1.0);
        let event = gstreamer::event::Seek::new(
            rate,
            flags,
            gstreamer::SeekType::Set,
            position,
            gstreamer::SeekType::None,
            gstreamer::ClockTime::NONE,
        );
        {
            let mut status = self
                .status
                .lock()
                .map_err(|_| StreamCaptureError::MutexPoisonError)?;
            status.previous_eos = Some(status.eos);
            status.eos = EosStatus {
                seqnum: Some(event.seqnum()),
                received: !flags.contains(gstreamer::SeekFlags::FLUSH) && status.eos.received,
            };
        }
        let accepted = self.pipeline.send_event(event);
        let mut status = self
            .status
            .lock()
            .map_err(|_| StreamCaptureError::MutexPoisonError)?;
        if let Some(previous) = status.previous_eos.take() {
            if !accepted {
                status.eos = previous;
            } else if !flags.contains(gstreamer::SeekFlags::FLUSH) {
                status.eos.received |= previous.received;
            }
        }
        if accepted {
            status.rate = Some(rate);
            Ok(())
        } else {
            Err(super::error::VideoReaderError::SeekError)
        }
    }
}

impl Drop for StreamCapture {
    fn drop(&mut self) {
        if let Err(err) = self.close() {
            log::warn!("capture shutdown failed: {err}");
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
            .seek(
                Some(1.0),
                gstreamer::SeekFlags::FLUSH,
                gstreamer::ClockTime::ZERO
            )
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
        for drop_capture in [false, true] {
            check_recording(drop_capture, false)?;
        }
        Ok(())
    }

    #[test]
    fn close_finalizes_recording_while_preview_is_waiting_for_preroll(
    ) -> Result<(), Box<dyn std::error::Error>> {
        check_recording(false, true)
    }

    fn check_recording(
        drop_capture: bool,
        delay_preview: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use super::super::video::{ImageFormat, VideoReader};
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("capture.mov");
        // Only two frames are sent. A threshold of three holds back the first
        // preview until EOS, while the other branch is free to write its file.
        let (preview, recording) = if delay_preview {
            ("queue min-threshold-buffers=3", "async=false")
        } else {
            ("queue", "")
        };
        let capture = StreamCapture::new(&format!(
            "appsrc name=src is-live=true format=time ! \
             video/x-raw,format=RGB,width=64,height=48,framerate=30/1 ! tee name=t \
             t. ! {preview} ! appsink name=sink sync=false max-buffers=1 drop=false \
             t. ! queue ! qtmux ! filesink name=recording {recording}",
        ))?;
        super::super::set_location_property(&capture.pipeline, "recording", &path)?;
        let queued = queue_notifications(&capture);
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let seen = std::sync::atomic::AtomicBool::new(false);
        let observed = if delay_preview {
            capture
                .pipeline
                .by_name("recording")
                .ok_or("missing recorder")?
        } else {
            capture.appsink.clone().upcast()
        };
        observed
            .static_pad("sink")
            .ok_or("missing sink pad")?
            .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                if delay_preview || seen.swap(true, Ordering::Relaxed) {
                    let _ = blocked_tx.send(());
                }
                gstreamer::PadProbeReturn::Ok
            })
            .ok_or("missing recording probe")?;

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
        blocked_rx.recv_timeout(DEADLINE)?;
        if delay_preview {
            assert_eq!(capture.appsink.current_state(), State::Ready);
        } else {
            queued.recv_timeout(DEADLINE)?;
        }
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
        Ok(())
    }

    #[test]
    fn close_preserves_worker_result_during_flush_grace() {
        // Force the deadline first, then complete the worker during the flush.
        let finish = |outcome| {
            let (done, result) = mpsc::channel();
            StreamCapture::wait_for_close(result, Instant::now(), |_| {
                done.send(outcome).unwrap();
            })
        };
        assert!(finish(Ok(())).is_ok());
        assert!(matches!(
            finish(Err(StreamCaptureError::SendEosError)),
            Err(StreamCaptureError::SendEosError)
        ));
    }

    // Add a second sink so these tests exercise the recording shutdown path.
    fn with_recording_branch(pipeline: &str) -> Result<StreamCapture, StreamCaptureError> {
        StreamCapture::new(&pipeline.replace(
            "appsink name=sink",
            "tee name=t t. ! queue ! fakesink sync=false async=false t. ! queue ! appsink name=sink",
        ))
    }

    fn wait_for_shutdown(capture: &StreamCapture) {
        let deadline = Instant::now() + DEADLINE;
        while capture.shutdown_pending.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "deferred shutdown did not finish"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(capture.pipeline.current_state(), State::Null);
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
        let capture = with_recording_branch(pipeline)?;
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
            matches!(result, Err(StreamCaptureError::CloseTimeout { timeout }) if timeout == CLOSE_EOS_TIMEOUT),
            "expected EOS timeout, got {result:?}"
        );
        wait_for_shutdown(&capture);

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
        let capture = with_recording_branch(
            "videotestsrc is-live=true ! video/x-raw,format=RGB,width=4,height=4 ! \
             identity sleep-time=100000 ! appsink name=sink sync=false",
        )?;
        capture.start()?;
        let sent = Arc::new(AtomicBool::new(false));
        let flag = sent.clone();
        capture.close_with_eos(move |pipeline| {
            flag.store(true, Ordering::Release);
            let (_, current, pending) = pipeline.state(gstreamer::ClockTime::ZERO);
            (current, pending) == (gstreamer::State::Playing, gstreamer::State::VoidPending)
                && pipeline.send_event(gstreamer::event::Eos::new())
        })?;
        assert!(sent.load(Ordering::Acquire), "close skipped EOS");
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);
        Ok(())
    }

    #[test]
    fn close_after_start_skips_eos_without_preroll() -> Result<(), Box<dyn std::error::Error>> {
        let pipeline =
            "appsrc name=src is-live=true format=time ! video/x-raw,format=RGB,width=4,height=4 ! \
             appsink name=sink sync=false wait-on-eos=false";
        for description in [pipeline, &format!("pipeline.( bin.( {pipeline} ) )")] {
            let capture = StreamCapture::new(description)?;
            capture.start()?;
            // A linked camera can stay silent indefinitely. There is no recording to drain.
            let begin = Instant::now();
            capture.close_with_eos(|_| false)?;
            assert!(
                begin.elapsed() < Duration::from_secs(1),
                "waited for camera preroll in {description}"
            );
            assert_eq!(capture.pipeline.current_state(), State::Null);
        }
        Ok(())
    }

    #[test]
    fn close_returns_while_eos_dispatch_is_stalled() -> Result<(), Box<dyn std::error::Error>> {
        let capture = with_recording_branch(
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

        assert!(
            matches!(result, Err(StreamCaptureError::CloseTimeout { timeout }) if timeout == CLOSE_EOS_TIMEOUT)
        );
        assert!(!capture.appsink.is_drop());
        assert!(capture.appsink.property::<bool>("sync"));
        for result in [capture.start(), capture.close()] {
            let error = result.expect_err("lifecycle call accepted during pending shutdown");
            assert!(matches!(error, StreamCaptureError::ShutdownPending));
        }
        let error = capture
            .seek(
                Some(1.0),
                gstreamer::SeekFlags::FLUSH,
                gstreamer::ClockTime::ZERO,
            )
            .expect_err("seek accepted during pending shutdown");
        assert!(matches!(
            error,
            super::super::error::VideoReaderError::StreamCaptureError(
                StreamCaptureError::ShutdownPending
            )
        ));

        release.send(())?;
        wait_for_shutdown(&capture);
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

    #[test]
    fn close_skips_eos_for_unlinked_source() -> Result<(), Box<dyn std::error::Error>> {
        // Model the period before a dynamic camera exposes its first source pad.
        let capture = with_recording_branch(
            "appsrc name=src is-live=true videoconvert ! appsink name=sink sync=false",
        )?;
        capture.start()?;
        let start = Instant::now();
        capture.close_with_eos(|_| false)?;
        assert!(start.elapsed() < CLOSE_EOS_TIMEOUT);
        assert_eq!(capture.pipeline.current_state(), State::Null);
        Ok(())
    }

    #[test]
    fn pause_after_close_starts_a_fresh_run() -> Result<(), Box<dyn std::error::Error>> {
        let mut capture = StreamCapture::new(CAPTURE_PIPELINE)?;
        let src = source(&capture)?;
        let queued = queue_notifications(&capture);
        capture.start()?;
        push_frame(&src, 1)?;
        queued.recv_timeout(DEADLINE)?;
        src.end_of_stream()?;
        let end = Instant::now() + DEADLINE;
        while !capture.is_eos() {
            assert!(Instant::now() < end);
            std::thread::yield_now();
        }
        capture.close()?;
        capture.pause()?;
        capture.start()?;
        assert!(matches!(capture.try_grab_rgb8()?, Grab::Pending));
        push_frame(&src, 2)?;
        queued.recv_timeout(DEADLINE)?;
        assert!(
            matches!(capture.try_grab_rgb8()?, Grab::Frame { image, .. } if image.as_slice()[0] == 2)
        );
        capture.close()?;
        Ok(())
    }

    #[test]
    fn blocked_flush_cannot_hold_the_close_caller() -> Result<(), Box<dyn std::error::Error>> {
        let capture = with_recording_branch(CAPTURE_PIPELINE)?;
        capture.start()?;
        let pad = capture.appsink.static_pad("sink").ok_or("missing pad")?;
        let (release, wake) = mpsc::channel();
        let wake = Mutex::new(wake);
        let (entered, arrived) = mpsc::channel();
        let probe = pad
            .add_probe(
                gstreamer::PadProbeType::EVENT_FLUSH | gstreamer::PadProbeType::EVENT_DOWNSTREAM,
                move |_, info| {
                    if info
                        .event()
                        .is_some_and(|e| e.type_() == gstreamer::EventType::FlushStart)
                    {
                        let _ = entered.send(());
                        if let Ok(wait) = wake.lock() {
                            let _ = wait.recv_timeout(DEADLINE);
                        }
                    }
                    gstreamer::PadProbeReturn::Ok
                },
            )
            .ok_or("no probe")?;
        let (resume, stalled) = mpsc::channel();
        let begin = Instant::now();
        let result = capture
            .close_with_eos(move |_| stalled.recv_timeout(DEADLINE + CLOSE_EOS_TIMEOUT).is_ok());
        assert!(matches!(
            result,
            Err(StreamCaptureError::CloseTimeout { .. })
        ));
        assert!(begin.elapsed() < DEADLINE);
        arrived.recv_timeout(DEADLINE)?;
        assert!(matches!(
            capture.start(),
            Err(StreamCaptureError::ShutdownPending)
        ));
        release.send(())?;
        resume.send(())?;
        wait_for_shutdown(&capture);
        pad.remove_probe(probe);
        Ok(())
    }
}
