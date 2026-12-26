#[cfg(test)]
use super::capture::DEFAULT_MAX_BUFFERS;
use super::{
    capture::{Grab, StreamerState},
    error::VideoReaderError,
    set_location_property, StreamCapture, StreamCaptureError,
};
use gstreamer::prelude::*;
use kornia_image::{Image, ImageSize};
use std::{path::Path, time::Duration};

pub use gstreamer::SeekFlags;

/// The codec to use for the video writer.
pub enum VideoCodec {
    /// H.264 codec, encoded at runtime by GStreamer's
    /// [`x264enc`](https://gstreamer.freedesktop.org/documentation/x264/index.html)
    /// element from `gst-plugins-ugly` (the GStreamer Ugly Plug-ins package).
    ///
    /// `kornia-io` neither bundles nor links `x264`, so `x264enc` must be installed
    /// where the writer runs. `x264` is GPL-2.0-or-later (a commercial license is
    /// also available from upstream), so packagers bundling `x264enc`/`x264` should
    /// check their own licensing against the
    /// [x264 licensing terms](https://www.videolan.org/developers/x264.html).
    /// See [`VideoWriter::new`] for details.
    H264,
}

/// The format of the image to write to the video file.
///
/// Usually will be the combination of the image format and the pixel type.
pub enum ImageFormat {
    /// 8-bit RGB format.
    Rgb8,
    /// 8-bit mono format.
    Mono8,
}

/// How long [`VideoWriter::close`] waits for end-of-stream to reach the file sink.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(30);

/// A struct for writing video files.
pub struct VideoWriter {
    pipeline: gstreamer::Pipeline,
    appsrc: gstreamer_app::AppSrc,
    /// The pipeline's bus. Auto-flush is off, so messages posted while the pipeline goes to
    /// null (such as the file sink failing to close the file) can still be read.
    bus: gstreamer::Bus,
    fps: i32,
    format: ImageFormat,
    /// The frame layout from the `appsrc` caps, including GStreamer's row stride.
    info: gstreamer_video::VideoInfo,
    counter: u64,
    /// Whether `start` has succeeded since the last `close`.
    started: bool,
    /// Whether end-of-stream has already been read from the bus during this run.
    eos_received: bool,
    /// The first pipeline error seen by `write`, returned again by `close`.
    error: Option<gstreamer::glib::Error>,
    /// How long `close` waits for end-of-stream.
    close_timeout: Duration,
}

impl VideoWriter {
    /// Create a new VideoWriter.
    ///
    /// # Runtime encoder dependency
    ///
    /// With [`VideoCodec::H264`] the pipeline uses GStreamer's
    /// [`x264enc`](https://gstreamer.freedesktop.org/documentation/x264/index.html)
    /// element from `gst-plugins-ugly`, which must be installed at runtime; if it is
    /// missing, building the pipeline fails (see Errors below). `kornia-io` does not
    /// bundle or link `x264`. Because `x264` is GPL-2.0-or-later (a commercial
    /// license is also available from upstream), anyone shipping an application or
    /// appliance that bundles `x264enc` should verify their distribution's licensing
    /// obligations against the
    /// [x264 licensing terms](https://www.videolan.org/developers/x264.html).
    /// H.264 patent licensing, where it applies, is separate from the `x264`
    /// software license.
    ///
    /// # Arguments
    ///
    /// * `path` - The path to save the video file.
    /// * `codec` - The codec to use for the video writer.
    /// * `format` - The expected image format.
    /// * `fps` - The frames per second of the video.
    /// * `size` - The size of the video.
    ///
    /// # Returns
    ///
    /// A writer that encodes H.264 into an MP4 file at `path`; call [`Self::start`] before
    /// writing.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::InvalidConfig`] if `path` is not valid UTF-8, `fps` is not
    /// positive or the size cannot be encoded (MP4 needs a width and height of at least 16, and
    /// H.264 4:2:0 needs them even), and [`StreamCaptureError::GStreamerError`] if GStreamer
    /// cannot be initialized or the pipeline cannot be built (e.g. `x264enc` is not installed).
    pub fn new(
        path: impl AsRef<Path>,
        codec: VideoCodec,
        format: ImageFormat,
        fps: i32,
        size: ImageSize,
    ) -> Result<Self, StreamCaptureError> {
        if size.width < 16
            || size.height < 16
            || !size.width.is_multiple_of(2)
            || !size.height.is_multiple_of(2)
        {
            return Err(StreamCaptureError::InvalidConfig(format!(
                "H.264 in MP4 needs an even width and height of at least 16, got {}x{}",
                size.width, size.height
            )));
        }

        let encoder = match codec {
            VideoCodec::H264 => "x264enc ! video/x-h264,profile=main ! h264parse",
        };

        // The output path is set as a property after parsing (see `set_location_property`).
        let pipeline_desc = format!(
            "appsrc name=src ! videoconvert ! video/x-raw,format=I420 ! {encoder} ! \
             mp4mux ! filesink name=filesink"
        );

        Self::from_pipeline_description(&pipeline_desc, path.as_ref(), format, fps, size)
    }

    /// Creates a writer from a pipeline description that starts with an `appsrc` named `src`
    /// and ends with a `filesink` named `filesink`, whose `location` is set to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::InvalidConfig`] if `fps` is not positive or `size` has no
    /// valid raw frame layout (a zero dimension, one above `i32::MAX`, or a row too long for
    /// GStreamer's stride), and the errors of parsing the pipeline or finding its `src` and
    /// `filesink` elements.
    fn from_pipeline_description(
        pipeline_desc: &str,
        path: &Path,
        format: ImageFormat,
        fps: i32,
        size: ImageSize,
    ) -> Result<Self, StreamCaptureError> {
        // make sure that we do not initialize gstreamer several times
        if !gstreamer::INITIALIZED.load(std::sync::atomic::Ordering::Relaxed) {
            gstreamer::init()?;
        }

        // TODO: Add support for other formats
        let format_str = match format {
            ImageFormat::Mono8 => "GRAY8",
            ImageFormat::Rgb8 => "RGB",
        };

        if fps <= 0 {
            return Err(StreamCaptureError::InvalidConfig(format!(
                "fps must be positive, got {fps}"
            )));
        }

        // The caps hold `i32` dimensions; a truncated one would describe another frame.
        let dimension = |v: usize| i32::try_from(v).ok().filter(|&v| v > 0);
        let (Some(width), Some(height)) = (dimension(size.width), dimension(size.height)) else {
            return Err(StreamCaptureError::InvalidConfig(format!(
                "frame size must be between 1 and i32::MAX on each side, got {}x{}",
                size.width, size.height
            )));
        };

        let pipeline = gstreamer::parse::launch(pipeline_desc)?
            .dynamic_cast::<gstreamer::Pipeline>()
            .map_err(StreamCaptureError::DowncastPipelineError)?;
        set_location_property(&pipeline, "filesink", path)?;

        let appsrc = pipeline
            .by_name("src")
            .ok_or_else(|| StreamCaptureError::GetElementByNameError)?
            .dynamic_cast::<gstreamer_app::AppSrc>()
            .map_err(StreamCaptureError::DowncastPipelineError)?;

        appsrc.set_format(gstreamer::Format::Time);

        let caps = gstreamer::Caps::builder("video/x-raw")
            .field("format", format_str)
            .field("width", width)
            .field("height", height)
            .field("framerate", gstreamer::Fraction::new(fps, 1))
            .build();

        appsrc.set_caps(Some(&caps));

        // GStreamer pads every row of a raw RGB or GRAY8 frame to a multiple of 4 bytes, so
        // `write` lays frames out as `info` describes instead of pushing them tightly packed.
        let info = gstreamer_video::VideoInfo::from_caps(&caps).map_err(|e| {
            StreamCaptureError::InvalidConfig(format!("unsupported frame caps {caps}: {e}"))
        })?;
        // `write` maps the buffer with `VideoFrameRef`, which asserts a valid layout, and copies
        // rows at the stride. `from_caps` guarantees neither for every size: a row too long for
        // GStreamer's `i32` stride comes back with a negative one.
        let channels = match format {
            ImageFormat::Mono8 => 1,
            ImageFormat::Rgb8 => 3,
        };
        let stride = usize::try_from(info.stride()[0]).unwrap_or(0);
        let layout_ok = info.is_valid()
            && size
                .width
                .checked_mul(channels)
                .is_some_and(|row| stride >= row)
            && stride
                .checked_mul(size.height)
                .is_some_and(|n| n <= info.size());
        if !layout_ok {
            return Err(StreamCaptureError::InvalidConfig(format!(
                "no valid frame layout for caps {caps}"
            )));
        }

        appsrc.set_is_live(true);
        appsrc.set_property("block", false);

        let bus = pipeline.bus().ok_or(StreamCaptureError::BusError)?;
        // By default the bus is flushed when the pipeline goes to null, which drops an error
        // the file sink posts in that same transition when it cannot close the file.
        pipeline.set_auto_flush_bus(false);
        // Log errors as soon as they are posted, even if `write` is not called again. `Pass`
        // keeps the message queued for `write` and `close`.
        bus.set_sync_handler(|_, msg| {
            if let gstreamer::MessageView::Error(err) = msg.view() {
                log::error!("{}", detailed_error(msg, err));
            }
            gstreamer::BusSyncReply::Pass
        });

        Ok(Self {
            pipeline,
            appsrc,
            bus,
            fps,
            format,
            info,
            counter: 0,
            started: false,
            eos_received: false,
            error: None,
            close_timeout: CLOSE_TIMEOUT,
        })
    }

    /// Start the video writer.
    ///
    /// Sets the pipeline to playing. Calling it again before [`Self::close`] has no effect.
    /// After a failed start the writer can be started again (e.g. once the output directory
    /// exists).
    ///
    /// # Returns
    ///
    /// `Ok(())` once the pipeline has been asked to start playing.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::GStreamerError`] with the pipeline's own error if it cannot
    /// start (e.g. the output file cannot be opened), or
    /// [`StreamCaptureError::SetPipelineStateError`] if it fails without posting one.
    pub fn start(&mut self) -> Result<(), StreamCaptureError> {
        if self.started {
            return Ok(());
        }
        self.error = None;
        self.eos_received = false;

        if let Err(state_err) = self.pipeline.set_state(gstreamer::State::Playing) {
            if let Err(e) = self.pipeline.set_state(gstreamer::State::Null) {
                log::warn!("failed to reset the pipeline after a failed start: {e}");
            }
            // Drain the bus, so no error of this attempt is left for the next run, and return
            // the elements' own cause (e.g. "Could not open file") instead of the bare
            // state-change error.
            let cause = self.read_bus();
            return Err(cause.map_or(state_err.into(), Into::into));
        }
        self.started = true;
        Ok(())
    }

    /// Close the video writer.
    ///
    /// Sends end-of-stream and waits until it reaches the file sink, so the muxer can finish the
    /// file, then sets the pipeline to null and checks what was posted while stopping (the file
    /// sink reports a failure to close the file only then).
    ///
    /// GStreamer keeps bus messages until they are read, so an error raised while writing (for
    /// example caps the encoder cannot accept) is still found here and returned, instead of
    /// leaving a silently broken file.
    ///
    /// The wait for end-of-stream is bounded (30 s). Setting the pipeline to null can still block
    /// if the file sink is stuck inside a blocking write (e.g. to a pipe whose reader stopped
    /// reading); GStreamer cannot interrupt that system call, so neither can this method or
    /// `Drop`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once end-of-stream has reached the file sink and the pipeline has stopped
    /// without errors. If no frame was written, the file may still not be playable.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::PipelineNotRunning`] if the writer was not started (or is
    /// already closed), [`StreamCaptureError::GStreamerError`] with the first pipeline error or
    /// if end-of-stream did not reach the sink in time,
    /// [`StreamCaptureError::GstreamerFlowError`] if end-of-stream cannot be sent, and
    /// [`StreamCaptureError::SetPipelineStateError`] if the pipeline cannot be stopped. Once
    /// started, the pipeline is set to null in every case.
    pub fn close(&mut self) -> Result<(), StreamCaptureError> {
        if !std::mem::take(&mut self.started) {
            return Err(StreamCaptureError::PipelineNotRunning);
        }
        let finished = match self.error.take().or_else(|| self.read_bus()) {
            // The pipeline already failed, so end-of-stream would not reach the sink.
            Some(err) => Err(err.into()),
            None if self.eos_received => Ok(()),
            None => self.finish_stream(),
        };

        // Stop the pipeline even if finishing failed, then report the most useful error.
        let stopped = self.pipeline.set_state(gstreamer::State::Null);
        let stop_error = self.read_bus();
        finished?;
        if let Some(err) = stop_error {
            return Err(err.into());
        }
        stopped?;
        Ok(())
    }

    /// Sends end-of-stream and waits, for at most `close_timeout`, until it reaches the file sink
    /// or the pipeline posts an error.
    fn finish_stream(&mut self) -> Result<(), StreamCaptureError> {
        self.appsrc.end_of_stream()?;
        // `u64::MAX` nanoseconds is GStreamer's "no time" and `from_nseconds` panics on it, so
        // clamp to the largest valid time first.
        let nanos = u64::try_from(self.close_timeout.as_nanos())
            .unwrap_or(u64::MAX)
            .min(gstreamer::ClockTime::MAX.nseconds());
        let timeout = gstreamer::ClockTime::from_nseconds(nanos);
        let types = [gstreamer::MessageType::Eos, gstreamer::MessageType::Error];
        let Some(msg) = self.bus.timed_pop_filtered(timeout, &types) else {
            return Err(gstreamer::glib::Error::new(
                gstreamer::CoreError::Failed,
                &format!(
                    "end-of-stream did not reach the file sink within {:?}; the file may be \
                     incomplete",
                    self.close_timeout
                ),
            )
            .into());
        };
        match msg.view() {
            gstreamer::MessageView::Error(err) => Err(detailed_error(&msg, err).into()),
            _ => Ok(()),
        }
    }

    /// Reads every message queued on the bus, remembers whether end-of-stream was among them and
    /// returns the first error.
    fn read_bus(&mut self) -> Option<gstreamer::glib::Error> {
        let mut first_error = None;
        while let Some(msg) = self.bus.pop() {
            match msg.view() {
                gstreamer::MessageView::Eos(_) => self.eos_received = true,
                gstreamer::MessageView::Error(err) if first_error.is_none() => {
                    first_error = Some(detailed_error(&msg, err));
                }
                _ => {}
            }
        }
        first_error
    }

    /// Write an image to the video file.
    ///
    /// # Arguments
    ///
    /// * `img` - The image to write to the video file.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the frame has been queued for encoding.
    ///
    /// # Errors
    ///
    /// Returns [`StreamCaptureError::PipelineNotRunning`] if the writer was not started,
    /// [`StreamCaptureError::InvalidImageFormat`] if the image has the wrong number of channels
    /// or a size other than the writer's,
    /// [`StreamCaptureError::GStreamerError`] if the pipeline has failed (this and every later
    /// frame is then rejected, and [`Self::close`] returns the same error),
    /// [`StreamCaptureError::GetBufferError`] if the frame buffer cannot be prepared, and
    /// [`StreamCaptureError::GstreamerFlowError`] if the pipeline no longer accepts frames
    /// (it is flushing or has reached end-of-stream).
    // TODO: explore supporting write_async
    pub fn write<const C: usize>(&mut self, img: &Image<u8, C>) -> Result<(), StreamCaptureError> {
        if !self.started {
            return Err(StreamCaptureError::PipelineNotRunning);
        }

        // check if the image channels are correct
        match self.format {
            ImageFormat::Mono8 => {
                if C != 1 {
                    return Err(StreamCaptureError::InvalidImageFormat(format!(
                        "Invalid number of channels: expected 1, got {C}"
                    )));
                }
            }
            ImageFormat::Rgb8 => {
                if C != 3 {
                    return Err(StreamCaptureError::InvalidImageFormat(format!(
                        "Invalid number of channels: expected 3, got {C}"
                    )));
                }
            }
        }

        let (width, height) = (self.info.width() as usize, self.info.height() as usize);
        if img.width() != width || img.height() != height {
            return Err(StreamCaptureError::InvalidImageFormat(format!(
                "Invalid image size: expected {width}x{height}, got {}x{}",
                img.width(),
                img.height()
            )));
        }

        let pts =
            gstreamer::ClockTime::from_nseconds(self.counter * 1_000_000_000 / self.fps as u64);
        let duration = gstreamer::ClockTime::from_nseconds(1_000_000_000 / self.fps as u64);

        // One copy into a buffer GStreamer owns: `appsrc` keeps the frame after `write` returns.
        // Allocating it per frame costs no measurable time next to the copy (the allocator
        // reuses the freed blocks), so there is no buffer pool.
        let mut buffer = gstreamer::Buffer::with_size(self.info.size())
            .map_err(|_| StreamCaptureError::GetBufferError)?;
        {
            use gstreamer_video::prelude::*;
            let buffer_ref = buffer.get_mut().ok_or(StreamCaptureError::GetBufferError)?;
            buffer_ref.set_pts(Some(pts));
            buffer_ref.set_duration(Some(duration));
            let mut frame =
                gstreamer_video::VideoFrameRef::from_buffer_ref_writable(buffer_ref, &self.info)
                    .map_err(|_| StreamCaptureError::GetBufferError)?;
            // `VideoInfo::from_caps` gives a positive stride of at least `width * C`.
            let stride = frame.plane_stride()[0] as usize;
            let row_bytes = width * C;
            let plane = frame
                .plane_data_mut(0)
                .map_err(|_| StreamCaptureError::GetBufferError)?;
            if stride == row_bytes {
                plane[..img.as_slice().len()].copy_from_slice(img.as_slice());
            } else {
                for (dst, src) in plane
                    .chunks_mut(stride)
                    .zip(img.as_slice().chunks_exact(row_bytes))
                {
                    // The padding is not part of the picture, but raw muxers store it.
                    let (pixels, padding) = dst.split_at_mut(row_bytes);
                    pixels.copy_from_slice(src);
                    padding.fill(0);
                }
            }
        }

        self.counter += 1;

        // A failed pipeline does not make `push_buffer` fail: frames would keep queueing in
        // `appsrc` until `close`. Check the bus so the error is returned at the next frame.
        if self.error.is_none() {
            self.error = self.read_bus();
        }
        if let Some(err) = &self.error {
            return Err(err.clone().into());
        }

        self.appsrc.push_buffer(buffer)?;
        Ok(())
    }
}

/// The bus error with GStreamer's debug details (which name the failing element) added to the
/// message on one line, e.g. `Internal data stream error. (gstbasesrc.c(3187): gst_base_src_loop
/// (): /GstPipeline:pipeline0/GstAppSrc:src: streaming stopped, reason not-negotiated (-4))`. The
/// GStreamer error domain and code are kept.
pub(crate) fn detailed_error(
    msg: &gstreamer::Message,
    err: &gstreamer::message::Error,
) -> gstreamer::glib::Error {
    let base = err.error();
    let details = match err.debug() {
        Some(debug) => debug.replace('\n', " "),
        None => msg
            .src()
            .map(|s| s.path_string().to_string())
            .unwrap_or_default(),
    };
    let text = format!("{} ({details})", base.message());
    if let Some(code) = base.kind::<gstreamer::CoreError>() {
        gstreamer::glib::Error::new(code, &text)
    } else if let Some(code) = base.kind::<gstreamer::LibraryError>() {
        gstreamer::glib::Error::new(code, &text)
    } else if let Some(code) = base.kind::<gstreamer::ResourceError>() {
        gstreamer::glib::Error::new(code, &text)
    } else if let Some(code) = base.kind::<gstreamer::StreamError>() {
        gstreamer::glib::Error::new(code, &text)
    } else {
        gstreamer::glib::Error::new(gstreamer::CoreError::Failed, &text)
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        if self.started
            && let Err(e) = self.close()
        {
            log::warn!("Failed to close video writer safely on drop: {:?}", e);
        }
    }
}

/// Keeps `decodebin` from picking decoders whose output `videoconvert` cannot read.
fn skip_device_memory_decoders(decodebin: &gstreamer::Element) {
    use gstreamer::glib::{subclass::SignalId, EnumClass, Type};

    // GstAutoplugSelectResult is not part of the bindings, so look its values up by name.
    let Some(signal) = SignalId::lookup("autoplug-select", decodebin.type_()) else {
        return;
    };
    let result_type: Type = signal.query().return_type().into();
    decodebin.connect("autoplug-select", false, move |args| {
        let usable = args
            .get(3)
            .and_then(|arg| arg.get::<gstreamer::ElementFactory>().ok())
            .is_none_or(|factory| {
                let templates = factory.static_pad_templates();
                let mut outputs = templates
                    .iter()
                    .filter(|template| template.direction() == gstreamer::PadDirection::Src)
                    .peekable();
                outputs.peek().is_none() || outputs.any(|t| is_convertible(&t.caps()))
            });
        EnumClass::with_type(result_type)?.to_value_by_nick(if usable { "try" } else { "skip" })
    });
}

/// Whether `videoconvert` can read what a decoder with these source caps outputs in `decodebin`.
///
/// `decodebin` links the decoder before `videoconvert`, so a decoder that offers both kinds of
/// memory chooses without knowing what `videoconvert` needs. `nvjpegdec` then chooses NVMM, so
/// NVMM is refused even next to system memory. Other mixed decoders are kept, but were not
/// tested here.
fn is_convertible(caps: &gstreamer::CapsRef) -> bool {
    let mut system_memory = caps.is_any();
    for (_, features) in caps.iter_with_features() {
        if features.is_any() || features.contains(gstreamer::CAPS_FEATURE_MEMORY_SYSTEM_MEMORY) {
            system_memory = true;
        } else if features.contains("memory:NVMM") {
            return false;
        }
    }
    system_memory
}

/// File reader with bounded, lossless delivery. By default decoding proceeds
/// as fast as the caller can consume frames. Configure pacing before starting.
pub struct VideoReader(StreamCapture);

impl VideoReader {
    /// Opens a file for decoding in the requested pixel format.
    ///
    /// Decoders that only output device memory, and all decoders with NVMM output on NVIDIA
    /// Jetson (`nvv4l2decoder`, `nvjpegdec`), are not used, because their frames could not be
    /// converted. The next decoder in rank, normally a software one, is used instead.
    ///
    /// # Arguments
    ///
    /// * `path` - File to open when playback starts.
    /// * `format` - Pixel format of the returned images.
    ///
    /// # Returns
    ///
    /// A stopped reader with room for five pending frames.
    ///
    /// # Errors
    ///
    /// Returns a reader error if `path` is not valid UTF-8 or the pipeline cannot be configured.
    pub fn new(path: impl AsRef<Path>, format: ImageFormat) -> Result<Self, VideoReaderError> {
        let pixels = match format {
            ImageFormat::Mono8 => "GRAY8",
            ImageFormat::Rgb8 => "RGB",
        };
        let description = format!(
            "filesrc name=filesrc ! decodebin name=decode ! videoconvert ! \
             video/x-raw,format={pixels} ! appsink name=sink drop=false sync=false"
        );
        let stream = StreamCapture::new(&description)?;
        set_location_property(&stream.pipeline, "filesrc", path.as_ref())?;
        let decodebin = stream
            .pipeline
            .by_name("decode")
            .ok_or(StreamCaptureError::GetElementByNameError)?;
        skip_device_memory_decoders(&decodebin);
        Ok(Self(stream))
    }

    /// The error for a stream that ended before the sink received a video format.
    fn empty_stream_error(&self) -> Option<gstreamer::glib::Error> {
        // The sink keeps its caps across seeks and drops them on close.
        let open = matches!(
            self.get_state(),
            StreamerState::Paused | StreamerState::Playing
        );
        (open && self.is_eos() && self.0.get_fps().is_none()).then(|| {
            gstreamer::glib::Error::new(
                gstreamer::StreamError::Decode,
                "the file ended before any video was decoded",
            )
        })
    }

    /// Replaces [`Grab::Eos`] with [`Self::empty_stream_error`], if there is one.
    fn reject_empty<const C: usize>(&self, grab: Grab<C>) -> Result<Grab<C>, VideoReaderError> {
        match grab {
            Grab::Eos => match self.empty_stream_error() {
                Some(error) => Err(StreamCaptureError::StreamError(error).into()),
                None => Ok(Grab::Eos),
            },
            grab => Ok(grab),
        }
    }

    /// Configures clock pacing before starting or after closing the reader.
    ///
    /// # Arguments
    ///
    /// * `realtime` - Wait for presentation time when true. The default is false.
    ///
    /// # Returns
    ///
    /// `Ok(())` after applying the setting to the stopped pipeline.
    ///
    /// # Errors
    ///
    /// Returns [StreamCaptureError::InvalidConfig] while running, paused or transitioning,
    /// [StreamCaptureError::ShutdownPending] during deferred shutdown, or
    /// [StreamCaptureError::MutexPoisonError] on lock failure, wrapped in
    /// [VideoReaderError::StreamCaptureError]. Switching clocks mid-stream could
    /// stall playback until the clock catches up with already decoded frames.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use kornia_io::gstreamer::video::{VideoReader, ImageFormat};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut reader = VideoReader::new("clip.mov", ImageFormat::Rgb8)?;
    /// reader.set_realtime(true)?;
    /// reader.start()?;
    /// # Ok(()) }
    /// ```
    pub fn set_realtime(&mut self, realtime: bool) -> Result<(), VideoReaderError> {
        self.0.configure_sink(|sink| sink.set_sync(realtime))?;
        Ok(())
    }

    /// Sets the number of queued frames before decoding waits for the consumer.
    ///
    /// # Arguments
    ///
    /// * `max_buffers` - Positive capacity, in frames. Defaults to five.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the stopped reader accepts the new capacity.
    ///
    /// # Errors
    ///
    /// Returns [VideoReaderError::StreamCaptureError] wrapping
    /// [StreamCaptureError::InvalidConfig] for zero capacity or an active pipeline,
    /// [StreamCaptureError::ShutdownPending] during a deferred stop, or
    /// [StreamCaptureError::MutexPoisonError] on lock failure.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use kornia_io::gstreamer::video::{VideoReader, ImageFormat};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut reader = VideoReader::new("clip.mov", ImageFormat::Mono8)?;
    /// reader.set_max_buffers(3)?;
    /// # Ok(()) }
    /// ```
    pub fn set_max_buffers(&mut self, max_buffers: u32) -> Result<(), VideoReaderError> {
        if max_buffers == 0 {
            return Err(StreamCaptureError::InvalidConfig(
                "a file queue needs at least one frame".into(),
            )
            .into());
        }
        self.0
            .configure_sink(|sink| sink.set_max_buffers(max_buffers))?;
        Ok(())
    }

    /// Starts decoding or resumes a paused reader.
    ///
    /// # Errors
    ///
    /// Returns [StreamCaptureError::ShutdownPending] if a previous close is still
    /// finishing, or a lock or state transition error, wrapped in [VideoReaderError].
    pub fn start(&mut self) -> Result<(), VideoReaderError> {
        Ok(self.0.start()?)
    }

    /// Pauses delivery. Pausing a stopped reader starts a new run in the paused state.
    ///
    /// # Errors
    ///
    /// Returns [StreamCaptureError::ShutdownPending] during deferred shutdown,
    /// or a lock or state transition error, wrapped in [VideoReaderError].
    pub fn pause(&mut self) -> Result<(), VideoReaderError> {
        Ok(self.0.pause()?)
    }

    /// Stops the reader. A later start begins a fresh run.
    ///
    /// # Errors
    ///
    /// Returns [StreamCaptureError::CloseTimeout] when shutdown exceeds
    /// the deadline or [StreamCaptureError::ShutdownPending] during an earlier
    /// deferred stop. All [StreamCapture::close] errors are wrapped in [VideoReaderError].
    pub fn close(&self) -> Result<(), VideoReaderError> {
        Ok(self.0.close()?)
    }

    /// Returns the current negotiated rate, zero for variable or unknown FPS,
    /// or `None` before negotiation and after shutdown.
    pub fn get_fps(&self) -> Option<f64> {
        self.0.get_fps()
    }

    /// Grabs the oldest decoded frame as an RGB image.
    ///
    /// The reader must have been created with [`ImageFormat::Rgb8`]. As with
    /// [`StreamCapture::grab_rgb8`], the image is a read-only view of the GStreamer buffer when
    /// its rows are tightly packed and an owned copy when GStreamer padded them; call `.clone()`
    /// to get a writable image in either case.
    ///
    /// # Returns
    ///
    /// An Option containing the oldest decoded Image, or None if no frame is buffered yet.
    ///
    /// # Errors
    ///
    /// Returns [`VideoReaderError::StreamCaptureError`] wrapping
    /// [`StreamCaptureError::InvalidImageFormat`] if the reader was created with another format,
    /// or any other error of [`StreamCapture::grab_rgb8`].
    ///
    /// `None` cannot distinguish "no frame yet" from end-of-stream or a pipeline error; use
    /// [`Self::try_grab_rgb8`] or [`Self::is_eos`]/[`Self::stream_error`] to tell them apart.
    #[inline]
    pub fn grab_rgb8(&mut self) -> Result<Option<Image<u8, 3>>, VideoReaderError> {
        self.0
            .grab_rgb8()
            .map_err(VideoReaderError::StreamCaptureError)
    }

    /// Grabs the oldest decoded frame as a grayscale image.
    ///
    /// The reader must have been created with [`ImageFormat::Mono8`]. As with
    /// [`StreamCapture::grab_gray8`], tightly packed rows are borrowed read-only and padded
    /// rows are copied. Call `.clone()` for a writable image.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable video reader.
    ///
    /// # Returns
    ///
    /// The oldest decoded image, or `None` if no frame is buffered yet.
    ///
    /// # Errors
    ///
    /// Returns [`VideoReaderError::StreamCaptureError`] wrapping
    /// [`StreamCaptureError::InvalidImageFormat`] if the pipeline produces a different format,
    /// or any other error of [`StreamCapture::grab_gray8`].
    ///
    /// `None` cannot distinguish "no frame yet" from end-of-stream or a pipeline error; use
    /// [`Self::try_grab_gray8`] or [`Self::is_eos`]/[`Self::stream_error`] to tell them apart.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use kornia_io::gstreamer::video::{ImageFormat, VideoReader};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut reader = VideoReader::new("input.mp4", ImageFormat::Mono8)?;
    /// reader.start()?;
    /// if let Some(frame) = reader.grab_gray8()? {
    ///     println!("{}x{}", frame.width(), frame.height());
    /// }
    /// reader.close()?;
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn grab_gray8(&mut self) -> Result<Option<Image<u8, 1>>, VideoReaderError> {
        self.0
            .grab_gray8()
            .map_err(VideoReaderError::StreamCaptureError)
    }

    /// Tries to grab the oldest decoded RGB frame, distinguishing a frame from "no frame yet",
    /// end-of-stream and a pipeline error.
    ///
    /// This is the loop-safe counterpart of [`Self::grab_rgb8`]: `Grab::Frame` continues,
    /// `Grab::Eos` stops, `Grab::Pending` backs off, and a failed pipeline is returned as
    /// `Err(VideoReaderError::StreamCaptureError(StreamCaptureError::StreamError(_)))`.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable video reader.
    ///
    /// # Returns
    ///
    /// [`Grab::Frame`] with the oldest decoded frame, [`Grab::Pending`] when none is buffered
    /// yet, or [`Grab::Eos`] once the video has ended and no frame is left.
    ///
    /// # Errors
    ///
    /// Returns [`VideoReaderError::StreamCaptureError`] wrapping
    /// [`StreamCaptureError::StreamError`] if the pipeline posted an error (e.g. the file cannot
    /// be decoded) or the file ended before any video format was known, or any other error of
    /// [`StreamCapture::try_grab_rgb8`]. A file that declares a raw video format but holds no
    /// frames ends with [`Grab::Eos`].
    #[inline]
    pub fn try_grab_rgb8(&mut self) -> Result<Grab<3>, VideoReaderError> {
        let grab = self.0.try_grab_rgb8()?;
        self.reject_empty(grab)
    }

    /// Tries to grab the oldest decoded grayscale frame, distinguishing a frame from "no frame
    /// yet", end-of-stream and a pipeline error.
    ///
    /// This is the loop-safe counterpart of [`Self::grab_gray8`]; see [`Self::try_grab_rgb8`]
    /// for the loop contract.
    ///
    /// # Arguments
    ///
    /// * `self` - The mutable video reader.
    ///
    /// # Returns
    ///
    /// [`Grab::Frame`] with the oldest decoded frame, [`Grab::Pending`] when none is buffered
    /// yet, or [`Grab::Eos`] once the video has ended and no frame is left.
    ///
    /// # Errors
    ///
    /// Returns [`VideoReaderError::StreamCaptureError`] wrapping
    /// [`StreamCaptureError::StreamError`] if the pipeline posted an error (e.g. the file cannot
    /// be decoded) or the file ended before any video format was known, or any other error of
    /// [`StreamCapture::try_grab_gray8`]. A file that declares a raw video format but holds no
    /// frames ends with [`Grab::Eos`].
    #[inline]
    pub fn try_grab_gray8(&mut self) -> Result<Grab<1>, VideoReaderError> {
        let grab = self.0.try_grab_gray8()?;
        self.reject_empty(grab)
    }

    /// Reports whether the pipeline posted end-of-stream.
    ///
    /// The decoder waits when the queue fills. Polling this flag alone on
    /// a longer file can wait forever. Keep calling [Self::try_grab_rgb8] or
    /// [Self::try_grab_gray8] until [Grab::Eos], even if this flag becomes true
    /// with frames still queued.
    pub fn is_eos(&self) -> bool {
        self.0.is_eos()
    }

    /// Returns the first error the video pipeline reported, if any.
    ///
    /// A file that cannot be decoded (audio-only, truncated, missing decoder, not a media file)
    /// sets this instead of leaving the caller with `None` frames forever. So does a file that
    /// ended before any video format was known, until the reader is closed. A file that declares
    /// a raw video format but holds no frames is not an error.
    ///
    /// # Arguments
    ///
    /// * `self` - The video reader.
    ///
    /// # Returns
    ///
    /// The GStreamer error, or `None` if the pipeline has not failed.
    #[inline]
    pub fn stream_error(&self) -> Option<gstreamer::glib::Error> {
        self.0.stream_error().or_else(|| self.empty_stream_error())
    }

    /// Gets the current state of the video pipeline
    #[inline]
    pub fn get_state(&self) -> StreamerState {
        self.0.get_state()
    }

    /// Gets the pipeline position, which may lead the next queued image.
    /// Use the presentation time in [Grab::Frame] for that image.
    ///
    /// # Returns
    ///
    /// * `Some(Duration)` - The current position as a Duration from the start of the video in nanoseconds
    /// * `None` - If the position could not be determined
    pub fn get_pos(&self) -> Option<Duration> {
        let clock_time = self
            .0
            .pipeline
            .query_position::<gstreamer::format::ClockTime>()?;

        let duration = Duration::from_nanos(clock_time.nseconds());
        Some(duration)
    }

    /// Gets the total duration of the video.
    ///
    /// # Returns
    ///
    /// * `Some(Duration)` - The total duration of the video
    /// * `None` - If the video duration could not be determined
    pub fn get_duration(&self) -> Option<Duration> {
        let clock_time = self
            .0
            .pipeline
            .query_duration::<gstreamer::format::ClockTime>()?;

        let duration = Duration::from_nanos(clock_time.nseconds());
        Some(duration)
    }

    /// Seeks at the most recently accepted playback rate.
    ///
    /// # Arguments
    ///
    /// * `seek_flags` - Include `FLUSH` to unblock the decoder and discard the
    ///   previous segment's samples.
    /// * `pos` - Target position in the file. In MPEG-TS files the seek can land before or
    ///   after it, whatever the flags.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the seek was accepted. EOS from older segments is ignored.
    ///
    /// # Errors
    ///
    /// A non-flushing request returns [StreamCaptureError::InvalidConfig]
    /// without draining the queue. Deferred shutdown, lock failure, an invalid
    /// timestamp or a rejected seek also returns a [VideoReaderError].
    /// # Example
    ///
    /// ```no_run
    /// use kornia_io::gstreamer::video::{ImageFormat, VideoReader};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut reader = VideoReader::new("clip.mp4", ImageFormat::Rgb8)?;
    /// reader.start()?;
    /// reader.seek(
    ///     gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
    ///     std::time::Duration::ZERO,
    /// )?;
    /// reader.close()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn seek(
        &self,
        seek_flags: gstreamer::SeekFlags,
        pos: Duration,
    ) -> Result<(), VideoReaderError> {
        let time = gstreamer::ClockTime::try_from(pos).map_err(|_| VideoReaderError::SeekError)?;
        self.0.seek(None, seek_flags, time)
    }

    /// Sets the playback speed of the video.
    ///
    /// This performs a flushing seek and discards buffered pre-seek frames.
    /// The rate affects delivery timing only after calling
    /// [`set_realtime(true)`](Self::set_realtime). The default is unpaced.
    ///
    /// # Arguments
    ///
    /// * `speed` - The playback speed factor. 1.0 is normal speed, 0.5 is half speed, 2.0 is
    ///   double speed, etc.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the flushing seek with the new playback rate was accepted.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive speed, an unavailable current position,
    /// a rejected seek, or a poisoned status lock.
    pub fn set_playback_speed(&self, speed: f64) -> Result<(), VideoReaderError> {
        if speed <= 0.0 {
            return Err(VideoReaderError::InvalidPlaybackSpeed); // Speed must be positive
        }

        let pipeline = &self.0.pipeline;

        // Get current position to maintain the playback position
        let position = pipeline
            .query_position::<gstreamer::format::ClockTime>()
            .ok_or(VideoReaderError::CurrentPosError)?;

        self.0.seek(
            Some(speed),
            SeekFlags::FLUSH | SeekFlags::ACCURATE,
            position,
        )
    }

    /// Discards pending frames and seeks to the beginning at normal speed.
    /// The reader stays paused or playing as before the reset.
    ///
    /// # Errors
    ///
    /// Returns a [VideoReaderError] if the pipeline rejects the reset, shutdown
    /// is still pending, or the lifecycle or status lock is poisoned.
    pub fn reset(&self) -> Result<(), VideoReaderError> {
        self.0.seek(
            Some(1.0),
            SeekFlags::FLUSH | SeekFlags::ACCURATE,
            gstreamer::ClockTime::ZERO,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        is_convertible, set_location_property, Grab, ImageFormat, StreamCapture,
        StreamCaptureError, VideoCodec, VideoReader, VideoReaderError, VideoWriter,
    };
    use gstreamer::prelude::*;
    use kornia_image::{Image, ImageSize};
    use std::time::Duration;

    /// Raw RGB into QuickTime. Unlike Matroska, `qtmux` writes its index only at end-of-stream,
    /// so a file closed before end-of-stream reaches the muxer cannot be read back, and the
    /// frames round-trip without any colour conversion. Needs only gst-plugins-good.
    const RAW_MOV: &str =
        "appsrc name=src ! video/x-raw,format=RGB ! qtmux ! filesink name=filesink";

    const SIZE: ImageSize = ImageSize {
        width: 64,
        height: 48,
    };

    /// A frame whose every byte is `value`.
    fn frame(value: u8) -> Result<Image<u8, 3>, Box<dyn std::error::Error>> {
        Ok(Image::new(SIZE, vec![value; SIZE.width * SIZE.height * 3])?)
    }

    /// Writes one frame per value and closes the writer, failing if `close` does not return
    /// within 10 s.
    fn write_and_close(
        mut writer: VideoWriter,
        values: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        for &v in values {
            writer.write(&frame(v)?)?;
        }
        let closed = finishes_within(Duration::from_secs(10), move || {
            writer.close().map_err(|e| e.to_string())
        });
        assert_eq!(closed, Some(Ok(())), "close did not return Ok within 10 s");
        Ok(())
    }

    /// Regression: paths were quoted into the pipeline string, which rejected `\`
    /// (breaking Windows paths). The path must now reach `filesrc` verbatim.
    #[test]
    fn video_reader_accepts_any_path() -> Result<(), Box<dyn std::error::Error>> {
        use gstreamer::prelude::*;
        let path = std::path::Path::new(r"C:\my videos\clip ! fakesink name=x.mp4");
        let reader = VideoReader::new(path, ImageFormat::Rgb8)?;
        let src = reader
            .0
            .pipeline
            .by_name("filesrc")
            .ok_or("missing filesrc")?;
        assert_eq!(
            src.property::<Option<String>>("location").as_deref(),
            path.to_str()
        );
        Ok(())
    }

    /// Runs `f` on its own thread and returns its result, or `None` if it has not finished
    /// after `timeout` (the thread is then left running). A panic in `f` is re-raised here, so
    /// it is not mistaken for a hang.
    fn finishes_within<T: Send + 'static>(
        timeout: Duration,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> Option<T> {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        match rx.recv_timeout(timeout) {
            Ok(value) => Some(value),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => match handle.join() {
                Err(panic) => std::panic::resume_unwind(panic),
                Ok(()) => None,
            },
        }
    }

    /// `close` must return after end-of-stream has reached the file sink, so every written
    /// frame ends up in the file. It used to set the pipeline to `Null` first, so the bus thread
    /// it then joined never saw end-of-stream and `close` could hang forever.
    #[test]
    fn video_writer_close_returns_and_keeps_every_frame() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("test.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        // Errors posted while the pipeline goes to null (e.g. the file sink failing to close the
        // file) are only readable if the bus is not flushed in that transition.
        assert!(!writer.pipeline.is_auto_flush_bus());
        // `u64::MAX` nanoseconds is GStreamer's "no time" value; it must be clamped, not panic.
        writer.close_timeout = Duration::from_nanos(u64::MAX);
        // A second start must not change anything (it used to spawn a second bus thread that
        // could take the end-of-stream message and leave close waiting forever).
        writer.start()?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80, 120, 160])?;
        assert_eq!(frame_values(&file_path)?, [0, 40, 80, 120, 160]);
        Ok(())
    }

    #[test]
    fn video_reader_grabs_mono8_frames() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("gray-read.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[80])?;

        let mut reader = VideoReader::new(&file_path, ImageFormat::Mono8)?;
        assert!(matches!(reader.try_grab_gray8()?, Grab::Pending));
        reader.start()?;
        let mut image = None;
        let mut saw_eos = false;
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            match reader.try_grab_gray8()? {
                Grab::Frame { image: frame, .. } if image.is_none() => image = Some(frame),
                Grab::Frame { .. } => {}
                Grab::Eos => {
                    saw_eos = true;
                    break;
                }
                Grab::Pending => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        assert!(saw_eos, "end-of-stream was not reported");
        reader.close()?;
        let image = image.ok_or("no grayscale frame received")?;
        assert_eq!(image.size(), SIZE);
        assert_eq!(image.as_slice(), vec![80; SIZE.width * SIZE.height]);
        Ok(())
    }

    /// Reads `reader` to end-of-stream and returns the value of the first byte of every frame, so
    /// missing, duplicated or blank frames all show up; a reader error is returned as an error.
    /// Fails if end-of-stream is not reported within 10 s, which also keeps a regression from
    /// hanging the test run.
    fn read_frame_values(reader: &mut VideoReader) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        read_frames(reader, |pixels| pixels[0])
    }

    /// Like [`read_frame_values`], but keeps `f` of every frame's RGB bytes.
    fn read_frames<T>(
        reader: &mut VideoReader,
        f: impl Fn(&[u8]) -> T,
    ) -> Result<Vec<T>, Box<dyn std::error::Error>> {
        let mut values = Vec::new();
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            match reader.try_grab_rgb8()? {
                Grab::Frame { image, .. } => values.push(f(image.as_slice())),
                Grab::Eos => {
                    assert!(
                        reader.stream_error().is_none(),
                        "a healthy file reported a stream error"
                    );
                    return Ok(values);
                }
                Grab::Pending => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        panic!("end-of-stream was not reported within 10 s");
    }

    /// Opens `path`, reads it to end-of-stream and closes it.
    fn frame_values(path: &std::path::Path) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut reader = VideoReader::new(path, ImageFormat::Rgb8)?;
        reader.start()?;
        let values = read_frame_values(&mut reader)?;
        reader.close()?;
        Ok(values)
    }

    /// A file that reaches its end must be detected through the explicit end-of-stream signal,
    /// not by the position reaching the duration or by a timeout (both of which never fired and
    /// made consumers hang or truncate).
    #[test]
    fn video_reader_reports_eos_after_the_last_frame() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("eos.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80, 120, 160])?;
        assert_eq!(frame_values(&file_path)?, [0, 40, 80, 120, 160]);
        Ok(())
    }

    #[test]
    fn refuses_caps_that_videoconvert_cannot_read() -> Result<(), Box<dyn std::error::Error>> {
        gstreamer::init()?;
        for (caps, expected) in [
            ("ANY", true),
            ("video/x-raw", true),
            ("video/x-raw(ANY)", true),
            ("video/x-raw(memory:CUDAMemory); video/x-raw", true),
            ("video/x-raw(memory:CUDAMemory)", false),
            ("video/x-raw(memory:NVMM)", false),
            ("video/x-raw(memory:NVMM); video/x-raw", false),
            ("video/x-raw; video/x-raw(memory:NVMM)", false),
        ] {
            let parsed: gstreamer::Caps = caps.parse()?;
            assert_eq!(is_convertible(&parsed), expected, "{caps}");
        }
        Ok(())
    }

    /// Asks the `decodebin` of a new reader about each decoder, so it needs no Jetson.
    #[test]
    fn video_reader_skips_a_device_memory_decoder() -> Result<(), Box<dyn std::error::Error>> {
        device_decoder::register()?;
        let reader = VideoReader::new("unused", ImageFormat::Rgb8)?;
        let decodebin = reader.0.pipeline.by_name("decode").ok_or("no decodebin")?;
        for (name, expected) in [
            ("korniatestdevicedecoder", "skip"),
            ("videoconvert", "try"),
            ("fakesink", "try"),
        ] {
            let factory = gstreamer::ElementFactory::find(name).ok_or("no factory")?;
            let answer = decodebin
                .emit_by_name_with_values(
                    "autoplug-select",
                    &[
                        gstreamer::Pad::new(gstreamer::PadDirection::Src).to_value(),
                        gstreamer::Caps::new_empty_simple("video/x-h264").to_value(),
                        factory.to_value(),
                    ],
                )
                .ok_or("no answer")?;
            let (_, answer) =
                gstreamer::glib::EnumValue::from_value(&answer).ok_or("not an enum")?;
            assert_eq!(answer.nick(), expected, "{name}");
        }
        Ok(())
    }

    /// On Jetson, `nvv4l2decoder` and `nvjpegdec` rank first and output NVMM memory. The reader
    /// used to end without a frame.
    #[test]
    fn video_reader_decodes_compressed_files() -> Result<(), Box<dyn std::error::Error>> {
        gstreamer::init()?;
        let tmp_dir = tempfile::tempdir()?;
        for (encoder, muxer, decoder) in [
            ("vp8enc", "webmmux", "vp8dec"),
            ("jpegenc", "avimux", "jpegdec"),
        ] {
            if [encoder, muxer, decoder]
                .iter()
                .any(|name| gstreamer::ElementFactory::find(name).is_none())
            {
                eprintln!("skipped: {encoder}, {muxer} or {decoder} is missing");
                continue;
            }
            let path = tmp_dir.path().join(encoder);
            let writer = gstreamer::parse::launch(&format!(
                "videotestsrc num-buffers=10 pattern=white ! \
                 video/x-raw,format=I420,width=320,height=240 ! \
                 {encoder} ! {muxer} ! filesink name=out"
            ))?
            .downcast::<gstreamer::Pipeline>()
            .map_err(|_| "not a pipeline")?;
            set_location_property(&writer, "out", &path)?;
            writer.set_state(gstreamer::State::Playing)?;
            let done = writer.bus().ok_or("no bus")?.timed_pop_filtered(
                gstreamer::ClockTime::from_seconds(10),
                &[gstreamer::MessageType::Eos, gstreamer::MessageType::Error],
            );
            writer.set_state(gstreamer::State::Null)?;
            assert_eq!(
                done.map(|msg| msg.type_()),
                Some(gstreamer::MessageType::Eos),
                "{encoder}"
            );
            let values = frame_values(&path).map_err(|err| format!("{encoder}: {err}"))?;
            assert_eq!(values.len(), 10, "{encoder}");
            // `videotestsrc` writes white as 235, and `jpegenc` keeps that value as full range.
            assert!(values.iter().all(|&v| v > 230), "{encoder}: {values:?}");
        }
        Ok(())
    }

    #[test]
    fn video_reader_reports_an_error_for_a_stream_without_frames(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut reader = VideoReader(StreamCapture::new(
            "fakesrc num-buffers=0 ! appsink name=sink",
        )?);
        reader.start()?;
        let error = read_frame_values(&mut reader).expect_err("an empty stream must fail");
        assert!(error.to_string().contains("before any video was decoded"));
        // A caller of `grab_rgb8` sees no error there, so it must be visible here.
        assert!(reader.grab_rgb8()?.is_none());
        assert!(reader.is_eos());
        assert!(reader.stream_error().is_some());
        reader.close()?;
        Ok(())
    }

    /// A file that can never decode must report a stream error instead of returning `Ok(None)`
    /// forever. Every consumer used to hang on this.
    #[test]
    fn video_reader_reports_an_error_for_a_non_media_file() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp_dir = tempfile::tempdir()?;
        let path = tmp_dir.path().join("not-a-video.bin");
        std::fs::write(&path, b"this is not a media file")?;
        let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
        reader.start()?;
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            match reader.try_grab_rgb8() {
                Err(
                    err @ VideoReaderError::StreamCaptureError(StreamCaptureError::StreamError(_)),
                ) => {
                    // The GStreamer cause survives the wrap: VideoReaderError ->
                    // StreamCaptureError -> glib::Error.
                    assert!(
                        std::error::Error::source(&err).is_some(),
                        "the stream error lost its cause"
                    );
                    assert!(
                        !err.to_string().is_empty(),
                        "the stream error has no message"
                    );
                    // `stream_error` reports the same failure without grabbing a frame.
                    assert!(
                        reader.stream_error().is_some(),
                        "stream_error() did not report the failure"
                    );
                    reader.close()?;
                    return Ok(());
                }
                Err(err) => return Err(err.into()),
                Ok(Grab::Pending) => std::thread::sleep(Duration::from_millis(5)),
                Ok(_) => panic!("a non-media file must not deliver frames or end-of-stream"),
            }
        }
        panic!("no stream error within 10 s");
    }

    /// Regression for #1337: inject EOS synchronously while the seek is in flight.
    /// A paused source keeps frame delivery out of the test, so no timing window is needed.
    #[test]
    fn video_reader_seek_filters_in_flight_eos() -> Result<(), Box<dyn std::error::Error>> {
        for matching in [false, true] {
            for reset in [false, true] {
                let mut reader = VideoReader(super::StreamCapture::new(
                    "videotestsrc ! video/x-raw,format=RGB,width=4,height=4 ! appsink name=sink",
                )?);
                let pipeline = &reader.0.pipeline;
                pipeline.set_state(gstreamer::State::Paused)?;
                pipeline.state(gstreamer::ClockTime::from_seconds(5)).0?;
                let sink = pipeline.by_name("sink").ok_or("missing sink")?;
                let pad = sink.static_pad("sink").ok_or("missing pad")?;
                let bus = pipeline.bus().ok_or("missing bus")?;
                let old = gstreamer::Seqnum::next();
                let injected = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let observed = injected.clone();
                let probe = pad
                    .add_probe(gstreamer::PadProbeType::EVENT_UPSTREAM, move |_, info| {
                        if let Some(gstreamer::PadProbeData::Event(event)) = &info.data
                            && matches!(event.view(), gstreamer::EventView::Seek(_))
                        {
                            let seqnum = if matching { event.seqnum() } else { old };
                            bus.post(gstreamer::message::Eos::builder().seqnum(seqnum).build())
                                .unwrap();
                            // Also deliver a stale EOS after a matching one.
                            bus.post(gstreamer::message::Eos::builder().seqnum(old).build())
                                .unwrap();
                            observed.store(true, std::sync::atomic::Ordering::SeqCst);
                            return gstreamer::PadProbeReturn::Handled;
                        }
                        gstreamer::PadProbeReturn::Ok
                    })
                    .ok_or("probe not installed")?;
                if reset {
                    reader.reset()?;
                } else {
                    reader.seek(gstreamer::SeekFlags::FLUSH, Duration::ZERO)?;
                }
                let eos = reader.is_eos();
                let rgb_eos = matches!(reader.try_grab_rgb8()?, Grab::Eos);
                let gray_eos = matches!(reader.try_grab_gray8()?, Grab::Eos);
                pad.remove_probe(probe);
                reader.0.pipeline.set_state(gstreamer::State::Playing)?;
                reader.close()?;
                assert!(injected.load(std::sync::atomic::Ordering::SeqCst));
                assert_eq!(eos, matching);
                assert_eq!(rgb_eos, matching);
                assert_eq!(gray_eos, matching);
            }
        }
        Ok(())
    }

    /// A flushing seek to the end must report end-of-stream again. Clearing EOS *after* the seek
    /// erases the EOS the seek itself posts.
    #[test]
    fn video_reader_reports_eos_after_seeking_to_the_end() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("seek-eos.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80])?;

        let mut reader = VideoReader::new(&file_path, ImageFormat::Rgb8)?;
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, [0, 40, 80]);
        let duration = reader.get_duration().ok_or("no duration")?;
        reader.seek(
            gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
            duration,
        )?;
        // Returns on the new EOS instead of panicking on the deadline.
        read_frame_values(&mut reader)?;
        reader.close()?;
        Ok(())
    }

    /// `reset` must let the reader replay from the beginning and report EOS a second time.
    #[test]
    fn video_reader_reset_replays_and_reports_eos() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("reset-eos.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80])?;

        let mut reader = VideoReader::new(&file_path, ImageFormat::Rgb8)?;
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, [0, 40, 80]);
        reader.reset()?;
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, [0, 40, 80]);
        reader.close()?;
        Ok(())
    }

    /// A failed seek must keep the previous end-of-stream state instead of erasing it.
    #[test]
    fn video_reader_failed_seek_keeps_eos() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("failed-seek.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[80])?;

        let mut reader = VideoReader::new(&file_path, ImageFormat::Rgb8)?;
        assert!(matches!(
            reader.seek(gstreamer::SeekFlags::FLUSH, Duration::ZERO),
            Err(VideoReaderError::SeekError)
        ));
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, [80]);
        // A stopped pipeline cannot seek; the EOS seen while reading must survive the failure.
        reader.close()?;
        assert!(matches!(
            reader.seek(gstreamer::SeekFlags::FLUSH, Duration::ZERO),
            Err(VideoReaderError::SeekError)
        ));
        assert!(reader.is_eos(), "a failed seek erased the end-of-stream");
        Ok(())
    }

    /// A seeking without `FLUSH` does not undo EOS in GStreamer, so the stored EOS must survive
    /// and later grabs must not report `Pending` forever.
    #[test]
    fn video_reader_non_flushing_seek_keeps_eos() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("non-flushing-seek.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80])?;

        let mut reader = VideoReader::new(&file_path, ImageFormat::Rgb8)?;
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, [0, 40, 80]);
        assert!(reader.is_eos());

        // No FLUSH: GStreamer keeps its EOS state, so the reader must keep reporting it.
        assert!(matches!(
            reader.seek(gstreamer::SeekFlags::ACCURATE, Duration::ZERO),
            Err(VideoReaderError::StreamCaptureError(
                StreamCaptureError::InvalidConfig(_)
            ))
        ));
        assert!(reader.is_eos(), "a non-flushing seek cleared EOS");
        assert!(
            !matches!(reader.try_grab_rgb8()?, Grab::Pending),
            "a non-flushing seek left the reader pending"
        );
        reader.close()?;
        Ok(())
    }

    /// `write` and `close` before `start` must fail instead of reporting success for a file that
    /// is never written. The early `close` also used to send end-of-stream into the stopped
    /// `appsrc`, which then rejected every frame of the next run with `Pad is EOS`.
    #[test]
    fn video_writer_requires_start_and_survives_an_early_close(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("test.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        assert!(matches!(
            writer.write(&frame(0)?),
            Err(StreamCaptureError::PipelineNotRunning)
        ));
        assert!(matches!(
            writer.close(),
            Err(StreamCaptureError::PipelineNotRunning)
        ));
        writer.start()?;
        for v in [10, 20, 30] {
            writer.write(&frame(v)?)?;
        }
        writer.close()?;
        // A second close used to send end-of-stream into a stopped `appsrc` again and fail with
        // `Flushing`.
        assert!(matches!(
            writer.close(),
            Err(StreamCaptureError::PipelineNotRunning)
        ));
        assert_eq!(frame_values(&file_path)?, [10, 20, 30]);
        Ok(())
    }

    /// `close` must give up when end-of-stream never reaches the sink (here a `valve` drops it)
    /// instead of waiting forever. A sink blocked inside a `write` system call is a different
    /// case: stopping the pipeline then blocks too, and nothing can interrupt it.
    #[test]
    fn video_writer_close_gives_up_when_end_of_stream_never_arrives(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let mut writer = VideoWriter::from_pipeline_description(
            "appsrc name=src ! valve drop=true ! filesink name=filesink",
            &tmp_dir.path().join("test.raw"),
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.close_timeout = Duration::from_millis(300);
        writer.start()?;
        writer.write(&frame(0)?)?;
        let closed = finishes_within(Duration::from_secs(10), move || match writer.close() {
            Err(StreamCaptureError::GStreamerError(err)) => err.to_string(),
            other => format!("unexpected: {other:?}"),
        })
        .ok_or("close did not return within 10 s")?;
        assert!(
            closed.contains("end-of-stream did not reach the file sink"),
            "{closed}"
        );
        Ok(())
    }

    /// A test-only pass-through element that posts an error while it goes from READY to NULL,
    /// the moment `filesink` reports that it could not close its file (a full disk or a dropped
    /// network mount, which a test cannot create).
    mod fail_on_stop {
        use gstreamer::glib;
        use gstreamer::prelude::*;
        use gstreamer::subclass::prelude::*;

        mod imp {
            use super::*;

            #[derive(Default)]
            pub struct FailOnStop;

            #[glib::object_subclass]
            impl ObjectSubclass for FailOnStop {
                const NAME: &'static str = "KorniaTestFailOnStop";
                type Type = super::FailOnStop;
                type ParentType = gstreamer::Bin;
            }

            impl ObjectImpl for FailOnStop {
                fn constructed(&self) {
                    self.parent_constructed();
                    let bin = self.obj();
                    let identity = gstreamer::ElementFactory::make("identity")
                        .build()
                        .expect("identity is a core element");
                    bin.add(&identity).expect("add identity");
                    for name in ["sink", "src"] {
                        let target = identity.static_pad(name).expect("identity pad");
                        let ghost = gstreamer::GhostPad::builder_with_target(&target)
                            .expect("ghost pad")
                            .name(name)
                            .build();
                        bin.add_pad(&ghost).expect("add ghost pad");
                    }
                }
            }

            impl GstObjectImpl for FailOnStop {}

            impl ElementImpl for FailOnStop {
                fn metadata() -> Option<&'static gstreamer::subclass::ElementMetadata> {
                    static METADATA: std::sync::OnceLock<gstreamer::subclass::ElementMetadata> =
                        std::sync::OnceLock::new();
                    Some(METADATA.get_or_init(|| {
                        gstreamer::subclass::ElementMetadata::new(
                            "Fail on stop",
                            "Generic",
                            "Posts an error when going from READY to NULL (tests only)",
                            "kornia",
                        )
                    }))
                }

                fn change_state(
                    &self,
                    transition: gstreamer::StateChange,
                ) -> Result<gstreamer::StateChangeSuccess, gstreamer::StateChangeError>
                {
                    if transition == gstreamer::StateChange::ReadyToNull {
                        gstreamer::element_imp_error!(
                            self,
                            gstreamer::ResourceError::Close,
                            ("Error closing file"),
                            ["simulated by a test"]
                        );
                    }
                    self.parent_change_state(transition)
                }
            }

            impl BinImpl for FailOnStop {}
        }

        glib::wrapper! {
            pub struct FailOnStop(ObjectSubclass<imp::FailOnStop>)
                @extends gstreamer::Bin, gstreamer::Element, gstreamer::Object;
        }

        /// Registers the element as `korniatestfailonstop`.
        pub fn register() -> Result<(), Box<dyn std::error::Error>> {
            gstreamer::init()?;
            gstreamer::Element::register(
                None,
                "korniatestfailonstop",
                gstreamer::Rank::NONE,
                FailOnStop::static_type(),
            )?;
            Ok(())
        }
    }

    /// A test-only decoder whose source template offers only device memory. It never runs.
    mod device_decoder {
        use gstreamer::glib;
        use gstreamer::prelude::*;
        use gstreamer::subclass::prelude::*;

        mod imp {
            use super::*;

            #[derive(Default)]
            pub struct DeviceDecoder;

            #[glib::object_subclass]
            impl ObjectSubclass for DeviceDecoder {
                const NAME: &'static str = "KorniaTestDeviceDecoder";
                type Type = super::DeviceDecoder;
                type ParentType = gstreamer::Element;
            }

            impl ObjectImpl for DeviceDecoder {}
            impl GstObjectImpl for DeviceDecoder {}

            impl ElementImpl for DeviceDecoder {
                fn metadata() -> Option<&'static gstreamer::subclass::ElementMetadata> {
                    static METADATA: std::sync::OnceLock<gstreamer::subclass::ElementMetadata> =
                        std::sync::OnceLock::new();
                    Some(METADATA.get_or_init(|| {
                        gstreamer::subclass::ElementMetadata::new(
                            "Device memory decoder",
                            "Codec/Decoder/Video",
                            "Offers only device memory (tests only)",
                            "kornia",
                        )
                    }))
                }

                fn pad_templates() -> &'static [gstreamer::PadTemplate] {
                    static TEMPLATES: std::sync::OnceLock<Vec<gstreamer::PadTemplate>> =
                        std::sync::OnceLock::new();
                    TEMPLATES.get_or_init(|| {
                        [
                            ("sink", gstreamer::PadDirection::Sink, "video/x-h264"),
                            (
                                "src",
                                gstreamer::PadDirection::Src,
                                "video/x-raw(memory:KorniaTest)",
                            ),
                        ]
                        .map(|(name, direction, caps)| {
                            gstreamer::PadTemplate::new(
                                name,
                                direction,
                                gstreamer::PadPresence::Always,
                                &caps.parse::<gstreamer::Caps>().expect("valid caps"),
                            )
                            .expect("valid template")
                        })
                        .into()
                    })
                }
            }
        }

        glib::wrapper! {
            pub struct DeviceDecoder(ObjectSubclass<imp::DeviceDecoder>)
                @extends gstreamer::Element, gstreamer::Object;
        }

        /// Registers the element as `korniatestdevicedecoder`.
        pub fn register() -> Result<(), Box<dyn std::error::Error>> {
            gstreamer::init()?;
            gstreamer::Element::register(
                None,
                "korniatestdevicedecoder",
                gstreamer::Rank::NONE,
                DeviceDecoder::static_type(),
            )?;
            Ok(())
        }
    }

    /// An error posted while the pipeline goes to null (here a test element fails as `filesink`
    /// does when it cannot close the file) must be returned by `close`. The bus used to be
    /// flushed in that transition, so `close` returned `Ok` for an incomplete file.
    #[test]
    fn video_writer_close_returns_an_error_posted_while_stopping(
    ) -> Result<(), Box<dyn std::error::Error>> {
        fail_on_stop::register()?;
        let tmp_dir = tempfile::tempdir()?;
        let mut writer = VideoWriter::from_pipeline_description(
            "appsrc name=src ! video/x-raw,format=RGB ! qtmux ! korniatestfailonstop ! \
             filesink name=filesink",
            &tmp_dir.path().join("test.mov"),
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        writer.write(&frame(0)?)?;
        let closed = finishes_within(Duration::from_secs(10), move || match writer.close() {
            Err(StreamCaptureError::GStreamerError(err)) => Ok(err.to_string()),
            other => Err(format!("{other:?}")),
        });
        match closed {
            Some(Ok(msg)) => assert!(msg.contains("Error closing file"), "{msg}"),
            other => panic!("close must return the error posted while stopping, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn capture_close_returns_an_error_posted_while_stopping(
    ) -> Result<(), Box<dyn std::error::Error>> {
        fail_on_stop::register()?;
        let capture = super::StreamCapture::new(
            "videotestsrc is-live=true ! korniatestfailonstop ! appsink name=sink sync=false",
        )?;
        capture.start()?;
        match capture.close() {
            Err(StreamCaptureError::GStreamerError(error)) => {
                assert!(error.to_string().contains("Error closing file"), "{error}");
            }
            other => panic!("close must return the error posted while stopping: {other:?}"),
        }
        assert_eq!(capture.pipeline.current_state(), gstreamer::State::Null);
        Ok(())
    }

    /// `new` must reject sizes the MP4/H.264 pipeline can never encode, instead of failing
    /// later with a generic error and an empty file.
    #[test]
    fn video_writer_new_rejects_sizes_mp4_cannot_encode() -> Result<(), Box<dyn std::error::Error>>
    {
        let tmp_dir = tempfile::tempdir()?;
        let path = tmp_dir.path().join("test.mp4");
        for (width, height) in [(15, 16), (16, 8), (17, 16), (16, 17), (0, 0)] {
            let size = ImageSize { width, height };
            assert!(
                matches!(
                    VideoWriter::new(&path, VideoCodec::H264, ImageFormat::Rgb8, 30, size),
                    Err(StreamCaptureError::InvalidConfig(_))
                ),
                "{width}x{height} must be rejected"
            );
        }
        Ok(())
    }

    /// A failed `start` (here the output directory does not exist yet) must return the real
    /// cause, and must not leave its errors on the bus where they used to fail every frame of the
    /// next, healthy run.
    #[test]
    fn video_writer_failed_start_does_not_poison_the_next_run(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let dir = tmp_dir.path().join("not-created-yet");
        let file_path = dir.join("test.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        match writer.start() {
            Err(StreamCaptureError::GStreamerError(err)) => assert!(
                err.to_string().contains("Could not open file"),
                "start must return the file sink's error, got: {err}"
            ),
            other => panic!("start must fail with the pipeline error, got {other:?}"),
        }
        // The failed attempt must leave the pipeline stopped, ready to start again.
        assert_eq!(writer.pipeline.current_state(), gstreamer::State::Null);
        std::fs::create_dir(&dir)?;
        writer.start()?;
        write_and_close(writer, &[50, 60])?;
        assert_eq!(frame_values(&file_path)?, [50, 60]);
        Ok(())
    }

    /// An end-of-stream already on the bus when `write` checks it for errors must not be lost.
    /// `write` used to discard every non-error message, and `close` then waited forever for an
    /// end-of-stream that had already arrived.
    #[test]
    fn video_writer_close_returns_after_write_saw_end_of_stream(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let file_path = tmp_dir.path().join("test.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            RAW_MOV,
            &file_path,
            ImageFormat::Rgb8,
            30,
            SIZE,
        )?;
        writer.start()?;
        writer.write(&frame(70)?)?;
        // As if the stream had ended on its own: end-of-stream reaches the sink and the bus. Wait
        // for that message, then put it back for `write` to find.
        writer.appsrc.end_of_stream()?;
        let eos = writer
            .bus
            .timed_pop_filtered(
                gstreamer::ClockTime::from_seconds(5),
                &[gstreamer::MessageType::Eos],
            )
            .ok_or("end-of-stream did not reach the bus")?;
        writer.bus.post(eos)?;
        // `appsrc` is at end-of-stream, so this frame is rejected; what matters is that `write`
        // reads the bus here and must keep the end-of-stream it finds.
        assert!(matches!(
            writer.write(&frame(80)?),
            Err(StreamCaptureError::GstreamerFlowError(_))
        ));
        let closed = finishes_within(Duration::from_secs(10), move || {
            writer.close().map_err(|e| e.to_string())
        });
        assert_eq!(closed, Some(Ok(())), "close did not return Ok within 10 s");
        assert_eq!(frame_values(&file_path)?, [70]);
        Ok(())
    }

    /// A pipeline error raised while writing (here, RGB frames forced into GRAY8 caps, so the
    /// caps cannot be negotiated) must be returned by `write` and by `close`, instead of `Ok`
    /// with an empty file.
    #[test]
    fn video_writer_close_returns_the_pipeline_error() -> Result<(), Box<dyn std::error::Error>> {
        let size = ImageSize {
            width: 64,
            height: 48,
        };
        let tmp_dir = tempfile::tempdir()?;
        let mut writer = VideoWriter::from_pipeline_description(
            "appsrc name=src ! video/x-raw,format=GRAY8 ! videoconvert ! \
             matroskamux ! filesink name=filesink",
            &tmp_dir.path().join("test.mkv"),
            ImageFormat::Rgb8,
            30,
            size,
        )?;
        writer.start()?;
        let frame = Image::<u8, 3>::new(size, vec![0; size.width * size.height * 3])?;
        // Frames are accepted until the pipeline has posted its error; from then on `write`
        // reports it instead of queueing frames that will never be encoded.
        let mut write_error = false;
        for _ in 0..200 {
            if matches!(
                writer.write(&frame),
                Err(StreamCaptureError::GStreamerError(_))
            ) {
                write_error = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(write_error, "write must report the pipeline error");
        let closed = finishes_within(Duration::from_secs(10), move || match writer.close() {
            Err(StreamCaptureError::GStreamerError(err)) => Ok(err.to_string()),
            other => Err(format!("{other:?}")),
        });
        // The error carries GStreamer's debug details, not just "Internal data stream error."
        match closed {
            Some(Ok(msg)) => assert!(msg.contains("not-negotiated"), "{msg}"),
            other => panic!("close must return the pipeline error within 10 s, got {other:?}"),
        }

        // The pipeline fails only once the first frame flows, after the last `write`, so the
        // error is found by `close` while it waits for end-of-stream.
        let mut writer = VideoWriter::from_pipeline_description(
            "appsrc name=src ! video/x-raw,format=GRAY8 ! videoconvert ! \
             matroskamux ! filesink name=filesink",
            &tmp_dir.path().join("test2.mkv"),
            ImageFormat::Rgb8,
            30,
            size,
        )?;
        writer.start()?;
        writer.write(&frame)?;
        let closed = finishes_within(Duration::from_secs(10), move || {
            matches!(writer.close(), Err(StreamCaptureError::GStreamerError(_)))
        });
        assert_eq!(
            closed,
            Some(true),
            "close must find the pipeline error while waiting"
        );
        Ok(())
    }

    /// Demuxes the file at `path` without decoding it, checks that it is an MP4 whose track is
    /// H.264 of `size`, and returns the number of encoded frames. The pixi environment has
    /// `x264enc` and `h264parse` but no H.264 decoder on Linux, so `frame_values` cannot read
    /// these files there.
    fn h264_frame_count(
        path: &std::path::Path,
        size: ImageSize,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        // qtdemux also reads QuickTime, so check mp4mux's brand.
        let file = std::fs::read(path)?;
        assert_eq!(
            file.get(4..12).map(String::from_utf8_lossy).as_deref(),
            Some("ftypmp42"),
            "{path:?} is not an MP4"
        );

        let pipeline = gstreamer::parse::launch(
            "filesrc name=filesrc ! qtdemux ! appsink name=sink sync=false",
        )?
        .downcast::<gstreamer::Pipeline>()
        .map_err(|_| "not a pipeline")?;
        super::set_location_property(&pipeline, "filesrc", path)?;
        let sink = pipeline
            .by_name("sink")
            .ok_or("missing sink")?
            .downcast::<gstreamer_app::AppSink>()
            .map_err(|_| "not an appsink")?;
        pipeline.set_state(gstreamer::State::Playing)?;

        let mut caps = None;
        let mut frames = 0;
        while let Some(sample) = sink.try_pull_sample(gstreamer::ClockTime::from_seconds(10)) {
            caps = caps.or_else(|| sample.caps_owned());
            frames += 1;
        }
        let reached_eos = sink.is_eos();
        let error = pipeline
            .bus()
            .and_then(|bus| bus.pop_filtered(&[gstreamer::MessageType::Error]));
        pipeline.set_state(gstreamer::State::Null)?;
        if !reached_eos {
            let cause = match error.as_ref().map(|msg| (msg, msg.view())) {
                Some((msg, gstreamer::MessageView::Error(err))) => {
                    super::detailed_error(msg, err).to_string()
                }
                _ => "no error on the bus".to_string(),
            };
            return Err(format!("demuxing {path:?} did not reach end-of-stream: {cause}").into());
        }

        let caps = caps.ok_or("no frames")?;
        let track = caps.structure(0).ok_or("caps without a structure")?;
        assert_eq!(track.name(), "video/x-h264", "{caps}");
        assert_eq!(
            (track.get::<i32>("width")?, track.get::<i32>("height")?),
            (i32::try_from(size.width)?, i32::try_from(size.height)?),
            "{caps}"
        );
        assert_eq!(track.get::<&str>("profile")?, "main", "{caps}");
        Ok(frames)
    }

    /// `new` must write an RGB frame as one H.264 frame of the same size into an MP4.
    #[test]
    fn video_writer_rgb8u() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        std::fs::create_dir_all(tmp_dir.path())?;

        let file_path = tmp_dir.path().join("test.mp4");

        // The smallest size the pipeline accepts: mp4mux needs at least 16x16.
        let size = ImageSize {
            width: 16,
            height: 16,
        };

        let mut writer =
            VideoWriter::new(&file_path, VideoCodec::H264, ImageFormat::Rgb8, 30, size)?;
        writer.start()?;

        let img = Image::<u8, 3>::new(size, vec![0; size.width * size.height * 3])?;
        writer.write(&img)?;
        writer.close()?;

        assert_eq!(
            h264_frame_count(&file_path, size)?,
            1,
            "frames demuxed from {file_path:?}"
        );

        Ok(())
    }

    /// `new` must write a grayscale frame as one H.264 frame of the same size into an MP4.
    #[test]
    fn video_writer_mono8u() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        std::fs::create_dir_all(tmp_dir.path())?;

        let file_path = tmp_dir.path().join("test.mp4");

        // The smallest size the pipeline accepts: mp4mux needs at least 16x16.
        let size = ImageSize {
            width: 16,
            height: 16,
        };

        let mut writer =
            VideoWriter::new(&file_path, VideoCodec::H264, ImageFormat::Mono8, 30, size)?;
        writer.start()?;

        let img = Image::<u8, 1>::new(size, vec![0; size.width * size.height])?;
        writer.write(&img)?;
        writer.close()?;

        assert_eq!(
            h264_frame_count(&file_path, size)?,
            1,
            "frames demuxed from {file_path:?}"
        );

        Ok(())
    }

    /// Grayscale frames must enter the pipeline as GRAY8 with their values intact. The H.264
    /// tests above cannot see this: given a wrongly sized buffer, `videoconvert` only posts a
    /// warning and passes an unfilled frame on, so this reads raw video back instead.
    #[test]
    fn video_writer_mono8_keeps_gray_values() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let path = tmp_dir.path().join("gray.mov");
        let mut writer = VideoWriter::from_pipeline_description(
            "appsrc name=src ! videoconvert ! video/x-raw,format=RGB ! qtmux ! filesink name=filesink",
            &path,
            ImageFormat::Mono8,
            30,
            SIZE,
        )?;
        writer.start()?;
        let values = [0, 80, 160, 255];
        for &v in &values {
            writer.write(&Image::<u8, 1>::new(
                SIZE,
                vec![v; SIZE.width * SIZE.height],
            )?)?;
        }
        writer.close()?;
        assert_eq!(frame_values(&path)?, values);
        Ok(())
    }

    /// Frames whose rows GStreamer pads to a multiple of 4 bytes must round-trip through a
    /// lossless pipeline unchanged, pixel for pixel. The pipeline converts to BGRx and back, so
    /// `videoconvert` reads the rows at their stride instead of passing the buffer on.
    #[test]
    fn video_writer_keeps_rows_that_need_padding() -> Result<(), Box<dyn std::error::Error>> {
        // 18 px: a 54-byte RGB row and an 18-byte GRAY8 row, both padded to the next
        // multiple of 4. qtmux needs at least 16 rows.
        let size = ImageSize {
            width: 18,
            height: 16,
        };
        let pixels = size.width * size.height;
        let value = |frame: usize, i: usize| ((frame * 61 + i * 7) % 251) as u8;
        for (gray, format) in [(false, ImageFormat::Rgb8), (true, ImageFormat::Mono8)] {
            let tmp_dir = tempfile::tempdir()?;
            let path = tmp_dir.path().join("padded.mov");
            let mut writer = VideoWriter::from_pipeline_description(
                "appsrc name=src ! videoconvert ! video/x-raw,format=BGRx ! videoconvert ! \
                 video/x-raw,format=RGB ! qtmux ! filesink name=filesink",
                &path,
                format,
                30,
                size,
            )?;
            writer.start()?;
            let mut expected = Vec::new();
            for frame in 0..3 {
                if gray {
                    let data: Vec<u8> = (0..pixels).map(|i| value(frame, i)).collect();
                    writer.write(&Image::<u8, 1>::new(size, data.clone())?)?;
                    expected.push(data.iter().flat_map(|&v| [v; 3]).collect::<Vec<u8>>());
                } else {
                    let data: Vec<u8> = (0..pixels * 3).map(|i| value(frame, i)).collect();
                    writer.write(&Image::<u8, 3>::new(size, data.clone())?)?;
                    expected.push(data);
                }
            }
            writer.close()?;

            let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
            reader.start()?;
            let frames = read_frames(&mut reader, <[u8]>::to_vec)?;
            reader.close()?;
            assert_eq!(
                frames, expected,
                "gray={gray}: frames changed in the round trip"
            );
        }
        Ok(())
    }

    /// A frame of another size than the writer's must be rejected instead of being pushed as a
    /// buffer the pipeline would misread.
    #[test]
    fn video_writer_rejects_a_frame_of_another_size() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let path = tmp_dir.path().join("size.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, SIZE)?;
        writer.start()?;
        let other = ImageSize {
            width: SIZE.width + 1,
            height: SIZE.height,
        };
        // Another width, and the writer's pixel count in another shape: a length check alone
        // would miss the second.
        let transposed = ImageSize {
            width: SIZE.height,
            height: SIZE.width,
        };
        for size in [other, transposed] {
            let result = writer.write(&Image::<u8, 3>::new(
                size,
                vec![0; size.width * size.height * 3],
            )?);
            assert!(
                matches!(result, Err(StreamCaptureError::InvalidImageFormat(_))),
                "{}x{}: got {result:?}",
                size.width,
                size.height
            );
        }
        write_and_close(writer, &[10])?;
        assert_eq!(frame_values(&path)?, [10]);
        Ok(())
    }

    /// A size the caps cannot hold, or that has no frame layout, must fail at construction
    /// instead of being truncated or reaching `write`, whose frame mapping requires a valid
    /// layout.
    #[test]
    fn video_writer_rejects_an_invalid_frame_size() -> Result<(), Box<dyn std::error::Error>> {
        let tmp_dir = tempfile::tempdir()?;
        let path = tmp_dir.path().join("invalid.mov");
        let too_big = i32::MAX as usize + 1;
        // 800M RGB pixels per row fit an `i32` width, but not GStreamer's `i32` row stride;
        // with one row, `from_caps` still accepts the caps.
        let row_overflow = 800_000_000;
        for (width, height) in [
            (0, 16),
            (16, 0),
            (too_big, 16),
            (16, too_big),
            (row_overflow, 1),
        ] {
            let size = ImageSize { width, height };
            let result =
                VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, size);
            assert!(
                matches!(result, Err(StreamCaptureError::InvalidConfig(_))),
                "{width}x{height}: got an unexpected result"
            );
        }
        Ok(())
    }

    /// Buffered frames from the old segment must not survive seek/reset for either format.
    #[test]
    fn video_reader_flushing_seek_discards_old_frames() -> Result<(), Box<dyn std::error::Error>> {
        for grayscale in [false, true] {
            for reset in [false, true] {
                let tmp = tempfile::tempdir()?;
                let path = tmp.path().join("seek-buffered.mov");
                let mut writer = VideoWriter::from_pipeline_description(
                    RAW_MOV,
                    &path,
                    ImageFormat::Rgb8,
                    30,
                    SIZE,
                )?;
                writer.start()?;
                write_and_close(writer, &[0, 20, 40, 60, 80, 100, 120, 140, 160, 180])?;
                let format = if grayscale {
                    ImageFormat::Mono8
                } else {
                    ImageFormat::Rgb8
                };
                let mut reader = VideoReader::new(&path, format)?;
                // Observe the third incoming buffer: earlier samples have reached the sink.
                // Unlike waiting for EOS without consuming, this also works with backpressure.
                let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
                let pad = sink.static_pad("sink").ok_or("missing sink pad")?;
                let count = std::sync::atomic::AtomicUsize::new(0);
                let (queued_tx, queued_rx) = std::sync::mpsc::sync_channel(1);
                pad.add_probe(gstreamer::PadProbeType::BUFFER, move |_pad, _info| {
                    if count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 2 {
                        let _ = queued_tx.try_send(());
                    }
                    gstreamer::PadProbeReturn::Ok
                });
                let read_value =
                    |reader: &mut VideoReader| -> Result<u8, Box<dyn std::error::Error>> {
                        let deadline = std::time::Instant::now() + Duration::from_secs(10);
                        loop {
                            let value = match grayscale {
                                false => match reader.try_grab_rgb8()? {
                                    Grab::Frame { image, .. } => Some(image.as_slice()[0]),
                                    Grab::Pending => None,
                                    Grab::Eos => return Err("unexpected EOS".into()),
                                },
                                true => match reader.try_grab_gray8()? {
                                    Grab::Frame { image, .. } => Some(image.as_slice()[0]),
                                    Grab::Pending => None,
                                    Grab::Eos => return Err("unexpected EOS".into()),
                                },
                            };
                            if let Some(value) = value {
                                return Ok(value);
                            }
                            assert!(std::time::Instant::now() < deadline, "no frame received");
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    };
                reader.start()?;
                assert_eq!(read_value(&mut reader)?, 0);
                queued_rx.recv_timeout(Duration::from_secs(10))?;
                if reset {
                    reader.reset()?;
                } else {
                    reader.seek(
                        gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
                        Duration::ZERO,
                    )?;
                }
                let mut replay = Vec::new();
                for _ in 0..10 {
                    replay.push(read_value(&mut reader)?);
                }
                reader.close()?;
                assert_eq!(
                    replay,
                    [0, 20, 40, 60, 80, 100, 120, 140, 160, 180],
                    "grayscale={grayscale}, reset={reset}: replay retained or reordered old frames"
                );
            }
        }
        Ok(())
    }

    /// Only actual flush events invalidate queued frames, including rate-change seeks.
    #[test]
    fn video_reader_flush_preserves_other_seek_behaviour() -> Result<(), Box<dyn std::error::Error>>
    {
        for operation in ["non-flushing", "speed"] {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("seek-controls.mov");
            let mut writer = VideoWriter::from_pipeline_description(
                RAW_MOV,
                &path,
                ImageFormat::Rgb8,
                30,
                SIZE,
            )?;
            writer.start()?;
            write_and_close(writer, &[0, 20, 40])?;
            let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
            reader.start()?;
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !reader.is_eos() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "file never reached EOS"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            // This clip fits in the bounded queue; EOS does not require discarding samples.
            match operation {
                "non-flushing" => {
                    assert!(matches!(
                        reader.seek(gstreamer::SeekFlags::ACCURATE, Duration::ZERO),
                        Err(VideoReaderError::StreamCaptureError(
                            StreamCaptureError::InvalidConfig(_)
                        ))
                    ));
                }
                "speed" => reader.set_playback_speed(2.0)?,
                _ => unreachable!(),
            }
            let first = reader.try_grab_rgb8()?;
            reader.close()?;
            if operation == "speed" {
                // The rate change seeks at EOS: no pre-seek frame may be returned.
                assert!(
                    !matches!(first, Grab::Frame { .. }),
                    "rate change retained an old frame"
                );
            } else {
                let Grab::Frame { image, .. } = first else {
                    panic!("{operation} seek discarded buffered data");
                };
                assert_eq!(
                    image.as_slice()[0],
                    0,
                    "{operation} seek changed buffered data"
                );
            }
        }
        Ok(())
    }
    /// Full bounded file queues must be flushable without a consumer draining them first.
    #[test]
    fn video_reader_full_queue_seek_reset_and_speed() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("full-queue.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, SIZE)?;
        writer.start()?;
        let expected: Vec<u8> = (0..20).map(|i| i * 10).collect();
        write_and_close(writer, &expected)?;
        for operation in ["seek", "reset", "speed"] {
            let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
            let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
            let pad = sink.static_pad("sink").ok_or("missing pad")?;
            let count = std::sync::atomic::AtomicUsize::new(0);
            let (full_tx, full_rx) = std::sync::mpsc::channel();
            let probe = pad
                .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                    // Five buffers have reached the sink; this sixth one encounters backpressure.
                    if count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 5 {
                        let _ = full_tx.send(());
                    }
                    gstreamer::PadProbeReturn::Ok
                })
                .ok_or("missing probe")?;
            reader.start()?;
            full_rx.recv_timeout(Duration::from_secs(5))?;
            pad.remove_probe(probe);
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || -> Result<(), String> {
                match operation {
                    "seek" => reader.seek(
                        gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
                        Duration::ZERO,
                    ),
                    "reset" => reader.reset(),
                    "speed" => reader.set_playback_speed(2.0),
                    _ => unreachable!(),
                }
                .map_err(|e| e.to_string())?;
                if operation != "speed" {
                    assert_eq!(
                        read_frame_values(&mut reader).map_err(|e| e.to_string())?,
                        (0..20).map(|i| i * 10).collect::<Vec<u8>>()
                    );
                }
                reader.close().map_err(|e| e.to_string())?;
                let _ = done_tx.send(());
                Ok(())
            });
            done_rx.recv_timeout(Duration::from_secs(10))?;
            worker.join().map_err(|_| "queue operation panicked")??;
        }
        Ok(())
    }

    /// Rejected non-flushing seeks must return even while file decoding is backpressured.
    #[test]
    fn video_reader_rejects_non_flushing_seek_with_full_queue(
    ) -> Result<(), Box<dyn std::error::Error>> {
        const CHILD_ENV: &str = "KORNIA_NON_FLUSHING_SEEK_TEST_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            // GStreamer may also block cleanup after a deadlock; enforce the deadline outside it.
            let mut child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "gstreamer::video::tests::video_reader_rejects_non_flushing_seek_with_full_queue", "--nocapture"])
                .env(CHILD_ENV, "1")
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()?;
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                if child.try_wait()?.is_some() {
                    break;
                }
                if std::time::Instant::now() >= deadline {
                    child.kill()?;
                    let output = child.wait_with_output()?;
                    panic!(
                        "non-flushing seek test timed out: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let output = child.wait_with_output()?;
            assert!(
                output.status.success(),
                "seek regression failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("non-flushing-full.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, SIZE)?;
        writer.start()?;
        let expected: Vec<u8> = (0..20).map(|i| i * 10).collect();
        write_and_close(writer, &expected)?;
        let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
        let sink = reader
            .0
            .pipeline
            .by_name("sink")
            .ok_or("missing sink")?
            .downcast::<gstreamer_app::AppSink>()
            .map_err(|_| "sink is not an appsink")?;
        assert_eq!(sink.max_buffers(), super::DEFAULT_MAX_BUFFERS);
        assert!(matches!(
            reader.set_max_buffers(0),
            Err(VideoReaderError::StreamCaptureError(
                StreamCaptureError::InvalidConfig(_)
            ))
        ));
        let capacity = 2;
        reader.set_max_buffers(capacity)?;
        assert_eq!(sink.max_buffers(), capacity);
        let pad = sink.static_pad("sink").ok_or("missing sink pad")?;
        let count = std::sync::atomic::AtomicUsize::new(0);
        let (full_tx, full_rx) = std::sync::mpsc::channel();
        let probe = pad
            .add_probe(gstreamer::PadProbeType::BUFFER, move |_, _| {
                if count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == capacity as usize {
                    let _ = full_tx.send(());
                }
                gstreamer::PadProbeReturn::Ok
            })
            .ok_or("missing probe")?;
        reader.start()?;
        full_rx.recv_timeout(Duration::from_secs(5))?;
        pad.remove_probe(probe);
        assert!(matches!(
            reader.set_max_buffers(capacity + 1),
            Err(VideoReaderError::StreamCaptureError(
                StreamCaptureError::InvalidConfig(_)
            ))
        ));
        assert_eq!(sink.max_buffers(), capacity);
        let result = reader.seek(gstreamer::SeekFlags::ACCURATE, Duration::ZERO);
        let Err(VideoReaderError::StreamCaptureError(StreamCaptureError::InvalidConfig(message))) =
            result
        else {
            panic!("non-flushing file seek was not rejected")
        };
        assert!(message.contains("FLUSH"));
        assert!(!reader.is_eos(), "rejected seek modified terminal state");
        assert_eq!(
            read_frame_values(&mut reader)?,
            expected,
            "rejected seek discarded frames"
        );
        reader.reset()?;
        assert_eq!(
            read_frame_values(&mut reader)?,
            expected,
            "flushing reset stopped working"
        );
        reader.close()?;
        Ok(())
    }

    #[test]
    fn video_reader_frame_pts_survive_replay_and_match_pixels(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("pts.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, SIZE)?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80, 120, 160])?;
        for grayscale in [false, true] {
            let mut reader = VideoReader::new(
                &path,
                if grayscale {
                    ImageFormat::Mono8
                } else {
                    ImageFormat::Rgb8
                },
            )?;
            reader.start()?;
            for replay in 0..3 {
                if replay == 1 {
                    reader.reset()?;
                }
                if replay == 2 {
                    reader.seek(
                        gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
                        Duration::ZERO,
                    )?;
                }
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                let mut frames = Vec::new();
                loop {
                    let frame = if grayscale {
                        match reader.try_grab_gray8()? {
                            Grab::Frame { image, pts } => Some((image.as_slice()[0], pts)),
                            Grab::Eos => break,
                            Grab::Pending => None,
                        }
                    } else {
                        match reader.try_grab_rgb8()? {
                            Grab::Frame { image, pts } => Some((image.as_slice()[0], pts)),
                            Grab::Eos => break,
                            Grab::Pending => None,
                        }
                    };
                    if let Some(frame) = frame {
                        frames.push(frame);
                    } else {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "PTS replay did not finish"
                    );
                }
                assert_eq!(frames.len(), 5);
                for (i, (value, pts)) in frames.iter().enumerate() {
                    assert_eq!(*value, i as u8 * 40);
                    let expected = Duration::from_nanos(i as u64 * 1_000_000_000 / 30);
                    assert!(
                        pts.ok_or("missing PTS")?.abs_diff(expected) < Duration::from_micros(1)
                    );
                }
            }
            reader.close()?;
        }
        Ok(())
    }

    #[test]
    fn video_reader_realtime_is_optional() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("realtime.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 10, SIZE)?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80, 120, 160])?;
        for realtime in [false, true] {
            let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
            let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
            assert!(!sink.property::<bool>("sync"));
            reader.set_realtime(realtime)?;
            assert_eq!(sink.property::<bool>("sync"), realtime);
            let start = std::time::Instant::now();
            reader.start()?;
            assert_eq!(read_frame_values(&mut reader)?, [0, 40, 80, 120, 160]);
            if realtime {
                assert!(
                    start.elapsed() >= Duration::from_millis(350),
                    "real-time delivery was not paced"
                );
            }
            reader.close()?;
        }
        Ok(())
    }

    #[test]
    fn video_reader_close_interrupts_slow_playback() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("slow.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 1, SIZE)?;
        writer.start()?;
        write_and_close(writer, &[0, 40, 80])?;
        let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
        reader.set_realtime(true)?;
        reader.pause()?;
        reader
            .0
            .pipeline
            .state(gstreamer::ClockTime::from_seconds(5))
            .0?;
        reader.set_playback_speed(0.1)?;
        let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
        let pad = sink.static_pad("sink").ok_or("missing pad")?;
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = pad
            .add_probe(gstreamer::PadProbeType::BUFFER, move |_, info| {
                if info.buffer().and_then(|buffer| buffer.pts())
                    == Some(gstreamer::ClockTime::SECOND)
                {
                    let _ = tx.send(());
                }
                gstreamer::PadProbeReturn::Ok
            })
            .ok_or("missing probe")?;
        reader.start()?;
        // The second frame is due ten seconds after the first, well past the close deadline.
        rx.recv_timeout(Duration::from_secs(5))?;
        pad.remove_probe(probe);
        let begin = std::time::Instant::now();
        reader.close()?;
        assert!(begin.elapsed() < Duration::from_secs(3));
        reader.start()?;
        reader.close()?;
        Ok(())
    }

    #[test]
    fn video_reader_realtime_requires_a_stopped_reader() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("clock.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 30, SIZE)?;
        writer.start()?;
        let values = [0, 10, 20, 30, 40, 50, 60, 70];
        write_and_close(writer, &values)?;
        let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
        reader.set_max_buffers(1)?;
        reader.start()?;
        let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
        for paused in [false, true] {
            if paused {
                reader.pause()?;
            }
            assert!(matches!(
                reader.set_realtime(true),
                Err(VideoReaderError::StreamCaptureError(
                    StreamCaptureError::InvalidConfig(_)
                ))
            ));
            assert!(!sink.property::<bool>("sync"));
        }
        reader.start()?;
        assert_eq!(read_frame_values(&mut reader)?, values);
        reader.close()?;
        reader.set_realtime(true)?;
        assert!(sink.property::<bool>("sync"));
        Ok(())
    }

    #[test]
    fn video_reader_seek_retains_rate_but_reset_restores_normal_speed(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("rate.mov");
        let mut writer =
            VideoWriter::from_pipeline_description(RAW_MOV, &path, ImageFormat::Rgb8, 1, SIZE)?;
        writer.start()?;
        write_and_close(writer, &[0, 10, 20, 30, 40, 50])?;
        let mut reader = VideoReader::new(&path, ImageFormat::Rgb8)?;
        reader.set_realtime(true)?;
        reader.pause()?;
        reader
            .0
            .pipeline
            .state(gstreamer::ClockTime::from_seconds(5))
            .0?;
        let sink = reader.0.pipeline.by_name("sink").ok_or("missing sink")?;
        let pad = sink.static_pad("sink").ok_or("missing sink pad")?;
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = pad
            .add_probe(gstreamer::PadProbeType::EVENT_UPSTREAM, move |_, info| {
                if let Some(gstreamer::EventView::Seek(event)) = info.event().map(|e| e.view()) {
                    let _ = tx.send(event.get().0);
                }
                gstreamer::PadProbeReturn::Ok
            })
            .ok_or("probe missing")?;
        reader.set_playback_speed(4.0)?;
        for second in [3, 1] {
            reader.seek(
                gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
                Duration::from_secs(second),
            )?;
        }
        reader.reset()?;
        pad.remove_probe(probe);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [4.0, 4.0, 4.0, 1.0]);
        reader.close()?;
        Ok(())
    }
}
