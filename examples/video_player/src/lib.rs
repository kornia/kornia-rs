use eframe::egui::{self, CentralPanel, Grid, TextEdit};
use humanize_duration::{prelude::*, Truncate};
use kornia::image::{Image, ImageSize};
use kornia::imgproc::resize::resize_fast_rgb;
use kornia::io::stream::error::VideoReaderError;
use kornia::io::stream::video::{ImageFormat, SeekFlags, VideoReader};
use kornia::io::stream::Grab;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const SLIDER_HEIGHT: f32 = 20.;
const RESTART_SPEED_TIMEOUT: Duration = Duration::from_secs(1);

pub struct MyApp {
    file_path: String,
    slider_pos: u64,
    seeking: bool,
    playback_speed: u32,
    restart_speed_deadline: Option<Instant>,
    /// Set when `try_grab_rgb8` reports `Grab::Eos`, i.e. after every buffered frame was drawn.
    finished: bool,
    /// Carries a grab error into the Finished/Failed transition.
    error: Option<String>,
    app_state: AppState,
}

struct TextureStore {
    image: Image<u8, 3>,
    texture_handle: egui::TextureHandle,
}

#[derive(Default)]
enum AppState {
    /// The video is currently playing. The tuple contains:
    /// - `VideoReader`
    /// - `TextureStore`
    Playing(VideoReader, Option<TextureStore>),
    /// The video is paused
    Paused(VideoReader, Option<TextureStore>),
    /// The video has been finished; the last texture is kept on screen until a restart.
    Finished(VideoReader, Option<TextureStore>),
    /// The stream failed; the error is kept and shown, and a retry reopens the file.
    Failed(VideoReader, String, Option<TextureStore>),
    /// The video is not loaded
    #[default]
    Stopped,
}

impl AppState {
    /// Returns the reader for the current state, if a video is loaded.
    fn inner(&mut self) -> Option<&mut VideoReader> {
        match self {
            AppState::Playing(reader, ..) => Some(reader),
            AppState::Paused(reader, ..) => Some(reader),
            AppState::Finished(reader, _) => Some(reader),
            AppState::Failed(reader, ..) => Some(reader),
            AppState::Stopped => None,
        }
    }
}

impl PartialEq for AppState {
    fn eq(&self, other: &Self) -> bool {
        use AppState::*;
        matches!(
            (self, other),
            (Playing(..), Playing(..))
                | (Paused(..), Paused(..))
                | (Finished(..), Finished(..))
                | (Failed(..), Failed(..))
                | (Stopped, Stopped)
        )
    }
}

impl Default for MyApp {
    /// Creates the player with default playback settings.
    fn default() -> Self {
        Self {
            file_path: String::new(),
            slider_pos: 0,
            seeking: false,
            playback_speed: 1,
            restart_speed_deadline: None,
            finished: false,
            error: None,
            app_state: AppState::default(),
        }
    }
}

impl eframe::App for MyApp {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        ctx.request_repaint();

        CentralPanel::default().show(ui, |ui| {
            render_navbar(self, ui);

            if self.app_state.inner().is_some() {
                render_play_controls(self, ctx);
                render_image(self, ui);
            }
        });
    }
}

/// Draws the file path field and the load button.
fn render_navbar(app: &mut MyApp, ui: &mut eframe::egui::Ui) {
    ui.horizontal(|ui| {
        // Clear Button
        ui.add_enabled_ui(app.app_state != AppState::Stopped, |ui| {
            if ui.button("clear").clicked() {
                app.app_state = AppState::Stopped;
                app.playback_speed = 1;
                app.seeking = false;
            }
        });

        // Load Button
        ui.add_enabled_ui(app.app_state == AppState::Stopped, |ui| {
            if ui.button("load").clicked() {
                log::info!("Loading the video, Path: {}", app.file_path);
                let file_path = PathBuf::from(&app.file_path);
                let mut video_reader = VideoReader::new(&file_path, ImageFormat::Rgb8).unwrap();
                video_reader.set_realtime(true);
                video_reader.start().unwrap();
                app.restart_speed_deadline = None;
                app.finished = false;
                app.error = None;

                app.app_state = AppState::Playing(video_reader, None);
            }

            ui.add_sized(
                [ui.available_width(), ui.available_height()],
                TextEdit::singleline(&mut app.file_path).hint_text("Click to set path"),
            )
        });
    });
}

// This function only runs if `VideoReader` is present
/// Draws the playback controls and switches to `Finished`/`Failed` when playback ends.
fn render_play_controls(app: &mut MyApp, ctx: &eframe::egui::Context) {
    let mut is_finished = false;

    if let AppState::Playing(video_reader, ..) = &app.app_state {
        // Keep the drag target until release so the advancing playback position cannot overwrite it.
        if let Some(current_pos) = video_reader.get_pos().filter(|_| !app.seeking) {
            app.slider_pos = current_pos.as_secs();
        }

        // The reader reports end-of-stream explicitly; the position never reaches the duration
        // (the last frame's PTS is always before it). Wait until every buffered frame was drawn.
        is_finished = app.finished;
    }

    // After release, a successful seek clears EOS; otherwise a pending EOS finishes on the next update.
    if is_finished && (!app.seeking || app.error.is_some()) {
        app.seeking = false;
        let app_state = match std::mem::take(&mut app.app_state) {
            AppState::Playing(video_player, texture_store) => match app.error.take() {
                Some(error) => AppState::Failed(video_player, error, texture_store),
                None => AppState::Finished(video_player, texture_store),
            },
            _ => panic!("Unexpected AppState"),
        };
        app.app_state = app_state;
    }

    // egui Windows
    // Control Window
    egui::Window::new("Control").show(ctx, |ui| {
        if let AppState::Failed(_, error, _) = &app.app_state {
            ui.colored_label(egui::Color32::RED, format!("Playback failed: {error}"));
        }
        ui.horizontal(|ui| {
            Grid::new("control_grid").show(ui, |ui| {
                let button_text = match app.app_state {
                    AppState::Playing(..) => "Pause",
                    AppState::Paused(..) => "Resume",
                    AppState::Finished(..) => "Restart",
                    AppState::Failed(..) => "Retry",
                    _ => "Play",
                };
                ui.label("State");
                if ui.button(button_text).clicked() {
                    let app_state = std::mem::take(&mut app.app_state);
                    match app_state {
                        AppState::Playing(mut video_reader, texture_store) => {
                            video_reader.pause().expect("Failed to pause video");
                            app.app_state = AppState::Paused(video_reader, texture_store);
                        }
                        AppState::Paused(mut video_reader, texture_store) => {
                            if app.restart_speed_deadline.is_none() {
                                video_reader
                                    .start()
                                    .expect("Failed to start/resume the video");
                            }
                            app.app_state = AppState::Playing(video_reader, texture_store);
                        }
                        AppState::Finished(mut video_reader, _) => {
                            app.restart_speed_deadline =
                                restart_video(&mut video_reader, app.playback_speed)
                                    .expect("Failed to restart the video");
                            app.finished = false;
                            app.app_state = AppState::Playing(video_reader, None);
                        }
                        AppState::Failed(video_reader, error, texture_store) => {
                            // The failed pipeline may not recover, so retry reopens the file.
                            // A failure to reopen keeps the failed state (and last frame) visible.
                            let file_path = PathBuf::from(&app.file_path);
                            let reopened = match VideoReader::new(&file_path, ImageFormat::Rgb8) {
                                Ok(mut reader) => {
                                    reader.set_realtime(true);
                                    match reader.start() {
                                        Ok(()) => Ok(reader),
                                        // `start` can fail with a bare state-change error; the file's
                                        // own reason is already on the reader's bus.
                                        Err(start_error) => Err(reader
                                            .stream_error()
                                            .map(|error| error.to_string())
                                            .unwrap_or_else(|| start_error.to_string())),
                                    }
                                }
                                Err(error) => Err(error.to_string()),
                            };
                            match reopened {
                                Ok(video_reader) => {
                                    log::warn!("Retrying after playback error: {error}");
                                    // The slider may still show the old speed; apply it to the new
                                    // pipeline, or reset it if the seek is not possible yet.
                                    if app.playback_speed != 1
                                        && video_reader
                                            .set_playback_speed(app.playback_speed as f64)
                                            .is_err()
                                    {
                                        app.playback_speed = 1;
                                    }
                                    app.finished = false;
                                    app.error = None;
                                    app.restart_speed_deadline = None;
                                    app.slider_pos = 0;
                                    // Keep the last frame visible until the new pipeline delivers
                                    // the first one; a later failure keeps it too.
                                    app.app_state = AppState::Playing(video_reader, texture_store);
                                }
                                Err(retry_error) => {
                                    app.app_state =
                                        AppState::Failed(video_reader, retry_error, texture_store);
                                }
                            }
                        }
                        _ => {
                            log::error!("Unrecognized AppState");
                            app.app_state = app_state
                        }
                    }
                }
                ui.end_row();

                // Slider
                // SAFTEY: This function only runs when video_reader is present
                let is_playing = matches!(app.app_state, AppState::Playing(..));
                let video_reader = unsafe { app.app_state.inner().unwrap_unchecked() };
                ui.label("Seek");

                if let Some(duration) = video_reader.get_duration() {
                    ui.add_enabled_ui(is_playing, |ui| {
                        let response = ui.add_sized(
                            egui::Vec2::new(ui.available_width(), SLIDER_HEIGHT),
                            egui::Slider::new(&mut app.slider_pos, 0..=duration.as_secs()),
                        );
                        app.seeking = is_playing && response.dragged();
                        if response.drag_stopped() || (response.changed() && !app.seeking) {
                            let seek_time = std::time::Duration::from_secs(app.slider_pos);
                            match video_reader
                                .seek(SeekFlags::ACCURATE | SeekFlags::FLUSH, seek_time)
                            {
                                Ok(()) => app.finished = false,
                                Err(error) => log::error!("Failed to seek: {error}"),
                            }
                        }
                    });
                }

                ui.end_row();

                ui.label("Playback Speed");
                if ui
                    .add(egui::Slider::new(&mut app.playback_speed, 1..=8))
                    .changed()
                    && app.restart_speed_deadline.is_none()
                    && video_reader
                        .set_playback_speed(app.playback_speed as f64)
                        .is_err()
                {
                    log::error!("Failed to set playback speed");
                }
                ui.end_row();
            });
        });
    });

    // Info Window
    egui::Window::new("Info").show(ctx, |ui| {
        ui.horizontal(|ui| {
            Grid::new("info_grid").show(ui, |ui| {
                let video_reader = app.app_state.inner().unwrap();

                if let Some(current_pos) = video_reader.get_pos() {
                    ui.label("Current Pos:");
                    ui.label(current_pos.human(Truncate::Second).to_string());
                    ui.end_row();
                }

                if let Some(duration) = video_reader.get_duration() {
                    ui.label("Duration:");
                    ui.label(duration.human(Truncate::Second).to_string());
                    ui.end_row();
                }

                if let Some(fps) = video_reader.get_fps() {
                    ui.label("FPS:");
                    ui.label(format!("{fps:.2}"));
                    ui.end_row();
                }
            })
        });
    });
}

/// Restarts at 1×, or prerolls while paused and returns a deadline to restore the selected rate.
fn restart_video(
    reader: &mut VideoReader,
    speed: u32,
) -> Result<Option<Instant>, VideoReaderError> {
    if speed != 1 {
        reader.pause()?;
    }
    reader.reset()?;
    if speed == 1 {
        reader.start()?;
        Ok(None)
    } else {
        Ok(Some(Instant::now() + RESTART_SPEED_TIMEOUT))
    }
}

/// Grabs the next frame, restoring the Restart rate before playback or falling back to 1×.
fn grab_player_frame(
    reader: &mut VideoReader,
    speed: &mut u32,
    restart_speed_deadline: &mut Option<Instant>,
    set_speed: impl FnOnce(&VideoReader, f64) -> Result<(), VideoReaderError>,
) -> Result<Grab<3>, VideoReaderError> {
    if let Some(deadline) = *restart_speed_deadline {
        if *speed != 1 {
            match set_speed(reader, f64::from(*speed)) {
                Ok(()) => {}
                // The paused pipeline reports its position once the reset has prerolled.
                Err(VideoReaderError::CurrentPosError) if Instant::now() < deadline => {
                    return reader.try_grab_rgb8();
                }
                Err(VideoReaderError::CurrentPosError) => {
                    log::warn!("Timed out restoring playback speed on restart. Starting at 1×.");
                    *speed = 1;
                }
                Err(error) => {
                    log::error!("Failed to restore playback speed on restart: {error}");
                    *speed = 1;
                }
            }
        }
        reader.start()?;
        *restart_speed_deadline = None;
    }
    reader.try_grab_rgb8()
}

/// Draws the current frame as clock-paced samples arrive.
fn render_image(app: &mut MyApp, ui: &mut eframe::egui::Ui) {
    match &mut app.app_state {
        AppState::Playing(video_reader, texture_store) => {
            // Real-time appsink delivery already paces frames, including variable-rate video.
            if let Some(image_frame) = match grab_player_frame(
                video_reader,
                &mut app.playback_speed,
                &mut app.restart_speed_deadline,
                VideoReader::set_playback_speed,
            ) {
                Ok(Grab::Frame { image, .. }) => Some(image),
                // Finish only after every buffered frame has been drawn.
                Ok(Grab::Eos) => {
                    app.finished = true;
                    None
                }
                Ok(Grab::Pending) => None,
                Err(err) => {
                    app.finished = true;
                    app.error = Some(err.to_string());
                    None
                }
            } {
                let mut resize_required = false;
                let new_image_size = if image_frame.width() as f32 <= ui.available_width()
                    && image_frame.height() as f32 - SLIDER_HEIGHT <= ui.available_height()
                {
                    image_frame.size()
                } else {
                    resize_required = true;
                    let aspect_ratio = image_frame.width() as f32 / image_frame.height() as f32;
                    // Try scaling by width
                    let mut new_width = ui.available_width();
                    let mut new_height = new_width / aspect_ratio;

                    if new_height > ui.available_height() - SLIDER_HEIGHT {
                        new_height = ui.available_height() - SLIDER_HEIGHT;
                        new_width = new_height * aspect_ratio;
                    }

                    ImageSize {
                        width: new_width as usize,
                        height: new_height as usize,
                    }
                };

                if resize_required {
                    if let Some(ts) = texture_store {
                        let dst = &mut ts.image;
                        resize_fast_rgb(
                            &image_frame,
                            dst,
                            kornia::imgproc::interpolation::InterpolationMode::Nearest,
                        )
                        .expect("Failed to resize frame");

                        let color_image =
                            egui::ColorImage::from_rgb([dst.width(), dst.height()], dst.as_slice());

                        ts.texture_handle
                            .set(color_image, egui::TextureOptions::default());
                    } else {
                        let mut dst: Image<u8, 3> = Image::from_size_val(new_image_size, 0)
                            .expect("Failed to create Image");
                        resize_fast_rgb(
                            &image_frame,
                            &mut dst,
                            kornia::imgproc::interpolation::InterpolationMode::Nearest,
                        )
                        .expect("Failed to resize frame");

                        let color_image = egui::ColorImage::from_rgb(
                            [new_image_size.width, new_image_size.height],
                            dst.as_slice(),
                        );

                        let texture_handle = ui.ctx().load_texture(
                            "video_frame",
                            color_image,
                            egui::TextureOptions::default(),
                        );

                        *texture_store = Some(TextureStore {
                            image: dst,
                            texture_handle,
                        });
                    }
                } else {
                    let color_image = egui::ColorImage::from_rgb(
                        [image_frame.width(), image_frame.height()],
                        image_frame.as_slice(),
                    );

                    if let Some(ts) = texture_store {
                        ts.texture_handle
                            .set(color_image, egui::TextureOptions::default());
                    } else {
                        let texture = ui.ctx().load_texture(
                            "video_frame",
                            color_image,
                            egui::TextureOptions::default(),
                        );

                        let owned =
                            Image::from_size_slice(image_frame.size(), image_frame.as_slice())
                                .expect("Failed to copy frame to owned buffer");
                        *texture_store = Some(TextureStore {
                            image: owned,
                            texture_handle: texture,
                        });
                    };
                }
            }

            if let Some(texture_store) = &texture_store {
                let sized_texture = egui::load::SizedTexture::new(
                    texture_store.texture_handle.id(),
                    egui::Vec2::new(
                        texture_store.image.width() as f32,
                        texture_store.image.height() as f32,
                    ),
                );

                ui.image(sized_texture);
            }
        }
        AppState::Paused(_, Some(texture_store))
        | AppState::Finished(_, Some(texture_store))
        | AppState::Failed(_, _, Some(texture_store)) => {
            let sized_texture = egui::load::SizedTexture::new(
                texture_store.texture_handle.id(),
                egui::Vec2::new(
                    texture_store.image.width() as f32,
                    texture_store.image.height() as f32,
                ),
            );

            ui.image(sized_texture);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open_test_video() -> Result<VideoReader, VideoReaderError> {
        // Five raw RGB frames at one frame per second. The last frame is at 4 seconds.
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/five-frames.mov");
        let mut reader = VideoReader::new(path, ImageFormat::Rgb8)?;
        reader.set_realtime(true);
        Ok(reader)
    }

    #[test]
    fn restart_preserves_selected_speed() -> Result<(), Box<dyn std::error::Error>> {
        let mut reader = open_test_video()?;
        reader.start()?;
        let mut speed = 1;
        let mut restore_speed = None;
        play_to_end(&mut reader, &mut speed, &mut restore_speed)?;

        speed = 4;
        for replay in 0..2 {
            restore_speed = restart_video(&mut reader, speed)?;
            if replay == 0 {
                // A late UI update must still replay from the beginning.
                std::thread::sleep(Duration::from_millis(1200));
            }
            let start = Instant::now();
            play_to_end(&mut reader, &mut speed, &mut restore_speed)?;
            assert_eq!(speed, 4);
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "expected 4× replay"
            );
        }

        let start = Instant::now();
        speed = 1;
        restore_speed = restart_video(&mut reader, speed)?;
        play_to_end(&mut reader, &mut speed, &mut restore_speed)?;
        assert!(
            start.elapsed() >= Duration::from_secs(3),
            "expected 1× replay"
        );
        reader.close()?;
        Ok(())
    }

    #[test]
    fn restart_falls_back_to_normal_speed_when_position_stays_unavailable(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut reader = open_test_video()?;
        reader.start()?;
        let mut speed = 1;
        play_to_end(&mut reader, &mut speed, &mut None)?;

        speed = 4;
        let mut restore_speed = restart_video(&mut reader, speed)?;
        let no_position = |_: &VideoReader, _: f64| Err(VideoReaderError::CurrentPosError);
        let _ = grab_player_frame(&mut reader, &mut speed, &mut restore_speed, no_position)?;
        assert_eq!(speed, 4);
        assert!(restore_speed.is_some(), "preroll should still be pending");

        // Expire the deadline directly so this test does not depend on a sleep.
        restore_speed = Some(Instant::now());
        let start = Instant::now();
        let first = grab_player_frame(&mut reader, &mut speed, &mut restore_speed, no_position)?;
        assert_eq!(speed, 1);
        assert!(restore_speed.is_none());
        let first_frames = usize::from(matches!(first, Grab::Frame { .. }));
        assert_eq!(
            first_frames + count_frames_to_end(&mut reader, &mut speed, &mut restore_speed)?,
            5
        );
        assert!(
            start.elapsed() >= Duration::from_secs(3),
            "expected 1× replay"
        );
        reader.close()?;
        Ok(())
    }

    fn play_to_end(
        reader: &mut VideoReader,
        speed: &mut u32,
        restore_speed: &mut Option<Instant>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(count_frames_to_end(reader, speed, restore_speed)?, 5);
        Ok(())
    }

    fn count_frames_to_end(
        reader: &mut VideoReader,
        speed: &mut u32,
        restore_speed: &mut Option<Instant>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut frames = 0;
        loop {
            match grab_player_frame(
                reader,
                speed,
                restore_speed,
                VideoReader::set_playback_speed,
            )? {
                Grab::Frame { .. } => frames += 1,
                Grab::Eos => return Ok(frames),
                Grab::Pending => std::thread::sleep(Duration::from_millis(5)),
            }
            assert!(Instant::now() < deadline, "playback did not finish");
        }
    }
}
