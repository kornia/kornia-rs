//! Cost of `StreamCapture::grab_rgb8` and `grab_gray8`, and of `VideoWriter::write`, for
//! packed versus padded rows.
//!
//! `videotestsrc` runs unsynchronised with an explicit dropping queue, and only the
//! grab calls that return a frame are timed. Widths divisible by 4 are tightly packed
//! and borrowed from the GStreamer buffer (zero-copy). The other widths are padded by
//! GStreamer's default layout, so each grab copies the rows into a packed image.
//!
//! `write` copies each frame into a GStreamer buffer at that same layout. It runs through the
//! public H.264 writer, paced at the stream's frame rate so the encoder keeps up and the
//! `appsrc` queue stays short; only the `write` calls are timed. The encoder runs between the
//! writes, so these numbers are not comparable with the grab groups.

use criterion::{BenchmarkId, Criterion, SamplingMode};
use kornia_image::{Image, ImageSize};
use kornia_io::gstreamer::{
    video::{ImageFormat, VideoCodec},
    StreamCapture, StreamCaptureError, VideoWriter,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

/// Whether GStreamer's default layout stores a row of `row_bytes` packed or padded.
fn layout(row_bytes: usize) -> &'static str {
    if row_bytes.is_multiple_of(4) {
        "packed"
    } else {
        "padded"
    }
}

fn bench_grab_layout<const C: usize>(
    c: &mut Criterion,
    name: &str,
    format: &str,
    grab: fn(&mut StreamCapture) -> Result<Option<Image<u8, C>>, StreamCaptureError>,
) {
    let mut group = c.benchmark_group(name);
    for (width, height) in [(856, 480), (854, 480), (1920, 1080), (1918, 1080)] {
        let layout = layout(width * C);
        let pipeline_desc = format!(
            "videotestsrc pattern=black ! \
             video/x-raw,format={format},width={width},height={height},framerate=30/1 ! \
             appsink name=sink sync=false max-buffers=5 drop=true"
        );
        let mut capture = StreamCapture::new(&pipeline_desc).expect("Failed to create pipeline");
        capture.start().expect("Failed to start pipeline");

        group.bench_function(BenchmarkId::new(layout, format!("{width}x{height}")), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    // Fail instead of hanging if the pipeline stops producing frames.
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        let start = Instant::now();
                        let frame = grab(&mut capture).expect("Failed to grab the image");
                        let elapsed = start.elapsed();
                        if let Some(frame) = frame {
                            total += elapsed;
                            black_box(frame);
                            break;
                        }
                        assert!(
                            Instant::now() < deadline,
                            "no frame from the pipeline within 5 s"
                        );
                        // Only the grab is timed, so yielding here does not bias the result.
                        std::thread::yield_now();
                    }
                }
                total
            });
        });

        capture.close().expect("Failed to close pipeline");
    }
    group.finish();
}

fn bench_write_layout<const C: usize>(c: &mut Criterion, name: &str) {
    const FPS: i32 = 30;
    let period = Duration::from_secs(1) / FPS as u32;
    let mut group = c.benchmark_group(name);
    // Every timed write is followed by a wait for the next frame slot, and criterion counts
    // that wait when it plans a sample, so 3 s per case is about 90 frames.
    group
        .sampling_mode(SamplingMode::Flat)
        .sample_size(10)
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_secs(3));
    for (width, height) in [
        (856, 480),
        (854, 480),
        (1920, 1080),
        (1918, 1080),
        (3840, 2160),
    ] {
        let layout = layout(width * C);
        let size = ImageSize { width, height };
        let dir = tempfile::tempdir().expect("Failed to create a temporary directory");
        let mut writer = VideoWriter::new(
            dir.path().join("out.mp4"),
            VideoCodec::H264,
            if C == 1 {
                ImageFormat::Mono8
            } else {
                ImageFormat::Rgb8
            },
            FPS,
            size,
        )
        .expect("Failed to create the writer");
        writer.start().expect("Failed to start the writer");
        let image = Image::<u8, C>::new(size, vec![128; width * height * C]).expect("image");

        group.bench_function(BenchmarkId::new(layout, format!("{width}x{height}")), |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let start = Instant::now();
                    writer
                        .write(black_box(&image))
                        .expect("Failed to write the frame");
                    let elapsed = start.elapsed();
                    total += elapsed;
                    std::thread::sleep(period.saturating_sub(elapsed));
                }
                total
            });
        });

        writer.close().expect("Failed to close the writer");
    }
    group.finish();
}

fn bench_grab_rgb8_layout(c: &mut Criterion) {
    bench_grab_layout(c, "grab_rgb8", "RGB", StreamCapture::grab_rgb8);
}

fn bench_grab_gray8_layout(c: &mut Criterion) {
    bench_grab_layout(c, "grab_gray8", "GRAY8", StreamCapture::grab_gray8);
}

fn bench_write_rgb8_layout(c: &mut Criterion) {
    bench_write_layout::<3>(c, "write_rgb8");
}

fn bench_write_gray8_layout(c: &mut Criterion) {
    bench_write_layout::<1>(c, "write_gray8");
}

criterion::criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_secs(1));
    targets = bench_grab_rgb8_layout, bench_grab_gray8_layout, bench_write_rgb8_layout,
        bench_write_gray8_layout
}

criterion::criterion_main!(benches);
