//! End-to-end Structure-from-Motion from a video file.
//!
//! Pipeline: read the MP4 into RGB + grayscale frames, extract features
//! (ORB or SIFT), match frames in a sliding window, chain the matches into
//! tracks via `kornia_calib::build_tracks`, reconstruct the scene with
//! `kornia_calib::reconstruct`, and export the point cloud (XYZ + RGB +
//! normals) to a binary PLY file.
//!
//! Every pipeline stage logs its start, progress, and completion time to
//! stderr so slow stages can be identified.

mod features;
mod matching;
mod ply_viewer;
mod ply_writer;
mod reconstruction;
mod video;

#[cfg(test)]
mod test_util;

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use argh::FromArgs;
use kornia_3d::io::ply::write_ply_binary;
use kornia_calib::build_tracks;

#[derive(FromArgs)]
/// Structure-from-Motion from a video file to a point-cloud PLY.
struct Args {
    /// path to the input video file
    #[argh(positional)]
    video: PathBuf,

    /// path to the output PLY file
    #[argh(positional)]
    output: PathBuf,

    /// feature detector: "orb" or "sift"
    #[argh(option, default = "features::DetectorKind::Orb")]
    detector: features::DetectorKind,

    /// focal length X in pixels
    #[argh(option)]
    fx: f64,

    /// focal length Y in pixels
    #[argh(option)]
    fy: f64,

    /// principal point X in pixels
    #[argh(option)]
    cx: f64,

    /// principal point Y in pixels
    #[argh(option)]
    cy: f64,

    /// max features per frame
    #[argh(option, default = "2000")]
    n_features: usize,

    /// match each frame against this many following frames
    #[argh(option, default = "5")]
    match_window: usize,

    /// lowe's ratio test threshold (lower = stricter)
    #[argh(option, default = "0.8")]
    ratio: f32,

    /// process every Nth frame (1 = all frames)
    #[argh(option, default = "1")]
    frame_step: usize,

    /// worker threads for parallel feature extraction/matching (0 = auto)
    #[argh(option, default = "0")]
    threads: usize,

    /// log the point cloud and camera poses to the rerun viewer after writing
    #[argh(switch)]
    view: bool,

    /// max bundle adjustment iterations (default: 100)
    #[argh(option, default = "100")]
    max_ba_iterations: usize,

    /// min PnP inliers to register a view (default: 30)
    #[argh(option, default = "30")]
    min_registration_inliers: usize,

    /// motion prior sigma (0.0 = disabled)
    #[argh(option, default = "0.0")]
    motion_prior_sigma: f64,

    /// up prior sigma (0.0 = disabled)
    #[argh(option, default = "0.0")]
    up_prior_sigma: f64,

    /// max reprojection error in normalized units (default: 0.01)
    #[argh(option, default = "0.01")]
    max_reprojection_error: f64,

    /// verify matches with epipolar RANSAC (rejects false matches)
    #[argh(switch)]
    geo_verify: bool,

    /// epipolar RANSAC inlier threshold in pixels (default: 3.0)
    #[argh(option, default = "3.0")]
    geo_threshold: f64,

    /// min inliers for a pair's fundamental matrix to be trusted (default: 15;
    /// values below 15 warn — a seven-point model validates its own minimal sample)
    #[argh(option, default = "15")]
    geo_min_inliers: usize,

    /// use CUDA for SIFT extraction (requires an NVIDIA GPU and a build with
    /// `--features cuda`)
    #[argh(switch)]
    cuda: bool,

    /// enable Wald's SPRT for PnP registration (rejects bad poses early)
    #[argh(switch)]
    sprt: bool,

    /// SPRT expected inlier ratio (default: 0.5; kornia-3d caps it at 0.3
    /// until a consensus exists, then tracks the observed ratio)
    #[argh(option, default = "0.5")]
    sprt_epsilon: f64,

    /// SPRT Type-I error delta, probability of rejecting a good pose (default: 0.05)
    #[argh(option, default = "0.05")]
    sprt_delta: f64,

    /// refine focal length + radial/tangential distortion against the
    /// reconstruction (helps when intrinsics are guessed)
    #[argh(switch)]
    refine_intrinsics: bool,

    /// also match frame i against i+K, i+2K, ... (wide baseline, longer
    /// tracks, more registered views; 0 = off)
    #[argh(option, default = "0")]
    wide_baseline: usize,
}

/// Validate CLI values that must be positive.
///
/// `--frame-step 0` otherwise reaches `video::read_frames`'s `assert!` and
/// panics (a backtrace hint, not a CLI error); `--match-window 0` produces zero
/// frame pairs and only fails later with an opaque bootstrap error. Reject both
/// up front.
fn validate_positive_args(frame_step: usize, match_window: usize) -> Result<(), String> {
    if frame_step == 0 {
        return Err("--frame-step must be >= 1".into());
    }
    if match_window == 0 {
        return Err("--match-window must be >= 1".into());
    }
    Ok(())
}

/// Reject camera intrinsics that cannot describe a pinhole camera.
///
/// A zero, negative or non-finite focal length (or a non-finite principal
/// point) is accepted by the CLI but only fails much later, after decoding and
/// matching, when the camera is constructed. Reject it before the pipeline
/// starts and name the offending flag.
fn validate_intrinsics(fx: f64, fy: f64, cx: f64, cy: f64) -> Result<(), String> {
    if !fx.is_finite() || fx <= 0.0 {
        return Err(format!("--fx must be finite and > 0, got {fx}"));
    }
    if !fy.is_finite() || fy <= 0.0 {
        return Err(format!("--fy must be finite and > 0, got {fy}"));
    }
    if !cx.is_finite() {
        return Err(format!("--cx must be finite, got {cx}"));
    }
    if !cy.is_finite() {
        return Err(format!("--cy must be finite, got {cy}"));
    }
    Ok(())
}

/// Reject matcher parameters that argh accepts but that yield empty or broken
/// matches: a non-positive or non-finite ratio, a non-positive or non-finite
/// epipolar threshold, and a zero ORB feature budget (`0` means "unlimited"
/// only for SIFT).
fn validate_matcher_args(
    ratio: f32,
    geo_threshold: f64,
    n_features: usize,
    detector: features::DetectorKind,
) -> Result<(), String> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(format!("--ratio must be finite and > 0, got {ratio}"));
    }
    if !geo_threshold.is_finite() || geo_threshold <= 0.0 {
        return Err(format!(
            "--geo-threshold must be finite and > 0, got {geo_threshold}"
        ));
    }
    if n_features == 0 && detector == features::DetectorKind::Orb {
        return Err("--n-features must be > 0 for ORB (0 means unlimited only for SIFT)".into());
    }
    Ok(())
}

/// Build and validate the SPRT config from CLI flags.
///
/// Returns `None` when SPRT is disabled. An invalid config (epsilon/delta
/// outside `(0, 1)`) makes PnP silently skip SPRT, so reject it as a CLI error
/// instead of letting `--sprt` appear enabled while it does nothing.
fn build_sprt_config(
    enabled: bool,
    epsilon: f64,
    delta: f64,
) -> Result<Option<kornia_3d::ransac::SPRTConfig>, String> {
    if !enabled {
        return Ok(None);
    }
    let cfg = kornia_3d::ransac::SPRTConfig {
        epsilon,
        delta,
        ..Default::default()
    };
    if !cfg.is_valid() {
        return Err(format!(
            "invalid SPRT config (epsilon={epsilon}, delta={delta}): both must be in (0, 1)"
        ));
    }
    Ok(Some(cfg))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Args = argh::from_env();

    // Configure the rayon thread pool (0 = auto-detect).
    features::configure_thread_pool(args.threads)?;

    // Reject zero values up front rather than panicking deep in the pipeline.
    validate_positive_args(args.frame_step, args.match_window)
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    validate_intrinsics(args.fx, args.fy, args.cx, args.cy)
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    validate_matcher_args(
        args.ratio,
        args.geo_threshold,
        args.n_features,
        args.detector,
    )
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    #[cfg(not(feature = "cuda"))]
    if args.cuda {
        return Err(
            "--cuda requires the `cuda` feature: run `cargo run -p sfm --features cuda`".into(),
        );
    }

    // Validate SPRT before the pipeline runs; an invalid config would otherwise
    // silently disable it.
    let sprt = build_sprt_config(args.sprt, args.sprt_epsilon, args.sprt_delta)
        .map_err(|e| -> Box<dyn Error> { e.into() })?;

    // 1. Decode frames.
    eprintln!("[1/6] reading video: {}", args.video.display());
    let t = Instant::now();
    let (rgb_frames, gray_frames) = video::read_frames(&args.video, args.frame_step)?;
    let n_frames = gray_frames.len();
    let (frame_w, frame_h) = rgb_frames
        .first()
        .map(|f| (f.width(), f.height()))
        .unwrap_or((0, 0));
    eprintln!(
        "[1/6] decoded {} frames ({}x{}) in {:.1}s",
        n_frames,
        frame_w,
        frame_h,
        t.elapsed().as_secs_f64()
    );
    if n_frames < 2 {
        return Err("need at least two frames to reconstruct".into());
    }
    if n_frames > 200 {
        eprintln!(
            "  warning: {n_frames} frames may make reconstruction slow; consider a larger --frame-step"
        );
    }

    // 2. Extract features per frame (parallel via rayon; sequential for CUDA).
    // --cuda only affects SIFT; ignore it for the CPU-only ORB detector.
    let use_cuda = args.cuda && args.detector == features::DetectorKind::Sift;
    if args.cuda && !use_cuda {
        eprintln!(
            "  warning: --cuda only applies to SIFT; ignoring it for {:?}",
            args.detector
        );
    }
    eprintln!("[2/6] extracting features with {:?}", args.detector);
    if use_cuda {
        eprintln!("[2/6] CUDA SIFT extraction (device 0)");
    }
    let t = Instant::now();
    let extractor = features::make_extractor(args.detector, args.n_features, use_cuda)?;
    // CUDA shares one device stream, so extraction must be sequential.
    let all_features = if use_cuda {
        gray_frames
            .iter()
            .map(|frame| extractor.extract(frame))
            .collect::<Result<_, _>>()?
    } else {
        features::extract_features_parallel(&gray_frames, extractor.as_ref())
            .map_err(|e| -> Box<dyn Error> { e.into() })?
    };
    let total_keypoints: usize = all_features.iter().map(|f| f.n_keypoints()).sum();
    eprintln!(
        "[2/6] extracted {total_keypoints} keypoints across {} frames in {:.1}s",
        all_features.len(),
        t.elapsed().as_secs_f64()
    );
    // Gray frames are only needed for extraction; release them before matching.
    drop(gray_frames);
    // The extractor, and with --cuda its device plan and scratch, is likewise
    // only needed for extraction; free it before matching and bundle adjustment.
    drop(extractor);

    // Device SIFT matcher (only when descriptors are CUDA-resident), sized to
    // the largest descriptor set so no pair can exceed its capacity.
    #[cfg(feature = "cuda")]
    let cuda_matcher = if use_cuda {
        Some(features::CudaSiftMatcher::new(
            features::max_sift_descriptors(&all_features),
        )?)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let cuda_matcher: Option<()> = None;

    // 3. Match frames in a sliding window (parallel via rayon).
    eprintln!("[3/6] matching frames (window={})", args.match_window);
    let t = Instant::now();
    let mut edges = matching::match_pairs_parallel(
        &all_features,
        args.match_window,
        args.ratio,
        cuda_matcher.as_ref(),
    )?;
    eprintln!(
        "[3/6] found {} matched correspondences in {:.1}s",
        edges.len(),
        t.elapsed().as_secs_f64()
    );

    // 3.25. Optional: wide-baseline matching (long jumps beyond the window).
    if args.wide_baseline > 0 {
        eprintln!(
            "[3/6] wide-baseline matching (stride={})",
            args.wide_baseline
        );
        let t = Instant::now();
        let added = matching::append_wide_baseline_edges(
            &all_features,
            args.match_window,
            args.wide_baseline,
            args.ratio,
            cuda_matcher.as_ref(),
            &mut edges,
        )?;
        eprintln!(
            "[3/6] added {added} wide-baseline matches in {:.1}s",
            t.elapsed().as_secs_f64()
        );
    }

    // 3.5. Optional: geometric verification (epipolar RANSAC) to reject false matches.
    let edges = if args.geo_verify {
        eprintln!(
            "[3.5/6] geometric verification (threshold={} px, min_inliers={})",
            args.geo_threshold, args.geo_min_inliers
        );
        if let Some(w) = matching::min_inliers_warning(args.geo_min_inliers) {
            eprintln!("  {w}");
        }
        let t = Instant::now();
        let before = edges.len();
        let edges = matching::verify_matches_geometrically(
            &edges,
            args.geo_threshold,
            args.geo_min_inliers,
        );
        eprintln!(
            "[3.5/6] filtered {before} -> {} matches in {:.1}s",
            edges.len(),
            t.elapsed().as_secs_f64()
        );
        edges
    } else {
        edges
    };

    // 4. Chain matches into multi-view tracks.
    eprintln!("[4/6] building tracks");
    let t = Instant::now();
    let tracks = build_tracks(&edges);
    eprintln!(
        "[4/6] built {} tracks in {:.1}s",
        tracks.len(),
        t.elapsed().as_secs_f64()
    );

    // Descriptors and the device matcher are only needed for matching; release
    // them before reconstruction so a long clip does not keep them resident
    // through bundle adjustment.
    drop(all_features);
    #[cfg(feature = "cuda")]
    drop(cuda_matcher);

    // Sample every raw observation's colour now, then release the RGB frames
    // before reconstruction. Colours are later looked up by the surviving
    // observation, so the frames need not stay resident.
    let observation_colors = ply_writer::sample_observation_colors(&tracks, &rgb_frames);
    drop(rgb_frames);

    // 5. Reconstruct the scene.
    eprintln!("[5/6] reconstructing scene");
    let t = Instant::now();
    let progress_start = Instant::now();
    let progress: Arc<dyn Fn(usize, usize) + Send + Sync> = Arc::new(move |registered, n_cams| {
        eprintln!(
            "  reconstruct: {registered}/{n_cams} views registered ({:.1}s)",
            progress_start.elapsed().as_secs_f64()
        );
    });
    let overrides = reconstruction::ReconstructionOverrides {
        max_iterations: Some(args.max_ba_iterations),
        min_registration_inliers: Some(args.min_registration_inliers),
        motion_prior_sigma: Some(args.motion_prior_sigma),
        up_prior_sigma: Some(args.up_prior_sigma),
        max_reprojection_error: Some(args.max_reprojection_error),
        sprt,
        refine_intrinsics: args.refine_intrinsics.then_some(true),
    };
    let reconstruction = reconstruction::run_sfm(
        &tracks,
        args.fx,
        args.fy,
        args.cx,
        args.cy,
        n_frames,
        Some(progress),
        overrides,
    )?;
    let registered = reconstruction.views.iter().filter(|v| v.is_some()).count();
    eprintln!(
        "[5/6] reconstructed {} points across {} registered views (scale: {:?}, rmse {:.3} px) in {:.1}s",
        reconstruction.points.len(),
        registered,
        reconstruction.scale,
        reconstruction.reproj_rmse_px,
        t.elapsed().as_secs_f64(),
    );
    if let Some((gamma, k1, k2, p1, p2)) = reconstruction.camera_correction {
        eprintln!(
            "[5/6] refined intrinsics: gamma {gamma:.4} (fx ~ {:.1} px), k1 {k1:.4}, k2 {k2:.4}, \
             p1 {p1:.4}, p2 {p2:.4}",
            args.fx / gamma
        );
    }

    // 6. Export the point cloud to PLY (XYZ + RGB + normals).
    eprintln!("[6/6] building point cloud and writing PLY");
    let t = Instant::now();
    let cloud = ply_writer::build_point_cloud(&reconstruction, &observation_colors);
    let cloud = ply_writer::retain_finite(cloud);
    write_ply_binary(&args.output, &cloud)?;
    eprintln!(
        "[6/6] wrote {} vertices to {} in {:.1}s",
        cloud.len(),
        args.output.display(),
        t.elapsed().as_secs_f64(),
    );

    // 7. Optional: visualize the result (point cloud + camera poses) in rerun.
    if args.view {
        eprintln!("[view] logging point cloud + camera poses to the rerun viewer...");
        // If intrinsics were refined, use the effective focal length so the
        // frustum FOV matches the reconstruction.
        let (view_fx, view_fy) = match reconstruction.camera_correction {
            Some((gamma, ..)) if gamma > 0.0 => (args.fx / gamma, args.fy / gamma),
            _ => (args.fx, args.fy),
        };
        ply_viewer::view_world(
            &cloud,
            &reconstruction.views,
            view_fx,
            view_fy,
            args.cx,
            args.cy,
            frame_w,
            frame_h,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_positive_args_rejects_zero() {
        assert!(validate_positive_args(1, 5).is_ok());
        assert!(validate_positive_args(10, 1).is_ok());
        assert!(validate_positive_args(0, 5).is_err(), "frame-step 0");
        assert!(validate_positive_args(1, 0).is_err(), "match-window 0");
        assert!(validate_positive_args(0, 0).is_err());
    }

    #[test]
    fn validate_intrinsics_rejects_invalid() {
        assert!(validate_intrinsics(895.0, 895.0, 640.0, 360.0).is_ok());
        assert!(
            validate_intrinsics(0.0, 895.0, 640.0, 360.0).is_err(),
            "--fx 0"
        );
        assert!(
            validate_intrinsics(895.0, -1.0, 640.0, 360.0).is_err(),
            "--fy < 0"
        );
        assert!(
            validate_intrinsics(f64::NAN, 895.0, 640.0, 360.0).is_err(),
            "--fx NaN"
        );
        assert!(
            validate_intrinsics(895.0, f64::INFINITY, 640.0, 360.0).is_err(),
            "--fy inf"
        );
        assert!(
            validate_intrinsics(895.0, 895.0, f64::NAN, 360.0).is_err(),
            "--cx NaN"
        );
        assert!(
            validate_intrinsics(895.0, 895.0, 640.0, f64::NEG_INFINITY).is_err(),
            "--cy -inf"
        );
    }

    #[test]
    fn validate_matcher_args_rejects_invalid() {
        use features::DetectorKind::{Orb, Sift};
        assert!(validate_matcher_args(0.8, 3.0, 500, Orb).is_ok());
        assert!(
            validate_matcher_args(0.8, 3.0, 0, Sift).is_ok(),
            "0 means unlimited for SIFT"
        );
        assert!(
            validate_matcher_args(0.0, 3.0, 500, Orb).is_err(),
            "--ratio 0"
        );
        assert!(
            validate_matcher_args(f32::NAN, 3.0, 500, Orb).is_err(),
            "--ratio NaN"
        );
        assert!(
            validate_matcher_args(0.8, 0.0, 500, Orb).is_err(),
            "--geo-threshold 0"
        );
        assert!(
            validate_matcher_args(0.8, f64::NAN, 500, Orb).is_err(),
            "--geo-threshold NaN"
        );
        assert!(
            validate_matcher_args(0.8, 3.0, 0, Orb).is_err(),
            "ORB with a zero budget"
        );
    }

    #[test]
    fn build_sprt_config_validates_bounds() {
        // Disabled: always None, whatever the values.
        assert!(build_sprt_config(false, 1.0, 0.0).unwrap().is_none());
        // Valid bounds.
        assert!(build_sprt_config(true, 0.5, 0.05).unwrap().is_some());
        // epsilon/delta must be strictly inside (0, 1).
        assert!(build_sprt_config(true, 1.0, 0.05).is_err(), "epsilon = 1.0");
        assert!(build_sprt_config(true, 0.5, 0.0).is_err(), "delta = 0.0");
        assert!(build_sprt_config(true, 0.0, 0.05).is_err(), "epsilon = 0.0");
    }
}
