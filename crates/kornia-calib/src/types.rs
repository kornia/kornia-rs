//! Input/output types for multi-camera calibration.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{Vec2F64, Vec3F64};

use crate::error::CalibError;

/// One AprilTag observed by one or more cameras.
///
/// Corners are given in **aruco winding** `(TL, TR, BR, BL)` in the raw
/// (possibly distorted) image pixels of each camera. The same physical corner
/// index must be used across every camera that observes the tag.
#[derive(Debug, Clone)]
pub struct TagObservation {
    /// Tag id (as decoded by the detector).
    pub tag_id: u16,
    /// `(camera_index, [corner0..3])` for every camera that saw this tag.
    pub per_camera: Vec<(usize, [Vec2F64; 4])>,
}

/// A multi-view feature track: one observation of the same physical scene point per camera that
/// sees it. Replaces the `C(k,2)` independent two-view points (one per camera pair) with a single
/// shared 3D point — removing statistical double-counting of each pixel and coupling the poses
/// through shared structure. Build these from pairwise matches with [`crate::build_tracks`].
#[derive(Debug, Clone)]
pub struct FeatureTrack {
    /// `(camera_index, raw_pixel)`, one per camera observing this point (at least two).
    pub obs: Vec<(usize, Vec2F64)>,
}

/// A single feature correspondence: the same physical scene point seen by two
/// cameras, given as the source pixel in each. Feature matches are optional;
/// they add the rotation/translation constraints a single planar tag lacks.
#[derive(Debug, Clone)]
pub struct FeatureMatch {
    /// First camera index.
    pub cam_a: usize,
    /// Second camera index.
    pub cam_b: usize,
    /// Pixel of the point in camera `cam_a`.
    pub uv_a: Vec2F64,
    /// Pixel of the point in camera `cam_b`.
    pub uv_b: Vec2F64,
}

/// Tunable parameters for [`crate::calibrate_apriltag`] and the rest of the rig-calibration path.
///
/// For [`crate::reconstruct`] (incremental SfM) see [`ReconstructionConfig`] instead.
///
/// Note: `robust_scale_sq`, `min_parallax_deg`, and `max_reprojection_error`
/// live in **normalized** image coordinates because bundle adjustment runs on
/// an identity pinhole (per-camera intrinsics are folded into the observations).
pub struct CalibConfig {
    /// AprilTag side length in metres (sets absolute metric scale).
    pub tag_size_m: f64,
    /// Maximum bundle-adjustment LM iterations.
    pub max_iterations: usize,
    /// Squared Huber scale (normalized units). `(0.01)^2` ≈ 5 px at focal 500.
    pub robust_scale_sq: f32,
    /// Minimum parallax (degrees) for a triangulated free point.
    pub min_parallax_deg: f64,
    /// Maximum reprojection error (normalized units) when validating a
    /// triangulated point.
    pub max_reprojection_error: f64,
    /// X84 cutoff multiplier: after a Huber warm-start, free-point (feature) observations whose
    /// residual exceeds `median + x84_k·1.4826·MAD` are dropped before the final Cauchy pass. `2.5`
    /// is the standard X84 value; fixed board/tag corners (the gauge) are never dropped.
    pub x84_k: f64,
}

impl CalibConfig {
    /// Config with flux-derived defaults for the given tag size (metres).
    pub fn new(tag_size_m: f64) -> Self {
        Self {
            tag_size_m,
            max_iterations: 40,
            robust_scale_sq: (0.01f32).powi(2),
            min_parallax_deg: 0.2,
            max_reprojection_error: 0.01,
            x84_k: 2.5,
        }
    }
}

/// Tunable parameters for [`crate::reconstruct`].
///
/// Split from [`CalibConfig`]: incremental SfM and rig calibration share a solver core but not a
/// parameter set, and the priors below are meaningless for a rig (its views are simultaneous and
/// unordered, and its cameras are not all upright). The two structs duplicate the handful of fields
/// that genuinely apply to both rather than nest a "common" struct.
///
/// Note: `robust_scale_sq`, `min_parallax_deg`, and `max_reprojection_error`
/// live in **normalized** image coordinates because bundle adjustment runs on
/// an identity pinhole (per-camera intrinsics are folded into the observations).
///
/// Every floating-point field must be finite, or [`crate::reconstruct`] returns an error that names
/// it. Two fields differ: [`Self::tag_size_m`] counts a non-finite size as unset, and
/// [`Self::robust_scale_sq`] accepts infinity.
pub struct ReconstructionConfig {
    /// Side length in metres of the tag passed to [`crate::reconstruct`] as the scale bar.
    ///
    /// Anything but a finite, positive length (`0.0`, a negative value, NaN, infinity) means unset:
    /// the map is then [`ScaleSource::UpToScale`], tag or no tag. A length so extreme that the scaled
    /// map would leave the range of `f64` counts as unset too.
    pub tag_size_m: f64,
    /// Maximum bundle-adjustment LM iterations.
    pub max_iterations: usize,
    /// Squared Huber scale (normalized units). `(0.01)^2` ≈ 5 px at focal 500.
    ///
    /// Infinity, zero or a negative value turns the robust loss off (plain least squares). NaN is an
    /// error.
    pub robust_scale_sq: f32,
    /// Minimum parallax (degrees) for a triangulated free point.
    pub min_parallax_deg: f64,
    /// Maximum reprojection error (normalized units) when validating a
    /// triangulated point.
    pub max_reprojection_error: f64,
    /// Relative standard deviation of the per-observation metric depth priors passed to
    /// [`crate::reconstruct`], as `σ = depth_prior_rel_sigma · d`. **`0.0` (the default) disables
    /// depth entirely**; `0.15` trusts a monocular depth network to ~15%.
    ///
    /// Depth is what makes a monocular reconstruction metric without a fiducial and — pinning every
    /// segment of the chain rather than one global average — what stops scale drifting along a
    /// no-revisit walkthrough. Deflated into reprojection units; see `sfm.rs::depth_fields`.
    pub depth_prior_rel_sigma: f64,
    /// Re-gauge each view's depth priors by its OWN fitted scale before bundle adjustment, instead
    /// of trusting a single global scale. `true` by default; inert unless
    /// [`Self::depth_prior_rel_sigma`] is non-zero and depths are supplied.
    ///
    /// Learned depth is not gauge-stable frame to frame, and on forward motion a per-frame scale
    /// error is indistinguishable from along-axis translation — so one global scale hands every
    /// wander of the network to the trajectory. See `sfm.rs::fit_depth_scales`.
    pub depth_per_keyframe_scale: bool,
    /// Standard deviation (unit-vector units) of a per-view prior pulling each camera's image-up
    /// toward world up. **`0.0` (the default) disables it** — rig cameras are not all upright, so
    /// this must stay off for rig calibration.
    ///
    /// On handheld walkthrough video with no revisits it is the only observation of global
    /// orientation the capture carries. `0.25` tolerates ~14° of genuine hand tilt at 1σ.
    pub up_prior_sigma: f64,
    /// Constant-velocity motion-prior sigma over consecutive registered triplets. **`0.0` (the
    /// default) disables it.**
    ///
    /// The value is the sigma of the translation norm-RATIO residual (unitless — see
    /// [`kornia_3d::ba::BaMotionPrior`]); the angular sigma is half of it, in radians. `0.1`
    /// tolerates ~10% deviation from constant velocity at 1σ. Only meaningful when view indices are
    /// TIME-ORDERED, which is why it is off for a rig.
    pub motion_prior_sigma: f64,
    /// Absolute PnP inlier count required to register a view (COLMAP's
    /// `abs_pose_min_num_inliers`). Default `30`.
    ///
    /// PnP-RANSAC succeeds whenever it finds *a* consensus, and a thin registration is not a
    /// self-correcting mistake: new points are triangulated FROM the bad pose and then feed the
    /// next view's PnP. Set to `0` for the pre-gate behaviour of accepting any successful PnP.
    pub min_registration_inliers: usize,
    /// Refine a global focal scale plus radial/tangential distortion against the reconstruction,
    /// alternating with bundle adjustment. **`false` by default**; leave it off when the intrinsics
    /// are calibrated.
    ///
    /// For guessed intrinsics (a FOV sweep, `k1` assumed zero on an ultra-wide) the error bends the
    /// whole reconstruction in a way no reprojection residual reveals. The fit is reported on
    /// [`Reconstruction::camera_correction`] and a second BA re-settles the geometry against it.
    pub refine_intrinsics: bool,
    /// Factorise bundle adjustment's reduced camera system SPARSELY. **`true` by default**, which
    /// is right for anything this entry point reconstructs.
    ///
    /// The reduced system is `6P x 6P`, and two cameras occupy a nonzero 6x6 block only if they
    /// share a point. On a walkthrough, cameras a few hundred frames apart share nothing, so the
    /// dense path pays `O(dim^2)` memory and `O(dim^3)` factorisation for structure that is not
    /// there. Measured on a sequential synthetic, 10 LM iterations, same cost to 5 significant
    /// figures and the same iteration count either way:
    ///
    /// | views | dense | sparse |
    /// |---|---|---|
    /// | 100 | 0.11 s | 0.02 s |
    /// | 300 | 1.20 s | 0.08 s |
    /// | 600 | 8.34 s | **0.13 s** |
    ///
    /// The gap widens with camera count — dense grows roughly cubically, sparse roughly linearly —
    /// and sparse was never slower, down to 8 views. Turn it OFF only for a genuine RIG, where
    /// every camera sees the same subject, the block pattern really is dense, and the sparse
    /// bookkeeping is overhead with nothing to save. [`crate::CalibConfig`]'s rig path is
    /// unaffected: this flag only reaches [`crate::reconstruct`].
    pub sparse_reduced_system: bool,
    /// Re-admit observations the reprojection filter removed, once the poses that condemned them
    /// have improved (COLMAP's `CompleteTracks`). **`true` by default.**
    ///
    /// Filtering judges a sighting against the geometry of the moment, and the first filter fires
    /// three cameras in — so without this a sighting rejected against an early, raw PnP pose is
    /// gone for the rest of the run even after the solve that would have vindicated it, and track
    /// length erodes monotonically over a long capture. Costs one retained copy of the original
    /// observations.
    pub complete_tracks: bool,
    /// Called after each view is registered, as `(registered_so_far, total_views)`. `None` by
    /// default.
    pub progress: Option<std::sync::Arc<dyn Fn(usize, usize) + Send + Sync>>,
}

impl ReconstructionConfig {
    /// Config with flux-derived defaults for the given tag size (metres).
    ///
    /// Every prior defaults to off, so none of them touches a solve unless a caller opts in. The
    /// one exception is [`Self::min_registration_inliers`], which defaults to COLMAP's `30` rather
    /// than `0`: views whose PnP found only a handful of inliers are now refused where they were
    /// previously admitted. Set it to `0` for the old behaviour.
    pub fn new(tag_size_m: f64) -> Self {
        Self {
            tag_size_m,
            max_iterations: 40,
            robust_scale_sq: (0.01f32).powi(2),
            min_parallax_deg: 0.2,
            max_reprojection_error: 0.01,
            depth_prior_rel_sigma: 0.0,
            depth_per_keyframe_scale: true,
            up_prior_sigma: 0.0,
            motion_prior_sigma: 0.0,
            min_registration_inliers: 30,
            refine_intrinsics: false,
            sparse_reduced_system: true,
            complete_tracks: true,
            progress: None,
        }
    }

    /// Adjust the defaults for **sequential capture** — video, or any walkthrough where consecutive
    /// views are close together.
    ///
    /// ```
    /// # use kornia_calib::ReconstructionConfig;
    /// let cfg = ReconstructionConfig::new(0.0).sequential();
    /// assert!(cfg.min_parallax_deg < ReconstructionConfig::new(0.0).min_parallax_deg);
    /// assert!(cfg.max_iterations > ReconstructionConfig::new(0.0).max_iterations);
    /// assert_eq!(cfg.motion_prior_sigma, 0.0); // NOT armed — see the note below
    /// ```
    ///
    /// # Why the general defaults are wrong for video
    ///
    /// The bootstrap pair is chosen by MOST SHARED TRACKS. For a rig of cameras pointed at a common
    /// subject that is a good proxy for a well-conditioned pair. For forward-motion video it picks
    /// two ADJACENT frames — which is the pair with the smallest baseline in the whole sequence,
    /// because adjacency is exactly what maximises shared tracks.
    ///
    /// [`Self::min_parallax_deg`] then gates every triangulation from that pair. At a general-purpose
    /// threshold most of them fall below it, the seed cloud comes back near-empty, and the growth
    /// loop finds no unplaced camera sharing enough triangulated points to register — so it exits on
    /// its first iteration and the solve fails with `NoFreeVariables`, having placed only the anchor.
    /// Measured downstream on a 459-keyframe phone walkthrough, and reproduced at 120 keyframes.
    ///
    /// The gate is not wrong in general — small-parallax points genuinely have unconstrained depth.
    /// It is wrong *for the bootstrap*, where the alternative to an ill-conditioned point cloud is
    /// no point cloud at all. Registration only needs a scaffold good enough to place the next
    /// camera; bundle adjustment refines it afterwards, and a caller that wants a clean OUTPUT cloud
    /// should filter by triangulation angle at the point it consumes [`Reconstruction::points`],
    /// which is a separate decision from what the solver may register against.
    ///
    /// # What else changes, and why only these
    ///
    /// [`Self::max_iterations`] 40 -> 100. The 40 is sized for rig calibration — a handful of
    /// cameras and a few hundred points. A video solve carries hundreds of poses and tens of
    /// thousands of points and is still descending when a 40-iteration cap lands; an
    /// under-converged BA reads as a smeared cloud no matter how good the correspondences were.
    ///
    /// [`Self::motion_prior_sigma`] is deliberately LEFT OFF, despite being the one prior whose
    /// semantics require sequential input. Arming it at 0.1 was measured to BEND a variable-speed
    /// trajectory: on a walk that accelerates and then pauses, the disarmed solve recovers the
    /// segment lengths exactly while the armed one overshoots one segment by 85%
    /// (`sequential_preset_does_not_bend_a_variable_speed_walk`). A constant-velocity prior is a
    /// statement about the capture, not about sequentiality, and a preset cannot know whether the
    /// operator walked at a constant pace. Callers who know their capture is smooth should set it
    /// themselves.
    ///
    /// The 0.05 is a floor in principle, not in practice: `TriangulationConfig`'s
    /// `max_midpoint_gap` is absolute in map units and independently rejects points whose two rays
    /// miss each other by more than it. Since sequential capture bootstraps on the smallest baseline
    /// in the sequence, scene depths are large in map units and that gate becomes binding around
    /// `noise/focal` — roughly 0.057 degrees at 1 px and focal 1000. Lowering `min_parallax_deg`
    /// further without raising `max_midpoint_gap` buys nothing on real, noisy input.
    ///
    /// Deliberately NOT set: [`Self::up_prior_sigma`]. "The camera was held roughly upright" is a
    /// property of HANDHELD capture, not of sequential capture — a drone or a robot-mounted camera
    /// is sequential and not upright. That one belongs to the caller.
    pub fn sequential(mut self) -> Self {
        self.min_parallax_deg = 0.05;
        self.max_iterations = 100;
        self
    }

    /// Adjust the defaults for **dense, low-noise video around a subject**.
    ///
    /// ```
    /// # use kornia_calib::ReconstructionConfig;
    /// let cfg = ReconstructionConfig::default().orbital();
    /// assert_eq!((cfg.min_parallax_deg, cfg.max_iterations), (0.05, 100));
    /// ```
    ///
    /// Sets the same thresholds as [`Self::sequential`]; every other field keeps its value.
    ///
    /// # When to use it
    ///
    /// When neighbouring frames see the subject less than the default 0.2 degrees apart and you cannot
    /// skip frames. The map is seeded from one of the view pairs that share the most tracks. Unless
    /// most tracks span the whole capture, those are neighbouring frames, however long the arc is. The
    /// default [`Self::min_parallax_deg`] can then reject every point of the seed, and the solve fails
    /// with `NoFreeVariables` or stops after a few views.
    ///
    /// # What can go wrong
    ///
    /// * Such frames barely constrain depth. With noisy points the map can be complete and still have
    ///   a wrong camera path, even with a low reprojection error. Skip frames if you can.
    /// * The threshold also applies to the scale tag. A tag seen with too little parallax for the
    ///   defaults can now set a wrong scale, and [`Reconstruction::scale`] still says
    ///   [`ScaleSource::Tag`]. What counts is the angle between the two registered views farthest
    ///   apart that see the tag.
    pub fn orbital(self) -> Self {
        self.sequential()
    }

    /// Adjust the defaults for a **rig**: fixed cameras with wide baselines on a shared subject.
    ///
    /// ```
    /// # use kornia_calib::ReconstructionConfig;
    /// let cfg = ReconstructionConfig::default().rig();
    /// assert_eq!((cfg.min_parallax_deg, cfg.max_iterations), (0.5, 40));
    /// ```
    ///
    /// Raises [`Self::min_parallax_deg`] from 0.2 to 0.5, because wide baselines can afford to drop
    /// the points whose depth they barely constrain. [`Self::max_iterations`] is the default 40, set
    /// here so that `rig()` also overrides a preset applied before it. Every other field keeps its
    /// value. That includes [`Self::sparse_reduced_system`], a speed setting you may turn off for a
    /// rig.
    ///
    /// # When not to use it
    ///
    /// * Neighbouring cameras see the subject less than 0.5 degrees apart, as in narrow stereo or with
    ///   a far subject. The seed can lose all its points, and the solve fails with `NoFreeVariables`.
    /// * A camera shares only distant points with the others. Without those points it stays
    ///   unregistered.
    ///
    /// # What it costs
    ///
    /// * Distant background seen only by two neighbouring cameras is dropped from the map.
    /// * A scale tag seen at 0.2 to 0.5 degrees by the two registered cameras farthest apart that see
    ///   it sets the scale under the defaults, but leaves the map [`ScaleSource::UpToScale`] here.
    ///   Check [`Reconstruction::scale`], or lower the threshold after calling `rig()`.
    pub fn rig(mut self) -> Self {
        self.min_parallax_deg = 0.5;
        self.max_iterations = 40;
        self
    }
}

impl Default for ReconstructionConfig {
    /// [`Self::new`] with no tag size: the map is up to scale unless [`Self::tag_size_m`] is set.
    fn default() -> Self {
        Self::new(0.0)
    }
}

/// Per-camera pose covariance + observability, conditional on fixed intrinsics + fixed target
/// geometry. Computed from each camera's fixed-point (board/gauge) reprojections.
#[derive(Debug, Clone)]
pub struct CameraStats {
    /// Camera index.
    pub camera: usize,
    /// Did this camera observe the target (get a pose)?
    pub registered: bool,
    /// Number of fixed-point observations used for the covariance.
    pub num_obs: usize,
    /// This camera's reprojection RMS in **pixels** over its fixed-point observations (`-1` if none).
    pub reproj_rmse_px: f64,
    /// Rotation standard deviation (**degrees**): √trace of the rotation covariance block. `∞` if
    /// unregistered / under-constrained.
    pub rot_sigma_deg: f64,
    /// Translation standard deviation (**metres**): √trace of the translation covariance block.
    pub trans_sigma_m: f64,
    /// Smallest eigenvalue of the non-dimensionalized pose Hessian. Near zero ⇒ an **unobservable**
    /// DOF (e.g. the in-plane tilt a single planar tag cannot fix). Larger ⇒ better constrained.
    /// `None` when there is no Hessian to analyse — an unregistered camera, or the empirical
    /// (multi-shot) path whose uncertainty is a measured sample spread, not a linearized covariance.
    pub min_eigenvalue: Option<f64>,
    /// Eigenvector of `min_eigenvalue` — the weakest direction `[ωx,ωy,ωz, νx,νy,νz]` in the camera
    /// frame. `None` in the same cases as [`CameraStats::min_eigenvalue`].
    pub weakest_dof: Option<[f64; 6]>,
}

impl CameraStats {
    /// An entry for a camera with no usable pose covariance: unregistered, or too few fixed-point
    /// observations to form the `6×6` Hessian. All uncertainty fields are the "unknown" sentinels.
    pub(crate) fn unconstrained(camera: usize, registered: bool, num_obs: usize) -> Self {
        Self {
            camera,
            registered,
            num_obs,
            reproj_rmse_px: -1.0,
            rot_sigma_deg: f64::INFINITY,
            trans_sigma_m: f64::INFINITY,
            min_eigenvalue: None,
            weakest_dof: None,
        }
    }
}

/// Result of a multi-camera extrinsic calibration.
#[derive(Debug, Clone)]
pub struct RigCalibration {
    /// Per-camera pose `T_world_cam` (camera optical frame → world). `None`
    /// for a camera that did not observe the reference tag. World frame = the
    /// reference tag's frame.
    pub poses: Vec<Option<Pose3d>>,
    /// Id of the tag chosen as the world/gauge anchor, for the tag and board producers.
    ///
    /// On the feature/SfM path ([`crate::reconstruct`]) the world frame is the bootstrap view's
    /// and the tag only fixes scale, so this names the scale bar rather than a gauge anchor.
    /// `0` doubles as "no tag", which collides with a real tag id -- see
    /// [`ScaleSource`] and the `From<Reconstruction>` impl.
    pub reference_tag_id: u16,
    /// Final reprojection RMS in **pixels** (each residual scaled by its own
    /// camera's focal). `-1.0` if no valid observation remained.
    pub reproj_rmse_px: f64,
    /// Per-camera covariance + observability (one entry per camera; see [`CameraStats`]).
    pub per_camera: Vec<CameraStats>,
}

/// A reconstructed world point and the input track it came from.
///
/// One struct rather than parallel `points` / `point_track_id` vectors, so the pairing cannot come
/// apart: there is no length to keep in sync and no way to reorder one without the other. The
/// track id is what lets a caller carry its own per-track data -- descriptors, colours, semantic
/// labels -- onto the map without re-matching.
#[derive(Debug, Clone, Copy)]
pub struct Point {
    /// Position in the world frame, after bundle adjustment and after metric scaling when the
    /// reconstruction's [`ScaleSource`] is [`ScaleSource::Tag`].
    pub position: Vec3F64,
    /// Index of the input track this point was reconstructed from.
    pub track_id: usize,
}

/// One image measurement that survived into the final solve: view `view` saw point `point` at
/// pixel `pixel`.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    /// Index into [`Reconstruction::views`].
    pub view: usize,
    /// Index into [`Reconstruction::points`].
    pub point: usize,
    /// Raw image pixel, in the same convention the input tracks used.
    pub pixel: Vec2F64,
}

/// How the reconstruction's metric scale was fixed.
///
/// A feature-only reconstruction is determined up to a similarity, so the scale has to come from
/// somewhere outside the images. Reporting WHICH is not cosmetic: a caller that mistakes an
/// up-to-scale map for a metric one gets distances that are self-consistent and wrong.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScaleSource {
    /// A tag of known side length anchored the scale; [`Reconstruction::points`] are in metres.
    Tag {
        /// Id of the tag used as the metric anchor.
        id: u16,
        /// Its known side length, in metres.
        size_m: f64,
    },
    /// No metric anchor was available. Poses and points are consistent with each other but carry
    /// an arbitrary global scale.
    UpToScale,
}

/// Where an incremental reconstruction spent its time, and what each maintenance pass actually did.
///
/// Exists because the alternative is inferring both from aggregates, and that has a poor record:
/// a solve measured at 2h04 turned out to be only 18% bundle adjustment, and a newly added track
/// merge was assumed to be working because the map looked different — while the point count moved
/// the WRONG WAY, which is what "it never fired" looks like from outside. Counters, not guesses.
///
/// Seconds are wall-clock and overlap nothing: each pass is timed where it runs.
#[derive(Debug, Clone, Default)]
pub struct SfmStats {
    /// Views registered by PnP.
    pub registered: usize,
    /// Seconds in triangulation, including every retriangulation round.
    pub triangulate_secs: f64,
    /// Points dropped by the reprojection filter.
    pub filtered_points: usize,
    /// Seconds in `filter_points`.
    pub filter_secs: f64,
    /// Observations re-admitted by track completion.
    pub completed_obs: usize,
    /// Seconds in `complete_tracks`.
    pub complete_secs: f64,
}

/// A feature-based reconstruction: the map, not just the cameras.
///
/// The solver computes all of this; the earlier API threw most of it away to return a
/// [`RigCalibration`]. That is the right shape for rig calibration, where the cameras ARE the
/// answer, and the wrong one for mapping, where the points, the correspondence between tracks and
/// points, and the surviving observations are the answer. Downstream code needing the map had to
/// re-derive it or fork; [`reconstruct`](crate::reconstruct) returns it.
///
/// [`RigCalibration`] remains reachable via `From` for the rig-calibration use case.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Reconstruction {
    /// Per-view pose `T_world_cam` (camera optical frame → world). `None` for a view that could
    /// not be registered.
    pub views: Vec<Option<Pose3d>>,
    /// Reconstructed world points, each carrying the input track it came from. Published in
    /// ascending track order, so two runs over identical input agree.
    pub points: Vec<Point>,
    /// The observations that survived into the final solve. At most the input observation count,
    /// and usually fewer: tracks that never triangulated, and views that never registered,
    /// contribute none — and individual sightings whose reprojection the solve could not reconcile
    /// are filtered out even from tracks that did triangulate in views that did register. Never
    /// assume equality with the input count, and do not size a per-input-observation array from it.
    pub observations: Vec<Observation>,
    /// Where the solve spent its time and what each maintenance pass did. See [`SfmStats`].
    pub stats: SfmStats,
    /// Final reprojection RMS in pixels, or `-1.0` if no valid observation remained.
    pub reproj_rmse_px: f64,
    /// Per-view covariance + observability, one entry per input view.
    pub per_view: Vec<CameraStats>,
    /// Where the metric scale came from -- see [`ScaleSource`].
    pub scale: ScaleSource,
    /// Intrinsics correction the solve FITTED, as `(gamma, k1, k2, p1, p2)`. `None` when
    /// [`ReconstructionConfig::refine_intrinsics`] was off, the fit was singular, or it landed
    /// outside its sanity bounds.
    ///
    /// Load-bearing output, not telemetry: refinement applies itself by rewriting the NORMALIZED
    /// observations in place, leaving the caller's camera model at its original guess — a caller
    /// that stores that guess alongside these poses records a camera that did not produce them.
    ///
    /// `gamma` scales normalized coordinates, so it INVERTS into focal length:
    /// `fx_true = fx_assumed / gamma`. The distortion terms are OpenCV's, to be applied to the
    /// assumed camera's existing model.
    pub camera_correction: Option<(f64, f64, f64, f64, f64)>,
}

impl From<Reconstruction> for RigCalibration {
    /// Keep only what rig calibration needs. Lossy by construction, and in two ways worth stating.
    ///
    /// The obvious one: the points, the track correspondence and the observations are dropped.
    ///
    /// The consequential one: [`ScaleSource`] collapses into a bare `reference_tag_id`, using `0`
    /// to mean "no tag". `0` is a VALID tag id, so a `RigCalibration` consumer cannot distinguish
    /// "metric, anchored by tag 0" from "up to scale, no tag involved" -- the exact ambiguity
    /// `ScaleSource` exists to remove. Keep the [`Reconstruction`] if that distinction matters.
    ///
    /// Note also that on the feature/SfM path the world frame is the bootstrap view's, not the
    /// tag's: the tag is a scale bar, so `reference_tag_id` names a tag that fixed the metric
    /// rather than one that anchored the gauge.
    fn from(r: Reconstruction) -> Self {
        RigCalibration {
            poses: r.views,
            reference_tag_id: match r.scale {
                ScaleSource::Tag { id, .. } => id,
                ScaleSource::UpToScale => 0,
            },
            reproj_rmse_px: r.reproj_rmse_px,
            per_camera: r.per_view,
        }
    }
}

impl RigCalibration {
    /// Re-express every camera pose so the `reference` camera's frame becomes
    /// the world origin, optionally pre-multiplied by a world `gauge` (e.g. a
    /// z-up re-gauging). Returns `T_world'_cam` per camera, `None` where the
    /// camera was not solved.
    ///
    /// `world' = gauge ∘ T_ref⁻¹`, so `poses[reference]` maps to `gauge`
    /// (identity when `gauge` is `None`).
    pub fn rebased(
        &self,
        reference: usize,
        gauge: Option<Pose3d>,
    ) -> Result<Vec<Option<Pose3d>>, CalibError> {
        let ref_pose = self
            .poses
            .get(reference)
            .copied()
            .flatten()
            .ok_or(CalibError::ReferenceNotSolved(reference))?;
        let g = gauge.unwrap_or(Pose3d::IDENTITY);
        let ref_inv = ref_pose.inverse();
        Ok(self
            .poses
            .iter()
            .map(|p| p.as_ref().map(|pc| g.compose(&ref_inv.compose(pc))))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assert that `got` and `want` agree on every field the presets leave alone.
    ///
    /// The pattern has no `..`, so a new field does not compile until it is listed here, and the
    /// unused-variable lint fires until it is compared.
    fn assert_same_outside_presets(got: ReconstructionConfig, want: ReconstructionConfig) {
        let ReconstructionConfig {
            min_parallax_deg: _,
            max_iterations: _,
            tag_size_m,
            robust_scale_sq,
            max_reprojection_error,
            depth_prior_rel_sigma,
            depth_per_keyframe_scale,
            up_prior_sigma,
            motion_prior_sigma,
            min_registration_inliers,
            refine_intrinsics,
            sparse_reduced_system,
            complete_tracks,
            progress,
        } = got;
        assert_eq!(tag_size_m, want.tag_size_m);
        assert_eq!(robust_scale_sq, want.robust_scale_sq);
        assert_eq!(max_reprojection_error, want.max_reprojection_error);
        assert_eq!(depth_prior_rel_sigma, want.depth_prior_rel_sigma);
        assert_eq!(depth_per_keyframe_scale, want.depth_per_keyframe_scale);
        assert_eq!(up_prior_sigma, want.up_prior_sigma);
        assert_eq!(motion_prior_sigma, want.motion_prior_sigma);
        assert_eq!(min_registration_inliers, want.min_registration_inliers);
        assert_eq!(refine_intrinsics, want.refine_intrinsics);
        assert_eq!(sparse_reduced_system, want.sparse_reduced_system);
        assert_eq!(complete_tracks, want.complete_tracks);
        assert_eq!(progress.is_some(), want.progress.is_some());
    }

    /// A config whose every field differs from the default.
    fn customised() -> ReconstructionConfig {
        ReconstructionConfig {
            tag_size_m: 0.16,
            max_iterations: 7,
            robust_scale_sq: 0.5,
            min_parallax_deg: 3.0,
            max_reprojection_error: 0.02,
            depth_prior_rel_sigma: 0.15,
            depth_per_keyframe_scale: false,
            up_prior_sigma: 0.25,
            motion_prior_sigma: 0.1,
            min_registration_inliers: 12,
            refine_intrinsics: true,
            sparse_reduced_system: false,
            complete_tracks: false,
            progress: Some(std::sync::Arc::new(|_, _| {})),
        }
    }

    type Preset = fn(ReconstructionConfig) -> ReconstructionConfig;

    /// Each preset with the `(min_parallax_deg, max_iterations)` it documents.
    const PRESETS: [(Preset, (f64, usize)); 3] = [
        (ReconstructionConfig::sequential, (0.05, 100)),
        (ReconstructionConfig::orbital, (0.05, 100)),
        (ReconstructionConfig::rig, (0.5, 40)),
    ];

    #[test]
    fn a_preset_changes_only_its_two_thresholds() {
        for (preset, _) in PRESETS {
            assert_same_outside_presets(
                preset(ReconstructionConfig::default()),
                ReconstructionConfig::default(),
            );
            // What the caller set before the preset survives it.
            assert_same_outside_presets(preset(customised()), customised());
        }
    }

    #[test]
    fn a_preset_sets_both_thresholds_whatever_ran_before_it() {
        for (preset, want) in PRESETS {
            let mut starts = vec![ReconstructionConfig::default(), customised()];
            starts.extend(PRESETS.map(|(earlier, _)| earlier(ReconstructionConfig::default())));
            for start in starts {
                let got = preset(start);
                assert_eq!((got.min_parallax_deg, got.max_iterations), want);
            }
        }
    }

    #[test]
    fn default_is_new_without_a_tag_size() {
        let got = ReconstructionConfig::default();
        let want = ReconstructionConfig::new(0.0);
        assert_eq!(got.tag_size_m, 0.0);
        assert_eq!(got.min_parallax_deg, want.min_parallax_deg);
        assert_eq!(got.max_iterations, want.max_iterations);
        assert_same_outside_presets(got, want);
    }
}
