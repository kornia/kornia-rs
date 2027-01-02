use super::{
    calc_optical_flow_pyr_lk_with_pyramids, LkPyramid, PyrLKError, PyrLKParams, PyrLKResult,
};

/// Forward tracks and their round-trip distances, in input order.
#[derive(Debug, Clone)]
pub struct PyrLKForwardBackwardResult {
    /// The unfiltered forward result, including its original status and tracking error.
    pub forward: PyrLKResult,
    /// Euclidean distance in pixels from each starting point to its backward
    /// estimate, or [`f32::INFINITY`] if either pass failed.
    pub round_trip_error: Vec<f32>,
}

/// Tracks `prev_pts` from `prev` to `next` and back on the CPU.
///
/// The backward pass starts at the forward positions without an initial
/// guess, so the original points do not bias the return estimates.
///
/// # Arguments
///
/// * `prev`, `next` - Previous and next pyramids. Call [`LkPyramid::compute_gradients`]
///   on both after their last build or rebuild.
/// * `prev_pts` - Previous frame points in pixels, as `[x, y]` pairs.
/// * `params` - LK settings for both passes, with `use_initial_flow` disabled.
///
/// # Returns
///
/// The unchanged forward result and one round-trip distance per point.
/// Threshold these distances to select consistent tracks without rerunning LK.
///
/// # Errors
///
/// Returns the errors of [`calc_optical_flow_pyr_lk_with_pyramids`] in either
/// direction, including [`PyrLKError::InvalidPrecomputedLevels`] if either
/// pyramid lacks gradients and [`PyrLKError::InitialFlowMissing`] if
/// `params.use_initial_flow` is set.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::optical_flow_pyr_lk::{
///     build_lk_pyramid, calc_optical_flow_pyr_lk_forward_backward, PyrLKParams,
/// };
///
/// let params = PyrLKParams::default();
/// let mut frame = Image::<f32, 1>::from_size_val(ImageSize { width: 64, height: 48 }, 0.0)?;
/// frame.as_slice_mut()[24 * 64 + 32] = 255.0;
/// let mut pyramid = build_lk_pyramid(&frame, params.max_level)?;
/// pyramid.compute_gradients()?;
/// let result = calc_optical_flow_pyr_lk_forward_backward(
///     &pyramid, &pyramid, &[[32.0, 24.0]], &params,
/// )?;
/// assert!(result.round_trip_error[0] <= 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn calc_optical_flow_pyr_lk_forward_backward(
    prev: &LkPyramid,
    next: &LkPyramid,
    prev_pts: &[[f32; 2]],
    params: &PyrLKParams,
) -> Result<PyrLKForwardBackwardResult, PyrLKError> {
    let forward = calc_optical_flow_pyr_lk_with_pyramids(prev, next, prev_pts, None, params)?;
    let backward =
        calc_optical_flow_pyr_lk_with_pyramids(next, prev, &forward.next_pts, None, params)?;

    // Reuse the backward pass's per-point error buffer.
    let mut round_trip_error = backward.error;
    for (i, &[x, y]) in prev_pts.iter().enumerate() {
        round_trip_error[i] = if forward.status[i] == 1 && backward.status[i] == 1 {
            let [u, v] = backward.next_pts[i];
            (u - x).hypot(v - y)
        } else {
            f32::INFINITY
        };
    }
    Ok(PyrLKForwardBackwardResult {
        forward,
        round_trip_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical_flow_pyr_lk::{
        build_lk_pyramid,
        pyramid_tests::{assert_same_result, texture},
    };

    #[test]
    fn translated_tracks_match_two_unseeded_passes() -> Result<(), PyrLKError> {
        let params = PyrLKParams {
            max_level: 1,
            ..Default::default()
        };
        let mut prev = build_lk_pyramid(&texture(160, 120, 0.0, 0.0)?, params.max_level)?;
        let mut next = build_lk_pyramid(&texture(160, 120, 2.6, -1.7)?, params.max_level)?;
        prev.compute_gradients()?;
        next.compute_gradients()?;
        let pts = [[48.0, 48.0], [f32::NAN, 60.0], [94.3, 61.8]];
        let result = calc_optical_flow_pyr_lk_forward_backward(&prev, &next, &pts, &params)?;
        let forward = calc_optical_flow_pyr_lk_with_pyramids(&prev, &next, &pts, None, &params)?;
        let back =
            calc_optical_flow_pyr_lk_with_pyramids(&next, &prev, &forward.next_pts, None, &params)?;
        assert_same_result(&result.forward, &forward);
        assert_eq!(forward.status, [1, 0, 1]);
        assert_eq!(result.round_trip_error.len(), pts.len());
        assert_eq!(result.round_trip_error[1], f32::INFINITY);
        for i in [0, 2] {
            let [x, y] = pts[i];
            let [u, v] = back.next_pts[i];
            let distance = (u - x).hypot(v - y);
            assert!(distance < 0.1);
            assert_eq!(result.round_trip_error[i], distance);
        }
        Ok(())
    }

    #[test]
    fn occlusion_can_fail_either_pass() -> Result<(), PyrLKError> {
        let params = PyrLKParams {
            max_level: 0,
            // Keep the fully occluded window inside the flat region.
            max_iter: 1,
            ..Default::default()
        };
        let mut frame = texture(160, 120, 0.0, 0.0)?;
        let mut prev = build_lk_pyramid(&frame, 0)?;
        for row in frame.as_slice_mut().chunks_exact_mut(160) {
            row[80..].fill(128.0);
        }
        let mut next = build_lk_pyramid(&frame, 0)?;
        prev.compute_gradients()?;
        next.compute_gradients()?;
        let pts = [[40.0, 60.0], [80.0, 60.0], [120.0, 60.0]];
        for (a, b, status) in [(&prev, &next, 1), (&next, &prev, 0)] {
            let result = calc_optical_flow_pyr_lk_forward_backward(a, b, &pts, &params)?;
            assert_eq!(result.forward.status, [1, 1, status]);
            assert_eq!(result.round_trip_error[0], 0.0);
            // Both passes succeed at the boundary, but the track is inconsistent.
            let boundary = result.round_trip_error[1];
            assert!(boundary.is_finite() && boundary > 1.0);
            assert_eq!(result.round_trip_error[2], f32::INFINITY);
        }
        Ok(())
    }

    #[test]
    fn empty_input_still_requires_both_gradients_and_no_initial_flow() -> Result<(), PyrLKError> {
        let mut params = PyrLKParams::default();
        let image = texture(64, 48, 0.0, 0.0)?;
        let mut ready = build_lk_pyramid(&image, params.max_level)?;
        ready.compute_gradients()?;
        let missing = build_lk_pyramid(&image, params.max_level)?;
        for (a, b) in [(&ready, &missing), (&missing, &ready)] {
            assert!(matches!(
                calc_optical_flow_pyr_lk_forward_backward(a, b, &[], &params),
                Err(PyrLKError::InvalidPrecomputedLevels {
                    grad_x_levels: 0,
                    grad_y_levels: 0,
                    ..
                })
            ));
        }
        let result = calc_optical_flow_pyr_lk_forward_backward(&ready, &ready, &[], &params)?;
        assert!(result.forward.status.is_empty());
        assert!(result.round_trip_error.is_empty());

        params.use_initial_flow = true;
        assert!(matches!(
            calc_optical_flow_pyr_lk_forward_backward(&ready, &ready, &[], &params),
            Err(PyrLKError::InitialFlowMissing)
        ));
        Ok(())
    }
}
