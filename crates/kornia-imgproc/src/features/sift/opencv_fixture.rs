//! OpenCV's SIFT on a small crop, and the check the CPU and CUDA pipelines are
//! held to against it.
//!
//! `tests/data/sift_opencv.bin` is written by `benches/opencv_sift_fixtures.py`:
//! `cv2.SIFT_create().detectAndCompute` with its defaults on a 97x73 crop of
//! `mh01_frame1.png`, which the file also stores. Both sides are odd, so the
//! halving into octave 1 truncates (97x73 to 48x36), and 10 keypoints lie in
//! octaves 1 and 2: a pipeline that rounds the halving up fails the check.
//!
//! The comparison uses tolerances, not bit equality: OpenCV's own keypoints
//! move by a few ULP between builds and platforms (compiler contraction, math
//! backends), and off aarch64 `magnitude` takes a real square root where
//! OpenCV's aarch64 build uses estimate instructions.

use std::io::Write;

use super::{SiftKeypoint, DESCR_LEN};

/// A keypoint matches when its octave and layer equal the reference's and its
/// position and angle are this close. On aarch64 the pipeline is within
/// 1.2e-4 px and 1.2e-4 degrees of OpenCV 5.0.
const POS_TOL_PX: f32 = 0.01;
const ANGLE_TOL_DEG: f32 = 0.1;
/// Relative size and response error allowed on a matched keypoint (measured:
/// below 2e-5).
const SCALAR_REL_TOL: f32 = 1e-3;
/// L2 distance between matched descriptors, relative to the reference's norm.
/// One quantisation level on one bin is about 2e-3, the worst on aarch64; this
/// is five, and a 1% scale error (`INT_DESCR_FCTR` 512 -> 507) fails it. It
/// is too loose to see a lost rounding (at most 0.5 per bin, about 1.1%), so
/// every value is also held to OpenCV's representation: a whole number in
/// `0..=255`.
const DESC_REL_TOL: f32 = 0.01;
/// Keypoints allowed to go unmatched on each side: reference keypoints with no
/// match, and returned keypoints that match none. Every measured run (aarch64,
/// x86_64, CUDA) has 0 on both; one leaves room for a borderline keypoint,
/// while a 6-pixel detection border (OpenCV's is 5) loses 2 and fails.
const MAX_UNMATCHED: usize = 1;

/// The crop and OpenCV's keypoints and descriptors for it.
pub(crate) struct OpencvSift {
    pub w: usize,
    pub h: usize,
    /// The crop's 8-bit values as `f32`, the input the pipelines take.
    pub image: Vec<f32>,
    pub keypoints: Vec<SiftKeypoint>,
    /// Row-major `keypoints.len() * DESCR_LEN`.
    pub descriptors: Vec<f32>,
}

/// Reads `tests/data/sift_opencv.bin`.
pub(crate) fn load() -> OpencvSift {
    let path = crate::test_fixtures::data_dir().join("sift_opencv.bin");
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());

    let (w, h) = (u32_at(0), u32_at(4));
    let image = b[8..8 + w * h].iter().map(|&v| v as f32).collect();
    let mut o = 8 + w * h;
    let n = u32_at(o);
    o += 4;
    let keypoints = (0..n)
        .map(|i| {
            let r = o + i * 24;
            SiftKeypoint {
                x: f32_at(r),
                y: f32_at(r + 4),
                size: f32_at(r + 8),
                angle: f32_at(r + 12),
                response: f32_at(r + 16),
                octave: i32::from_le_bytes(b[r + 20..r + 24].try_into().unwrap()),
            }
        })
        .collect();
    o += n * 24;
    let descriptors = (0..n * DESCR_LEN).map(|i| f32_at(o + 4 * i)).collect();
    assert_eq!(
        o + n * DESCR_LEN * 4,
        b.len(),
        "{}: trailing bytes",
        path.display()
    );
    OpencvSift {
        w,
        h,
        image,
        keypoints,
        descriptors,
    }
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    d.min(360.0 - d)
}

/// Asserts that `got` (keypoints and their row-major descriptors) reproduces
/// `want` within the tolerances above.
pub(crate) fn assert_close(got: &[SiftKeypoint], got_desc: &[f32], want: &OpencvSift, label: &str) {
    assert_eq!(
        got_desc.len(),
        got.len() * DESCR_LEN,
        "{label}: descriptor rows"
    );
    if let Some(i) = got_desc
        .iter()
        .position(|v| v.fract() != 0.0 || !(0.0..=255.0).contains(v))
    {
        panic!(
            "{label}: returned keypoint {} has descriptor value {}, not a whole number in 0..=255",
            i / DESCR_LEN,
            got_desc[i]
        );
    }

    let n_ref = want.keypoints.len();
    let mut used = vec![false; got.len()];
    let mut matched = 0usize;
    // Worst position (px), angle (degrees), relative size or response, and
    // relative descriptor distance over the matched keypoints.
    let (mut worst_pos, mut worst_angle, mut worst_scalar, mut worst_desc) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (i, r) in want.keypoints.iter().enumerate() {
        // Octave and layer; the packed sub-layer offset above them moves with
        // the refinement's last bits.
        let candidate = got
            .iter()
            .enumerate()
            .filter(|(j, g)| {
                !used[*j]
                    && (g.octave & 0xffff) == (r.octave & 0xffff)
                    && (g.x - r.x).hypot(g.y - r.y) <= POS_TOL_PX
                    && angle_diff(g.angle, r.angle) <= ANGLE_TOL_DEG
            })
            .min_by(|(_, a), (_, b)| {
                let da = (a.x - r.x).hypot(a.y - r.y);
                let db = (b.x - r.x).hypot(b.y - r.y);
                da.total_cmp(&db)
            });
        let Some((j, g)) = candidate else {
            continue;
        };
        used[j] = true;
        matched += 1;
        worst_pos = worst_pos.max((g.x - r.x).hypot(g.y - r.y));
        worst_angle = worst_angle.max(angle_diff(g.angle, r.angle));

        let rel = |a: f32, b: f32| (a - b).abs() / b.abs();
        assert!(
            rel(g.size, r.size) <= SCALAR_REL_TOL,
            "{label}: OpenCV keypoint {i} size {} against {}",
            g.size,
            r.size
        );
        assert!(
            rel(g.response, r.response) <= SCALAR_REL_TOL,
            "{label}: OpenCV keypoint {i} response {} against {}",
            g.response,
            r.response
        );
        worst_scalar = worst_scalar.max(rel(g.size, r.size).max(rel(g.response, r.response)));
        let gd = &got_desc[j * DESCR_LEN..(j + 1) * DESCR_LEN];
        let rd = &want.descriptors[i * DESCR_LEN..(i + 1) * DESCR_LEN];
        let dist = gd
            .iter()
            .zip(rd)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let norm = rd.iter().map(|a| a * a).sum::<f32>().sqrt();
        let desc_rel = dist / norm;
        assert!(
            desc_rel <= DESC_REL_TOL,
            "{label}: OpenCV keypoint {i} descriptor is {desc_rel} (relative L2) from the returned one"
        );
        worst_desc = worst_desc.max(desc_rel);
    }
    // Straight to stderr, which libtest does not capture, so CI logs show the
    // margins on every platform and backend that runs the gate.
    let _ = writeln!(
        std::io::stderr(),
        "  {label}: {} keypoints, {matched} of OpenCV's {n_ref} matched; worst {worst_pos:.1e} px, \
         {worst_angle:.1e} deg, {worst_scalar:.1e} relative size or response, \
         {worst_desc:.1e} descriptor",
        got.len()
    );
    assert!(
        n_ref - matched <= MAX_UNMATCHED,
        "{label}: only {matched} of OpenCV's {n_ref} keypoints matched"
    );
    assert!(
        got.len() - matched <= MAX_UNMATCHED,
        "{label}: {} of {} keypoints match none of OpenCV's",
        got.len() - matched,
        got.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenCV's own result passes: the baseline the changes below break.
    #[test]
    fn reference_passes() {
        let want = load();
        assert_close(
            &want.keypoints,
            &want.descriptors,
            &want,
            "checker self-test (reference)",
        );
    }

    /// Descriptors that lost their rounding: 0.25 per bin is about 0.6% of the
    /// norm, inside `DESC_REL_TOL`, so only the representation check sees it.
    #[test]
    #[should_panic(expected = "not a whole number in 0..=255")]
    fn rejects_unrounded_descriptors() {
        let want = load();
        let desc: Vec<f32> = want.descriptors.iter().map(|v| v + 0.25).collect();
        assert_close(
            &want.keypoints,
            &desc,
            &want,
            "checker self-test (unrounded)",
        );
    }

    /// One keypoint dropped and three spurious ones added: the count is off by
    /// two and all but one of the reference's keypoints match, so only the
    /// check on returned keypoints that match none sees it.
    #[test]
    #[should_panic(expected = "3 of 109 keypoints match none of OpenCV's")]
    fn rejects_spurious_keypoints() {
        let want = load();
        let mut keypoints = want.keypoints[1..].to_vec();
        let mut desc = want.descriptors[DESCR_LEN..].to_vec();
        for i in 0..3 {
            keypoints.push(SiftKeypoint {
                x: -10.0 - i as f32,
                ..want.keypoints[0]
            });
            desc.extend_from_slice(&want.descriptors[..DESCR_LEN]);
        }
        assert_close(&keypoints, &desc, &want, "checker self-test (spurious)");
    }
}
