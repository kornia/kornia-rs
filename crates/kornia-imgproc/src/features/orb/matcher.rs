use crate::features::r#match::hamming_row;

/// Configuration for ORB-style descriptor matching.
#[derive(Clone, Copy, Debug)]
pub struct OrbMatchConfig {
    /// Nearest-neighbor ratio for accepting matches.
    pub nn_ratio: f32,
    /// Maximum Hamming distance to accept a match.
    pub th_low: u32,
    /// Whether to apply orientation histogram consistency filtering.
    pub check_orientation: bool,
    /// Number of orientation histogram bins covering 360° (default `12`, i.e. 30° per bin).
    pub histo_length: usize,
}

impl Default for OrbMatchConfig {
    fn default() -> Self {
        Self {
            nn_ratio: 0.6,
            th_low: 50,
            check_orientation: true,
            histo_length: 12,
        }
    }
}

/// Match ORB descriptors using ORB-SLAM3-style logic (ratio test + optional orientation histogram).
/// Descriptors must be packed 32-byte arrays (256 bits).
///
/// # Arguments
///
/// * `angles1` - Query orientations in radians, one per descriptor.
/// * `desc1` - Query descriptors.
/// * `angles2` - Candidate orientations in radians, one per descriptor.
/// * `desc2` - Candidate descriptors.
/// * `config` - Distance, ratio and orientation histogram thresholds.
///
/// # Returns
///
/// `(query_index, candidate_index)` pairs in query order, keeping the earliest
/// candidate on a distance tie. The strict ratio test rejects zero-distance ties.
/// When `config.check_orientation` is enabled, orientation differences are binned
/// into `config.histo_length` bins across 360° and up to the three largest bins are
/// retained. The second and third largest bins are dropped when their match count is
/// below `(max_count as f32 * 0.1) as usize`, i.e. 10% of the largest bin's count
/// `max_count`, truncated to an integer. Matches with non-finite orientations (or
/// whose degree difference is non-finite) are dropped because their orientation
/// cannot be checked.
///
/// # Errors
///
/// This function does not return errors.
///
/// # Panics
///
/// Panics if either orientation slice does not match its descriptor count, or
/// if orientation filtering is enabled and `histo_length` is zero.
///
/// # Example
///
/// ```
/// use kornia_imgproc::features::{match_orb_descriptors, OrbMatchConfig};
/// let queries = [[0u8; 32]];
/// let candidates = [[0u8; 32], [255u8; 32]];
/// assert_eq!(match_orb_descriptors(&[0.0], &queries, &[0.0, 0.0], &candidates,
///     OrbMatchConfig::default()), vec![(0, 0)]);
/// ```
pub fn match_orb_descriptors(
    angles1: &[f32],
    desc1: &[[u8; 32]],
    angles2: &[f32],
    desc2: &[[u8; 32]],
    config: OrbMatchConfig,
) -> Vec<(usize, usize)> {
    assert_eq!(angles1.len(), desc1.len(), "angles1/desc1 length mismatch");
    assert_eq!(angles2.len(), desc2.len(), "angles2/desc2 length mismatch");
    assert!(
        !config.check_orientation || config.histo_length > 0,
        "histo_length must be non-zero when check_orientation is enabled"
    );

    if desc1.is_empty() || desc2.is_empty() {
        return Vec::new();
    }

    let mut matches: Vec<Option<usize>> = vec![None; desc1.len()];
    let mut rot_hist: Vec<Vec<usize>> = if config.check_orientation {
        vec![Vec::new(); config.histo_length]
    } else {
        Vec::new()
    };
    let factor = config.histo_length as f32 / 360.0;

    for i in 0..desc1.len() {
        let (best_j, best, second) = hamming_row::<32, true>(&desc1[i], desc2);

        if best <= config.th_low && (best as f32) < config.nn_ratio * (second as f32) {
            let j = best_j;
            if config.check_orientation {
                let rot = (angles1[i].to_degrees() - angles2[j].to_degrees()).rem_euclid(360.0);
                if rot.is_finite() {
                    let bin = ((rot * factor).round() as usize) % config.histo_length;
                    rot_hist[bin].push(i);
                    matches[i] = Some(j);
                }
            } else {
                matches[i] = Some(j);
            }
        }
    }

    if config.check_orientation {
        let (ind1, ind2, ind3) = three_maxima(&rot_hist);
        for (bin_idx, bin) in rot_hist.iter().enumerate() {
            if Some(bin_idx) == ind1 || Some(bin_idx) == ind2 || Some(bin_idx) == ind3 {
                continue;
            }
            for &i in bin {
                matches[i] = None;
            }
        }
    }

    let mut result = Vec::new();
    for (i, m) in matches.into_iter().enumerate() {
        if let Some(j) = m {
            result.push((i, j));
        }
    }
    result
}

/// Return the indices of the three largest histogram bins, discarding any that
/// fall below 10% of the largest bin.
fn three_maxima(histo: &[Vec<usize>]) -> (Option<usize>, Option<usize>, Option<usize>) {
    let mut ind1 = None;
    let mut ind2 = None;
    let mut ind3 = None;
    let mut max1 = 0usize;
    let mut max2 = 0usize;
    let mut max3 = 0usize;

    for (i, bin) in histo.iter().enumerate() {
        let s = bin.len();
        if s > max1 {
            max3 = max2;
            ind3 = ind2;
            max2 = max1;
            ind2 = ind1;
            max1 = s;
            ind1 = Some(i);
        } else if s > max2 {
            max3 = max2;
            ind3 = ind2;
            max2 = s;
            ind2 = Some(i);
        } else if s > max3 {
            max3 = s;
            ind3 = Some(i);
        }
    }

    if max2 < (max1 as f32 * 0.1) as usize {
        ind2 = None;
        ind3 = None;
    } else if max3 < (max1 as f32 * 0.1) as usize {
        ind3 = None;
    }

    (ind1, ind2, ind3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::hamming_distance;

    fn unique_descriptors(n: usize) -> Vec<[u8; 32]> {
        (0..n)
            .map(|i| {
                let mut d = [0u8; 32];
                d[0..4].copy_from_slice(&(i as u32).to_le_bytes());
                d[4..8].copy_from_slice(&(i as u32).wrapping_mul(0x9E37_79B9).to_le_bytes());
                d
            })
            .collect()
    }

    #[test]
    fn test_orb_match_orientation_histogram() {
        // Create 21 distinct descriptors: 20 inliers + 1 outlier.
        // Need enough inliers so that 10% threshold (20 * 0.1 = 2) filters the single outlier.
        const N: usize = 21;
        let mut desc1 = vec![[0u8; 32]; N];
        let mut desc2 = vec![[0u8; 32]; N];

        // Set different bytes to make descriptors distinguishable.
        for i in 0..N {
            desc1[i][i % 32] ^= 1 << (i % 8);
            desc1[i][(i + 1) % 32] = (i * 17) as u8; // Make them unique
            desc2[i][i % 32] ^= 1 << (i % 8);
            desc2[i][(i + 1) % 32] = (i * 17) as u8;
        }

        // Angles: first 20 in same bin, last 1 in different bin.
        let angles1 = vec![0.0f32; N];
        let mut angles2 = vec![0.0f32; N];
        angles2[N - 1] = 180.0_f32.to_radians(); // Outlier

        let config = OrbMatchConfig {
            nn_ratio: 0.9,
            th_low: 50,
            check_orientation: true,
            histo_length: 30,
        };

        let matches = match_orb_descriptors(&angles1, &desc1, &angles2, &desc2, config);
        // The outlier bin (1 match) should be removed because 1 < 20 * 0.1 = 2.
        // Expect 20 matches.
        assert_eq!(matches.len(), N - 1);
    }

    #[test]
    fn test_orb_match_default_config() {
        let cfg = OrbMatchConfig::default();
        assert_eq!(cfg.histo_length, 12);
        assert!(cfg.check_orientation);

        // Zero histo_length is allowed when orientation filtering is disabled.
        let desc1 = [[0u8; 32]];
        let desc2 = [[0u8; 32], [0xFFu8; 32]];
        let matches = match_orb_descriptors(
            &[0.0],
            &desc1,
            &[0.0, 0.0],
            &desc2,
            OrbMatchConfig {
                check_orientation: false,
                histo_length: 0,
                ..cfg
            },
        );
        assert_eq!(matches, vec![(0, 0)]);
    }

    #[test]
    #[should_panic(expected = "histo_length")]
    fn test_orb_match_zero_histo_length_panics() {
        let desc1 = [[0u8; 32]];
        let desc2 = [[0u8; 32], [0xFFu8; 32]];
        let _ = match_orb_descriptors(
            &[0.0],
            &desc1,
            &[0.0, 0.0],
            &desc2,
            OrbMatchConfig {
                check_orientation: true,
                histo_length: 0,
                ..Default::default()
            },
        );
    }

    #[test]
    fn test_orb_match_short_histo_length_bins_full_circle() {
        // 20 matches at +5°, 1 at 350°, 1 at 359°, 1 at 340°, 1 at 180°.
        let n = 24;
        let desc1 = unique_descriptors(n);
        let desc2 = desc1.clone();
        let mut angles1 = vec![5.0_f32.to_radians(); n];
        angles1[20] = 350.0_f32.to_radians();
        angles1[21] = 359.0_f32.to_radians();
        angles1[22] = 340.0_f32.to_radians();
        angles1[23] = 180.0_f32.to_radians();
        let angles2 = vec![0.0_f32; n];

        // For histo_length = 12 (30° bins, bin 0 boundary at 345°) and
        // histo_length = 10 (36° bins, bin 0 boundary at 342°):
        // 350° and 359° wrap into bin 0 and survive (22 inliers), while 340°
        // lands in the last bin (count 1 < 2) and 180° lands in the opposite
        // bin (count 1 < 2), so both are filtered out.
        for histo_length in [12, 10] {
            let matches = match_orb_descriptors(
                &angles1,
                &desc1,
                &angles2,
                &desc2,
                OrbMatchConfig {
                    histo_length,
                    ..Default::default()
                },
            );
            let expected: Vec<(usize, usize)> = (0..22).map(|i| (i, i)).collect();
            assert_eq!(matches, expected, "failed for histo_length={histo_length}");
        }

        // For histo_length = 1 (single 360° bin), every finite orientation lands
        // in bin 0 and all 24 matches are retained.
        let matches_single_bin = match_orb_descriptors(
            &angles1,
            &desc1,
            &angles2,
            &desc2,
            OrbMatchConfig {
                histo_length: 1,
                ..Default::default()
            },
        );
        let all_expected: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        assert_eq!(matches_single_bin, all_expected);
    }

    #[test]
    fn test_orb_match_wrap_around_at_histo_length_30() {
        // Tiny negative degree difference whose rem_euclid(360.0) rounds to 360.0.
        let tiny_neg_rad = -1e-6_f32.to_radians();
        assert_eq!(tiny_neg_rad.to_degrees().rem_euclid(360.0), 360.0);

        // 31 matches at +1°, 1 at -1° (359°), 1 at tiny negative (~360°), and 1 outlier at 180°.
        // With 31 matches in bin 0, the 10% cutoff in three_maxima is 3, so if the
        // two negative-side wrap-around matches landed in a separate bin (count 2 < 3)
        // they would be discarded.
        let n = 34;
        let desc1 = unique_descriptors(n);
        let desc2 = desc1.clone();
        let mut angles1 = vec![1.0_f32.to_radians(); n];
        angles1[31] = (-1.0_f32).to_radians();
        angles1[32] = tiny_neg_rad;
        angles1[33] = 180.0_f32.to_radians();
        let angles2 = vec![0.0_f32; n];

        let matches = match_orb_descriptors(
            &angles1,
            &desc1,
            &angles2,
            &desc2,
            OrbMatchConfig {
                histo_length: 30,
                ..Default::default()
            },
        );
        let expected: Vec<(usize, usize)> = (0..33).map(|i| (i, i)).collect();
        assert_eq!(matches, expected);
    }

    #[test]
    fn test_orb_match_unwrapped_angles_outside_two_pi() {
        use std::f32::consts::PI;

        let n = 25;
        let desc1 = unique_descriptors(n);
        let desc2 = desc1.clone();
        let mut angles1 = vec![2.0_f32.to_radians(); n];
        let mut angles2 = vec![0.0_f32; n];

        // Multi-turn differences equivalent to ~0° modulo 2π (land in bin 0).
        angles1[20] = 4.0 * PI + 2.0_f32.to_radians();
        angles1[21] = -6.0 * PI + 1.0_f32.to_radians();
        angles1[22] = -6.0 * PI - 1.0_f32.to_radians();
        angles1[23] = 2.0 * PI;
        angles2[23] = -4.0 * PI;

        // Multi-turn difference equivalent to 180° modulo 2π (lands in opposite bin, dropped).
        angles1[24] = 5.0 * PI;

        let matches = match_orb_descriptors(
            &angles1,
            &desc1,
            &angles2,
            &desc2,
            OrbMatchConfig::default(),
        );
        let expected: Vec<(usize, usize)> = (0..24).map(|i| (i, i)).collect();
        assert_eq!(matches, expected);
    }

    #[test]
    fn test_orb_match_non_finite_orientations_dropped() {
        // 2 finite matches alongside NaN, ±Inf in angles1/angles2, and extreme
        // finite radians that overflow to_degrees() or degree subtraction.
        let non_finite_pairs = [
            (f32::NAN, 0.0),
            (0.0, f32::NAN),
            (f32::INFINITY, 0.0),
            (0.0, f32::INFINITY),
            (f32::NEG_INFINITY, 0.0),
            (0.0, f32::NEG_INFINITY),
            (f32::MAX, 0.0),
            (0.0, -f32::MAX),
            (3e36_f32, -3e36_f32),
        ];

        let n = 2 + non_finite_pairs.len();
        let desc1 = unique_descriptors(n);
        let desc2 = desc1.clone();
        let mut angles1 = vec![0.0_f32; n];
        let mut angles2 = vec![0.0_f32; n];
        for (idx, &(a1, a2)) in non_finite_pairs.iter().enumerate() {
            angles1[2 + idx] = a1;
            angles2[2 + idx] = a2;
        }

        let matches = match_orb_descriptors(
            &angles1,
            &desc1,
            &angles2,
            &desc2,
            OrbMatchConfig::default(),
        );
        assert_eq!(matches, vec![(0, 0), (1, 1)]);

        // When every candidate match has a non-finite orientation difference, all are dropped.
        let all_non_finite = match_orb_descriptors(
            &angles1[2..],
            &desc1[2..],
            &angles2[2..],
            &desc2[2..],
            OrbMatchConfig::default(),
        );
        assert!(all_non_finite.is_empty());

        // When check_orientation is disabled, orientations are not inspected.
        let unchecked = match_orb_descriptors(
            &angles1[2..],
            &desc1[2..],
            &angles2[2..],
            &desc2[2..],
            OrbMatchConfig {
                check_orientation: false,
                ..Default::default()
            },
        );
        let expected_unchecked: Vec<(usize, usize)> =
            (0..non_finite_pairs.len()).map(|i| (i, i)).collect();
        assert_eq!(unchecked, expected_unchecked);
    }

    #[test]
    fn test_hamming_distance() {
        let a = [0u8; 32];
        let b = [0u8; 32];
        assert_eq!(hamming_distance(&a, &b), 0);

        let mut c = [0u8; 32];
        c[0] = 0xFF; // 8 bits set
        assert_eq!(hamming_distance(&a, &c), 8);

        let d = [0xFFu8; 32]; // all 256 bits set
        assert_eq!(hamming_distance(&a, &d), 256);
    }
}
