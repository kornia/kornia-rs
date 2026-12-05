//! Helpers shared by the integration tests of kornia-imgproc.

/// Deterministic 64-bit LCG (Knuth's MMIX constants), returning the top 31
/// bits of each state. The cv2 generator scripts in the test modules' docs
/// define the same `lcg`, so the pinned values can be regenerated.
pub fn lcg(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        })
        .collect()
}
