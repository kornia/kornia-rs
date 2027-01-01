//! Hamming distances between two sets of binary descriptors; the CPU twin is `match_descriptors`
//! in `crates/kornia-imgproc/src/features/match.rs`.

use cuda_device::{kernel, launch_contract, thread, warp};

/// 256 bits with the alignment that lets a thread load them in two accesses.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Descriptor([u32; 8]);

/// Low bits of a key, which hold the index (`INDEX_BITS` in the launcher's `hamming.rs`).
const INDEX_BITS: u32 = 23;

/// The nearest and the second nearest of `train` for one row of `query` per block: the keys
/// `distance << INDEX_BITS | index` go to `nearest[row]` and `nearest[queries + row]`, `u32::MAX`
/// where there is none. Of equal distances the lower index is the nearer one.
///
/// Each lane of the warp scans every 32nd row of `train`, then the lanes merge what they found.
/// With a whole scan per thread, a few thousand descriptors would leave most of a GPU idle.
///
/// # Safety
///
/// `query` and `train` hold `queries` and `trains` rows, aligned to 16 bytes, with
/// `trains <= 1 << INDEX_BITS`; `nearest` holds `2 * queries` keys and overlaps neither; the grid
/// has `queries` blocks. `HammingMatcher::match_descriptors` checks this and sizes the grid.
#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub unsafe fn hamming_nearest_two(
    query: *const u8,
    queries: u32,
    train: *const u8,
    trains: u32,
    nearest: *mut u32,
) {
    let row = thread::blockIdx_x() as usize;
    let load = |set: *const u8, row: usize| {
        // SAFETY: both callers pass a row of `set`, which has the alignment of `Descriptor`.
        unsafe { *(set as *const Descriptor).add(row) }.0
    };
    let a = load(query, row);
    let (mut first, mut second) = (u32::MAX, u32::MAX);
    let mut index = warp::lane_id();
    while index < trains {
        let b = load(train, index as usize);
        let mut distance = 0;
        for word in 0..8 {
            distance += (a[word] ^ b[word]).count_ones();
        }
        let key = distance << INDEX_BITS | index;
        second = second.min(first.max(key));
        first = first.min(key);
        index += 32;
    }
    let mut mask = 16;
    while mask != 0 {
        let other_first = warp::shuffle_xor_sync(u32::MAX, first, mask);
        let other_second = warp::shuffle_xor_sync(u32::MAX, second, mask);
        second = second.min(other_second).min(first.max(other_first));
        first = first.min(other_first);
        mask >>= 1;
    }
    if warp::lane_id() == 0 {
        // SAFETY: `row < queries`, and only this thread writes these two keys.
        unsafe {
            *nearest.add(row) = first;
            *nearest.add(queries as usize + row) = second;
        }
    }
}
