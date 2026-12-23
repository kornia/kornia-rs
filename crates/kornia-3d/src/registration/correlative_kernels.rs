//! Vector kernels of the likelihood grid and its response sums. Written as
//! plain loops they stay scalar on aarch64: a match there took 2.6 ms instead
//! of 1.1, and a grid rebuild 1.8 ms instead of 0.7.

use wide::{bytemuck::cast, u16x8, u8x16};

/// Cells handled at once: the bytes of a vector register.
pub(super) const LANES: usize = 16;

/// A mask lane that lets its cell through; 0 leaves the cell out.
pub(super) const KEEP: u16 = 0x00ff;

/// Each cell becomes the larger of itself and its kernel value.
#[inline(always)]
pub(super) fn raise_to(cells: &mut [u8; LANES], kernel: &[u8; LANES]) {
    *cells = u8x16::from(*cells).max(u8x16::from(*kernel)).to_array();
}

/// Adds each cell that `mask` keeps to its sum, wrapping.
#[inline(always)]
pub(super) fn add(sums: &mut [u16; LANES], cells: &[u8; LANES], mask: &[u16; LANES]) {
    let cells = u8x16::from(*cells);
    let words = [u16x8::from_u8x16_low(cells), u16x8::from_u8x16_high(cells)];
    add_words(sums, words, mask);
}

/// Adds every second cell, from the first, that `mask` keeps to its sum,
/// wrapping.
#[inline(always)]
pub(super) fn add_even(sums: &mut [u16; LANES], cells: &[u8; 2 * LANES], mask: &[u16; LANES]) {
    // The first cell of a pair is the low byte of its little-endian word:
    // `mask` drops the other.
    let words: [u16; LANES] = cast(*cells);
    add_words(sums, cast(words.map(u16::from_le)), mask);
}

#[inline(always)]
fn add_words(sums: &mut [u16; LANES], words: [u16x8; 2], mask: &[u16; LANES]) {
    let (at, mask): ([u16x8; 2], [u16x8; 2]) = (cast(*sums), cast(*mask));
    *sums = cast([at[0] + (words[0] & mask[0]), at[1] + (words[1] & mask[1])]);
}
