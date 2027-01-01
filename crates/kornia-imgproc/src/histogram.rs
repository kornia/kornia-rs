use crate::color::kernel_common::{check_host, check_host_pair, PAR_THRESHOLD};
use crate::parallel::{current_num_threads, prelude::*};
use kornia_image::{Image, ImageError};

/// Compute the pixel intensity histogram of an image.
///
/// Each 8-bit intensity `level` in `0..=255` maps to bin
/// `(level * num_bins) / 256`.
///
/// NOTE: this is limited to 8-bit 1-channel images.
///
/// # Arguments
///
/// * `src` - The input image to compute the histogram.
/// * `hist` - The histogram, `num_bins` long. The counts are added to the values
///   it holds, so fill it with zeros first to get the counts of `src` alone.
/// * `num_bins` - The number of bins to use for the histogram.
///
/// # Errors
///
/// Returns an error if `num_bins` is not in `[1, 256]` or differs from
/// `hist.len()`, or if the device computation fails.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::histogram::compute_histogram;
///
/// let image = Image::<u8, 1>::new(
///   ImageSize {
///     width: 3,
///     height: 3,
///   },
///   vec![0, 2, 4, 128, 130, 132, 254, 255, 255],
/// ).unwrap();
///
/// let mut histogram = vec![0; 3];
///
/// compute_histogram(&image, &mut histogram, 3).unwrap();
/// assert_eq!(histogram, vec![3, 3, 3]);
/// ```
pub fn compute_histogram(
    src: &Image<u8, 1>,
    hist: &mut [usize],
    num_bins: usize,
) -> Result<(), ImageError> {
    if num_bins == 0 || num_bins > 256 {
        return Err(ImageError::InvalidHistogramBins(num_bins));
    }

    if hist.len() != num_bins {
        return Err(ImageError::InvalidHistogramBins(num_bins));
    }

    #[cfg(feature = "cuda")]
    if let crate::cuda::dispatch::Residency::Device(exec) =
        crate::cuda::dispatch::single_residency(src)?
    {
        return exec
            .run(|stream| cuda_adapters::compute_histogram_cuda(src, hist, num_bins, stream));
    }

    check_host(src)?;
    let counts = count_levels(src.as_slice());
    for (level, count) in counts.into_iter().enumerate() {
        // Exact integer binning matching `cuda::histogram::histogram_u8`.
        // `num_bins` is in `1..=256`, so `level * num_bins <= 65_280` and
        // the quotient is strictly less than `num_bins`.
        hist[(level * num_bins) / 256] += count;
    }

    Ok(())
}

/// Number of pixels at each of the 256 levels. Images below [`PAR_THRESHOLD`]
/// pixels are counted on the calling thread.
fn count_levels(pixels: &[u8]) -> [usize; 256] {
    if pixels.len() < PAR_THRESHOLD {
        return count_levels_serial(pixels);
    }
    pixels
        .par_chunks(pixels.len().div_ceil(current_num_threads().max(1)))
        .map(count_levels_serial)
        .par_reduce(
            || [0; 256],
            |mut a, b| {
                for (total, count) in a.iter_mut().zip(b) {
                    *total += count;
                }
                a
            },
        )
}

/// Single-threaded body of [`count_levels`].
///
/// Neighbouring pixels count into different tables. With one table, a run of
/// equal pixels makes each increment wait for the store of the previous one.
fn count_levels_serial(pixels: &[u8]) -> [usize; 256] {
    let mut tables = [[0_usize; 256]; 8];
    let (groups, rest) = pixels.as_chunks::<8>();
    for group in groups {
        // One load for eight pixels.
        let word = u64::from_le_bytes(*group);
        for (i, table) in tables.iter_mut().enumerate() {
            table[usize::from((word >> (8 * i)) as u8)] += 1;
        }
    }
    for &pixel in rest {
        tables[0][usize::from(pixel)] += 1;
    }
    std::array::from_fn(|level| tables.iter().map(|table| table[level]).sum())
}

#[cfg(test)]
mod tests {
    use kornia_image::{Image, ImageError, ImageSize};

    #[test]
    fn test_compute_histogram() -> Result<(), ImageError> {
        let image = Image::new(
            ImageSize {
                width: 3,
                height: 3,
            },
            vec![0, 2, 4, 128, 130, 132, 254, 255, 255],
        )?;

        let mut histogram = vec![0; 3];

        super::compute_histogram(&image, &mut histogram, 3)?;
        assert_eq!(histogram, vec![3, 3, 3]);

        Ok(())
    }

    #[test]
    fn test_compute_histogram_empty_image() -> Result<(), ImageError> {
        for (width, height) in [(0, 5), (5, 0), (0, 0)] {
            let image = Image::<u8, 1>::new(ImageSize { width, height }, vec![])?;
            let mut histogram = vec![7; 4];

            let result = super::compute_histogram(&image, &mut histogram, 4);
            assert!(result.is_ok(), "case {width}x{height}: got {result:?}");
            assert_eq!(histogram, vec![7; 4], "case {width}x{height}");
        }

        Ok(())
    }
}

/// OpenCV-exact histogram-equalization LUT from a 256-bin histogram.
///
/// `lut[i] = rint((cdf[i] − cdf_min) · (255f32 / (N − cdf_min)))` with f32
/// scale and round-half-to-even — byte-for-byte what `cv2.equalizeHist`
/// computes (verified empirically, including its tie rounding). A constant
/// image (`N == cdf_min`) gets the identity LUT, matching cv2. The CUDA
/// `equalize_lut_u8` kernel is the textual twin of this function.
pub(crate) fn equalize_lut(hist: &[usize; 256], total: usize) -> [u8; 256] {
    let mut cdf = [0usize; 256];
    let mut acc = 0usize;
    let mut cdf_min = 0usize;
    let mut found = false;
    for i in 0..256 {
        acc += hist[i];
        cdf[i] = acc;
        if !found && acc > 0 {
            cdf_min = acc;
            found = true;
        }
    }
    let mut lut = [0u8; 256];
    if total == cdf_min {
        for (i, l) in lut.iter_mut().enumerate() {
            *l = i as u8;
        }
        return lut;
    }
    let scale = 255.0f32 / (total - cdf_min) as f32;
    for i in 0..256 {
        let v = (cdf[i] as i64 - cdf_min as i64) as f32 * scale;
        lut[i] = (v.round_ties_even() as i32).clamp(0, 255) as u8;
    }
    lut
}

/// Histogram equalization for 8-bit single-channel images — byte-for-byte
/// with `cv2.equalizeHist` (see [`equalize_lut`]). Device pairs run the
/// CUDA histogram → LUT → apply chain, byte-identical to the CPU path.
pub fn equalize_hist(src: &Image<u8, 1>, dst: &mut Image<u8, 1>) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    #[cfg(feature = "cuda")]
    {
        use crate::try_device;
        try_device!(src, dst, |stream| cuda_adapters::equalize_hist_cuda(
            src, dst, stream
        ));
    }

    check_host_pair(src, dst)?;
    let mut hist_vec = vec![0usize; 256];
    compute_histogram(src, &mut hist_vec, 256)?;
    let mut hist = [0usize; 256];
    hist.copy_from_slice(&hist_vec);
    let lut = equalize_lut(&hist, src.as_slice().len());

    dst.as_slice_mut()
        .par_iter_mut()
        .zip(src.as_slice().par_iter())
        .for_each(|(d, &s)| {
            *d = lut[s as usize];
        });
    Ok(())
}

#[cfg(feature = "cuda")]
mod cuda_adapters {
    use super::*;
    use crate::cuda::dispatch::{device_slices, untyped_device_err};
    use crate::cuda::histogram::{
        launch_apply_lut_u8, launch_equalize_lut_u8, launch_histogram_u8,
    };
    use cudarc::driver::CudaStream;
    use std::sync::Arc;

    fn err(e: impl std::fmt::Display) -> ImageError {
        ImageError::Cuda(e.to_string())
    }

    /// Accumulate a `num_bins`-bin histogram of a device-resident image into
    /// host `hist` via the CUDA `histogram_u8` kernel.
    pub(super) fn compute_histogram_cuda(
        src: &Image<u8, 1>,
        hist: &mut [usize],
        num_bins: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<(), ImageError> {
        let ctx = stream.context();
        let s = src
            .0
            .as_cudaslice()
            .ok_or_else(|| untyped_device_err("source"))?;
        let n = src.rows() * src.cols();
        let mut d_hist = stream.alloc_zeros::<u32>(num_bins).map_err(err)?;
        launch_histogram_u8(ctx, stream, s, &mut d_hist, n, num_bins as u32).map_err(err)?;
        let host: Vec<u32> = stream.clone_dtoh(&d_hist).map_err(err)?;
        stream.synchronize().map_err(err)?;
        for (h, v) in hist.iter_mut().zip(host) {
            *h += v as usize;
        }
        Ok(())
    }

    /// Equalize a device-resident image on the GPU via the CUDA histogram,
    /// equalization-LUT, and LUT-apply kernels.
    pub(super) fn equalize_hist_cuda(
        src: &Image<u8, 1>,
        dst: &mut Image<u8, 1>,
        stream: &Arc<CudaStream>,
    ) -> Result<(), ImageError> {
        let ctx = stream.context();
        let (s, d) = device_slices!(src, dst);
        let n = src.rows() * src.cols();
        let mut d_hist = stream.alloc_zeros::<u32>(256).map_err(err)?;
        let mut d_lut = stream.alloc_zeros::<u8>(256).map_err(err)?;
        launch_histogram_u8(ctx, stream, s, &mut d_hist, n, 256).map_err(err)?;
        launch_equalize_lut_u8(ctx, stream, &d_hist, &mut d_lut, n).map_err(err)?;
        launch_apply_lut_u8(ctx, stream, s, d, &d_lut, n).map_err(err)?;
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::cuda::color::test_utils::{default_stream, pattern_u8};
    use kornia_image::ImageSize;

    fn sz(w: usize, h: usize) -> ImageSize {
        ImageSize {
            width: w,
            height: h,
        }
    }

    /// Device histogram counts must EXACTLY equal the CPU's (same binning
    /// expression, commutative integer atomics), for 256 and coarse bins,
    /// odd sizes and tiny images. Both add to what `hist` holds.
    #[test]
    fn histogram_device_equals_host_exact() {
        let stream = default_stream();
        for (w, h) in [(64usize, 48usize), (67, 43), (5, 4), (1, 1)] {
            for num_bins in [256usize, 64, 10, 1] {
                let src = Image::<u8, 1>::new(sz(w, h), pattern_u8(w * h)).unwrap();
                let initial: Vec<usize> = (1..=num_bins).collect();
                let mut cpu = initial.clone();
                compute_histogram(&src, &mut cpu, num_bins).unwrap();

                let d_src = src.to_cuda(&stream).unwrap();
                let mut gpu = initial.clone();
                compute_histogram(&d_src, &mut gpu, num_bins).unwrap();
                assert_eq!(cpu, gpu, "{w}x{h} bins={num_bins}");
                let added = gpu.iter().sum::<usize>() - initial.iter().sum::<usize>();
                assert_eq!(added, w * h);
            }
        }
    }

    /// Device and CPU histograms must match exact integer binning
    /// `(level * num_bins) / 256` across every `num_bins` in `1..=256` and
    /// every 8-bit level `0..=255`. Each level `v` appears `v + 1` times
    /// (32,896 pixels = 257x128), giving every level a distinct multiplicity
    /// so any misplaced or swapped level alters the bin totals while reusing
    /// one device upload across all 256 bin counts.
    #[test]
    fn histogram_device_matches_host_and_exact_all_bins_and_levels() {
        let stream = default_stream();
        let mut data = Vec::with_capacity(256 * 257 / 2);
        for level in 0u8..=255 {
            data.extend(std::iter::repeat_n(level, usize::from(level) + 1));
        }
        let src = Image::<u8, 1>::new(sz(257, 128), data).unwrap();
        let d_src = src.to_cuda(&stream).unwrap();

        for num_bins in 1..=256 {
            let mut expected = vec![0usize; num_bins];
            for level in 0..256usize {
                expected[(level * num_bins) / 256] += level + 1;
            }

            let mut cpu = vec![0usize; num_bins];
            compute_histogram(&src, &mut cpu, num_bins).unwrap();
            assert_eq!(cpu, expected, "cpu mismatch for num_bins={num_bins}");

            let mut gpu = vec![0usize; num_bins];
            compute_histogram(&d_src, &mut gpu, num_bins).unwrap();
            assert_eq!(gpu, expected, "gpu mismatch for num_bins={num_bins}");
        }
    }

    /// equalize_hist device output must be byte-exact vs the CPU path.
    #[test]
    fn equalize_device_equals_host_byte_exact() {
        let stream = default_stream();
        for (w, h) in [(64usize, 48usize), (67, 43), (5, 4), (1, 1)] {
            let src = Image::<u8, 1>::new(sz(w, h), pattern_u8(w * h)).unwrap();
            let mut cpu = Image::<u8, 1>::from_size_val(sz(w, h), 0).unwrap();
            equalize_hist(&src, &mut cpu).unwrap();

            let d_src = src.to_cuda(&stream).unwrap();
            let mut d_dst = Image::<u8, 1>::zeros_cuda(sz(w, h), &stream).unwrap();
            equalize_hist(&d_src, &mut d_dst).unwrap();
            let back = d_dst.to_host_owned().unwrap();
            assert_eq!(back.as_slice(), cpu.as_slice(), "{w}x{h}");
        }

        // Constant image: identity (cv2 behavior), both paths.
        let src = Image::<u8, 1>::from_size_val(sz(16, 16), 77).unwrap();
        let mut cpu = Image::<u8, 1>::from_size_val(sz(16, 16), 0).unwrap();
        equalize_hist(&src, &mut cpu).unwrap();
        assert!(cpu.as_slice().iter().all(|&v| v == 77));
        let d_src = src.to_cuda(&stream).unwrap();
        let mut d_dst = Image::<u8, 1>::zeros_cuda(sz(16, 16), &stream).unwrap();
        equalize_hist(&d_src, &mut d_dst).unwrap();
        assert!(d_dst
            .to_host_owned()
            .unwrap()
            .as_slice()
            .iter()
            .all(|&v| v == 77));
    }
}

#[cfg(test)]
mod equalize_tests {
    use super::*;
    use kornia_image::ImageSize;

    /// cv2's tie rounding is round-half-to-even (f32 rint), calibrated
    /// empirically against cv2.equalizeHist: a 512-px image crafted so two
    /// LUT products land exactly on .5 — 0.5 must round to 0 and 1.5 to 2.
    #[test]
    fn equalize_lut_matches_cv2_tie_rounding() {
        // hist: value 0 x255, value 1 x1, value 2 x1, value 255 x255 → N=512.
        // cdf_min=255, N-cdf_min=257... craft simpler: direct LUT check.
        let mut hist = [0usize; 256];
        // N = 1020: cdf_min = 2 at bin 10; scale = 255/1018.
        // bin 12: cdf-cdf_min = 2 -> 2*255/1018 = 0.50098 -> 1 (not a tie)
        // Craft exact ties instead: N - cdf_min = 510 -> scale = 0.5 exactly.
        // cdf-cdf_min = 1 -> 0.5 -> rint -> 0 ; = 3 -> 1.5 -> rint -> 2.
        hist[10] = 2; // cdf_min = 2
        hist[20] = 1; // cdf = 3 -> diff 1 -> 0.5 -> 0
        hist[30] = 2; // cdf = 5 -> diff 3 -> 1.5 -> 2
        hist[255] = 507; // cdf = 512 = N -> diff 510 -> 255
        let lut = equalize_lut(&hist, 512);
        assert_eq!(lut[10], 0);
        assert_eq!(lut[20], 0, "0.5 must round-half-to-even to 0");
        assert_eq!(lut[30], 2, "1.5 must round-half-to-even to 2");
        assert_eq!(lut[255], 255);
        // Below cdf_min: signed diff saturates to 0.
        assert_eq!(lut[0], 0);
    }

    /// Constant image → identity LUT (cv2 returns the image unchanged).
    #[test]
    fn equalize_constant_image_is_identity() {
        let sz = ImageSize {
            width: 8,
            height: 8,
        };
        let src = Image::<u8, 1>::from_size_val(sz, 200).unwrap();
        let mut dst = Image::<u8, 1>::from_size_val(sz, 0).unwrap();
        equalize_hist(&src, &mut dst).unwrap();
        assert_eq!(src.as_slice(), dst.as_slice());
    }

    /// Full-range ramp equalizes to (approximately) itself.
    #[test]
    fn equalize_uniform_ramp_is_near_identity() {
        let sz = ImageSize {
            width: 256,
            height: 1,
        };
        let data: Vec<u8> = (0..=255).collect();
        let src = Image::<u8, 1>::new(sz, data).unwrap();
        let mut dst = Image::<u8, 1>::from_size_val(sz, 0).unwrap();
        equalize_hist(&src, &mut dst).unwrap();
        for (i, &v) in dst.as_slice().iter().enumerate() {
            let expect = ((i as f32) * 255.0 / 255.0).round_ties_even() as i32;
            assert!((v as i32 - expect).abs() <= 1, "i={i} v={v}");
        }
    }
}
