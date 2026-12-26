//! Sparse CPU stereo matching for single-scale binary descriptors.

use crate::pyutils::{c_slice, value_err};
use kornia_3d::stereo::{
    StereoDescriptors, StereoKeypoints, StereoMatchConfig, StereoMatcher, StereoMatches,
};
use numpy::{PyArray1, PyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// One entry per left keypoint. All three arrays hold -1 for an unmatched point.
#[pyclass(name = "StereoMatches", module = "kornia_rs.k3d", frozen)]
pub struct PyStereoMatches {
    /// Matched right image column in pixels (float32).
    #[pyo3(get)]
    u_right: Py<PyArray1<f32>>,
    /// Depth in metres (float32).
    #[pyo3(get)]
    depth: Py<PyArray1<f32>>,
    /// Zero-based index into the right keypoints (int32).
    #[pyo3(get)]
    right_idx: Py<PyArray1<i32>>,
}

/// Borrow one view's rows. The native matcher validates descriptor widths.
fn keypoints<'a>(
    xy: &'a Bound<'_, PyArray2<f32>>,
    desc: &'a Bound<'_, PyArray2<u8>>,
    side: &str,
) -> PyResult<StereoKeypoints<'a>> {
    if xy.shape()[1] != 2 || xy.shape()[0] != desc.shape()[0] {
        return Err(value_err(format!(
            "{side} needs (N, 2) keypoints and (N, D) descriptors"
        )));
    }
    let xy = c_slice(xy, side)?.as_chunks::<2>().0;
    Ok(StereoKeypoints {
        xy,
        octaves: None,
        descriptors: StereoDescriptors::Binary {
            data: c_slice(desc, side)?,
            bytes: desc.shape()[1],
        },
    })
}

/// Match single-scale binary descriptors on a row-aligned stereo pair.
///
/// SAD refinement, enabled by default in Rust, is disabled here (sad=None).
/// No image pyramids are needed. Depth is fx * baseline / disparity.
/// With min_disparity=0, a zero disparity is adjusted to 0.01 pixels.
///
/// Args:
///     fx: Positive rectified focal length in pixels.
///     baseline: Positive camera separation in metres.
///     max_hamming: Exclusive upper bound on differing bits.
///     row_band: Half-height of the row search band in pixels.
///     min_disparity: Inclusive lower bound in pixels.
///     max_disparity: Exclusive upper bound in pixels, defaulting to fx.
#[pyclass(name = "StereoMatcher", module = "kornia_rs.k3d", frozen)]
pub struct PyStereoMatcher {
    inner: StereoMatcher,
}

#[pymethods]
impl PyStereoMatcher {
    #[new]
    #[pyo3(signature = (fx, baseline, *, max_hamming=75, row_band=2.0, min_disparity=0.0, max_disparity=None))]
    fn new(
        fx: f32,
        baseline: f32,
        max_hamming: u32,
        row_band: f32,
        min_disparity: f32,
        max_disparity: Option<f32>,
    ) -> PyResult<Self> {
        if fx <= 0.0 || baseline <= 0.0 {
            return Err(value_err("fx and baseline must be positive"));
        }
        let mut cfg = StereoMatchConfig::new(fx, baseline);
        cfg.sad = None;
        cfg.max_hamming = max_hamming;
        cfg.row_band = row_band;
        cfg.min_disparity = min_disparity;
        cfg.max_disparity = max_disparity.unwrap_or(cfg.max_disparity);
        if !cfg.row_band.is_finite() || !cfg.max_disparity.is_finite() {
            return Err(value_err("row_band and max_disparity must be finite"));
        }
        Ok(Self {
            inner: StereoMatcher::new(cfg).map_err(value_err)?,
        })
    }

    /// Match C-contiguous arrays with the same descriptor width D > 0.
    ///
    /// Args:
    ///     left_xy: (N, 2) float32 left pixel coordinates (column, row).
    ///     left_desc: (N, D) uint8 left descriptors.
    ///     right_xy: (M, 2) float32 right pixel coordinates.
    ///     right_desc: (M, D) uint8 right descriptors.
    ///
    /// Returns:
    ///     StereoMatches with three independent length-N arrays, using -1 for misses.
    fn r#match(
        &self,
        py: Python<'_>,
        left_xy: &Bound<'_, PyArray2<f32>>,
        left_desc: &Bound<'_, PyArray2<u8>>,
        right_xy: &Bound<'_, PyArray2<f32>>,
        right_desc: &Bound<'_, PyArray2<u8>>,
    ) -> PyResult<PyStereoMatches> {
        let left = keypoints(left_xy, left_desc, "left")?;
        let right = keypoints(right_xy, right_desc, "right")?;
        let mut out = StereoMatches::default();
        py.detach(|| self.inner.match_into(&[], &[], &left, &right, &mut out))
            .map_err(value_err)?;
        Ok(PyStereoMatches {
            u_right: PyArray1::from_vec(py, out.u_right).unbind(),
            depth: PyArray1::from_vec(py, out.depth).unbind(),
            right_idx: PyArray1::from_vec(py, out.right_idx).unbind(),
        })
    }
}
