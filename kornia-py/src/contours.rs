use kornia_imgproc::contours::{self, ContourApproximationMode, ContoursError, RetrievalMode};
use numpy::{PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::dispatch::host_view_and_dtype;
use crate::image::numpy_as_image;
use crate::pyutils::{require_c_contig_aligned, rows_to_numpy};

/// One array of (x, y) points per contour and one row of links per contour.
type ContourArrays = (Vec<Py<PyArray2<i32>>>, Py<PyArray2<i32>>);

/// Trace the contours of a mask. Any non-zero pixel is foreground.
///
/// Args:
///     mask: A uint8 NumPy array of shape (H, W) or (H, W, 1), or a single-channel
///         host ``Image``. Use ``np.ascontiguousarray`` for strided views. The mask is
///         read without copying while the GIL is released. Do not modify or resize
///         it during the call.
///     mode: ``"external"`` for outermost contours, ``"list"`` for all contours without
///         links, ``"ccomp"`` for two levels (objects and holes), or ``"tree"`` for
///         full nesting.
///     method: ``"none"`` keeps every border point. ``"simple"`` keeps only the
///         endpoints of horizontal, vertical and diagonal segments.
///
/// Returns:
///     A list of owned (N_i, 2) int32 arrays of (x, y) points and a (K, 4) int32
///     hierarchy. Row i holds the zero-based indices of the next sibling, previous
///     sibling, first child and parent of contour i. Missing links are -1, as are
///     all links in external and list modes. With no foreground the list is empty
///     and the hierarchy has shape (0, 4).
///
/// Raises:
///     TypeError: If the mask is not uint8.
///     ValueError: If the shape, memory layout, mode or method is invalid.
///     OverflowError: If tracing exceeds the 16-bit border numbering limit.
///
/// Example:
///     >>> import numpy as np
///     >>> import kornia_rs as K
///     >>> mask = np.zeros((5, 7), dtype=np.uint8)
///     >>> mask[1, 3] = 7
///     >>> contours, hierarchy = K.imgproc.find_contours(mask)
///     >>> contours[0].tolist(), hierarchy.tolist()
///     ([[3, 1]], [[-1, -1, -1, -1]])
#[pyfunction]
#[pyo3(signature = (mask, mode="tree", method="simple"))]
pub fn find_contours(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    mode: &str,
    method: &str,
) -> PyResult<ContourArrays> {
    let mode = match mode {
        "external" => RetrievalMode::External,
        "list" => RetrievalMode::List,
        "ccomp" => RetrievalMode::CComp,
        "tree" => RetrievalMode::Tree,
        _ => {
            return Err(PyValueError::new_err(
                "mode must be external, list, ccomp or tree",
            ))
        }
    };
    let method = match method {
        "none" => ContourApproximationMode::None,
        "simple" => ContourApproximationMode::Simple,
        _ => return Err(PyValueError::new_err("method must be none or simple")),
    };

    let (view, dtype) = host_view_and_dtype(mask)?;
    if dtype != "uint8" {
        return Err(PyTypeError::new_err(format!(
            "find_contours expects a uint8 mask, got {dtype}"
        )));
    }
    let arr: Py<PyArray3<u8>> = if let Ok(gray) = view.cast::<PyArray2<u8>>() {
        // Reject strided masks before reshape can silently copy them.
        require_c_contig_aligned(gray, "mask")?;
        let shape = gray.shape();
        gray.reshape([shape[0], shape[1], 1])?.unbind()
    } else {
        view.extract()
            .map_err(|_| PyValueError::new_err("mask must have shape (H, W) or (H, W, 1)"))?
    };
    // SAFETY: arr outlives src and the caller must not mutate or resize the mask
    // while it is borrowed, including during the detached trace.
    let src = unsafe { numpy_as_image::<1>(py, &arr)? };
    let result = py
        .detach(|| contours::find_contours(&src, mode, method))
        .map_err(|err| match err {
            ContoursError::NbdOverflow => PyOverflowError::new_err(
                "find_contours: too many borders for 16-bit border numbers (maximum 32767)",
            ),
            err => PyValueError::new_err(err.to_string()),
        })?;

    let mut contours = Vec::with_capacity(result.contours.len());
    for points in result.contours {
        contours.push(rows_to_numpy(py, points.into_flattened(), 2)?.unbind());
    }
    let hierarchy = rows_to_numpy(py, result.hierarchy.into_flattened(), 4)?;
    Ok((contours, hierarchy.unbind()))
}
