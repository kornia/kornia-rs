//! Numpy ↔ kornia-algebra small-matrix/vector conversions shared across the
//! geometry bindings (homography, two-view pose, …), plus the memory-safety
//! validators every raw numpy buffer access in this crate goes through.
//!
//! Numpy arrays handed in from Python are untrusted: they can be strided
//! (`a[::-1]`), zero-stride broadcasts (`np.broadcast_to`), misaligned
//! (`np.frombuffer(buf, offset=1, dtype=np.float32)`) or read-only. Reading
//! `len` contiguous elements from `arr.data()` is only sound once the array
//! is known to be C-contiguous and aligned — use [`c_slice`] (or
//! [`require_c_contig_aligned`]) instead of `slice::from_raw_parts` directly.

use numpy::ndarray::Dimension;
use numpy::{Element, PyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;

use kornia_algebra::{Mat3F64, Vec2F64};

/// Map any displayable error (or message) to a Python `ValueError`.
pub(crate) fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Require a RANSAC `confidence` that is finite and strictly between 0 and 1.
///
/// The generic driver would treat any other value as "never stop early", so
/// every RANSAC binding rejects it, as the Rust PnP and two-view solvers do.
pub(crate) fn require_valid_confidence(confidence: f64) -> PyResult<()> {
    if kornia_3d::ransac::is_valid_confidence(confidence) {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "confidence must be finite and strictly between 0 and 1",
        ))
    }
}

/// Require SPRT parameters that are finite and strictly between 0 and 1.
///
/// Checked whether or not SPRT is enabled, so a typo fails loudly instead of
/// lying dormant until someone turns SPRT on.
pub(crate) fn require_valid_sprt(epsilon: f64, delta: f64) -> PyResult<()> {
    if !(epsilon.is_finite() && epsilon > 0.0 && epsilon < 1.0) {
        return Err(PyValueError::new_err(
            "sprt_epsilon must be a finite number in (0, 1)",
        ));
    }
    if !(delta.is_finite() && delta > 0.0 && delta < 1.0) {
        return Err(PyValueError::new_err(
            "sprt_delta must be a finite number in (0, 1)",
        ));
    }
    Ok(())
}

/// `true` if `ptr` is a multiple of `align` (which must be non-zero).
#[inline]
pub(crate) fn is_ptr_aligned(ptr: *const u8, align: usize) -> bool {
    (ptr as usize).is_multiple_of(align)
}

/// Require `ptr` to be aligned to `align` bytes.
///
/// Typed (`u16`/`f32`/...) access through a misaligned pointer is undefined
/// behaviour, so every raw buffer that is reinterpreted as `&[T]` goes through
/// this. Returns a `ValueError` naming `what` otherwise.
pub(crate) fn require_ptr_aligned(
    ptr: *const u8,
    align: usize,
    what: impl std::fmt::Display,
) -> PyResult<()> {
    if is_ptr_aligned(ptr, align) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{what} data pointer is not aligned to {align} bytes for its dtype; pass a copy \
         (np.ascontiguousarray(...) / .copy())"
    )))
}

/// Require the data pointer and every byte stride of `arr` to be aligned for `T`.
///
/// Needed before `as_array()`: `rust-numpy` converts NumPy byte strides into
/// element strides by integer-dividing by `size_of::<T>()`, so a strided view
/// whose byte stride is not a multiple of `size_of::<T>()` (for example a
/// field view into a packed structured array) would silently miscompute element
/// addresses even when the base pointer itself is aligned.
pub(crate) fn require_aligned<T: Element, D: Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
    what: impl std::fmt::Display,
) -> PyResult<()> {
    let elem_size = std::mem::size_of::<T>();
    require_ptr_aligned(arr.data() as *const u8, std::mem::align_of::<T>(), &what)?;
    if elem_size > 0
        && !arr
            .shape()
            .iter()
            .zip(arr.strides())
            .all(|(&dim, &s)| dim <= 1 || s.unsigned_abs().is_multiple_of(elem_size))
    {
        return Err(PyValueError::new_err(format!(
            "{what} has byte strides not aligned to {elem_size} bytes for its dtype; pass a copy \
             (np.ascontiguousarray(...) / .copy())"
        )));
    }
    Ok(())
}

/// Require `arr` to be C-contiguous with a data pointer aligned for `T`.
///
/// Returns a `ValueError` naming `what` otherwise. Non-contiguous arrays
/// (negative / zero / non-unit strides) would make a flat `len`-element read
/// run past the real allocation; a misaligned pointer makes any typed `&[T]`
/// over it undefined behaviour.
pub(crate) fn require_c_contig_aligned<T: Element, D: Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
    what: impl std::fmt::Display,
) -> PyResult<()> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{what} must be a C-contiguous array (got a strided/broadcast view; \
             pass np.ascontiguousarray(...))"
        )));
    }
    require_aligned(arr, what)
}

/// Borrow the elements of a numpy array as a flat row-major slice.
///
/// Validates C-contiguity and alignment first (see
/// [`require_c_contig_aligned`]); the slice length is the array's real
/// element count, never a caller-computed product.
pub(crate) fn c_slice<'a, T: Element, D: Dimension>(
    arr: &'a Bound<'_, PyArray<T, D>>,
    what: impl std::fmt::Display,
) -> PyResult<&'a [T]> {
    require_c_contig_aligned(arr, what)?;
    let len = arr.len();
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: the array is C-contiguous and aligned (checked above), so its
    // `len` elements are laid out back to back starting at `data()`, which is
    // non-null for a non-empty array. The returned slice borrows `arr`, which
    // holds a strong reference, so the buffer outlives the slice. The GIL is
    // held for the lifetime of the `Bound`, so Python code cannot resize or
    // free the buffer while the slice is in use on this thread.
    Ok(unsafe { std::slice::from_raw_parts(arr.data() as *const T, len) })
}

/// Require that `arr` has numpy's `WRITEABLE` flag set.
///
/// `out=` destinations are written through a raw pointer, which would silently
/// bypass numpy's read-only protection (e.g. an `np.frombuffer(bytes)` view).
pub(crate) fn require_writeable<T: Element, D: Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
    what: impl std::fmt::Display,
) -> PyResult<()> {
    // SAFETY: `as_array_ptr` returns the live `PyArrayObject` behind `arr`
    // (kept alive by the `Bound`); reading its `flags` field is a plain load.
    // numpy 0.30 moved the fields behind `_PyArray_GET_ITEM_DATA` (abi3t layout).
    let flags = unsafe { (*numpy::npyffi::_PyArray_GET_ITEM_DATA(arr.as_array_ptr())).flags };
    if flags & numpy::npyffi::NPY_ARRAY_WRITEABLE == 0 {
        return Err(PyValueError::new_err(format!(
            "{what} is read-only; pass a writeable array"
        )));
    }
    Ok(())
}

/// `true` if the byte ranges `[a, a + a_len)` and `[b, b + b_len)` intersect.
pub(crate) fn ranges_overlap(a: *const u8, a_len: usize, b: *const u8, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let (a0, b0) = (a as usize, b as usize);
    a0 < b0.saturating_add(b_len) && b0 < a0.saturating_add(a_len)
}

/// Checked element count of an array with `dims`, whose total byte size with
/// `itemsize`-byte elements must also fit in `isize` (Rust's allocation limit).
///
/// Returns an `OverflowError` instead of silently wrapping. This is the single
/// size check behind every user-controlled shape in the bindings (see also
/// [`checked_bytes`] and `backing::byte_len`), so the same overflow raises the
/// same exception everywhere.
pub(crate) fn checked_numel(dims: &[usize], itemsize: usize) -> PyResult<usize> {
    let n = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
    match n {
        Some(n)
            if n.checked_mul(itemsize)
                .is_some_and(|b| b <= isize::MAX as usize) =>
        {
            Ok(n)
        }
        _ => Err(PyOverflowError::new_err(format!(
            "array dimensions {dims:?} are too large"
        ))),
    }
}

/// Checked total byte size of an array with `dims` and `itemsize`-byte
/// elements; see [`checked_numel`].
pub(crate) fn checked_bytes(dims: &[usize], itemsize: usize) -> PyResult<usize> {
    // Cannot overflow: `checked_numel` bounds `n * itemsize` by `isize::MAX`.
    Ok(checked_numel(dims, itemsize)? * itemsize)
}

/// Validate a caller-provided `out=` array before writing through its pointer.
///
/// Checks, in order: the shape is exactly `expected`; the array is writeable
/// (a raw-pointer write would otherwise silently mutate e.g. an immutable
/// `bytes` buffer); it is C-contiguous and aligned for `T`; and its bytes do
/// not overlap `[src_ptr, src_ptr + src_bytes)` (the kernels read the source
/// while writing `out`, so aliasing them is a data race / Rust aliasing
/// violation). Error messages are prefixed with `"{op}: out"`, which is only
/// formatted on the error path.
pub(crate) fn validate_out<T: Element, D: Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
    expected: &[usize],
    src_ptr: *const u8,
    src_bytes: usize,
    op: &str,
) -> PyResult<()> {
    if arr.shape() != expected {
        return Err(PyValueError::new_err(format!(
            "{op}: out shape {:?} must be {expected:?}",
            arr.shape()
        )));
    }
    require_writeable(arr, format_args!("{op}: out"))?;
    require_c_contig_aligned(arr, format_args!("{op}: out"))?;
    let out_bytes = arr.len() * std::mem::size_of::<T>();
    if ranges_overlap(arr.data() as *const u8, out_bytes, src_ptr, src_bytes) {
        return Err(PyValueError::new_err(format!(
            "{op}: out must not share memory with the input image"
        )));
    }
    Ok(())
}

/// Allocate a zero-filled `Vec<T>` of `n` elements, reporting allocation
/// failure as a Python `MemoryError` instead of aborting the interpreter
/// (`n` is often user-controlled).
pub(crate) fn try_zeroed_vec<T: Clone + Default>(n: usize) -> PyResult<Vec<T>> {
    let mut v: Vec<T> = Vec::new();
    v.try_reserve_exact(n).map_err(|_| {
        PyMemoryError::new_err(format!(
            "cannot allocate a buffer of {n} x {}-byte elements",
            std::mem::size_of::<T>()
        ))
    })?;
    v.resize(n, T::default());
    Ok(v)
}

/// Reshape a flat row-major block into `(len / cols, cols)`.
///
/// `PyArray2::from_vec2` derives the column count from the first row, so an
/// empty result would come back as `(0, 0)` instead of `(0, cols)` and break
/// any caller that slices a column or stacks the array. Going through a flat
/// vector also skips the per-row `Vec` allocation and copy.
pub(crate) fn rows_to_numpy<T: numpy::Element>(
    py: Python<'_>,
    flat: Vec<T>,
    cols: usize,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    let rows = flat.len() / cols;
    numpy::PyArray1::from_vec(py, flat)
        .reshape([rows, cols])
        .map_err(value_err)
}

/// Copy the rows of an `(N, C)` float64 numpy array into `N` arrays of `C`
/// values.
///
/// Accepts C-contiguous arrays and strided views (for example `matches[:, :2]`)
/// whose data pointer and byte strides are aligned for `f64`; the values are
/// copied either way. Returns `ValueError` naming `what` on a wrong column
/// count or a misaligned buffer.
pub(crate) fn read_rows<const C: usize>(
    arr: &Bound<'_, PyArray2<f64>>,
    what: &str,
) -> PyResult<Vec<[f64; C]>> {
    let s = arr.shape();
    if s[1] != C {
        return Err(PyValueError::new_err(format!(
            "{what} must be (N, {C}) float64, got ({}, {})",
            s[0], s[1]
        )));
    }
    require_aligned(arr, what)?;
    // SAFETY: `require_aligned` checked the data pointer and every byte stride
    // against `f64`, so ndarray's element strides address valid elements; the
    // read-only view is copied out before this function returns.
    let view = unsafe { arr.as_array() };
    Ok(view
        .rows()
        .into_iter()
        .map(|row| std::array::from_fn(|j| row[j]))
        .collect())
}

/// Copy an `(N, 2)` float64 numpy array (C-contiguous or aligned strided) into
/// a `Vec<Vec2F64>`.
///
/// Returns `ValueError` if the array is not `(N, 2)` or is misaligned.
pub(crate) fn unpack_pts(arr: &Bound<'_, PyArray2<f64>>) -> PyResult<Vec<Vec2F64>> {
    Ok(read_rows::<2>(arr, "point array")?
        .into_iter()
        .map(|[x, y]| Vec2F64::new(x, y))
        .collect())
}

/// Validate and copy two matching `(N, 2)` float64 point arrays (C-contiguous
/// or aligned strided).
pub(crate) fn unpack_point_pair(
    pts1: &Bound<'_, PyArray2<f64>>,
    pts2: &Bound<'_, PyArray2<f64>>,
) -> PyResult<(Vec<Vec2F64>, Vec<Vec2F64>)> {
    let s1 = pts1.shape();
    let s2 = pts2.shape();
    if s1[1] != 2 || s2[1] != 2 || s1[0] != s2[0] {
        return Err(PyValueError::new_err(format!(
            "expected (N, 2) float64 arrays with matching length, got ({}, {}) and ({}, {})",
            s1[0], s1[1], s2[0], s2[1]
        )));
    }
    let x1 = unpack_pts(pts1)?;
    let x2 = unpack_pts(pts2)?;
    Ok((x1, x2))
}

/// Validate and copy a `(3, 3)` float64 numpy array (C-contiguous or aligned
/// strided) into a column-major `Mat3F64`. Returns `PyValueError` on a
/// mismatched shape or a misaligned buffer.
pub(crate) fn unpack_mat3(arr: &Bound<'_, PyArray2<f64>>) -> PyResult<Mat3F64> {
    let s = arr.shape();
    if s[0] != 3 || s[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "expected (3, 3) float64 matrix, got ({}, {})",
            s[0], s[1]
        )));
    }
    let rows = read_rows::<3>(arr, "matrix")?;
    // Numpy is row-major, Mat3F64 is column-major: transpose on load.
    Ok(Mat3F64::from_cols_array(&[
        rows[0][0], rows[1][0], rows[2][0], rows[0][1], rows[1][1], rows[2][1], rows[0][2],
        rows[1][2], rows[2][2],
    ]))
}

/// Pack a `Mat3F64` into a row-major `(3, 3)` numpy array (column-major →
/// row-major transpose on write).
pub(crate) fn mat3_to_py<'py>(py: Python<'py>, m: &Mat3F64) -> Bound<'py, PyArray2<f64>> {
    let cols = m.to_cols_array();
    let arr = unsafe { PyArray::<f64, _>::new(py, [3, 3], false) };
    let slice = unsafe { std::slice::from_raw_parts_mut(arr.data(), 9) };
    for r in 0..3 {
        for c in 0..3 {
            slice[r * 3 + c] = cols[c * 3 + r];
        }
    }
    arr
}

/// Pack a `&[bool]` inlier mask into a `(N,)` uint8 numpy array (1 = inlier).
pub(crate) fn mask_to_py<'py>(py: Python<'py>, inliers: &[bool]) -> Bound<'py, PyArray1<u8>> {
    let n = inliers.len();
    let arr = unsafe { PyArray::<u8, _>::new(py, [n], false) };
    let slice = unsafe { std::slice::from_raw_parts_mut(arr.data(), n) };
    for (dst, src) in slice.iter_mut().zip(inliers.iter()) {
        *dst = *src as u8;
    }
    arr
}
