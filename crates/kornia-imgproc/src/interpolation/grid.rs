use crate::parallel::prelude::*;
use kornia_tensor::{allocator::TensorAllocatorError, CpuTensor2, TensorError};
use num_traits::Float;

const ROWS_PER_TASK: usize = 16;

/// Create a meshgrid of x and y coordinates using a custom function
///
/// # Arguments
///
/// * `cols` - The number of columns (width) of the grid
/// * `rows` - The number of rows (height) of the grid
/// * `f` - A function that takes column and row indices (u, v) and returns (x, y) coordinates
///
/// # Returns
///
/// A tuple of two 2D tensors of shape (rows, cols) containing the x and y coordinates
///
/// # Errors
///
/// Returns [`TensorError::StorageError`] if either plane is too large or cannot be allocated,
/// or [`TensorError::UnsupportedOperation`] if `f` returns an error.
///
/// # Example
///
/// ```
/// use kornia_imgproc::interpolation::grid::meshgrid_from_fn;
///
/// let (map_x, map_y) = meshgrid_from_fn(3, 2, |u, v| {
///     Ok((u as f32 * 0.5, v as f32 * 2.0))
/// }).unwrap();
///
/// assert_eq!(map_x.shape, [2, 3]);
/// assert_eq!(map_y.shape, [2, 3]);
/// ```
pub fn meshgrid_from_fn<T>(
    cols: usize,
    rows: usize,
    f: impl Fn(usize, usize) -> Result<(T, T), Box<dyn std::error::Error + Send + Sync>> + Send + Sync,
) -> Result<(CpuTensor2<T>, CpuTensor2<T>), TensorError>
where
    T: Float + Send + Sync,
{
    let allocation_failed = || {
        TensorError::StorageError(TensorAllocatorError::AllocationFailed(format!(
            "cannot allocate a {rows} by {cols} meshgrid plane"
        )))
    };
    let len = rows.checked_mul(cols).ok_or_else(allocation_failed)?;
    // Reserve both planes before touching the pages of either one.
    let mut map_x = Vec::new();
    let mut map_y = Vec::new();
    for plane in [&mut map_x, &mut map_y] {
        plane
            .try_reserve_exact(len)
            .map_err(|_| allocation_failed())?;
    }
    map_x.resize(len, T::zero());
    map_y.resize(len, T::zero());

    // Bound the product by the checked length and keep empty grids chunkable.
    let chunk_elems = (ROWS_PER_TASK.min(rows) * cols).max(1);
    map_x
        .par_chunks_mut(chunk_elems)
        .zip_eq(map_y.par_chunks_mut(chunk_elems))
        .enumerate()
        .try_for_each(|(chunk_idx, (x_big, y_big))| {
            let row_base = chunk_idx * ROWS_PER_TASK;
            x_big
                .chunks_exact_mut(cols)
                .zip(y_big.chunks_exact_mut(cols))
                .enumerate()
                .try_for_each(|(dr, (row_x, row_y))| {
                    let v = row_base + dr;
                    for (u, (x, y)) in row_x.iter_mut().zip(row_y.iter_mut()).enumerate() {
                        let (x_out, y_out) = f(u, v)
                            .map_err(|e| TensorError::UnsupportedOperation(e.to_string()))?;
                        *x = x_out;
                        *y = y_out;
                    }
                    Ok::<(), TensorError>(())
                })
        })?;

    Ok((
        CpuTensor2::from_shape_vec([rows, cols], map_x)?,
        CpuTensor2::from_shape_vec([rows, cols], map_y)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_meshgrids_preserve_shape_without_calling_the_callback() -> Result<(), TensorError> {
        for (cols, rows) in [(0, 3), (3, 0), (0, 0)] {
            let (x, y) = meshgrid_from_fn::<f32>(cols, rows, |_, _| unreachable!())?;
            for plane in [x, y] {
                assert_eq!(plane.shape, [rows, cols]);
                assert!(plane.as_slice().is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn impossible_meshgrid_returns_allocation_failure() {
        // The element count fits for one row and overflows for two.
        for rows in [1, 2] {
            let result = meshgrid_from_fn::<f32>(usize::MAX, rows, |_, _| unreachable!());
            assert!(matches!(
                result,
                Err(TensorError::StorageError(
                    TensorAllocatorError::AllocationFailed(_)
                ))
            ));
        }
    }

    #[test]
    fn test_meshgrid_from_fn_identity() -> Result<(), TensorError> {
        let (map_x, map_y) = meshgrid_from_fn(3, 2, |u, v| Ok((u as f64, v as f64)))?;

        assert_eq!(map_x.shape, [2, 3]);
        assert_eq!(map_y.shape, [2, 3]);

        let expected_x = [0.0f64, 1.0, 2.0, 0.0, 1.0, 2.0];
        let expected_y = [0.0f64, 0.0, 0.0, 1.0, 1.0, 1.0];

        assert_eq!(map_x.as_slice(), expected_x.as_slice());
        assert_eq!(map_y.as_slice(), expected_y.as_slice());

        Ok(())
    }

    #[test]
    fn test_meshgrid_from_fn_scaled() -> Result<(), TensorError> {
        let (map_x, map_y) =
            meshgrid_from_fn(3, 2, |u, v| Ok((u as f32 * 0.5, v as f32 * 2.0))).unwrap();

        assert_eq!(map_x.shape, [2, 3]);
        assert_eq!(map_y.shape, [2, 3]);

        let expected_x = [0.0, 0.5, 1.0, 0.0, 0.5, 1.0];
        let expected_y = [0.0, 0.0, 0.0, 2.0, 2.0, 2.0];

        assert_eq!(map_x.as_slice(), expected_x.as_slice());
        assert_eq!(map_y.as_slice(), expected_y.as_slice());

        Ok(())
    }
}
