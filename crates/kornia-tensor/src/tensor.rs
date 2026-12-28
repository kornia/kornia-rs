use thiserror::Error;

use crate::resource::MemoryDomain;
use alloc::{
    format,
    string::{String, ToString},
    sync::Arc,
    vec,
    vec::Vec,
};
use core::any::Any;

use super::{
    allocator::{host_alloc, AllocHandle, TensorAllocatorError},
    storage::TensorStorage,
    view::TensorView,
};

/// An error type for tensor operations.
#[derive(Error, Debug, PartialEq)]
pub enum TensorError {
    /// Error when the cast operation fails.
    #[error("Failed to cast data")]
    CastError,

    /// The number of elements in the data does not match the shape of the tensor.
    #[error("The number of elements in the data does not match the shape of the tensor: {0}")]
    InvalidShape(usize),

    /// Index out of bounds.
    #[error("Index out of bounds. The index {0} is out of bounds.")]
    IndexOutOfBounds(usize),

    /// Error with the tensor storage.
    #[error("Error with the tensor storage: {0}")]
    StorageError(#[from] TensorAllocatorError),

    /// Dimension mismatch for operations requiring compatible shapes.
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// Unsupported operation for the given data type or tensor configuration.
    #[error("Unsupported operation: {0}")]
    UnsupportedOperation(String),

    /// The product of the shape dimensions (or its size in bytes) overflows `usize`.
    #[error("The shape {0:?} overflows usize")]
    ShapeOverflow(Vec<usize>),

    /// The shape/strides of a tensor address memory outside of its storage, or
    /// are otherwise invalid (e.g. `permute_axes` with a non-permutation).
    #[error("Invalid tensor layout: {0}")]
    InvalidLayout(String),
}

/// Computes the number of elements described by `shape`, checking for overflow.
///
/// # Arguments
///
/// * `shape` - The shape of the tensor.
///
/// # Returns
///
/// The product of all dimensions of `shape`.
///
/// # Errors
///
/// Returns [`TensorError::ShapeOverflow`] if the product overflows `usize`.
///
/// # Example
///
/// ```rust
/// use kornia_tensor::tensor::checked_numel;
///
/// assert_eq!(checked_numel(&[2, 3, 4]).unwrap(), 24);
/// assert!(checked_numel(&[1usize << 40, 1 << 40]).is_err());
/// ```
pub fn checked_numel<const N: usize>(shape: &[usize; N]) -> Result<usize, TensorError> {
    // A zero-sized dimension makes the product exactly 0, regardless of the order.
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| TensorError::ShapeOverflow(shape.to_vec()))
}

/// Computes the number of bytes needed to store `shape` elements of type `T`,
/// checking for overflow.
///
/// # Arguments
///
/// * `shape` - The shape of the tensor.
///
/// # Returns
///
/// `product(shape) * size_of::<T>()`.
///
/// # Errors
///
/// Returns [`TensorError::ShapeOverflow`] if the computation overflows `usize`.
pub fn checked_len_bytes<T, const N: usize>(shape: &[usize; N]) -> Result<usize, TensorError> {
    checked_numel(shape)?
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| TensorError::ShapeOverflow(shape.to_vec()))
}

/// Validates that every element addressed by `shape` and `strides` lies inside a
/// buffer holding `len` elements.
///
/// A layout is valid when either one of the dimensions is zero (no element is
/// addressed) or the largest reachable offset,
/// `sum((shape[i] - 1) * strides[i])`, is strictly smaller than `len`. All
/// arithmetic is checked, so an overflowing layout is rejected.
///
/// # Arguments
///
/// * `shape` - The logical shape.
/// * `strides` - The strides (in elements) of each dimension.
/// * `len` - Number of elements available in the backing buffer.
///
/// # Returns
///
/// `Ok(())` if every index `idx` with `idx[i] < shape[i]` maps to an offset `< len`.
///
/// # Errors
///
/// Returns [`TensorError::InvalidLayout`] if some element would be out of bounds
/// or the offset computation overflows.
///
/// # Example
///
/// ```rust
/// use kornia_tensor::tensor::validate_layout;
///
/// assert!(validate_layout(&[2, 3], &[3, 1], 6).is_ok());
/// assert!(validate_layout(&[2, 3], &[4, 1], 6).is_err());
/// assert!(validate_layout(&[0, 3], &[100, 1], 0).is_ok());
/// ```
pub fn validate_layout<const N: usize>(
    shape: &[usize; N],
    strides: &[usize; N],
    len: usize,
) -> Result<(), TensorError> {
    if shape.contains(&0) {
        return Ok(());
    }
    let max_offset = shape
        .iter()
        .zip(strides.iter())
        .try_fold(0usize, |acc, (&d, &s)| {
            (d - 1).checked_mul(s).and_then(|o| acc.checked_add(o))
        })
        .ok_or_else(|| {
            TensorError::InvalidLayout(format!(
                "offset computation overflows for shape {shape:?} and strides {strides:?}"
            ))
        })?;
    if max_offset >= len {
        return Err(TensorError::InvalidLayout(format!(
            "shape {shape:?} with strides {strides:?} reaches offset {max_offset}, \
             but the storage holds only {len} elements"
        )));
    }
    Ok(())
}

/// Computes the storage offset `sum(index[i] * strides[i])` of an element, checking
/// bounds and overflow.
///
/// # Arguments
///
/// * `index` - The multi-dimensional index of the element.
/// * `shape` - The logical shape.
/// * `strides` - The strides (in elements) of each dimension.
///
/// # Returns
///
/// `Some(offset)` if `index[i] < shape[i]` for every dimension and the offset
/// computation does not overflow, `None` otherwise. The offset is not checked against
/// the storage length; see [`validate_layout`].
///
/// # Example
///
/// ```rust
/// use kornia_tensor::tensor::checked_offset;
///
/// assert_eq!(checked_offset(&[1, 2], &[2, 3], &[3, 1]), Some(5));
/// assert_eq!(checked_offset(&[2, 0], &[2, 3], &[3, 1]), None);
/// ```
pub fn checked_offset<const N: usize>(
    index: &[usize; N],
    shape: &[usize; N],
    strides: &[usize; N],
) -> Option<usize> {
    let mut offset: usize = 0;
    for ((&idx, &dim), &stride) in index.iter().zip(shape).zip(strides) {
        if idx >= dim {
            return None;
        }
        offset = offset.checked_add(idx.checked_mul(stride)?)?;
    }
    Some(offset)
}

/// Computes the strides for a row-major (C-contiguous) tensor layout.
///
/// Strides define how many elements to skip in memory to move along each dimension.
/// For row-major layout, the rightmost dimension has stride 1, and each dimension's
/// stride is the product of all dimensions to its right.
///
/// # Arguments
///
/// * `shape` - The shape of the tensor
///
/// # Returns
///
/// An array of strides corresponding to each dimension.
///
/// # Examples
///
/// ```rust
/// use kornia_tensor::tensor::get_strides_from_shape;
///
/// // For a 2x3 matrix: [[a, b, c], [d, e, f]]
/// let strides = get_strides_from_shape([2, 3]);
/// assert_eq!(strides, [3, 1]); // Move 3 elements for rows, 1 for columns
///
/// // For a 2x3x4 tensor
/// let strides = get_strides_from_shape([2, 3, 4]);
/// assert_eq!(strides, [12, 4, 1]); // 12 = 3*4, 4 = 4*1, 1 = 1
/// ```
///
/// The partial products saturate at `usize::MAX` instead of wrapping. For any shape
/// whose element count fits in `usize` (which all constructors enforce) this only
/// affects strides of dimensions preceded by a zero-sized dimension, which are never
/// used to address an element.
pub fn get_strides_from_shape<const N: usize>(shape: [usize; N]) -> [usize; N] {
    let mut strides: [usize; N] = [0; N];
    let mut stride: usize = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        stride = stride.saturating_mul(shape[i]);
    }
    strides
}

/// True when `a` and `b` produce the same offset for every index inside `shape`.
///
/// An axis of extent 0 or 1 contributes nothing to the offset, so its stride is
/// ignored. The remaining axes have to match exactly.
fn strides_agree_on_addressed_axes<const N: usize>(
    shape: &[usize; N],
    a: &[usize; N],
    b: &[usize; N],
) -> bool {
    shape
        .iter()
        .zip(a.iter().zip(b.iter()))
        .all(|(&extent, (&stride_a, &stride_b))| extent <= 1 || stride_a == stride_b)
}

/// Checks that the non-broadcast axes tile all `len` storage slots without gaps or overlap.
///
/// A zero extent makes the entire shape empty. Otherwise, an axis of extent 1
/// has only index 0, and a zero stride repeats the same offset for every index.
/// Neither changes the set of reached slots, so omitting both keeps broadcasts
/// over dense storage eligible for the zip path.
fn layout_covers_storage<const N: usize>(
    shape: &[usize; N],
    strides: &[usize; N],
    len: usize,
) -> bool {
    if shape.contains(&0) {
        return false;
    }

    let mut axes = [(0usize, 0usize); N];
    let mut count = 0;
    for (&extent, &stride) in shape.iter().zip(strides) {
        if extent > 1 && stride > 0 {
            axes[count] = (extent, stride);
            count += 1;
        }
    }
    axes[..count].sort_unstable_by_key(|&(_, stride)| stride);

    // Each step along the next axis must skip exactly the block covered so far.
    let mut expected = 1usize;
    for &(extent, stride) in &axes[..count] {
        if stride != expected {
            return false;
        }
        expected = match expected.checked_mul(extent) {
            Some(n) => n,
            None => return false,
        };
    }
    expected == len
}

/// Storage offsets of every logical index, visited in row-major order.
///
/// The running offset uses wrapping arithmetic. For an index that is inside
/// `shape`, a layout whose elements sit in a real buffer has an offset that
/// fits in `usize`, so the wrapped sum equals that offset. The value produced
/// while an axis wraps is not yielded.
struct RowMajorOffsets<const N: usize> {
    shape: [usize; N],
    strides: [usize; N],
    index: [usize; N],
    offset: usize,
    remaining: usize,
}

impl<const N: usize> Iterator for RowMajorOffsets<N> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        let current = self.offset;
        self.remaining -= 1;
        for axis in (0..N).rev() {
            self.index[axis] += 1;
            self.offset = self.offset.wrapping_add(self.strides[axis]);
            if self.index[axis] < self.shape[axis] {
                break;
            }
            self.offset = self
                .offset
                .wrapping_sub(self.shape[axis].wrapping_mul(self.strides[axis]));
            self.index[axis] = 0;
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

/// Walk `(shape, strides)` in row-major order and yield `len` storage offsets.
fn row_major_offsets<const N: usize>(
    shape: [usize; N],
    strides: [usize; N],
    len: usize,
) -> RowMajorOffsets<N> {
    RowMajorOffsets {
        shape,
        strides,
        index: [0; N],
        offset: 0,
        remaining: len,
    }
}

/// Computes `product(shape)` and panics with a descriptive message on overflow.
///
/// Used by the infallible constructors (`from_shape_val`, `from_shape_fn`, `zeros`),
/// whose signatures cannot report an error. Such a shape could never be allocated.
fn numel_or_panic<const N: usize>(shape: &[usize; N]) -> usize {
    match checked_numel(shape) {
        Ok(n) => n,
        Err(_) => panic!("tensor shape {shape:?} overflows usize"),
    }
}

/// A multi-dimensional array (tensor) with owned data.
///
/// `Tensor` is the core data structure for storing and manipulating multi-dimensional arrays.
/// It combines data storage, shape information, and memory layout (strides) into a single,
/// type-safe structure with compile-time dimensionality checking.
///
/// # Type Parameters
///
/// * `T` - The element type stored in the tensor
/// * `N` - The number of dimensions (const generic, checked at compile time)
///
/// # Architecture
///
/// The tensor consists of three main components:
///
/// * **Storage** - Owns the actual data in a contiguous memory buffer managed by a runtime allocator handle
/// * **Shape** - Defines the size of each dimension
/// * **Strides** - Describes the memory layout for element access
///
/// # Memory Layout
///
/// By default, tensors use row-major (C-contiguous) layout where the rightmost dimension
/// varies fastest in memory. The strides array defines how many elements to skip when
/// moving along each dimension.
///
/// # Thread Safety
///
/// Tensors are `Send` and `Sync` when `T: Send + Sync`, allowing safe sharing
/// across thread boundaries.
///
/// # Examples
///
/// Creating a tensor from data:
///
/// ```rust
/// use kornia_tensor::Tensor;
///
/// let data = vec![1, 2, 3, 4, 5, 6];
/// let tensor = Tensor::<i32, 2>::from_shape_vec([2, 3], data).unwrap();
///
/// assert_eq!(tensor.shape, [2, 3]);
/// assert_eq!(tensor.strides, [3, 1]); // Row-major layout
/// assert_eq!(tensor.numel(), 6);
/// ```
///
/// Creating tensors with convenience constructors:
///
/// ```rust
/// use kornia_tensor::Tensor;
///
/// // All zeros
/// let zeros = Tensor::<f32, 2>::zeros([3, 3]);
///
/// // All ones
/// let ones = Tensor::<f32, 2>::from_shape_val([3, 3], 1.0);
///
/// // Generated with a function
/// let range = Tensor::<i32, 1>::from_shape_fn([10], |[i]| i as i32);
/// ```
pub struct Tensor<T, const N: usize> {
    /// The storage of the tensor.
    pub storage: TensorStorage<T>,
    /// The shape of the tensor.
    pub shape: [usize; N],
    /// The strides of the tensor data in memory.
    pub strides: [usize; N],
}

impl<T, const N: usize> Tensor<T, N> {
    /// Get the data of the tensor as a slice.
    ///
    /// # Returns
    ///
    /// A slice containing the data of the tensor.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.storage.as_slice()
    }

    /// Get the data of the tensor as a mutable slice.
    ///
    /// # Returns
    ///
    /// A mutable slice containing the data of the tensor.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [T] {
        self.storage.as_mut_slice()
    }

    /// Get the data of the tensor as a pointer.
    ///
    /// For a device tensor this is the device address, not a host pointer.
    ///
    /// A tensor with no elements, host or device, has a dangling pointer: non-null
    /// and aligned for `T` (for example `0x4` for `f32`), owned by no allocation.
    /// It must not be dereferenced or handed to the CUDA driver as an address.
    /// Interfaces that expect a null pointer for an empty buffer (the CUDA Array
    /// Interface and DLPack both do) must check for zero elements themselves.
    ///
    /// # Returns
    ///
    /// A pointer to the data of the tensor.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.storage.as_ptr()
    }

    /// Get the data of the tensor as a mutable pointer.
    ///
    /// Dangling for a tensor with no elements; see [`as_ptr`](Self::as_ptr).
    ///
    /// # Returns
    ///
    /// A mutable pointer to the data of the tensor.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.storage.as_mut_ptr()
    }

    /// Consumes the tensor and returns the underlying vector.
    ///
    /// This method destroys the tensor and returns ownership of the underlying data.
    /// The returned vector will have a length equal to the total number of elements in the tensor.
    ///
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.storage.into_vec()
    }

    /// Creates a new `Tensor` with the given shape and data.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A vector containing the data of the tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Errors
    ///
    /// If the number of elements in the data does not match the shape of the tensor, an error is returned.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    /// let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data).unwrap();
    /// assert_eq!(t.shape, [2, 2]);
    /// ```
    pub fn from_shape_vec(shape: [usize; N], data: Vec<T>) -> Result<Self, TensorError> {
        Self::from_shape_vec_in(shape, data, host_alloc())
    }

    /// Like [`from_shape_vec`](Self::from_shape_vec) but with an explicit allocator handle.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A vector containing the data of the tensor.
    /// * `alloc` - The allocator handle to associate with the tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeOverflow`] if the shape product overflows, or
    /// [`TensorError::InvalidShape`] if it does not match `data.len()`.
    pub fn from_shape_vec_in(
        shape: [usize; N],
        data: Vec<T>,
        alloc: AllocHandle,
    ) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape)?;
        if numel != data.len() {
            return Err(TensorError::InvalidShape(numel));
        }
        let storage = TensorStorage::from_vec(data, alloc);
        let strides = get_strides_from_shape(shape);
        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    /// Creates a new host `Tensor` from a data vector with an explicit shape and strides,
    /// validating that the layout is consistent with the data.
    ///
    /// Used by deserializers, where all three parts come from untrusted input.
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape of the tensor.
    /// * `strides` - The strides (in elements) of the tensor.
    /// * `data` - The tensor data.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Errors
    ///
    /// * [`TensorError::ShapeOverflow`] if the shape product overflows.
    /// * [`TensorError::InvalidShape`] if `product(shape) != data.len()`.
    /// * [`TensorError::InvalidLayout`] if `strides` address elements outside `data`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let t = Tensor::<u8, 2>::from_shape_strides_vec([2, 2], [2, 1], vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(t.get([1, 0]), Some(&3));
    /// assert!(Tensor::<u8, 2>::from_shape_strides_vec([2, 2], [4, 1], vec![1, 2, 3, 4]).is_err());
    /// ```
    pub fn from_shape_strides_vec(
        shape: [usize; N],
        strides: [usize; N],
        data: Vec<T>,
    ) -> Result<Self, TensorError> {
        let numel = checked_numel(&shape)?;
        if numel != data.len() {
            return Err(TensorError::InvalidShape(numel));
        }
        validate_layout(&shape, &strides, data.len())?;
        Ok(Self {
            storage: TensorStorage::from_vec(data, host_alloc()),
            shape,
            strides,
        })
    }

    /// Creates a new `Tensor` with the given shape and slice of data.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A slice containing the data of the tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Errors
    ///
    /// If the number of elements in the data does not match the shape of the tensor, an error is returned.
    pub fn from_shape_slice(shape: [usize; N], data: &[T]) -> Result<Self, TensorError>
    where
        T: Clone,
    {
        Self::from_shape_slice_in(shape, data, host_alloc())
    }

    /// Like [`from_shape_slice`](Self::from_shape_slice) but with an explicit allocator handle.
    pub fn from_shape_slice_in(
        shape: [usize; N],
        data: &[T],
        alloc: AllocHandle,
    ) -> Result<Self, TensorError>
    where
        T: Clone,
    {
        Self::from_shape_vec_in(shape, data.to_vec(), alloc)
    }

    /// Creates a new `Tensor` with the given shape and raw parts.
    ///
    /// The resulting tensor does not own the memory (see
    /// [`TensorStorage::from_raw_parts`]).
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A pointer to the data of the tensor.
    /// * `len` - The length of the buffer pointed to by `data`, in **bytes** (not elements).
    /// * `alloc` - The allocator handle to use.
    ///
    /// # Returns
    ///
    /// A new `Tensor` over the buffer.
    ///
    /// # Errors
    ///
    /// * [`TensorError::StorageError`] if `data` is null.
    /// * [`TensorError::ShapeOverflow`] if `product(shape) * size_of::<T>()` overflows.
    /// * [`TensorError::InvalidShape`] if `len` is not a multiple of `size_of::<T>()`
    ///   or is smaller than `product(shape) * size_of::<T>()` bytes.
    ///
    /// # Safety
    ///
    /// * `data` must be properly aligned for `T` and valid for reads and writes of
    ///   `len` bytes for the whole lifetime of the returned tensor.
    /// * The memory must not be freed or accessed through another mutable alias
    ///   while the tensor is alive.
    pub unsafe fn from_raw_parts(
        shape: [usize; N],
        data: *const T,
        len: usize,
        alloc: AllocHandle,
    ) -> Result<Self, TensorError>
    where
        T: Clone,
    {
        if data.is_null() {
            return Err(TensorError::StorageError(TensorAllocatorError::NullPointer));
        }
        let needed = checked_len_bytes::<T, N>(&shape)?;
        let elem_size = core::mem::size_of::<T>();
        if len < needed || (elem_size != 0 && !len.is_multiple_of(elem_size)) {
            return Err(TensorError::InvalidShape(needed));
        }
        // SAFETY: `data` is non-null (checked above); the caller guarantees it is aligned
        // and valid for `len` bytes for the lifetime of the storage.
        let storage = unsafe { TensorStorage::from_raw_parts(data, len, alloc) };
        let strides = get_strides_from_shape(shape);
        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    /// Creates a new `Tensor` with the given shape and a default value.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `value` - The default value to fill the tensor with.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let t = Tensor::<u8, 1>::from_shape_val([4], 0);
    /// assert_eq!(t.as_slice(), vec![0, 0, 0, 0]);
    ///
    /// let t = Tensor::<u8, 2>::from_shape_val([2, 2], 1);
    /// assert_eq!(t.as_slice(), vec![1, 1, 1, 1]);
    ///
    /// let t = Tensor::<u8, 3>::from_shape_val([2, 1, 3], 2);
    /// assert_eq!(t.as_slice(), vec![2, 2, 2, 2, 2, 2]);
    /// ```
    pub fn from_shape_val(shape: [usize; N], value: T) -> Self
    where
        T: Clone,
    {
        Self::from_shape_val_in(shape, value, host_alloc())
    }

    /// Like [`from_shape_val`](Self::from_shape_val) but with an explicit allocator handle.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `value` - The default value to fill the tensor with.
    /// * `alloc` - The allocator handle to associate with the tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Panics
    ///
    /// Panics if the product of `shape` overflows `usize` (such a tensor could never
    /// be allocated; the allocation itself would fail as well).
    pub fn from_shape_val_in(shape: [usize; N], value: T, alloc: AllocHandle) -> Self
    where
        T: Clone,
    {
        let numel = numel_or_panic(&shape);
        let data = vec![value; numel];
        let storage = TensorStorage::from_vec(data, alloc);
        let strides = get_strides_from_shape(shape);
        Self {
            storage,
            shape,
            strides,
        }
    }

    /// Create a new `Tensor` with the given shape and a function to generate the data.
    ///
    /// The function `f` is called with the index of the element to generate.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `f` - The function to generate the data.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let t = Tensor::<u8, 1>::from_shape_fn([4], |[i]| i as u8);
    /// assert_eq!(t.as_slice(), vec![0, 1, 2, 3]);
    ///
    /// let t = Tensor::<u8, 2>::from_shape_fn([2, 2], |[i, j]| (i * 2 + j) as u8);
    /// assert_eq!(t.as_slice(), vec![0, 1, 2, 3]);
    /// ```
    pub fn from_shape_fn<F>(shape: [usize; N], f: F) -> Self
    where
        F: Fn([usize; N]) -> T,
    {
        Self::from_shape_fn_in(shape, host_alloc(), f)
    }

    /// Like [`from_shape_fn`](Self::from_shape_fn) but with an explicit allocator handle.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `alloc` - The allocator handle to associate with the tensor.
    /// * `f` - The function to generate the data.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Panics
    ///
    /// Panics if the product of `shape` overflows `usize`.
    pub fn from_shape_fn_in<F>(shape: [usize; N], alloc: AllocHandle, f: F) -> Self
    where
        F: Fn([usize; N]) -> T,
    {
        let numel = numel_or_panic(&shape);
        let data: Vec<T> = (0..numel)
            .map(|i| {
                let mut index = [0; N];
                let mut j = i;
                for k in (0..N).rev() {
                    index[k] = j % shape[k];
                    j /= shape[k];
                }
                f(index)
            })
            .collect();
        let storage = TensorStorage::from_vec(data, alloc);
        let strides = get_strides_from_shape(shape);
        Self {
            storage,
            shape,
            strides,
        }
    }

    /// Creates a tensor from a foreign borrowed buffer with zero-copy, specifying its memory domain.
    ///
    /// The `keepalive` argument ensures that the external owner of the memory
    /// (e.g., a GStreamer buffer or C++ reference count) is not dropped until
    /// this tensor and all its views are destroyed.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A pointer to the data of the tensor.
    /// * `len` - The length of the data.
    /// * `domain` - The memory domain (Host or Device) where the data resides.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Panics
    ///
    /// Panics if `data` is null (after shape validation and byte-length overflow checks succeed,
    /// which return `Err`). Calling `as_slice` or [`as_slice_mut`](Self::as_slice_mut) later
    /// panics when `domain` is [`MemoryDomain::Device`].
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and properly aligned for `T`.
    /// - When `len > 0`, `data` must point into a single allocated object containing at least
    ///   `len` initialized elements of `T`, with `len * size_of::<T>() <= isize::MAX`.
    /// - `domain` must match the memory domain where `data` resides.
    /// - The memory must remain valid (not freed externally) for the lifetime of `keepalive`.
    /// - While a shared slice from the tensor or a view is in use, the memory must not be written
    ///   through another alias.
    /// - While a mutable slice from the tensor or a view is in use, no other alias may read or
    ///   write the memory.
    /// - If a mutable slice is obtained (for example via [`as_slice_mut`](Self::as_slice_mut)) or
    ///   the tensor is written through, `data` must carry write provenance (must not be derived
    ///   from a shared reference) and the memory must be writable.
    pub unsafe fn from_borrowed(
        shape: [usize; N],
        data: *const T,
        len: usize,
        domain: MemoryDomain,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, TensorError> {
        let expected_len = checked_numel(&shape)?;
        if expected_len != len {
            return Err(TensorError::InvalidShape(expected_len));
        }

        let len_bytes = expected_len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| TensorError::ShapeOverflow(shape.to_vec()))?;

        // SAFETY: `len_bytes` matches `len * size_of::<T>()` without `usize` overflow (checked
        // above); non-null, alignment, single initialized allocation within `isize::MAX`,
        // lifetime, domain, aliasing, and write-provenance rules come from `# Safety`.
        let storage = unsafe {
            TensorStorage::from_borrowed(data, len_bytes, host_alloc(), domain, keepalive)
        };

        let strides = get_strides_from_shape(shape);

        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    /// Creates a tensor from a foreign borrowed buffer with zero-copy.
    ///
    /// The `keepalive` argument ensures that the external owner of the memory
    /// (e.g., a GStreamer buffer or C++ reference count) is not dropped until
    /// this tensor and all its views are destroyed.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A pointer to the data of the tensor.
    /// * `len` - The length of the data.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Panics
    ///
    /// Panics if `data` is null (after shape validation and byte-length overflow checks succeed,
    /// which return `Err`).
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and properly aligned for `T`.
    /// - When `len > 0`, `data` must point into a single allocated object containing at least
    ///   `len` initialized elements of `T`, with `len * size_of::<T>() <= isize::MAX`.
    /// - `data` must reside in [`MemoryDomain::Host`] memory (use [`Self::from_borrowed`] for
    ///   [`MemoryDomain::Unified`] or [`MemoryDomain::Device`] memory).
    /// - The memory must remain valid (not freed externally) for the lifetime of `keepalive`.
    /// - While a shared slice from the tensor or a view is in use, the memory must not be written
    ///   through another alias.
    /// - While a mutable slice from the tensor or a view is in use, no other alias may read or
    ///   write the memory.
    /// - If a mutable slice is obtained (for example via [`as_slice_mut`](Self::as_slice_mut)) or
    ///   the tensor is written through, `data` must carry write provenance (must not be derived
    ///   from a shared reference) and the memory must be writable.
    pub unsafe fn from_borrowed_host(
        shape: [usize; N],
        data: *const T,
        len: usize,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, TensorError> {
        // SAFETY: forwards the caller's `# Safety` contract with `MemoryDomain::Host`.
        unsafe { Self::from_borrowed(shape, data, len, MemoryDomain::Host, keepalive) }
    }

    /// Creates a read-only tensor from a foreign borrowed buffer with zero-copy, specifying its memory domain.
    ///
    /// Similar to `from_borrowed_host`, but strictly forbids mutable access
    /// to the underlying foreign memory slice.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A pointer to the data of the tensor.
    /// * `len` - The length of the data.
    /// * `domain` - The memory domain (Host or Device) where the data resides.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Panics
    ///
    /// Panics if `data` is null (after shape validation and byte-length overflow checks succeed,
    /// which return `Err`). Calling [`as_slice_mut`](Self::as_slice_mut) or
    /// [`as_mut_ptr`](Self::as_mut_ptr) always panics on read-only storage, and calling
    /// `as_slice` panics when `domain` is [`MemoryDomain::Device`].
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and properly aligned for `T`.
    /// - When `len > 0`, `data` must point into a single allocated object readable for at least
    ///   `len` initialized elements of `T`, with `len * size_of::<T>() <= isize::MAX`.
    /// - `domain` must match the memory domain where `data` resides.
    /// - The memory must remain valid (not freed externally) for the lifetime of `keepalive`.
    /// - The memory must not be mutated (except inside `core::cell::UnsafeCell`) while a slice
    ///   borrowed from the tensor or a view is in use.
    pub unsafe fn from_borrowed_readonly(
        shape: [usize; N],
        data: *const T,
        len: usize,
        domain: MemoryDomain,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, TensorError> {
        let expected_len = checked_numel(&shape)?;
        if expected_len != len {
            return Err(TensorError::InvalidShape(expected_len));
        }

        let len_bytes = expected_len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| TensorError::ShapeOverflow(shape.to_vec()))?;

        // SAFETY: `len_bytes` matches `len * size_of::<T>()` without `usize` overflow (checked
        // above); non-null, alignment, single initialized allocation within `isize::MAX`,
        // lifetime, domain, and aliasing rules come from `# Safety`, and read-only mode prevents
        // mutable slice access.
        let storage = unsafe {
            TensorStorage::from_borrowed_readonly(data, len_bytes, host_alloc(), domain, keepalive)
        };

        let strides = get_strides_from_shape(shape);

        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    /// Creates a read-only tensor from a foreign borrowed buffer with zero-copy.
    ///
    /// Similar to `from_borrowed_host`, but strictly forbids mutable access
    /// to the underlying foreign memory slice.
    ///
    /// # Arguments
    ///
    /// * `shape` - An array containing the shape of the tensor.
    /// * `data` - A pointer to the data of the tensor.
    /// * `len` - The length of the data.
    /// * `keepalive` - A thread safe pointer to the host buffer.
    ///
    /// # Panics
    ///
    /// Panics if `data` is null (after shape validation and byte-length overflow checks succeed,
    /// which return `Err`). Calling [`as_slice_mut`](Self::as_slice_mut) or
    /// [`as_mut_ptr`](Self::as_mut_ptr) always panics on read-only storage.
    ///
    /// # Safety
    ///
    /// - `data` must be non-null and properly aligned for `T`.
    /// - When `len > 0`, `data` must point into a single allocated object readable for at least
    ///   `len` initialized elements of `T`, with `len * size_of::<T>() <= isize::MAX`.
    /// - `data` must reside in [`MemoryDomain::Host`] memory (use
    ///   [`Self::from_borrowed_readonly`] for [`MemoryDomain::Unified`] or
    ///   [`MemoryDomain::Device`] memory).
    /// - The memory must remain valid (not freed externally) for the lifetime of `keepalive`.
    /// - The memory must not be mutated (except inside `core::cell::UnsafeCell`) while a slice
    ///   borrowed from the tensor or a view is in use.
    pub unsafe fn from_borrowed_host_readonly(
        shape: [usize; N],
        data: *const T,
        len: usize,
        keepalive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, TensorError> {
        // SAFETY: forwards the caller's `# Safety` contract with `MemoryDomain::Host` and
        // read-only mode.
        unsafe { Self::from_borrowed_readonly(shape, data, len, MemoryDomain::Host, keepalive) }
    }

    /// Returns the number of elements in the tensor storage.
    ///
    /// # Returns
    ///
    /// The number of elements held by the backing storage (0 for zero-sized `T`).
    #[inline]
    pub fn numel(&self) -> usize {
        self.storage.num_elements()
    }

    /// Checks that the tensor's `shape` and `strides` only address elements inside
    /// its storage.
    ///
    /// `shape`, `strides` and `storage` are public fields, so a tensor may be put in
    /// an inconsistent state by safe code. Every unsafe fast path that trusts the
    /// layout should call this (or an equivalent check) first.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the layout is in bounds.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidLayout`] if any element addressed by the
    /// layout is outside the storage.
    pub fn check_layout(&self) -> Result<(), TensorError> {
        validate_layout(&self.shape, &self.strides, self.numel())
    }

    /// Get the offset of the element at the given index.
    ///
    /// # Arguments
    ///
    /// * `index` - The list of indices to get the element from.
    ///
    /// # Returns
    ///
    /// The offset of the element at the given index.
    pub fn get_iter_offset(&self, index: [usize; N]) -> Option<usize> {
        checked_offset(&index, &self.shape, &self.strides)
    }

    /// Get the offset of the element at the given index without checking dim sizes.
    ///
    /// # Arguments
    ///
    /// * `index` - The list of indices to get the element from.
    ///
    /// # Returns
    ///
    /// The offset of the element at the given index.
    pub fn get_iter_offset_unchecked(&self, index: [usize; N]) -> usize {
        let mut offset: usize = 0;
        for (&idx, stride) in index.iter().zip(self.strides) {
            offset = offset.wrapping_add(idx.wrapping_mul(stride));
        }
        offset
    }

    /// Get the index of the element at the given offset without checking dim sizes. The reverse of `Self::get_iter_offset_unchecked`.
    ///
    /// The index is computed greedily from the outermost to the innermost dimension,
    /// which inverts [`get_iter_offset_unchecked`](Self::get_iter_offset_unchecked) for
    /// row-major layouts (including padded ones, e.g. strides `[5, 2, 1]`). A zero
    /// stride (broadcast dimension) always yields index `0` for that dimension.
    ///
    /// # Arguments
    ///
    /// * `offset` - The offset of the element at the given index.
    ///
    /// # Returns
    ///
    /// The array of indices to get the element from.
    pub fn get_index_unchecked(&self, offset: usize) -> [usize; N] {
        let mut idx = [0; N];
        let mut rem = offset;
        for (dim_i, &s) in self.strides.iter().enumerate() {
            if s == 0 {
                continue;
            }
            idx[dim_i] = rem / s;
            rem %= s;
        }

        idx
    }

    /// Get the index of the element at the given offset. The reverse of `Self::get_iter_offset`.
    ///
    /// # Arguments
    ///
    /// * `offset` - The offset of the element at the given index.
    ///
    /// # Returns
    ///
    /// The array of indices to get the element from.
    ///
    /// # Errors
    ///
    /// If the offset is out of bounds (>= numel), an error is returned.
    pub fn get_index(&self, offset: usize) -> Result<[usize; N], TensorError> {
        if offset >= self.numel() {
            return Err(TensorError::IndexOutOfBounds(offset));
        }
        let idx = self.get_index_unchecked(offset);

        Ok(idx)
    }

    /// Get the element at the given index without checking if the index is out of bounds.
    ///
    /// For a checked alternative use [`get`](Self::get).
    ///
    /// # Arguments
    ///
    /// * `index` - The list of indices to get the element from.
    ///
    /// # Returns
    ///
    /// A reference to the element at the given index.
    ///
    /// # Safety
    ///
    /// The offset `sum(index[i] * strides[i])` must be smaller than
    /// [`numel`](Self::numel) (the number of elements in the storage). This holds when
    /// `index[i] < shape[i]` for every dimension **and** the tensor layout is valid
    /// (see [`check_layout`](Self::check_layout)); since `shape`/`strides` are public
    /// fields the caller is responsible for both.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    ///
    /// let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data).unwrap();
    /// // SAFETY: all indices are within the [2, 2] shape of a freshly built tensor.
    /// unsafe {
    ///     assert_eq!(*t.get_unchecked([0, 0]), 1);
    ///     assert_eq!(*t.get_unchecked([0, 1]), 2);
    ///     assert_eq!(*t.get_unchecked([1, 0]), 3);
    ///     assert_eq!(*t.get_unchecked([1, 1]), 4);
    /// }
    /// ```
    #[inline]
    pub unsafe fn get_unchecked(&self, index: [usize; N]) -> &T {
        let offset = self.get_iter_offset_unchecked(index);
        // SAFETY: the caller guarantees `offset < self.numel()` (see `# Safety`).
        unsafe { self.storage.as_slice().get_unchecked(offset) }
    }

    /// Get the element at the given index, checking if the index is out of bounds.
    ///
    /// # Arguments
    ///
    /// * `index` - The list of indices to get the element from.
    ///
    /// # Returns
    ///
    /// A reference to the element at the given index.
    ///
    /// # Errors
    ///
    /// If the index is out of bounds, an error is returned.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    ///
    /// let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data).unwrap();
    ///
    /// assert_eq!(t.get([0, 0]), Some(&1));
    /// assert_eq!(t.get([0, 1]), Some(&2));
    /// assert_eq!(t.get([1, 0]), Some(&3));
    /// assert_eq!(t.get([1, 1]), Some(&4));
    ///
    /// assert!(t.get([2, 0]).is_none());
    /// ```
    pub fn get(&self, index: [usize; N]) -> Option<&T> {
        self.get_iter_offset(index)
            .and_then(|i| self.storage.as_slice().get(i))
    }

    /// Reshape the tensor to a new shape.
    ///
    /// # Arguments
    ///
    /// * `shape` - The new shape of the tensor.
    ///
    /// # Returns
    ///
    /// A new `TensorView` instance.
    ///
    /// # Errors
    ///
    /// If the number of elements in the new shape does not match the number of elements in the tensor, an error is returned.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    ///
    /// let t = Tensor::<u8, 1>::from_shape_vec([4], data).unwrap();
    /// let t2 = t.reshape([2, 2]).unwrap();
    /// assert_eq!(t2.shape, [2, 2]);
    /// assert_eq!(t2.as_slice(), vec![1, 2, 3, 4]);
    /// assert_eq!(t2.strides, [2, 1]);
    /// assert_eq!(t2.numel(), 4);
    /// ```
    pub fn reshape<const M: usize>(
        &self,
        shape: [usize; M],
    ) -> Result<TensorView<'_, T, M>, TensorError> {
        let numel = checked_numel(&shape)?;
        if numel != self.numel() {
            return Err(TensorError::DimensionMismatch(format!(
                "Cannot reshape tensor of shape {:?} with {} elements to shape {:?} with {} elements",
                self.shape, self.numel(), shape, numel
            )));
        }

        let strides = get_strides_from_shape(shape);

        Ok(TensorView {
            storage: &self.storage,
            shape,
            strides,
        })
    }

    /// Permutes (reorders) the dimensions of the tensor.
    ///
    /// This is a zero-copy operation that returns a view with reordered dimensions.
    /// The underlying data is not moved; only the shape and strides are adjusted.
    /// Common use cases include matrix transposition and changing data layout.
    ///
    /// # Arguments
    ///
    /// * `axes` - An array specifying the new dimension order. `axes[i]` indicates which
    ///   source dimension becomes the i-th dimension in the output.
    ///
    /// # Returns
    ///
    /// A [`TensorView`] with permuted dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidLayout`] if `axes` is not a permutation of
    /// `0..N` (an axis is out of range or repeated).
    ///
    /// # Examples
    ///
    /// Transposing a 2D tensor (matrix):
    ///
    /// ```rust
    /// use kornia_tensor::Tensor;
    ///
    /// let data = vec![1, 2, 3, 4, 5, 6];
    /// let tensor = Tensor::<i32, 2>::from_shape_vec([2, 3], data).unwrap();
    ///
    /// // Transpose by swapping dimensions
    /// let transposed = tensor.permute_axes([1, 0]).unwrap();
    /// assert_eq!(transposed.shape, [3, 2]);
    ///
    /// // Repeated axes are rejected.
    /// assert!(tensor.permute_axes([0, 0]).is_err());
    /// ```
    pub fn permute_axes(&self, axes: [usize; N]) -> Result<TensorView<'_, T, N>, TensorError> {
        let mut seen = [false; N];
        for &axis in axes.iter() {
            if axis >= N || seen[axis] {
                return Err(TensorError::InvalidLayout(format!(
                    "axes {axes:?} are not a permutation of 0..{N}"
                )));
            }
            seen[axis] = true;
        }

        let mut new_shape = [0; N];
        let mut new_strides = [0; N];
        for (i, &axis) in axes.iter().enumerate() {
            new_shape[i] = self.shape[axis];
            new_strides[i] = self.strides[axis];
        }

        Ok(TensorView {
            storage: &self.storage,
            shape: new_shape,
            strides: new_strides,
        })
    }

    /// Return a view of the tensor.
    ///
    /// The view is a reference to the tensor storage with a different shape and strides.
    ///
    /// # Returns
    ///
    /// A `TensorView` instance.
    pub fn view(&self) -> TensorView<'_, T, N> {
        TensorView {
            storage: &self.storage,
            shape: self.shape,
            strides: self.strides,
        }
    }

    /// Create a new tensor with all elements set to zero.
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape of the tensor.
    ///
    /// # Returns
    pub fn zeros(shape: [usize; N]) -> Tensor<T, N>
    where
        T: Clone + num_traits::Zero,
    {
        Self::zeros_in(shape, host_alloc())
    }

    /// Like [`zeros`](Self::zeros) but with an explicit allocator handle.
    pub fn zeros_in(shape: [usize; N], alloc: AllocHandle) -> Tensor<T, N>
    where
        T: Clone + num_traits::Zero,
    {
        Self::from_shape_val_in(shape, T::zero(), alloc)
    }

    /// Apply a function to each element of the tensor.
    ///
    /// # Arguments
    ///
    /// * `f` - The function to apply to each element.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    /// let t = Tensor::<u8, 1>::from_shape_vec([4], data).unwrap();
    ///
    /// let t2 = t.map(|x| *x + 1);
    /// assert_eq!(t2.as_slice(), vec![2, 3, 4, 5]);
    /// ```
    pub fn map<U, F>(&self, f: F) -> Tensor<U, N>
    where
        F: Fn(&T) -> U,
    {
        let data: Vec<U> = self.as_slice().iter().map(f).collect();
        let storage = TensorStorage::from_vec(data, self.storage.alloc().clone());

        Tensor {
            storage,
            shape: self.shape,
            strides: self.strides,
        }
    }

    /// Checks if the tensor has a standard contiguous (row-major) memory layout.
    ///
    /// A standard layout means the tensor's data is stored contiguously in memory
    /// following row-major order, where the rightmost dimension varies fastest.
    /// This is important for performance in many operations and for interoperability
    /// with other libraries.
    ///
    /// # Returns
    ///
    /// `true` if the tensor has contiguous row-major layout, `false` otherwise.
    pub fn is_standard_layout(&self) -> bool {
        let mut expected_stride: usize = 1;
        for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
            if stride != expected_stride {
                return false;
            }
            expected_stride = expected_stride.saturating_mul(dim);
        }
        true
    }

    /// Converts the tensor to standard contiguous (row-major) memory layout.
    ///
    /// If the tensor already has standard layout, returns a clone. Otherwise, creates a new
    /// tensor with contiguous memory by copying elements in the correct order according to
    /// the current shape and strides.
    ///
    /// # Arguments
    ///
    /// * `alloc` - The allocator handle to use for the new tensor if reallocation is needed
    ///
    /// # Returns
    ///
    /// A new tensor with standard layout on success.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimensionMismatch`] if the tensor's shape and data are inconsistent.
    pub fn to_standard_layout(&self, alloc: AllocHandle) -> Result<Self, TensorError>
    where
        T: Clone + core::fmt::Debug,
    {
        self.check_layout()?;
        if self.is_standard_layout() {
            return Ok(self.clone());
        }

        let total_elems: usize = checked_numel(&self.shape)?;
        let mut flat = Vec::with_capacity(total_elems);
        let slice = self.storage.as_slice();

        for offset in row_major_offsets(self.shape, self.strides, total_elems) {
            // `check_layout` put every yielded offset inside `slice`.
            flat.push(slice[offset].clone());
        }

        Tensor::from_shape_vec_in(self.shape, flat, alloc).map_err(|_| {
            TensorError::DimensionMismatch(format!(
                "Cannot construct tensor of shape {:?} with {:?} elements",
                self.shape, total_elems,
            ))
        })
    }

    /// Cast the tensor to a new type.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data: Vec<u8> = vec![1, 2, 3, 4];
    /// let t = Tensor::<u8, 1>::from_shape_vec([4], data).unwrap();
    ///
    /// let t2 = t.cast::<f32>();
    /// assert_eq!(t2.as_slice(), vec![1.0, 2.0, 3.0, 4.0]);
    /// ```
    pub fn cast<U>(&self) -> Tensor<U, N>
    where
        U: From<T>,
        T: Clone,
    {
        let mut data: Vec<U> = Vec::with_capacity(self.numel());
        self.as_slice().iter().for_each(|x| {
            data.push(U::from(x.clone()));
        });
        let storage = TensorStorage::from_vec(data, self.storage.alloc().clone());
        Tensor {
            storage,
            shape: self.shape,
            strides: self.strides,
        }
    }

    /// Perform an element-wise operation on two tensors.
    ///
    /// Elements are paired by logical index. The fast path zips the storages and
    /// keeps `self`'s strides only when both storages have the same length, strides
    /// agree on every axis of extent greater than 1, and either `T` is zero-sized
    /// or the shape is nonempty and the layout covers every storage slot exactly
    /// once after ignoring axes of extent 1 or stride 0.
    /// This includes dense layouts, transposes and broadcasts over dense storage.
    ///
    /// Otherwise the operation walks logical indices and returns row-major strides.
    /// If any extent is zero, the result is empty and `op` is never called.
    ///
    /// # Arguments
    ///
    /// * `other` - The other tensor to perform the operation with.
    /// * `op` - The operation to perform.
    ///
    /// # Returns
    ///
    /// A new `Tensor` instance.
    ///
    /// # Errors
    ///
    /// * [`TensorError::DimensionMismatch`] if the shapes differ.
    /// * [`TensorError::UnsupportedOperation`] if the tensors live in different memory
    ///   domains.
    /// * [`TensorError::InvalidLayout`] if the row-major path is taken and either layout
    ///   addresses elements outside its storage.
    /// * [`TensorError::ShapeOverflow`] if the logical element count overflows `usize`,
    ///   or the row-major output cannot be reserved. `try_reserve_exact` reports both
    ///   a byte-length overflow and an allocator failure, and `TryReserveError::kind`
    ///   is still unstable, so both come back as `ShapeOverflow`.
    /// * [`TensorError::IndexOutOfBounds`] only if the offset walk disagrees with
    ///   `check_layout`. That is a logic error in the walk, not a caller error.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_tensor::Tensor;
    ///
    /// let data1: Vec<u8> = vec![1, 2, 3, 4];
    /// let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1).unwrap();
    ///
    /// let data2: Vec<u8> = vec![1, 2, 3, 4];
    /// let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2).unwrap();
    ///
    /// let t3 = t1.element_wise_op(&t2, |a, b| *a + *b).unwrap();
    /// assert_eq!(t3.as_slice(), vec![2, 4, 6, 8]);
    /// ```
    pub fn element_wise_op<F>(
        &self,
        other: &Tensor<T, N>,
        op: F,
    ) -> Result<Tensor<T, N>, TensorError>
    where
        F: Fn(&T, &T) -> T,
    {
        if self.shape != other.shape {
            return Err(TensorError::DimensionMismatch(format!(
                "Shapes {:?} and {:?} are not compatible for element-wise operations",
                self.shape, other.shape
            )));
        }

        if self.storage.domain() != other.storage.domain() {
            return Err(TensorError::UnsupportedOperation(format!(
                "element-wise op on tensors in different memory domains: {:?} vs {:?}",
                self.storage.domain(),
                other.storage.domain()
            )));
        }

        // Equal lengths and matching strides on non-unit axes let us check coverage
        // once for both tensors so `op` never sees padding. For zero-sized `T`,
        // both slices are empty, so zipping never calls `op`.
        if self.numel() == other.numel()
            && strides_agree_on_addressed_axes(&self.shape, &self.strides, &other.strides)
            && (core::mem::size_of::<T>() == 0
                || layout_covers_storage(&self.shape, &self.strides, self.numel()))
        {
            let data = self
                .as_slice()
                .iter()
                .zip(other.as_slice().iter())
                .map(|(a, b)| op(a, b))
                .collect();

            let storage = TensorStorage::from_vec(data, self.storage.alloc().clone());

            return Ok(Tensor {
                storage,
                shape: self.shape,
                strides: self.strides,
            });
        }

        // Walk logical indices in row-major order. A zero extent yields no offsets.
        self.check_layout()?;
        other.check_layout()?;
        let total = checked_numel(&self.shape)?;
        // `Vec::with_capacity` panics when the byte length overflows `usize` or
        // exceeds `isize::MAX`. A stride-0 axis can pass `check_layout` with a tiny
        // buffer and a logical shape that large, so reserve fallibly instead.
        let mut data = Vec::new();
        // `TryReserveError::kind` is unstable (rust-lang/rust#48043), so an
        // allocator failure cannot be told apart from a capacity overflow here.
        data.try_reserve_exact(total)
            .map_err(|_| TensorError::ShapeOverflow(self.shape.to_vec()))?;
        let (lhs, rhs) = (self.as_slice(), other.as_slice());
        let offsets = row_major_offsets(self.shape, self.strides, total).zip(row_major_offsets(
            self.shape,
            other.strides,
            total,
        ));
        for (off_a, off_b) in offsets {
            // `check_layout` put both offsets inside their buffers. Checked access
            // keeps a logic error in the offset walk from panicking.
            let a = lhs.get(off_a).ok_or(TensorError::IndexOutOfBounds(off_a))?;
            let b = rhs.get(off_b).ok_or(TensorError::IndexOutOfBounds(off_b))?;
            data.push(op(a, b));
        }

        let storage = TensorStorage::from_vec(data, self.storage.alloc().clone());

        Ok(Tensor {
            storage,
            shape: self.shape,
            strides: get_strides_from_shape(self.shape),
        })
    }
}

impl<T: Clone, const N: usize> Clone for Tensor<T, N> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            shape: self.shape,
            strides: self.strides,
        }
    }
}

impl<T, const N: usize> core::fmt::Display for Tensor<T, N>
where
    T: core::fmt::Display + core::fmt::LowerExp,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let width = self
            .storage
            .as_slice()
            .iter()
            .map(|v| format!("{v:.4}").len())
            .max()
            .unwrap_or(0);

        let scientific = width > 8;

        let should_mask: [bool; N] = self.shape.map(|s| s > 8);
        let mut skip_until = 0;

        for (i, v) in self.storage.as_slice().iter().enumerate() {
            if i < skip_until {
                continue;
            }
            let mut value = String::new();
            let mut prefix = String::new();
            let mut suffix = String::new();
            let mut separator = ",".to_string();
            let mut last_size = 1;
            for (dim, (&size, maskable)) in self.shape.iter().zip(should_mask).enumerate().rev() {
                let prod = size * last_size;
                if i % prod == (3 * last_size) && maskable {
                    let pad = if dim == (N - 1) { 0 } else { dim + 1 };
                    value = format!("{}...", " ".repeat(pad));
                    skip_until = i + (size - 4) * last_size;
                    prefix = "".to_string();
                    if dim != (N - 1) {
                        separator = "\n".repeat(N - 1 - dim);
                    }
                    break;
                } else if i % prod == 0 {
                    prefix.push('[');
                } else if (i + 1) % prod == 0 {
                    suffix.push(']');
                    separator.push('\n');
                    if dim == 0 {
                        separator = "".to_string();
                    }
                } else {
                    break;
                }
                last_size = prod;
            }
            if !prefix.is_empty() {
                prefix = format!("{prefix:>N$}");
            }

            if value.is_empty() {
                value = if scientific {
                    let num = format!("{v:.4e}");
                    let (before, after) = num.split_once('e').unwrap_or((num.as_str(), ""));
                    let after = if let Some(stripped) = after.strip_prefix('-') {
                        format!("-{stripped:0>2}")
                    } else {
                        format!("+{after:0>2}")
                    };
                    format!("{before}e{after}")
                } else {
                    let rounded = format!("{v:.4}");
                    format!("{rounded:>width$}")
                }
            };
            write!(f, "{prefix}{value}{suffix}{separator}",)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use core::any::Any;
    use core::cell::Cell;
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::allocator::host_alloc;
    use crate::storage::TensorStorage;
    use crate::tensor::{get_strides_from_shape, Tensor, TensorError};

    struct MockForeignBuffer {
        ptr: *mut f32,
        len: usize,
        is_dropped: Arc<AtomicBool>,
    }

    unsafe impl Send for MockForeignBuffer {}
    unsafe impl Sync for MockForeignBuffer {}

    impl MockForeignBuffer {
        fn new(data: Vec<f32>, flag: Arc<AtomicBool>) -> Self {
            let mut leaked_data = core::mem::ManuallyDrop::new(data);

            Self {
                ptr: leaked_data.as_mut_ptr(),
                len: leaked_data.len(),
                is_dropped: flag,
            }
        }
    }

    impl Drop for MockForeignBuffer {
        fn drop(&mut self) {
            unsafe {
                let _ = Vec::from_raw_parts(self.ptr, self.len, self.len);
            }

            self.is_dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn test_borrowed_host_lifecycle() -> Result<(), TensorError> {
        let dropped_flag = Arc::new(AtomicBool::new(false));
        let buffer = MockForeignBuffer::new(vec![1.0, 2.0, 3.00, 4.0], dropped_flag.clone());
        let ptr = buffer.ptr as *const f32;
        let len = buffer.len;

        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(buffer);

        {
            let tensor = unsafe {
                Tensor::<f32, 2>::from_borrowed_host([2, 2], ptr, len, keepalive.clone())?
            };

            drop(keepalive);

            assert!(!dropped_flag.load(Ordering::SeqCst));
            assert_eq!(tensor.shape, [2, 2]);
            assert_eq!(tensor.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
            assert_eq!(tensor.strides, [2, 1]);
        }

        assert!(dropped_flag.load(Ordering::SeqCst));

        Ok(())
    }

    #[test]
    fn test_borrowed_host_readonly_reads() -> Result<(), TensorError> {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let ptr = data.as_ptr();
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(data);

        let tensor =
            unsafe { Tensor::<f32, 2>::from_borrowed_host_readonly([2, 2], ptr, 4, keepalive)? };

        assert_eq!(tensor.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "read-only")]
    fn test_borrowed_host_readonly_prevents_mutation() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let ptr = data.as_ptr();
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(data);

        let mut tensor = unsafe {
            Tensor::<f32, 2>::from_borrowed_host_readonly([2, 2], ptr, 4, keepalive).unwrap()
        };

        let _mut_slice = tensor.as_slice_mut();
    }

    #[test]
    fn test_borrowed_host_shape_mismatch() -> Result<(), TensorError> {
        let dropped_flag = Arc::new(AtomicBool::new(false));
        let buffer = MockForeignBuffer::new(vec![5.0, 6.0], dropped_flag.clone());
        let ptr = buffer.ptr as *const f32;
        let keepalive: Arc<dyn Any + Send + Sync> = Arc::new(buffer);

        let result =
            unsafe { Tensor::<f32, 1>::from_borrowed_host([3], ptr, 2, keepalive.clone()) };

        assert!(
            matches!(result, Err(TensorError::InvalidShape(3))),
            "Expected InvalidShape(4) error"
        );

        Ok(())
    }

    #[test]
    fn constructor_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1];
        let t = Tensor::<u8, 1>::from_shape_vec([1], data)?;
        assert_eq!(t.shape, [1]);
        assert_eq!(t.as_slice(), vec![1]);
        assert_eq!(t.strides, [1]);
        assert_eq!(t.numel(), 1);
        Ok(())
    }

    #[test]
    fn constructor_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2];
        let t = Tensor::<u8, 2>::from_shape_vec([1, 2], data)?;
        assert_eq!(t.shape, [1, 2]);
        assert_eq!(t.as_slice(), vec![1, 2]);
        assert_eq!(t.strides, [2, 1]);
        assert_eq!(t.numel(), 2);
        Ok(())
    }

    #[test]
    fn get_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        assert_eq!(t.get([0]), Some(&1));
        assert_eq!(t.get([1]), Some(&2));
        assert_eq!(t.get([2]), Some(&3));
        assert_eq!(t.get([3]), Some(&4));
        assert!(t.get([4]).is_none());
        Ok(())
    }

    #[test]
    fn get_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        assert_eq!(t.get([0, 0]), Some(&1));
        assert_eq!(t.get([0, 1]), Some(&2));
        assert_eq!(t.get([1, 0]), Some(&3));
        assert_eq!(t.get([1, 1]), Some(&4));
        assert!(t.get([2, 0]).is_none());
        assert!(t.get([0, 2]).is_none());
        Ok(())
    }

    #[test]
    fn get_3d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 1, 3], data)?;
        assert_eq!(t.get([0, 0, 0]), Some(&1));
        assert_eq!(t.get([0, 0, 1]), Some(&2));
        assert_eq!(t.get([0, 0, 2]), Some(&3));
        assert_eq!(t.get([1, 0, 0]), Some(&4));
        assert_eq!(t.get([1, 0, 1]), Some(&5));
        assert_eq!(t.get([1, 0, 2]), Some(&6));
        assert!(t.get([2, 0, 0]).is_none());
        assert!(t.get([0, 1, 0]).is_none());
        assert!(t.get([0, 0, 3]).is_none());
        Ok(())
    }

    #[test]
    fn get_checked_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        assert_eq!(t.get([0]), Some(&1));
        assert_eq!(t.get([1]), Some(&2));
        assert_eq!(t.get([2]), Some(&3));
        assert_eq!(t.get([3]), Some(&4));
        Ok(())
    }

    #[test]
    fn get_unchecked_in_bounds() -> Result<(), TensorError> {
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        t.check_layout()?;
        // SAFETY: the layout was validated above and every index is < shape.
        let v = unsafe { *t.get_unchecked([1, 1]) };
        assert_eq!(v, 4);
        Ok(())
    }

    #[test]
    fn get_out_of_bounds_is_none() -> Result<(), TensorError> {
        // Regression (F1): `get_unchecked([3, 3])` on a 2x2 tensor was a safe call that
        // read offset 9 of a 4-element buffer. The safe accessor must refuse.
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        assert!(t.get([3, 3]).is_none());
        Ok(())
    }

    #[test]
    fn get_checked_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        assert_eq!(t.get([0, 0]), Some(&1));
        assert_eq!(t.get([0, 1]), Some(&2));
        assert_eq!(t.get([1, 0]), Some(&3));
        assert_eq!(t.get([1, 1]), Some(&4));
        Ok(())
    }
    #[test]
    fn reshape_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;

        let view = t.reshape([2, 2])?;

        assert_eq!(view.shape, [2, 2]);
        assert_eq!(view.as_slice(), vec![1, 2, 3, 4]);
        assert_eq!(view.strides, [2, 1]);
        assert_eq!(view.numel(), 4);
        assert_eq!(view.as_contiguous()?.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn reshape_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        let t2 = t.reshape([4])?;

        assert_eq!(t2.shape, [4]);
        assert_eq!(t2.as_slice(), vec![1, 2, 3, 4]);
        assert_eq!(t2.strides, [1]);
        assert_eq!(t2.numel(), 4);
        assert_eq!(t2.as_contiguous()?.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn reshape_get_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        let view = t.reshape([2, 2])?;
        assert_eq!(view.get([0, 0]), Some(&1));
        assert_eq!(view.get([0, 1]), Some(&2));
        assert_eq!(view.get([1, 0]), Some(&3));
        assert_eq!(view.get([1, 1]), Some(&4));
        assert_eq!(view.numel(), 4);
        assert_eq!(view.as_contiguous()?.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn permute_axes_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        let t2 = t.permute_axes([0])?;
        assert_eq!(t2.shape, [4]);
        assert_eq!(t2.as_slice(), vec![1, 2, 3, 4]);
        assert_eq!(t2.strides, [1]);
        assert_eq!(t2.as_contiguous()?.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn permute_axes_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        let view = t.permute_axes([1, 0])?;
        assert_eq!(view.shape, [2, 2]);
        assert_eq!(view.get([0, 0]), Some(&1u8));
        assert_eq!(view.get([1, 0]), Some(&2u8));
        assert_eq!(view.get([0, 1]), Some(&3u8));
        assert_eq!(view.get([1, 1]), Some(&4u8));
        assert_eq!(view.strides, [1, 2]);
        assert_eq!(view.as_contiguous()?.as_slice(), vec![1, 3, 2, 4]);
        Ok(())
    }

    #[test]
    fn contiguous_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 3], data)?;

        let view = t.permute_axes([1, 0])?;

        let contiguous = view.as_contiguous()?;

        assert_eq!(contiguous.shape, [3, 2]);
        assert_eq!(contiguous.strides, [2, 1]);
        assert_eq!(contiguous.as_slice(), vec![1, 4, 2, 5, 3, 6]);

        Ok(())
    }

    #[test]
    fn zeros_1d() -> Result<(), TensorError> {
        let t = Tensor::<u8, 1>::zeros([4]);
        assert_eq!(t.as_slice(), vec![0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn zeros_2d() -> Result<(), TensorError> {
        let t = Tensor::<u8, 2>::zeros([2, 2]);
        assert_eq!(t.as_slice(), vec![0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn map_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        let t2 = t.map(|x| *x + 1);
        assert_eq!(t2.as_slice(), vec![2, 3, 4, 5]);
        Ok(())
    }

    #[test]
    fn map_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        let t2 = t.map(|x| *x + 1);
        assert_eq!(t2.as_slice(), vec![2, 3, 4, 5]);
        Ok(())
    }

    #[test]
    fn from_shape_val_1d() -> Result<(), TensorError> {
        let t = Tensor::<u8, 1>::from_shape_val([4], 0);
        assert_eq!(t.as_slice(), vec![0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn from_shape_val_2d() -> Result<(), TensorError> {
        let t = Tensor::<u8, 2>::from_shape_val([2, 2], 1);
        assert_eq!(t.as_slice(), vec![1, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn from_shape_val_3d() -> Result<(), TensorError> {
        let t = Tensor::<u8, 3>::from_shape_val([2, 1, 3], 2);
        assert_eq!(t.as_slice(), vec![2, 2, 2, 2, 2, 2]);
        Ok(())
    }

    #[test]
    fn cast_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        let t2 = t.cast::<u16>();
        assert_eq!(t2.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn cast_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        let t2 = t.cast::<u16>();
        assert_eq!(t2.as_slice(), vec![1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn from_shape_fn_1d() -> Result<(), TensorError> {
        let alloc = host_alloc();
        let t = Tensor::from_shape_fn_in([3, 3], alloc, |[i, j]| ((1 + i) * (1 + j)) as u8);
        assert_eq!(t.as_slice(), vec![1, 2, 3, 2, 4, 6, 3, 6, 9]);
        Ok(())
    }

    #[test]
    fn from_shape_fn_2d() -> Result<(), TensorError> {
        let alloc = host_alloc();
        let t = Tensor::from_shape_fn_in([3, 3], alloc, |[i, j]| ((1 + i) * (1 + j)) as f32);
        assert_eq!(
            t.as_slice(),
            vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]
        );
        Ok(())
    }

    #[test]
    fn from_shape_fn_3d() -> Result<(), TensorError> {
        let alloc = host_alloc();
        let t = Tensor::from_shape_fn_in([2, 3, 3], alloc, |[x, y, c]| {
            ((1 + x) * (1 + y) * (1 + c)) as i16
        });
        assert_eq!(
            t.as_slice(),
            vec![1, 2, 3, 2, 4, 6, 3, 6, 9, 2, 4, 6, 4, 8, 12, 6, 12, 18]
        );
        Ok(())
    }

    #[test]
    fn view_1d() -> Result<(), TensorError> {
        let alloc = host_alloc();
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec_in([4], data, alloc)?;
        let view = t.view();

        // check that the view has the same data
        assert_eq!(view.as_slice(), t.as_slice());

        // check that the data pointer is the same
        assert!(core::ptr::eq(view.as_ptr(), t.as_ptr()));

        Ok(())
    }

    #[test]
    fn from_slice() -> Result<(), TensorError> {
        let data: [u8; 4] = [1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_slice([2, 2], &data)?;

        assert_eq!(t.shape, [2, 2]);
        assert_eq!(t.as_slice(), &[1, 2, 3, 4]);

        Ok(())
    }

    #[test]
    fn display_2d() -> Result<(), TensorError> {
        let data: [u8; 4] = [1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_slice([2, 2], &data)?;
        let disp = t.to_string();
        let lines = disp.lines().collect::<Vec<_>>();

        #[rustfmt::skip]
        assert_eq!(lines.as_slice(),
        ["[[1,2],",
         " [3,4]]"]);
        Ok(())
    }

    #[test]
    fn display_3d() -> Result<(), TensorError> {
        let data: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_slice([2, 3, 2], &data)?;
        let disp = t.to_string();
        let lines = disp.lines().collect::<Vec<_>>();

        #[rustfmt::skip]
        assert_eq!(lines.as_slice(),
        ["[[[ 1, 2],",
         "  [ 3, 4],",
         "  [ 5, 6]],",
         "",
         " [[ 7, 8],",
         "  [ 9,10],",
         "  [11,12]]]"]);
        Ok(())
    }

    #[test]
    fn display_float() -> Result<(), TensorError> {
        let data: [f32; 4] = [1.00001, 1.00009, 0.99991, 0.99999];
        let t = Tensor::<f32, 2>::from_shape_slice([2, 2], &data)?;
        let disp = t.to_string();
        let lines = disp.lines().collect::<Vec<_>>();

        #[rustfmt::skip]
        assert_eq!(lines.as_slice(),
        ["[[1.0000,1.0001],",
         " [0.9999,1.0000]]"]);
        Ok(())
    }

    #[test]
    fn display_big_float() -> Result<(), TensorError> {
        let data: [f32; 4] = [1000.00001, 1.00009, 0.99991, 0.99999];
        let t = Tensor::<f32, 2>::from_shape_slice([2, 2], &data)?;
        let disp = t.to_string();
        let lines = disp.lines().collect::<Vec<_>>();

        #[rustfmt::skip]
        assert_eq!(lines.as_slice(),
        ["[[1.0000e+03,1.0001e+00],",
         " [9.9991e-01,9.9999e-01]]"]);
        Ok(())
    }

    #[test]
    fn display_big_tensor() -> Result<(), TensorError> {
        let data: [u8; 1000] = [0; 1000];
        let t = Tensor::<u8, 3>::from_shape_slice([10, 10, 10], &data)?;
        let disp = t.to_string();
        let lines = disp.lines().collect::<Vec<_>>();

        #[rustfmt::skip]
        assert_eq!(lines.as_slice(),
        ["[[[0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  ...",
         "  [0,0,0,...,0]],",
         "",
         " [[0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  ...",
         "  [0,0,0,...,0]],",
         "",
         " [[0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  ...",
         "  [0,0,0,...,0]],",
         "",
         " ...",
         "",
         " [[0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  [0,0,0,...,0],",
         "  ...",
         "  [0,0,0,...,0]]]"]);
        Ok(())
    }

    #[test]
    fn get_index_unchecked_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        assert_eq!(t.get_index_unchecked(0), [0]);
        assert_eq!(t.get_index_unchecked(1), [1]);
        assert_eq!(t.get_index_unchecked(2), [2]);
        assert_eq!(t.get_index_unchecked(3), [3]);
        Ok(())
    }

    #[test]
    fn get_index_unchecked_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        assert_eq!(t.get_index_unchecked(0), [0, 0]);
        assert_eq!(t.get_index_unchecked(1), [0, 1]);
        assert_eq!(t.get_index_unchecked(2), [1, 0]);
        assert_eq!(t.get_index_unchecked(3), [1, 1]);
        Ok(())
    }

    #[test]
    fn get_index_unchecked_3d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        assert_eq!(t.get_index_unchecked(0), [0, 0, 0]);
        assert_eq!(t.get_index_unchecked(1), [0, 0, 1]);
        assert_eq!(t.get_index_unchecked(2), [0, 0, 2]);
        assert_eq!(t.get_index_unchecked(3), [0, 1, 0]);
        assert_eq!(t.get_index_unchecked(4), [0, 1, 1]);
        assert_eq!(t.get_index_unchecked(5), [0, 1, 2]);
        assert_eq!(t.get_index_unchecked(6), [1, 0, 0]);
        assert_eq!(t.get_index_unchecked(7), [1, 0, 1]);
        assert_eq!(t.get_index_unchecked(8), [1, 0, 2]);
        assert_eq!(t.get_index_unchecked(9), [1, 1, 0]);
        assert_eq!(t.get_index_unchecked(10), [1, 1, 1]);
        assert_eq!(t.get_index_unchecked(11), [1, 1, 2]);
        Ok(())
    }

    #[test]
    fn get_index_to_offset_and_back() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        for offset in 0..12 {
            assert_eq!(
                t.get_iter_offset_unchecked(t.get_index_unchecked(offset)),
                offset
            );
        }
        Ok(())
    }

    #[test]
    fn get_offset_to_index_and_back() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        for ind in [
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 2],
            [0, 1, 0],
            [0, 1, 1],
            [0, 1, 2],
            [1, 0, 0],
            [1, 0, 1],
            [1, 0, 2],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 2],
        ] {
            assert_eq!(t.get_index_unchecked(t.get_iter_offset_unchecked(ind)), ind);
        }
        Ok(())
    }

    #[test]
    fn get_index_1d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        assert_eq!(t.get_index(3), Ok([3]));
        assert!(t
            .get_index(4)
            .is_err_and(|x| x == TensorError::IndexOutOfBounds(4)));
        Ok(())
    }

    #[test]
    fn get_index_2d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 2], data)?;
        assert_eq!(t.get_index_unchecked(3), [1, 1]);
        assert!(t
            .get_index(4)
            .is_err_and(|x| x == TensorError::IndexOutOfBounds(4)));
        Ok(())
    }

    #[test]
    fn get_index_3d() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        assert_eq!(t.get_index_unchecked(11), [1, 1, 2]);
        assert!(t
            .get_index(12)
            .is_err_and(|x| x == TensorError::IndexOutOfBounds(12)));
        Ok(())
    }

    #[test]
    fn from_raw_parts() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = unsafe { Tensor::from_raw_parts([2, 2], data.as_ptr(), data.len(), host_alloc())? };
        core::mem::forget(data);
        assert_eq!(t.shape, [2, 2]);
        assert_eq!(t.as_slice(), &[1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn test_from_shape_vec_shape_data_mismatch() {
        // 2*3 = 6 elements expected but only 3 supplied — must return InvalidShape.
        let result = Tensor::<u8, 2>::from_shape_vec([2, 3], vec![1, 2, 3]);
        assert!(
            matches!(result, Err(TensorError::InvalidShape(6))),
            "expected Err(TensorError::InvalidShape(6))"
        );
    }

    #[test]
    fn test_reshape_invalid_numel() -> Result<(), TensorError> {
        // 4-element tensor cannot be reshaped to [3, 2] (= 6 elements).
        let data: Vec<u8> = vec![1, 2, 3, 4];
        let t = Tensor::<u8, 1>::from_shape_vec([4], data)?;
        let result = t.reshape([3, 2]);
        assert!(
            matches!(result, Err(TensorError::DimensionMismatch(_))),
            "expected Err(TensorError::DimensionMismatch)"
        );
        Ok(())
    }

    #[test]
    fn test_zero_sized_tensor_roundtrip() -> Result<(), TensorError> {
        // A 1-D tensor with zero elements must be constructable and report correct metadata.
        let t = Tensor::<f32, 1>::from_shape_vec([0], vec![])?;
        assert_eq!(t.numel(), 0);
        assert!(t.as_slice().is_empty());

        // Casting an empty tensor must also yield an empty tensor.
        let t2 = t.cast::<f64>();
        assert_eq!(t2.numel(), 0);
        assert!(t2.as_slice().is_empty());

        Ok(())
    }

    #[test]
    fn test_cast_on_permuted_view() -> Result<(), TensorError> {
        // Build a 2x3 tensor [[1,2,3],[4,5,6]] and permute (transpose) to 3x2.
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
        let t = Tensor::<u8, 2>::from_shape_vec([2, 3], data)?;

        // permute_axes returns a TensorView; materialise it before casting.
        let permuted_view = t.permute_axes([1, 0])?;
        assert_eq!(permuted_view.shape, [3, 2]);

        let contiguous = permuted_view.as_contiguous()?;
        // as_contiguous() iterates in the view's logical order, so the flat layout
        // of the 3x2 transposed matrix [[1,4],[2,5],[3,6]] is [1,4,2,5,3,6].
        assert_eq!(contiguous.shape, [3, 2]);
        assert_eq!(contiguous.as_slice(), &[1u8, 4, 2, 5, 3, 6]);

        // Cast the contiguous tensor to u16 — shape and values must be preserved.
        let casted = contiguous.cast::<u16>();
        assert_eq!(casted.shape, [3, 2]);
        assert_eq!(casted.as_slice(), &[1u16, 4, 2, 5, 3, 6]);

        Ok(())
    }

    #[test]
    fn contiguous_tensor_is_standard_layout_true() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        assert!(t.is_standard_layout());
        Ok(())
    }

    #[test]
    fn broken_stride_is_standard_layout_false() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data)?;
        // arbitrary incorrect stride
        t.strides = [10, 5, 1];
        assert!(!t.is_standard_layout());
        Ok(())
    }

    #[test]
    fn contiguous_tensor_roundtrip() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data.clone())?;
        assert!(t.is_standard_layout());
        let t2 = t.to_standard_layout(host_alloc())?;
        assert!(t2.is_standard_layout());
        assert_eq!(t2.storage.as_slice(), data.as_slice());
        Ok(())
    }

    #[test]
    fn non_contiguous_to_standard_layout() -> Result<(), TensorError> {
        let data: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut t = Tensor::<u8, 3>::from_shape_vec([2, 2, 3], data.clone())?;
        // altering strides
        t.strides = [1, 6, 2];
        assert!(!t.is_standard_layout());
        let t2 = t.to_standard_layout(host_alloc())?;
        assert!(t2.is_standard_layout());
        Ok(())
    }

    #[test]
    fn to_standard_layout_rejects_out_of_bounds_strides() -> Result<(), TensorError> {
        let mut t = Tensor::<u8, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        t.strides = [3, 1];
        assert!(matches!(
            t.to_standard_layout(host_alloc()),
            Err(TensorError::InvalidLayout(_))
        ));
        Ok(())
    }

    #[test]
    fn permute_axes_rejects_non_permutation() -> Result<(), TensorError> {
        // Regression (F2): `permute_axes([0, 0])` produced a [2, 2] view with strides
        // [3, 3] and `as_contiguous` then read past the 6-element buffer.
        let t = Tensor::<u32, 2>::from_shape_vec([2, 3], (0..6).collect())?;
        assert!(matches!(
            t.permute_axes([0, 0]),
            Err(TensorError::InvalidLayout(_))
        ));
        assert!(matches!(
            t.permute_axes([0, 2]),
            Err(TensorError::InvalidLayout(_))
        ));
        let t3 = Tensor::<u8, 3>::from_shape_vec([1, 2, 3], vec![0; 6])?;
        assert!(t3.permute_axes([2, 0, 1]).is_ok());
        assert!(t3.permute_axes([2, 2, 1]).is_err());
        Ok(())
    }

    #[test]
    fn shape_overflow_is_rejected() {
        // Regression (F3/F6): `1 << 32 * 1 << 32` wrapped to 0 in release builds and an
        // empty buffer was accepted for a gigantic shape.
        let big = 1usize << (usize::BITS / 2);
        assert!(matches!(
            Tensor::<u8, 2>::from_shape_vec([big, big], vec![]),
            Err(TensorError::ShapeOverflow(_))
        ));
        assert!(matches!(
            crate::tensor::checked_numel(&[big, big]),
            Err(TensorError::ShapeOverflow(_))
        ));
        // Byte-length overflow is caught as well.
        assert!(matches!(
            crate::tensor::checked_len_bytes::<u64, 1>(&[usize::MAX / 2]),
            Err(TensorError::ShapeOverflow(_))
        ));
        // Strides saturate instead of wrapping.
        assert_eq!(
            crate::tensor::get_strides_from_shape([0, big, big]),
            [usize::MAX, big, 1]
        );
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn from_shape_val_overflow_panics() {
        let big = 1usize << (usize::BITS / 2);
        let _ = Tensor::<u8, 2>::from_shape_val([big, big], 0);
    }

    #[test]
    fn reshape_overflow_is_rejected() -> Result<(), TensorError> {
        let t = Tensor::<u8, 1>::from_shape_vec([0], vec![])?;
        let big = 1usize << (usize::BITS / 2);
        assert!(t.reshape([big, big, 0]).is_ok());
        assert!(matches!(
            t.reshape([big, big]),
            Err(TensorError::ShapeOverflow(_))
        ));
        Ok(())
    }

    #[test]
    fn from_shape_strides_vec_validates() -> Result<(), TensorError> {
        let t = Tensor::<u8, 2>::from_shape_strides_vec([2, 2], [1, 2], vec![1, 2, 3, 4])?;
        assert_eq!(t.get([0, 1]), Some(&3));
        assert!(matches!(
            Tensor::<u8, 3>::from_shape_strides_vec([4, 4, 1], [4, 1, 1], vec![1]),
            Err(TensorError::InvalidShape(16))
        ));
        assert!(matches!(
            Tensor::<u8, 2>::from_shape_strides_vec([2, 2], [2, 2], vec![1, 2, 3, 4]),
            Err(TensorError::InvalidLayout(_))
        ));
        Ok(())
    }

    #[test]
    fn check_layout_detects_tampered_fields() -> Result<(), TensorError> {
        let mut t = Tensor::<u32, 2>::from_shape_vec([1, 5], vec![1; 5])?;
        assert!(t.check_layout().is_ok());
        // A legit padded layout: 2x2 view with row stride 3 over 5 elements.
        t.shape = [2, 2];
        t.strides = [3, 1];
        assert!(t.check_layout().is_ok());
        t.shape = [4, 4];
        assert!(t.check_layout().is_err());
        assert!(t.get([3, 3]).is_none());
        Ok(())
    }

    #[test]
    fn from_raw_parts_validates_len() {
        let data: Vec<u16> = vec![1, 2, 3, 4];
        // `len` is in bytes: 4 elements * 2 bytes.
        // SAFETY: `data` is valid for 8 bytes and outlives the tensor.
        let ok =
            unsafe { Tensor::<u16, 2>::from_raw_parts([2, 2], data.as_ptr(), 8, host_alloc()) };
        assert!(ok.is_ok());
        // Element count instead of bytes is too small and must be rejected.
        // SAFETY: the buffer is valid for 4 bytes; the call must fail before use.
        let short =
            unsafe { Tensor::<u16, 2>::from_raw_parts([2, 2], data.as_ptr(), 4, host_alloc()) };
        assert!(matches!(short, Err(TensorError::InvalidShape(8))));
        // A byte length that is not a multiple of the element size is rejected.
        // SAFETY: the buffer is valid for 8 bytes.
        let odd = unsafe { Tensor::<u16, 1>::from_raw_parts([3], data.as_ptr(), 7, host_alloc()) };
        assert!(odd.is_err());
        // Null pointers are rejected before any `NonNull` is formed.
        // SAFETY: the call must fail on the null check.
        let null =
            unsafe { Tensor::<u16, 1>::from_raw_parts([0], core::ptr::null(), 0, host_alloc()) };
        assert!(matches!(null, Err(TensorError::StorageError(_))));
    }

    #[test]
    fn get_index_unchecked_padded_strides() -> Result<(), TensorError> {
        // Regression (F10): `rem = offset % s` must be `rem % s`. With padded strides
        // [5, 2, 1] (shape [2, 2, 2]) offset 7 = 1*5 + 1*2 + 0*1 must map to [1, 1, 0].
        let mut t = Tensor::<u8, 3>::from_shape_vec([1, 1, 10], vec![0; 10])?;
        t.shape = [2, 2, 2];
        t.strides = [5, 2, 1];
        assert_eq!(t.get_index_unchecked(7), [1, 1, 0]);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let off = t.get_iter_offset_unchecked([i, j, k]);
                    assert_eq!(t.get_index_unchecked(off), [i, j, k]);
                }
            }
        }
        // A zero (broadcast) stride must not divide by zero.
        t.shape = [2, 3, 1];
        t.strides = [0, 1, 0];
        assert_eq!(t.get_index_unchecked(2), [0, 2, 0]);
        Ok(())
    }

    #[test]
    fn zero_sized_type_does_not_divide_by_zero() -> Result<(), TensorError> {
        // Regression (F10): `numel`/`as_slice`/`into_vec` divided by `size_of::<T>() == 0`.
        let t = Tensor::<(), 1>::from_shape_vec([3], vec![(); 3])?;
        assert_eq!(t.numel(), 0);
        assert!(t.as_slice().is_empty());
        assert!(t.get([0]).is_none());
        let v = t.into_vec();
        assert!(v.is_empty());
        Ok(())
    }

    #[test]
    fn element_wise_op_reads_logical_prefix_when_storage_is_longer() -> Result<(), TensorError> {
        // Same strides, but `b` has two trailing elements outside the shape.
        // Those elements are not part of the tensor, so the op reads the logical
        // prefix instead of rejecting the length mismatch.
        let a = Tensor::<u8, 1>::from_shape_vec([2], vec![1, 2])?;
        let mut b = Tensor::<u8, 1>::from_shape_vec([4], vec![10, 20, 30, 40])?;
        b.shape = [2];
        assert_eq!(b.strides, [1]);
        let c = a.element_wise_op(&b, |x, y| x + y)?;
        assert_eq!(c.as_slice(), &[11, 22]);
        assert_eq!(c.strides, [1]);
        Ok(())
    }

    #[test]
    fn element_wise_op_keeps_layout_when_only_unit_axis_strides_differ() -> Result<(), TensorError>
    {
        // Shape [1, 4]. Strides [1, 1] and [4, 1] differ on the extent-1 axis only,
        // so both address offsets 0, 1, 2, 3. The zip path keeps `self`'s strides.
        let a = Tensor::<i32, 2>::from_shape_strides_vec([1, 4], [1, 1], vec![1, 2, 3, 4])?;
        let b = Tensor::<i32, 2>::from_shape_vec([1, 4], vec![10, 20, 30, 40])?;
        assert_eq!(b.strides, [4, 1]);
        let c = a.element_wise_op(&b, |x, y| x + y)?;
        assert_eq!(c.as_slice(), &[11, 22, 33, 44]);
        assert_eq!(c.strides, [1, 1]);
        Ok(())
    }

    #[test]
    fn element_wise_op_pairs_logical_elements_across_strides() -> Result<(), TensorError> {
        // a = [[1, 2], [3, 4]] row-major; b = [[10, 20], [30, 40]] stored column-major.
        let a = Tensor::<i32, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        let b = Tensor::<i32, 2>::from_shape_strides_vec([2, 2], [1, 2], vec![10, 30, 20, 40])?;
        let c = a.element_wise_op(&b, |x, y| x + y)?;
        for (i, j, want) in [(0, 0, 11), (0, 1, 22), (1, 0, 33), (1, 1, 44)] {
            assert_eq!(c.get([i, j]), Some(&want), "c[{i}, {j}]");
        }
        // The other operand order must agree.
        let d = b.element_wise_op(&a, |x, y| x + y)?;
        for (i, j, want) in [(0, 0, 11), (0, 1, 22), (1, 0, 33), (1, 1, 44)] {
            assert_eq!(d.get([i, j]), Some(&want), "d[{i}, {j}]");
        }
        Ok(())
    }

    #[test]
    fn element_wise_op_accepts_padded_layout() -> Result<(), TensorError> {
        // e = [[10, 20], [30, 40]] with a row stride of 3: 6 storage slots, 2 unused.
        let a = Tensor::<i32, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        let mut e = Tensor::<i32, 2>::from_shape_vec([2, 3], vec![10, 20, 0, 30, 40, 0])?;
        e.shape = [2, 2];
        assert_eq!(e.strides, [3, 1]);
        e.check_layout()?;
        let c = a.element_wise_op(&e, |x, y| x + y)?;
        for (i, j, want) in [(0, 0, 11), (0, 1, 22), (1, 0, 33), (1, 1, 44)] {
            assert_eq!(c.get([i, j]), Some(&want), "c[{i}, {j}]");
        }
        Ok(())
    }

    fn tensor_with_storage<const N: usize>(
        shape: [usize; N],
        strides: [usize; N],
        data: Vec<i32>,
    ) -> Tensor<i32, N> {
        Tensor {
            shape,
            strides,
            storage: TensorStorage::from_vec(data, host_alloc()),
        }
    }

    fn assert_row_major_division(
        strides: [usize; 2],
        dividends: Vec<i32>,
        divisors: Vec<i32>,
        expected: [i32; 4],
    ) -> Result<(), TensorError> {
        let a = tensor_with_storage([2, 2], strides, dividends);
        let b = tensor_with_storage([2, 2], strides, divisors);
        let out = a.element_wise_op(&b, |x, y| x / y)?;
        assert_eq!(out.as_slice(), &expected);
        assert_eq!(out.strides, [2, 1]);
        Ok(())
    }

    #[test]
    fn element_wise_op_skips_matching_padding() -> Result<(), TensorError> {
        assert_row_major_division(
            [3, 1],
            vec![8, 15, 0, 24, 35, 0],
            vec![2, 3, 0, 4, 5, 0],
            [4, 5, 6, 7],
        )
    }

    #[test]
    fn element_wise_op_skips_trailing_divisor_when_lengths_differ() -> Result<(), TensorError> {
        assert_row_major_division(
            [1, 2],
            vec![8, 24, 15, 35],
            vec![2, 4, 3, 5, 0],
            [4, 5, 6, 7],
        )
    }

    #[test]
    fn element_wise_op_skips_unused_slot_in_overlapping_layout() -> Result<(), TensorError> {
        assert_row_major_division([1, 1], vec![8, 15, 24, 0], vec![2, 3, 4, 0], [4, 5, 5, 6])
    }

    #[test]
    fn element_wise_op_skips_hole_in_broadcast_layout() -> Result<(), TensorError> {
        assert_row_major_division([0, 2], vec![8, 0, 15], vec![2, 0, 3], [4, 5, 4, 5])
    }

    #[test]
    fn element_wise_op_preserves_broadcast_over_dense_storage() -> Result<(), TensorError> {
        let a = tensor_with_storage([2, 2], [0, 1], vec![8, 15]);
        let b = tensor_with_storage([2, 2], [0, 1], vec![2, 3]);
        let out = a.element_wise_op(&b, |x, y| x / y)?;
        assert_eq!(out.as_slice(), &[4, 5]);
        assert_eq!(out.strides, [0, 1]);
        Ok(())
    }

    #[test]
    fn element_wise_op_rejects_overflowing_storage_coverage() {
        let extent = usize::MAX / 2 + 1;
        assert!(!super::layout_covers_storage(&[extent, 2], &[1, extent], 0));
    }

    #[test]
    fn element_wise_op_skips_storage_for_zero_extent() -> Result<(), TensorError> {
        for (dividends, divisors) in [(vec![], vec![]), (vec![8], vec![0])] {
            let a = tensor_with_storage([0, 2], [1, 1], dividends);
            let b = tensor_with_storage([0, 2], [1, 1], divisors);
            let calls = Cell::new(0usize);
            let out = a.element_wise_op(&b, |x, y| {
                calls.set(calls.get() + 1);
                x / y
            })?;
            assert_eq!(calls.get(), 0);
            assert!(out.as_slice().is_empty());
            assert_eq!(out.strides, [2, 1]);
        }
        Ok(())
    }

    #[test]
    fn element_wise_op_skips_zero_sized_elements() -> Result<(), TensorError> {
        fn check<const N: usize>(t: Tensor<(), N>) -> Result<(), TensorError> {
            let calls = Cell::new(0usize);
            let out = t.element_wise_op(&t, |_, _| calls.set(calls.get() + 1))?;
            assert_eq!(calls.get(), 0);
            assert!(out.as_slice().is_empty());
            assert_eq!(out.strides, t.strides);
            Ok(())
        }

        check(Tensor::<(), 1>::from_shape_vec([3], vec![(); 3])?)?;
        check(Tensor::<(), 0>::from_shape_vec([], vec![()])?)
    }

    #[test]
    fn element_wise_op_preserves_dense_layouts() -> Result<(), TensorError> {
        for strides in [[2, 1], [1, 2]] {
            let a = tensor_with_storage([2, 2], strides, vec![8, 15, 24, 35]);
            let b = tensor_with_storage([2, 2], strides, vec![2, 3, 4, 5]);
            let out = a.element_wise_op(&b, |x, y| x / y)?;
            assert_eq!(out.as_slice(), &[4, 5, 6, 7]);
            assert_eq!(out.strides, strides);
        }
        Ok(())
    }

    #[test]
    fn element_wise_op_reads_only_the_scalar_slot() -> Result<(), TensorError> {
        for (dividends, divisors) in [(vec![8], vec![2]), (vec![8, 0], vec![2, 0])] {
            let a = tensor_with_storage([], [], dividends);
            let b = tensor_with_storage([], [], divisors);
            let out = a.element_wise_op(&b, |x, y| x / y)?;
            assert_eq!(out.as_slice(), &[4]);
            assert_eq!(out.strides, [0usize; 0]);
        }
        Ok(())
    }

    #[test]
    fn element_wise_op_rejects_out_of_bounds_layout() -> Result<(), TensorError> {
        // Strides [3, 1] over 4 elements reach offset 4, past the buffer.
        let a = Tensor::<i32, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        let mut b = Tensor::<i32, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        b.strides = [3, 1];
        assert!(matches!(
            a.element_wise_op(&b, |x, y| x + y),
            Err(TensorError::InvalidLayout(_))
        ));
        Ok(())
    }

    #[test]
    fn element_wise_op_broadcasts_zero_stride() -> Result<(), TensorError> {
        // `b` strides [0, 1] over [100, 200] is the column vector broadcast across
        // both rows: logical [[100, 200], [100, 200]].
        let a = Tensor::<i32, 2>::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
        let mut b = Tensor::<i32, 2>::from_shape_vec([1, 2], vec![100, 200])?;
        b.shape = [2, 2];
        b.strides = [0, 1];
        b.check_layout()?;
        let c = a.element_wise_op(&b, |x, y| x + y)?;
        assert_eq!(c.as_slice(), &[101, 202, 103, 204]);
        assert_eq!(c.strides, get_strides_from_shape([2, 2]));
        Ok(())
    }

    #[test]
    fn element_wise_op_pairs_permuted_3d() -> Result<(), TensorError> {
        // `b` is stored with strides [1, 2, 4]. Logical value at [i, j, k] is
        // 100 + 4*i + 2*j + k, and `a` is the same index in row-major order.
        let a = Tensor::<i32, 3>::from_shape_vec([2, 2, 2], (0..8).collect())?;
        let b_strides = [1, 2, 4];
        let mut b_data = vec![0; 8];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let offset = i * b_strides[0] + j * b_strides[1] + k * b_strides[2];
                    b_data[offset] = 100 + (4 * i + 2 * j + k) as i32;
                }
            }
        }
        let b = Tensor::<i32, 3>::from_shape_strides_vec([2, 2, 2], b_strides, b_data)?;
        let c = a.element_wise_op(&b, |x, y| x + y)?;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let logical = (4 * i + 2 * j + k) as i32;
                    assert_eq!(c.get([i, j, k]), Some(&(logical + 100 + logical)));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn element_wise_op_rejects_unallocatable_broadcast_result() -> Result<(), TensorError> {
        // Stride 0 on the long axis keeps both layouts inside a tiny buffer, and the
        // strides differ on an axis of extent 2, so the result has to be materialized.
        // `long * 2 * size_of::<u64>()` does not fit in `usize`.
        let long = usize::MAX / (2 * std::mem::size_of::<u64>()) + 1;
        let mut lhs = Tensor::<u64, 2>::from_shape_vec([1, 1], vec![1])?;
        lhs.shape = [long, 2];
        lhs.strides = [0, 0];
        let mut rhs = Tensor::<u64, 2>::from_shape_vec([1, 2], vec![3, 4])?;
        rhs.shape = [long, 2];
        rhs.strides = [0, 1];
        lhs.check_layout()?;
        rhs.check_layout()?;
        assert!(matches!(
            lhs.element_wise_op(&rhs, |x, y| x + y),
            Err(TensorError::ShapeOverflow(_))
        ));
        Ok(())
    }

    #[test]
    fn element_wise_op_rejects_result_over_isize_max() -> Result<(), TensorError> {
        // The byte length fits in `usize` but not in `isize`, which is the limit
        // `Vec` reserves against. Same broadcast shape as the overflow test, with
        // `u8` so the product itself does not wrap.
        let rows = (isize::MAX as usize) / 2 + 1;
        let mut lhs = Tensor::<u8, 2>::from_shape_vec([1, 1], vec![1])?;
        lhs.shape = [2, rows];
        lhs.strides = [0, 0];
        let mut rhs = Tensor::<u8, 2>::from_shape_vec([2, 1], vec![2, 3])?;
        rhs.shape = [2, rows];
        rhs.strides = [1, 0];
        lhs.check_layout()?;
        rhs.check_layout()?;
        assert!(matches!(
            lhs.element_wise_op(&rhs, |x, y| x + y),
            Err(TensorError::ShapeOverflow(_))
        ));
        Ok(())
    }

    #[test]
    fn element_wise_op_keeps_broadcast_when_unit_axis_stride_differs() -> Result<(), TensorError> {
        // Strides [0, 0] and [0, 1] differ only on the extent-1 axis, so both
        // address offset 0. The zip path returns one element.
        let n = usize::MAX / std::mem::size_of::<u64>() + 1;
        let mut lhs = Tensor::<u64, 2>::from_shape_vec([1, 1], vec![1])?;
        lhs.shape = [n, 1];
        lhs.strides = [0, 0];
        let mut rhs = Tensor::<u64, 2>::from_shape_vec([1, 1], vec![2])?;
        rhs.shape = [n, 1];
        rhs.strides = [0, 1];
        lhs.check_layout()?;
        rhs.check_layout()?;
        let out = lhs.element_wise_op(&rhs, |x, y| x + y)?;
        assert_eq!(out.as_slice(), &[3]);
        assert_eq!(out.shape, [n, 1]);
        assert_eq!(out.strides, [0, 0]);
        Ok(())
    }
}
