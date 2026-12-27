use crate::kernels::{cosine_similarity_float_kernel, dot_product1_kernel};
use kornia_tensor::{
    storage::TensorStorage,
    tensor::{checked_numel, get_strides_from_shape},
    Tensor, TensorError,
};
use num_traits::{Float, Zero};

use crate::error::TensorOpsError;

// Walks every logical index in row-major order and passes it to `visit`.
// Returns the total number of elements visited (1 for 0-D scalars).
fn walk_shape<const N: usize, E>(
    shape: &[usize; N],
    mut visit: impl FnMut(&[usize; N]) -> Result<(), E>,
) -> Result<usize, E>
where
    E: From<TensorError>,
{
    let numel = checked_numel(shape)?;
    let mut index = [0usize; N];
    for _ in 0..numel {
        visit(&index)?;
        for d in (0..N).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(numel)
}

// Composes `is_standard_layout` and `checked_numel` so hot ops stay allocation-free on
// tight row-major tensors while `check_layout()` still validates the cold strided path.
#[inline(always)]
fn is_tight_standard_layout<T, const N: usize>(tensor: &Tensor<T, N>) -> bool {
    // 1-D has one stride and cannot overflow `numel`, avoiding the general loop on tiny vectors.
    if N == 1 {
        return tensor.strides[0] == 1 && tensor.shape[0] == tensor.as_slice().len();
    }
    tensor.is_standard_layout()
        && checked_numel(&tensor.shape).is_ok_and(|numel| numel == tensor.as_slice().len())
}

#[cold]
#[inline(never)]
fn mean_strided<T, const N: usize>(tensor: &Tensor<T, N>) -> Result<T, TensorError>
where
    T: Float + Clone,
{
    tensor.check_layout()?;
    let src = tensor.as_slice();
    let mut acc = T::zero();
    let numel = walk_shape::<N, TensorError>(&tensor.shape, |index| {
        let offset = tensor.get_iter_offset_unchecked(*index);
        let v = src
            .get(offset)
            .ok_or(TensorError::IndexOutOfBounds(offset))?;
        acc = acc + *v;
        Ok(())
    })?;
    Ok(acc / T::from(numel).ok_or(TensorError::CastError)?)
}

#[cold]
#[inline(never)]
fn dot_product1_strided<T>(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
where
    T: Zero + Clone + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + Copy,
{
    a.check_layout()?;
    b.check_layout()?;
    let (src_a, src_b) = (a.as_slice(), b.as_slice());
    let mut acc = T::zero();
    walk_shape::<1, TensorOpsError>(&a.shape, |index| {
        let off_a = a.get_iter_offset_unchecked(*index);
        let off_b = b.get_iter_offset_unchecked(*index);
        let va = src_a
            .get(off_a)
            .ok_or(TensorError::IndexOutOfBounds(off_a))?;
        let vb = src_b
            .get(off_b)
            .ok_or(TensorError::IndexOutOfBounds(off_b))?;
        acc = acc + *va * *vb;
        Ok(())
    })?;
    Ok(acc)
}

#[cold]
#[inline(never)]
fn cosine_similarity_strided<T, const N: usize>(
    a: &Tensor<T, N>,
    b: &Tensor<T, N>,
) -> Result<T, TensorOpsError>
where
    T: num_traits::Float,
{
    a.check_layout()?;
    b.check_layout()?;
    let (src_a, src_b) = (a.as_slice(), b.as_slice());
    let (mut dot_product, mut magnitude_a, mut magnitude_b) = (T::zero(), T::zero(), T::zero());
    walk_shape::<N, TensorOpsError>(&a.shape, |index| {
        let off_a = a.get_iter_offset_unchecked(*index);
        let off_b = b.get_iter_offset_unchecked(*index);
        let va = *src_a
            .get(off_a)
            .ok_or(TensorError::IndexOutOfBounds(off_a))?;
        let vb = *src_b
            .get(off_b)
            .ok_or(TensorError::IndexOutOfBounds(off_b))?;
        dot_product = dot_product + va * vb;
        magnitude_a = magnitude_a + va * va;
        magnitude_b = magnitude_b + vb * vb;
        Ok(())
    })?;

    if magnitude_a == T::zero() || magnitude_b == T::zero() {
        return Ok(T::zero());
    }

    Ok(dot_product / (magnitude_a.sqrt() * magnitude_b.sqrt()))
}

fn checked_element_wise_op<T, const N: usize, F>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
    op: F,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    F: Fn(&T, &T) -> T,
{
    if tensor.shape != other.shape {
        return Err(TensorOpsError::ShapeMismatch(
            tensor.shape.to_vec(),
            other.shape.to_vec(),
        ));
    }
    tensor.check_layout()?;
    other.check_layout()?;
    Ok(tensor.element_wise_op(other, op)?)
}

/// Compute the sum of the elements in the tensor along dimension `dim`
///
/// # Arguments
///
/// * `tensor` - The tensor to sum the elements of.
/// * `dim` - The index of the dimension/axis to perform the sum operation over.
///
/// # Returns
///
/// A new `Tensor` containing the element sums.
///
/// # Errors
///
/// If the requested dimension is greater than the number of axes of the tensor, an error is returned.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let data: [u8; 6] = [1, 1, 1, 1, 1, 1];
/// let t = Tensor::<u8, 2>::from_shape_slice([2, 3], &data).unwrap();
/// let agg = Tensor::sum_elements(&t, 1).unwrap();
/// assert_eq!(agg.shape, [2, 1]);
/// assert_eq!(agg.as_slice(), [3, 3]);
/// ```
fn sum_elements<T, const N: usize>(
    tensor: &Tensor<T, N>,
    dim: usize,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: Zero + Clone + std::ops::Add<Output = T>,
{
    if dim >= N {
        return Err(TensorOpsError::DimOutOfBounds(dim, N.saturating_sub(1)));
    }

    // `shape`/`strides` are public fields: make sure they only address elements that
    // exist before walking them.
    tensor.check_layout()?;

    let mut out_shape = tensor.shape;
    out_shape[dim] = 1;

    // The output is a freshly allocated contiguous buffer, so it gets standard
    // row-major strides (deriving them from the input strides was wrong for strided
    // inputs and divided by zero for zero-sized dimensions).
    let out_strides = get_strides_from_shape(out_shape);

    let out_numel = checked_numel(&out_shape)?;
    let mut data = vec![T::zero(); out_numel];

    let src = tensor.as_slice();
    walk_shape::<N, TensorError>(&tensor.shape, |index| {
        let in_offset = tensor.get_iter_offset_unchecked(*index);
        let out_offset =
            index
                .iter()
                .zip(out_strides.iter())
                .enumerate()
                .fold(
                    0usize,
                    |acc, (d, (&i, &s))| {
                        if d == dim {
                            acc
                        } else {
                            acc + i * s
                        }
                    },
                );
        // Both offsets are in bounds: `check_layout` validated the input layout, and
        // the output index is `index` with `index[dim] = 0` over a standard layout.
        // Use checked access anyway so a logic error can never become an OOB access.
        let v = src
            .get(in_offset)
            .ok_or(TensorError::IndexOutOfBounds(in_offset))?;
        let agg = data
            .get_mut(out_offset)
            .ok_or(TensorError::IndexOutOfBounds(out_offset))?;
        *agg = agg.clone() + v.clone();
        Ok(())
    })?;

    let storage = TensorStorage::from_vec(data, tensor.storage.alloc().clone());

    Ok(Tensor {
        storage,
        shape: out_shape,
        strides: out_strides,
    })
}

/// Multiply the pixel data by a scalar.
///
/// # Arguments
///
/// * `n` - The scalar to multiply the pixel data by.
///
/// # Returns
///
/// A new image with the pixel data multiplied by the scalar.
fn mul_scalar<T, const N: usize>(tensor: &Tensor<T, N>, n: T) -> Tensor<T, N>
where
    T: Float + Clone,
{
    tensor.map(|&x| x * n)
}

/// Raise the pixel data to the power of a float.
///
/// # Arguments
///
/// * `n` - The power to raise the pixel data to.
///
/// # Returns
///
/// A new image with the pixel data raised to the power.
fn powf<T, const N: usize>(tensor: &Tensor<T, N>, n: T) -> Tensor<T, N>
where
    T: Float + Clone,
{
    tensor.map(|x| x.powf(n))
}
/// Perform an element-wise minimum operation on two tensors.
///
/// # Arguments
///
/// * `other` - The other tensor to compare.
///
/// # Returns
///
/// A new `Tensor` instance.
fn min<T, const N: usize>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: PartialOrd + Clone,
{
    checked_element_wise_op(
        tensor,
        other,
        |a, b| if a < b { a.clone() } else { b.clone() },
    )
}

/// Apply the power function to the pixel data.
///
/// # Arguments
///
/// * `n` - The power to raise the pixel data to.
///
/// # Returns
///
/// A new image with the pixel data raised to the power.
fn powi<T, const N: usize>(tensor: &Tensor<T, N>, n: i32) -> Tensor<T, N>
where
    T: Float + Clone,
{
    tensor.map(|x| x.powi(n))
}

/// Compute absolute value of the pixel data.
///
/// # Returns
///
/// A new image with the pixel data absolute value.
fn abs<T, const N: usize>(tensor: &Tensor<T, N>) -> Tensor<T, N>
where
    T: Float + Clone,
{
    tensor.map(|x| x.abs())
}

/// Compute the mean of the pixel data.
///
/// # Returns
///
/// The mean of the pixel data.
#[inline]
fn mean<T, const N: usize>(tensor: &Tensor<T, N>) -> Result<T, TensorError>
where
    T: Float + Clone,
{
    if !is_tight_standard_layout(tensor) {
        return mean_strided(tensor);
    }
    let slice = tensor.as_slice();
    let data_acc = slice.iter().fold(T::zero(), |acc, &x| acc + x);
    let mean = data_acc / T::from(slice.len()).ok_or(TensorError::CastError)?;

    Ok(mean)
}
/// Perform an element-wise addition on two tensors.
///
/// # Arguments
///
/// * `other` - The other tensor to add.
///
/// # Returns
///
/// A new `Tensor` instance.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let data1: Vec<u8> = vec![1, 2, 3, 4];
/// let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1).unwrap();
///
/// let data2: Vec<u8> = vec![1, 2, 3, 4];
/// let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2).unwrap();
///
/// let t3 = t1.add(&t2).unwrap();
/// assert_eq!(t3.as_slice(), vec![2, 4, 6, 8]);
/// ```
fn add<T, const N: usize>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: std::ops::Add<Output = T> + Clone,
{
    checked_element_wise_op(tensor, other, |a, b| a.clone() + b.clone())
}

/// Perform an element-wise subtraction on two tensors.
///
/// # Arguments
///
/// * `other` - The other tensor to subtract.
///
/// # Returns
///
/// A new `Tensor` instance.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let data1: Vec<u8> = vec![1, 2, 3, 4];
/// let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1).unwrap();
///
/// let data2: Vec<u8> = vec![1, 2, 3, 4];
/// let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2).unwrap();
///
/// let t3 = t1.sub(&t2).unwrap();
/// assert_eq!(t3.as_slice(), vec![0, 0, 0, 0]);
/// ```
fn sub<T, const N: usize>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: std::ops::Sub<Output = T> + Clone,
{
    checked_element_wise_op(tensor, other, |a, b| a.clone() - b.clone())
}

/// Perform an element-wise multiplication on two tensors.
///
/// # Arguments
///
/// * `other` - The other tensor to multiply.
///
/// # Returns
///
/// A new `Tensor` instance.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let data1: Vec<u8> = vec![1, 2, 3, 4];
/// let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1).unwrap();
///
/// let data2: Vec<u8> = vec![1, 2, 3, 4];
/// let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2).unwrap();
///
/// let t3 = t1.mul(&t2).unwrap();
/// assert_eq!(t3.as_slice(), vec![1, 4, 9, 16]);
/// ```
fn mul<T, const N: usize>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: std::ops::Mul<Output = T> + Clone,
{
    checked_element_wise_op(tensor, other, |a, b| a.clone() * b.clone())
}

/// Perform an element-wise division on two tensors.
///
/// # Arguments
///
/// * `other` - The other tensor to divide.
///
/// # Returns
///
/// A new `Tensor` instance.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let data1: Vec<u8> = vec![1, 2, 3, 4];
/// let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1).unwrap();
///
/// let data2: Vec<u8> = vec![1, 2, 3, 4];
/// let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2).unwrap();
///
/// let t3 = t1.div(&t2).unwrap();
/// assert_eq!(t3.as_slice(), vec![1, 1, 1, 1]);
/// ```
fn div<T, const N: usize>(
    tensor: &Tensor<T, N>,
    other: &Tensor<T, N>,
) -> Result<Tensor<T, N>, TensorOpsError>
where
    T: std::ops::Div<Output = T> + Clone,
{
    checked_element_wise_op(tensor, other, |a, b| a.clone() / b.clone())
}
/// Compute the dot product between two 1D tensors
///
/// # Arguments
///
/// * `a` - First tensor
/// * `b` - Second tensor
///
/// # Returns
///
/// A scalar value representing the dot product of the two tensors.
///
/// # Errors
///
/// If the shapes of the tensors don't match, an error is returned.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let a = Tensor::<i32, 1>::from_shape_slice([3], &[1, 2, 3]).unwrap();
/// let b = Tensor::<i32, 1>::from_shape_slice([3], &[4, 5, 6]).unwrap();
/// let result = Tensor::<i32,1>::dot_product1(&a, &b).unwrap();
/// assert_eq!(result, 32); // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
/// ```
#[inline]
fn dot_product1<T>(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
where
    T: Zero + Clone + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + Copy,
{
    if a.shape != b.shape {
        return Err(TensorOpsError::ShapeMismatch(
            a.shape.to_vec(),
            b.shape.to_vec(),
        ));
    }

    if is_tight_standard_layout(a) && is_tight_standard_layout(b) {
        return dot_product1_kernel(a.as_slice(), b.as_slice());
    }

    dot_product1_strided(a, b)
}

/// Compute the cosine similarity between two tensors with optimized computation
///
/// This version computes the dot product and magnitudes in a single pass through the data.
///
/// # Arguments
///
/// * `a` - First tensor
/// * `b` - Second tensor
///
/// # Returns
///
/// A scalar value representing the cosine similarity between the two tensors.
///
/// # Errors
///
/// If the shapes of the tensors don't match, an error is returned.
///
/// Example:
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let a = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0]).unwrap();
/// let b = Tensor::<f32, 1>::from_shape_slice([3], &[2.0, 4.0, 6.0]).unwrap();
/// let result = Tensor::cosine_similarity(&a, &b).unwrap();
/// assert!((result - 1.0).abs() < 1e-6);
/// ```
#[inline]
fn cosine_similarity<T, const N: usize>(
    a: &Tensor<T, N>,
    b: &Tensor<T, N>,
) -> Result<T, TensorOpsError>
where
    T: num_traits::Float,
{
    if a.shape != b.shape {
        return Err(TensorOpsError::ShapeMismatch(
            a.shape.to_vec(),
            b.shape.to_vec(),
        ));
    }

    if is_tight_standard_layout(a) && is_tight_standard_layout(b) {
        return cosine_similarity_float_kernel(a.as_slice(), b.as_slice());
    }

    cosine_similarity_strided(a, b)
}

/// Compute the cosine distance between two tensors with optimized computation
///
/// This version computes the dot product and magnitudes in a single pass through the data.
///
/// # Arguments
///
/// * `a` - First tensor
/// * `b` - Second tensor
///
/// # Returns
///
/// A scalar value representing the cosine distance between the two tensors.
///
/// # Errors
///
/// If the shapes of the tensors don't match, an error is returned.
///
/// # Example
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::TensorOps;
///
/// let a = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0]).unwrap();
/// let b = Tensor::<f32, 1>::from_shape_slice([3], &[2.0, 4.0, 6.0]).unwrap();
/// let result = Tensor::<f32,1>::cosine_distance(&a, &b).unwrap();
/// assert!(result.abs() < 1e-6);
/// ```
fn cosine_distance<T>(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
where
    T: num_traits::Float,
{
    let similarity = cosine_similarity(a, b)?;
    Ok(T::one() - similarity)
}

/// Trait providing tensor operations for CPU-based tensors.
///
/// This trait defines a collection of mathematical operations that can be performed on tensors.
/// It serves as an interface for implementing common tensor operations such as element-wise
/// operations (addition, multiplication, etc.), reductions (sum, mean), and transformations.
///
/// The operations exposed by this trait are implemented as static methods that take a reference
/// to the tensor as their first argument, following a functional programming style.
///
/// # Type Parameters
///
/// * `T` - The data type of the tensor elements.
/// * `N` - The number of dimensions (rank) of the tensor as a const generic.
///
/// # Implementation
///
/// This trait is implemented for `Tensor<T, N>` where `T` implements `Float`,
/// meaning these operations are available for floating-point tensors on CPU.
///
/// # Examples
///
/// ```
/// use kornia_tensor::Tensor;
/// use kornia_tensor_ops::ops::TensorOps;
///
/// // Create a tensor
/// let data = vec![1.0, 2.0, 3.0, 4.0];
/// let t = Tensor::<f32, 2>::from_shape_vec([2, 2], data).unwrap();
///
/// // Use operations through the trait
/// let scaled = t.mul_scalar(2.0);
/// let abs_val = t.abs();
/// let mean_val = t.mean().unwrap();
/// ```
pub trait TensorOps<T, const N: usize> {
    /// Compute the sum of the elements in the tensor along dimension `dim`
    fn sum_elements(tensor: &Tensor<T, N>, dim: usize) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: Zero + Clone + std::ops::Add<Output = T>;

    /// Multiply the pixel data by a scalar.
    fn mul_scalar(&self, n: T) -> Tensor<T, N>
    where
        T: Float + Clone;

    /// Raise the pixel data to the power of a float.
    fn powf(&self, n: T) -> Tensor<T, N>
    where
        T: Float + Clone;
    /// Perform an element-wise minimum operation on two tensors.
    fn min(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: PartialOrd + Clone;

    /// Apply the power function to the pixel data.
    fn powi(&self, n: i32) -> Tensor<T, N>
    where
        T: Float + Clone;

    /// Compute absolute value of the pixel data.
    fn abs(&self) -> Tensor<T, N>
    where
        T: Float + Clone;

    /// Compute the mean of the pixel data.
    fn mean(&self) -> Result<T, TensorError>
    where
        T: Float + Clone;

    /// Perform an element-wise addition on two tensors.
    fn add(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Add<Output = T> + Clone;

    /// Perform an element-wise subtraction on two tensors.
    fn sub(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Sub<Output = T> + Clone;

    /// Perform an element-wise division on two tensors.
    fn div(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Div<Output = T> + Clone;

    /// Perform an element-wise multiplication on two tensors.
    fn mul(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Mul<Output = T> + Clone;

    /// Compute the dot product between two 1D tensors
    fn dot_product1(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
    where
        T: Zero + Clone + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + Copy;

    /// Compute the cosine similarity between two tensors
    fn cosine_similarity(a: &Tensor<T, N>, b: &Tensor<T, N>) -> Result<T, TensorOpsError>
    where
        T: Float;

    /// Compute the cosine distance between two tensors
    fn cosine_distance(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
    where
        T: Float;
}
impl<T, const N: usize> TensorOps<T, N> for Tensor<T, N> {
    fn sum_elements(tensor: &Tensor<T, N>, dim: usize) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: Zero + Clone + std::ops::Add<Output = T>,
    {
        sum_elements(tensor, dim)
    }

    fn mul_scalar(&self, n: T) -> Tensor<T, N>
    where
        T: Float + Clone,
    {
        mul_scalar(self, n)
    }

    fn powf(&self, n: T) -> Tensor<T, N>
    where
        T: Float + Clone,
    {
        powf(self, n)
    }

    fn min(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: PartialOrd + Clone,
    {
        min(self, other)
    }

    fn powi(&self, n: i32) -> Tensor<T, N>
    where
        T: Float + Clone,
    {
        powi(self, n)
    }

    fn abs(&self) -> Tensor<T, N>
    where
        T: Float + Clone,
    {
        abs(self)
    }

    fn mean(&self) -> Result<T, TensorError>
    where
        T: Float + Clone,
    {
        mean(self)
    }

    fn add(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Add<Output = T> + Clone,
    {
        add(self, other)
    }

    fn sub(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Sub<Output = T> + Clone,
    {
        sub(self, other)
    }

    fn div(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Div<Output = T> + Clone,
    {
        div(self, other)
    }

    fn mul(&self, other: &Tensor<T, N>) -> Result<Tensor<T, N>, TensorOpsError>
    where
        T: std::ops::Mul<Output = T> + Clone,
    {
        mul(self, other)
    }

    fn dot_product1(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
    where
        T: Zero + Clone + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + Copy,
    {
        dot_product1(a, b)
    }

    fn cosine_similarity(a: &Tensor<T, N>, b: &Tensor<T, N>) -> Result<T, TensorOpsError>
    where
        T: Float,
    {
        cosine_similarity(a, b)
    }

    fn cosine_distance(a: &Tensor<T, 1>, b: &Tensor<T, 1>) -> Result<T, TensorOpsError>
    where
        T: Float,
    {
        cosine_distance(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_dim_oob() -> Result<(), TensorError> {
        let data: [u8; 4] = [2, 2, 2, 2];
        let t = Tensor::<u8, 2>::from_shape_slice([2, 2], &data)?;
        let res = sum_elements(&t, 2);
        assert!(res.is_err_and(|e| e == TensorOpsError::DimOutOfBounds(2, 1)));
        Ok(())
    }

    #[test]
    fn test_dot_product_shape_mismatch() {
        let a = Tensor::<i32, 1>::from_shape_slice([3], &[1, 2, 3]).unwrap();
        let b = Tensor::<i32, 1>::from_shape_slice([4], &[4, 5, 6, 7]).unwrap();
        let result = dot_product1(&a, &b);
        assert!(result.is_err());

        if let Err(TensorOpsError::ShapeMismatch(shape_a, shape_b)) = &result {
            assert_eq!(shape_a, &vec![3]);
            assert_eq!(shape_b, &vec![4]);
        } else {
            panic!("Expected ShapeMismatch error");
        }
    }

    #[test]
    fn test_sum_strided_layout() -> Result<(), TensorOpsError> {
        // Regression (F3): a legit padded 2x2 layout (row stride 3) over 5 elements
        // used to write the output at a stride-derived offset past its buffer.
        let mut t = Tensor::<u32, 2>::from_shape_vec([1, 5], vec![1, 2, 3, 4, 5])?;
        t.shape = [2, 2];
        t.strides = [3, 1];
        // logical tensor: [[1, 2], [4, 5]]
        let r0 = sum_elements(&t, 0)?;
        assert_eq!(r0.shape, [1, 2]);
        assert_eq!(r0.as_slice(), [5, 7]);
        let r1 = sum_elements(&t, 1)?;
        assert_eq!(r1.shape, [2, 1]);
        assert_eq!(r1.strides, [1, 1]);
        assert_eq!(r1.as_slice(), [3, 9]);

        // Transposed view of a 2x3 tensor: logical [[1, 4], [2, 5], [3, 6]].
        let mut t = Tensor::<u32, 2>::from_shape_vec([2, 3], vec![1, 2, 3, 4, 5, 6])?;
        t.shape = [3, 2];
        t.strides = [1, 3];
        assert_eq!(sum_elements(&t, 1)?.as_slice(), [5, 7, 9]);
        assert_eq!(sum_elements(&t, 0)?.as_slice(), [6, 15]);
        Ok(())
    }

    #[test]
    fn test_sum_rejects_out_of_bounds_layout() -> Result<(), TensorOpsError> {
        let mut t = Tensor::<u32, 2>::from_shape_vec([1, 4], vec![1; 4])?;
        t.shape = [4, 4];
        assert!(sum_elements(&t, 0).is_err());
        Ok(())
    }

    #[test]
    fn test_sum_zero_sized_dim() -> Result<(), TensorOpsError> {
        // Regression (F10): summing over a zero-sized dimension divided by zero.
        let t = Tensor::<f32, 2>::from_shape_vec([2, 0], vec![])?;
        let r = sum_elements(&t, 1)?;
        assert_eq!(r.shape, [2, 1]);
        assert_eq!(r.as_slice(), [0.0, 0.0]);
        let r = sum_elements(&t, 0)?;
        assert_eq!(r.shape, [1, 0]);
        assert!(r.as_slice().is_empty());
        Ok(())
    }

    #[test]
    fn test_sum_1d() -> Result<(), TensorError> {
        let data: [u8; 4] = [1, 1, 1, 1];
        let t = Tensor::<u8, 1>::from_shape_slice([4], &data)?;
        let res = sum_elements(&t, 0);

        assert!(res.is_ok_and(|v| v.as_slice() == [4]));
        Ok(())
    }

    #[test]
    fn test_sum_2d() -> Result<(), TensorOpsError> {
        let data: [u8; 6] = [1, 2, 3, 4, 5, 6];
        let t = Tensor::<u8, 2>::from_shape_slice([2, 3], &data)?;
        let t_f32 = t.cast::<f32>();
        let t_i32 = t.cast::<i32>();

        let agg = sum_elements(&t, 1)?;
        assert_eq!(agg.shape, [2, 1]);
        assert_eq!(agg.as_slice(), [6, 15]);

        assert_eq!(sum_elements(&t_f32, 1)?.as_slice(), [6., 15.]);
        assert_eq!(sum_elements(&t_i32, 1)?.as_slice(), [6, 15]);

        let agg = sum_elements(&t, 0)?;
        assert_eq!(agg.shape, [1, 3]);
        assert_eq!(agg.as_slice(), [5, 7, 9]);

        assert_eq!(sum_elements(&t_f32, 0)?.as_slice(), [5., 7., 9.]);
        assert_eq!(sum_elements(&t_i32, 0)?.as_slice(), [5, 7, 9]);
        Ok(())
    }

    #[test]
    fn test_sum_3d() -> Result<(), TensorOpsError> {
        let data: [u8; 24] = [1; 24];
        let t = Tensor::<u8, 3>::from_shape_slice([2, 3, 4], &data)?;
        let t_f32 = t.cast::<f32>();
        let t_i32 = t.cast::<i32>();

        let agg = sum_elements(&t, 0)?;
        assert_eq!(agg.shape, [1, 3, 4]);
        assert_eq!(agg.as_slice(), [2; 12]);
        assert_eq!(sum_elements(&t_f32, 0)?.as_slice(), [2.; 12]);
        assert_eq!(sum_elements(&t_i32, 0)?.as_slice(), [2; 12]);

        let agg = sum_elements(&t, 1)?;
        assert_eq!(agg.shape, [2, 1, 4]);
        assert_eq!(agg.as_slice(), [3; 8]);
        assert_eq!(sum_elements(&t_f32, 1)?.as_slice(), [3.; 8]);
        assert_eq!(sum_elements(&t_i32, 1)?.as_slice(), [3; 8]);

        let agg = sum_elements(&t, 2)?;
        assert_eq!(agg.shape, [2, 3, 1]);
        assert_eq!(agg.as_slice(), [4; 6]);
        assert_eq!(sum_elements(&t_f32, 2)?.as_slice(), [4.; 6]);
        assert_eq!(sum_elements(&t_i32, 2)?.as_slice(), [4; 6]);

        Ok(())
    }

    #[test]
    fn test_mul_scalar_f32() -> Result<(), TensorError> {
        let data: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
        let t = Tensor::<f32, 1>::from_shape_slice([5], &data)?;
        let result = mul_scalar(&t, 2.0);
        assert_eq!(result.as_slice(), &[2.0, 4.0, 6.0, 8.0, 10.0]);
        Ok(())
    }

    #[test]
    fn test_powf_f32() -> Result<(), TensorError> {
        let data: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
        let t = Tensor::<f32, 1>::from_shape_slice([5], &data)?;
        let result = powf(&t, 2.0);
        let expected: Vec<f32> = data.iter().map(|&x| x * x).collect();
        assert_eq!(result.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_min_f32() -> Result<(), TensorError> {
        let data_a: [f32; 5] = [3.0, 1.0, 4.0, 1.0, 5.0];
        let data_b: [f32; 5] = [2.0, 7.0, 1.0, 8.0, 2.0];
        let tensor_a = Tensor::<f32, 1>::from_shape_slice([5], &data_a)?;
        let tensor_b = Tensor::<f32, 1>::from_shape_slice([5], &data_b)?;
        let result = min(&tensor_a, &tensor_b).unwrap();
        let expected = vec![2.0, 1.0, 1.0, 1.0, 2.0];
        assert_eq!(result.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn powi_and_abs() -> Result<(), TensorError> {
        let data: Vec<f32> = vec![-1.0, 2.0, -3.0, 4.0];
        let t = Tensor::<f32, 1>::from_shape_vec([4], data)?;

        let t_powi = powi(&t, 2);
        assert_eq!(t_powi.as_slice(), &[1.0, 4.0, 9.0, 16.0]);

        let t_abs = abs(&t);
        assert_eq!(t_abs.as_slice(), &[1.0, 2.0, 3.0, 4.0]);

        Ok(())
    }

    #[test]
    fn add_1d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2)?;
        let t3 = add(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![2, 4, 6, 8]);
        Ok(())
    }

    #[test]
    fn add_2d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 2>::from_shape_vec([2, 2], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 2>::from_shape_vec([2, 2], data2)?;
        let t3 = add(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![2, 4, 6, 8]);
        Ok(())
    }

    #[test]
    fn add_3d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
        let t1 = Tensor::<u8, 3>::from_shape_vec([2, 1, 3], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4, 5, 6];
        let t2 = Tensor::<u8, 3>::from_shape_vec([2, 1, 3], data2)?;
        let t3 = add(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![2, 4, 6, 8, 10, 12]);
        Ok(())
    }

    #[test]
    fn sub_1d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2)?;
        let t3 = sub(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn sub_2d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 2>::from_shape_vec([2, 2], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 2>::from_shape_vec([2, 2], data2)?;
        let t3 = sub(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn div_1d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2)?;
        let t3 = div(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![1, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn div_2d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 2>::from_shape_vec([2, 2], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 2>::from_shape_vec([2, 2], data2)?;
        let t3 = div(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![1, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn mul_1d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 1>::from_shape_vec([4], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 1>::from_shape_vec([4], data2)?;
        let t3 = mul(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![1, 4, 9, 16]);
        Ok(())
    }

    #[test]
    fn mul_2d() -> Result<(), TensorOpsError> {
        let data1: Vec<u8> = vec![1, 2, 3, 4];
        let t1 = Tensor::<u8, 2>::from_shape_vec([2, 2], data1)?;
        let data2: Vec<u8> = vec![1, 2, 3, 4];
        let t2 = Tensor::<u8, 2>::from_shape_vec([2, 2], data2)?;
        let t3 = mul(&t1, &t2)?;
        assert_eq!(t3.as_slice(), vec![1, 4, 9, 16]);
        Ok(())
    }

    #[test]
    fn test_dot_product1_f32() -> Result<(), TensorOpsError> {
        let a_f32 = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let b_f32 = Tensor::<f32, 1>::from_shape_slice([3], &[4.0, 5.0, 6.0])?;
        let result = dot_product1(&a_f32, &b_f32)?;
        assert_eq!(result, 32.0);
        Ok(())
    }

    #[test]
    fn test_dot_product1_u8() -> Result<(), TensorOpsError> {
        let a_u8 = Tensor::<u8, 1>::from_shape_slice([3], &[1, 2, 3])?;
        let b_u8 = Tensor::<u8, 1>::from_shape_slice([3], &[4, 5, 6])?;
        let result = dot_product1(&a_u8, &b_u8)?;
        assert_eq!(result, 32);
        Ok(())
    }

    #[test]
    fn test_cosine_similarity_orthogonal_vectors() -> Result<(), TensorOpsError> {
        let a = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 0.0, 0.0])?;
        let b = Tensor::<f32, 1>::from_shape_slice([3], &[0.0, 1.0, 0.0])?;
        let result = cosine_similarity(&a, &b)?;
        assert_eq!(result, 0.0);
        Ok(())
    }

    #[test]
    fn test_cosine_similarity_opposite_vectors() -> Result<(), TensorOpsError> {
        let e = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let f = Tensor::<f32, 1>::from_shape_slice([3], &[-1.0, -2.0, -3.0])?;
        let result = cosine_similarity(&e, &f)?;
        assert!((result - -1.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn test_cosine_similarity_zero_vector() -> Result<(), TensorOpsError> {
        let zero = Tensor::<f32, 1>::from_shape_slice([3], &[0.0, 0.0, 0.0])?;
        let g = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let result = cosine_similarity(&zero, &g)?;
        assert_eq!(result, 0.0);
        Ok(())
    }

    #[test]
    fn test_cosine_similarity_zero_dot_product() -> Result<(), TensorOpsError> {
        let h = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 1.0, 0.0])?;
        let i = Tensor::<f32, 1>::from_shape_slice([3], &[-1.0, 1.0, 0.0])?;
        let result = cosine_similarity(&h, &i)?;
        assert!(result.abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn test_cosine_distance() -> Result<(), TensorOpsError> {
        let a = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let b = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let result = cosine_distance(&a, &b)?;
        assert!(result.abs() < 1e-6);

        let c = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 0.0, 0.0])?;
        let d = Tensor::<f32, 1>::from_shape_slice([3], &[0.0, 1.0, 0.0])?;
        let result = cosine_distance(&c, &d)?;
        assert!((result - 1.0).abs() < 1e-6);

        let e = Tensor::<f32, 1>::from_shape_slice([3], &[1.0, 2.0, 3.0])?;
        let f = Tensor::<f32, 1>::from_shape_slice([3], &[-1.0, -2.0, -3.0])?;
        let result = cosine_distance(&e, &f)?;
        assert!((result - 2.0).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn test_strided_metrics_and_mean_match_contiguous() -> Result<(), TensorOpsError> {
        use kornia_tensor::{allocator::host_alloc, storage::TensorStorage};

        // 1-D strided view selecting [1.0, 2.0] and skipping sentinel 100.0 entries.
        let col_a = Tensor::<f32, 1> {
            storage: TensorStorage::from_vec(vec![1.0, 100.0, 2.0, 100.0], host_alloc()),
            shape: [2],
            strides: [2],
        };
        let col_b = Tensor::<f32, 1>::from_shape_vec([2], vec![3.0, 4.0])?;
        let col_a_contig = Tensor::<f32, 1>::from_shape_vec([2], vec![1.0, 2.0])?;

        assert_eq!(col_a.mean()?, 1.5);
        assert_eq!(dot_product1(&col_a, &col_b)?, 11.0);

        let sim_strided = cosine_similarity(&col_a, &col_b)?;
        let sim_contig = cosine_similarity(&col_a_contig, &col_b)?;
        assert_eq!(sim_strided.to_bits(), sim_contig.to_bits());

        let dist_strided = cosine_distance(&col_a, &col_b)?;
        let dist_contig = cosine_distance(&col_a_contig, &col_b)?;
        assert_eq!(dist_strided.to_bits(), dist_contig.to_bits());

        // Transposed 2x2 matrix: logical [[1, 3], [2, 4]] vs [[1, 2], [3, 4]].
        let t2d = Tensor::<f32, 2>::from_shape_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
        let t2d_t =
            Tensor::<f32, 2>::from_shape_strides_vec([2, 2], [1, 2], vec![1.0, 2.0, 3.0, 4.0])?;
        let t2d_t_contig = Tensor::<f32, 2>::from_shape_vec([2, 2], vec![1.0, 3.0, 2.0, 4.0])?;

        let sim_t_strided = cosine_similarity(&t2d, &t2d_t)?;
        let sim_t_contig = cosine_similarity(&t2d, &t2d_t_contig)?;
        assert_eq!(sim_t_strided.to_bits(), sim_t_contig.to_bits());
        assert!((sim_t_strided - (29.0 / 30.0)).abs() < 1e-6);

        Ok(())
    }

    #[test]
    fn test_zero_dim_scalar_and_empty_mean() -> Result<(), TensorOpsError> {
        let scalar = Tensor::<f32, 0>::from_shape_vec([], vec![42.0])?;
        assert!(matches!(
            sum_elements(&scalar, 0),
            Err(TensorOpsError::DimOutOfBounds(0, 0))
        ));
        assert_eq!(scalar.mean()?, 42.0);

        let empty = Tensor::<f32, 2>::from_shape_vec([0, 3], vec![])?;
        assert!(empty.mean()?.is_nan());
        Ok(())
    }

    #[test]
    fn test_out_of_bounds_layout_errors_everywhere() -> Result<(), TensorError> {
        let mut oob_1d = Tensor::<f32, 1>::from_shape_vec([4], vec![1.0; 4])?;
        oob_1d.shape = [2];
        oob_1d.strides = [4]; // reads index 4 >= len 4
        let valid_1d = Tensor::<f32, 1>::from_shape_vec([2], vec![1.0, 2.0])?;

        assert!(matches!(
            sum_elements(&oob_1d, 0),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));
        assert!(matches!(oob_1d.mean(), Err(TensorError::InvalidLayout(_))));
        assert!(matches!(
            dot_product1(&oob_1d, &valid_1d),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));
        assert!(matches!(
            dot_product1(&valid_1d, &oob_1d),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));
        assert!(matches!(
            cosine_similarity(&oob_1d, &valid_1d),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));
        assert!(matches!(
            cosine_distance(&oob_1d, &valid_1d),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));

        for res in [
            min(&oob_1d, &oob_1d),
            min(&oob_1d, &valid_1d),
            add(&oob_1d, &oob_1d),
            add(&oob_1d, &valid_1d),
            sub(&oob_1d, &oob_1d),
            mul(&oob_1d, &oob_1d),
            div(&oob_1d, &oob_1d),
        ] {
            assert!(
                matches!(
                    res,
                    Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
                ),
                "expected InvalidLayout instead of {:?}",
                res.err()
            );
        }

        // Standard strides with too-short storage must also fail instead of running on truncated slice.
        let mut short_2d = Tensor::<f32, 2>::from_shape_vec([1, 3], vec![1.0, 2.0, 3.0])?;
        short_2d.shape = [2, 2];
        short_2d.strides = [2, 1];
        assert!(matches!(
            short_2d.mean(),
            Err(TensorError::InvalidLayout(_))
        ));
        assert!(matches!(
            add(&short_2d, &short_2d),
            Err(TensorOpsError::TensorError(TensorError::InvalidLayout(_)))
        ));
        Ok(())
    }
}
