//! Brute-force matching of 32-byte binary descriptors, such as those of ORB: the matches of
//! [`match_descriptors`](crate::features::match_descriptors), with the distances computed on the
//! GPU.
//!
//! The kernel is written in Rust (`kornia-oxide-kernels/device/src/hamming.rs`). Where it cannot
//! be loaded (a GPU older than sm_75, a build without real PTX), its NVRTC twin below runs.

use std::sync::Arc;

use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DeviceSlice, DriverError,
};
use kornia_oxide_kernels::{self as oxide, entry};
use kornia_tensor::CudaKernel;

use crate::features::select_matches;

static HAMMING_NEAREST_TWO_SRC: &str = r#"
extern "C" __global__ void hamming_nearest_two(
    const uint4* __restrict__ query, unsigned int queries,
    const uint4* __restrict__ train, unsigned int trains,
    unsigned int* __restrict__ nearest)
{
    const unsigned int none = 0xFFFFFFFFu;
    size_t row = blockIdx.x;
    uint4 a0 = query[2 * row], a1 = query[2 * row + 1];
    unsigned int first = none, second = none;
    for (unsigned int index = threadIdx.x; index < trains; index += 32) {
        uint4 b0 = train[2 * index], b1 = train[2 * index + 1];
        unsigned int distance =
            __popc(a0.x ^ b0.x) + __popc(a0.y ^ b0.y) + __popc(a0.z ^ b0.z) + __popc(a0.w ^ b0.w) +
            __popc(a1.x ^ b1.x) + __popc(a1.y ^ b1.y) + __popc(a1.z ^ b1.z) + __popc(a1.w ^ b1.w);
        unsigned int key = distance << 23 | index;
        second = min(second, max(first, key));
        first = min(first, key);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        unsigned int other_first = __shfl_xor_sync(0xFFFFFFFFu, first, mask);
        unsigned int other_second = __shfl_xor_sync(0xFFFFFFFFu, second, mask);
        second = min(min(second, other_second), max(first, other_first));
        first = min(first, other_first);
    }
    if (threadIdx.x == 0) {
        nearest[row] = first;
        nearest[queries + row] = second;
    }
}
"#;

/// Low bits of a key, which hold the row; the distance, at most 256, is above them. The kernels
/// use the same number.
const INDEX_BITS: u32 = 23;
const MAX_CAPACITY: usize = 1 << INDEX_BITS;

/// Why a [`HammingMatcher`] call failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HammingCudaError {
    /// CUDA driver, compile or launch error.
    #[error("CUDA Hamming matcher error: {0}")]
    Cuda(String),
    /// The capacity is zero or too large for the kernel.
    #[error("matcher capacity must be 1 to {MAX_CAPACITY}, got {0}")]
    Capacity(usize),
    /// A set has more descriptors than the matcher's capacity.
    #[error("matcher built for {capacity} descriptors per set, got {got}")]
    TooManyDescriptors {
        /// Descriptors in the set.
        got: usize,
        /// Capacity given to [`HammingMatcher::new`].
        capacity: usize,
    },
    /// A set is in memory of another CUDA context than the matcher's.
    #[error("the descriptors belong to another CUDA context than the matcher")]
    OtherContext,
    /// A set does not start at a multiple of 16 bytes, as every row of a device allocation does.
    #[error("descriptor device pointer {0:#x} is not 16-byte aligned")]
    Misaligned(u64),
}

impl From<DriverError> for HammingCudaError {
    fn from(e: DriverError) -> Self {
        Self::Cuda(e.to_string())
    }
}

/// Matches sets of 32-byte binary descriptors that are on the GPU.
///
/// Holds the kernel and all buffers, so a matcher that is reused allocates only the returned
/// matches and the short argument lists of the launches.
///
/// # Example
///
/// ```no_run
/// use cudarc::driver::CudaContext;
/// use kornia_imgproc::cuda::hamming::HammingMatcher;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let stream = CudaContext::new(0)?.default_stream();
/// let mut matcher = HammingMatcher::new(&stream, 4096)?;
/// let a = stream.clone_htod(&[[0u8; 32]])?;
/// let b = stream.clone_htod(&[[0u8; 32], [255u8; 32]])?;
/// let matches = matcher.match_descriptors(&a.as_view(), &b.as_view(), Some(50), true, Some(0.8))?;
/// assert_eq!(matches, vec![(0, 0)]);
/// # Ok(())
/// # }
/// ```
pub struct HammingMatcher {
    stream: Arc<CudaStream>,
    kernel: CudaKernel,
    capacity: usize,
    /// The kernel's keys for every query, then for every train descriptor.
    nearest: CudaSlice<u32>,
    /// The downloaded part of `nearest`.
    host: Vec<u32>,
}

impl HammingMatcher {
    /// Load the kernel and allocate the buffers. The NVRTC twin, if needed, is compiled each time.
    ///
    /// # Arguments
    ///
    /// * `stream` - The stream that runs the kernel. The matcher keeps a handle to it.
    /// * `capacity` - The largest number of descriptors in a set, from 1 to 8,388,608.
    ///
    /// # Returns
    ///
    /// The matcher. It holds 16 bytes on the GPU and 12 on the CPU per descriptor of `capacity`.
    ///
    /// # Errors
    ///
    /// [`HammingCudaError::Capacity`] if `capacity` is out of range, or a CUDA failure.
    pub fn new(stream: &Arc<CudaStream>, capacity: usize) -> Result<Self, HammingCudaError> {
        if !(1..=MAX_CAPACITY).contains(&capacity) {
            return Err(HammingCudaError::Capacity(capacity));
        }
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC.
        let kernel = oxide::__private::kernel(stream, entry::HAMMING_NEAREST_TWO).cloned();
        let kernel = kernel.or_else(|_| nvrtc_kernel(stream))?;
        Ok(Self {
            stream: stream.clone(),
            kernel,
            capacity,
            nearest: stream.alloc_zeros(4 * capacity)?,
            host: vec![0; 3 * capacity],
        })
    }

    /// Match two sets of descriptors: the same pairs, in the same order, as
    /// [`match_descriptors`](crate::features::match_descriptors) returns for the same arguments.
    /// The GPU finds the two nearest descriptors of each one, then the CPU applies the filters.
    ///
    /// # Arguments
    ///
    /// * `descriptors1`, `descriptors2` - The two sets, in memory of the matcher's CUDA context.
    /// * `max_distance` - If set, discard matches with a Hamming distance above it.
    /// * `cross_check` - If true, keep only mutual nearest neighbors. This doubles the GPU work.
    /// * `max_ratio` - Lowe's ratio test, from `descriptors1` to `descriptors2` only. `None`, NaN,
    ///   and values >= 1.0 disable it.
    ///
    /// # Returns
    ///
    /// Pairs `(i, j)` of rows of `descriptors1` and `descriptors2`, in the order of `i`.
    ///
    /// # Errors
    ///
    /// If a set is larger than the capacity, in another context or not aligned to 16 bytes, or if
    /// CUDA fails.
    pub fn match_descriptors(
        &mut self,
        descriptors1: &CudaView<'_, [u8; 32]>,
        descriptors2: &CudaView<'_, [u8; 32]>,
        max_distance: Option<u32>,
        cross_check: bool,
        max_ratio: Option<f32>,
    ) -> Result<Vec<(usize, usize)>, HammingCudaError> {
        self.check(descriptors1)?;
        self.check(descriptors2)?;
        let (n1, n2) = (descriptors1.len(), descriptors2.len());
        if n1 == 0 || n2 == 0 {
            return Ok(Vec::new());
        }
        let on = (&self.kernel, &self.stream);
        let (forward, reverse) = self.nearest.split_at_mut(2 * n1);
        launch(on, descriptors1, descriptors2, forward)?;
        if cross_check {
            launch(on, descriptors2, descriptors1, reverse)?;
        }
        // One download: both keys of each query, and the first key of each row of the other set.
        // A copy to pageable memory may be asynchronous, so wait for it.
        let host = &mut self.host[..2 * n1 + if cross_check { n2 } else { 0 }];
        self.stream
            .memcpy_dtoh(&self.nearest.slice(..host.len()), host)?;
        self.stream.synchronize()?;
        let (first, rest) = host.split_at(n1);
        let (second, reverse) = rest.split_at(n1);
        let index = |key: u32| key as usize % MAX_CAPACITY;
        // Without a second descriptor there is no key: the CPU path has this value too.
        let distance = |k: u32| if k == u32::MAX { k } else { k >> INDEX_BITS };
        let nearest = first.iter().zip(second);
        let nearest = nearest.map(|(&a, &b)| (index(a), distance(a), distance(b)));
        let is_mutual = |i, j: usize| !cross_check || index(reverse[j]) == i;
        Ok(select_matches(nearest, is_mutual, max_distance, max_ratio))
    }

    /// Check what the kernel assumes about a set.
    fn check(&self, set: &CudaView<'_, [u8; 32]>) -> Result<(), HammingCudaError> {
        let (got, capacity) = (set.len(), self.capacity);
        if got > capacity {
            return Err(HammingCudaError::TooManyDescriptors { got, capacity });
        }
        if set.stream().context() != self.stream.context() {
            return Err(HammingCudaError::OtherContext);
        }
        let (ptr, _sync) = set.device_ptr(&self.stream);
        if !ptr.is_multiple_of(16) {
            return Err(HammingCudaError::Misaligned(ptr));
        }
        Ok(())
    }
}

/// Compile the NVRTC twin of the cuda-oxide kernel for the context of `stream`.
fn nvrtc_kernel(stream: &Arc<CudaStream>) -> Result<CudaKernel, HammingCudaError> {
    let (src, name) = (HAMMING_NEAREST_TWO_SRC, entry::HAMMING_NEAREST_TWO);
    super::try_compile_with_l1(stream.context(), src, name).map_err(HammingCudaError::Cuda)
}

/// Write the keys of the two nearest rows of `train` for each row of `query`: all the nearest
/// ones, then all the second ones.
fn launch(
    (kernel, stream): (&CudaKernel, &Arc<CudaStream>),
    query: &CudaView<'_, [u8; 32]>,
    train: &CudaView<'_, [u8; 32]>,
    mut nearest: CudaViewMut<'_, u32>,
) -> Result<(), HammingCudaError> {
    let (queries, trains) = (query.len() as u32, train.len() as u32);
    // One block per query.
    kernel
        .launch_builder(stream)
        .arg(query)
        .arg(&queries)
        .arg(train)
        .arg(&trains)
        .arg(&mut nearest)
        .launch_cfg(super::make_config(32 * queries, 1, Some((32, 1))))
        .map_err(|e| HammingCudaError::Cuda(e.to_string()))
}

#[cfg(test)]
mod tests;
