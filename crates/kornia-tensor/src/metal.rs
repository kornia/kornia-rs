//! Shared Metal buffers require macOS 15.0 (iOS 18.0) for MSL 3.2 and math modes.
//! No `Apple*` GPU family is required. The D20 host-access gate uses
//! `MemoryDomain::Device { id: 0 }` so ordinary slice access panics.
//! ```no_run
//! use kornia_tensor::{MetalContext, zeros_metal};
//! let t = zeros_metal::<u32, 1>([4], &MetalContext::system_default()?)?;
//! assert_eq!(t.metal_host_view()?, &[0; 4]);
//! # Ok::<(), kornia_tensor::MetalError>(())
//! ```
use crate::{
    allocator::TensorAllocatorError, get_strides_from_shape, storage::TensorStorage,
    tensor::checked_len_bytes, AllocHandle, Backend, MemoryDomain, MemoryResource, Tensor,
    TensorAllocator, TensorError,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{alloc::Layout, any::Any, ptr, ptr::NonNull, slice};
use MetalError::{AllocationFailed, CommandFailed};

/// Metal setup, execution and tensor access failures.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MetalError {
    /// The OS lacks the required Metal APIs.
    #[error("Metal requires macOS 15.0 or iOS 18.0")]
    UnsupportedOs,
    /// No default device or queue is available.
    #[error("no default Metal device or command queue")]
    NoDevice,
    /// A shared buffer could not satisfy the requested layout.
    #[error("Metal allocation failed: {0}")]
    AllocationFailed(String),
    /// The command queue reported a failure.
    #[error("Metal command failed: {0}")]
    CommandFailed(String),
    /// The storage has no Metal resource.
    #[error("tensor is not backed by Metal")]
    NotMetalBacked,
    /// Mutable access requires writable storage.
    #[error("read-only Metal buffer")]
    ReadOnly,
    /// Invalid tensor shape or layout.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

mod private {
    pub trait Sealed {}
}

/// Numeric types for which every GPU-written bit pattern is valid.
pub trait MetalElement: private::Sealed + Copy + 'static {}
macro_rules! elements {
    ($($t:ty),*) => {$(
        impl private::Sealed for $t {}
        impl MetalElement for $t {}
    )*};
}
elements!(u8, u16, u32, u64, i8, i16, i32, i64, f32);

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
#[derive(Default)]
struct State {
    pending: Vec<CommandBuffer>,
    last_error: Option<String>,
}
// SAFETY: Metal allows one thread at a time to use a command buffer. Only committed
// buffers move here after encoding, and a single waiter takes exclusive ownership.
unsafe impl Send for State {}
struct Inner {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    state: Mutex<State>,
    wait_lock: Mutex<()>,
}

/// A device and queue whose clones share pending work and failures.
#[derive(Clone)]
pub struct MetalContext(Arc<Inner>);
impl MetalContext {
    /// Opens the system default device and creates its queue.
    /// # Errors
    /// Fails on older systems or if either object is unavailable.
    pub fn system_default() -> Result<Self, MetalError> {
        if !objc2::available!(macos = 15.0, ios = 18.0) {
            return Err(MetalError::UnsupportedOs);
        }
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = device.newCommandQueue().ok_or(MetalError::NoDevice)?;
        Ok(Self(Arc::new(Inner {
            device,
            queue,
            state: Mutex::default(),
            wait_lock: Mutex::new(()),
        })))
    }

    /// The device's display name.
    pub fn device_name(&self) -> String {
        self.device().name().to_string()
    }
    pub(crate) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.0.device
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new_command_buffer(&self) -> Result<CommandBuffer, MetalError> {
        let cmd = self.0.queue.commandBuffer();
        cmd.ok_or_else(|| CommandFailed("could not create command buffer".into()))
    }
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// Transfer a committed command after ending all encoding and releasing other handles.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn record_command_buffer(&self, cmd: CommandBuffer) {
        self.state().pending.push(cmd);
    }

    /// Waits for all previously recorded commands, including those another caller is draining.
    /// # Errors
    /// The first command failure persists for the lifetime of this context and its clones.
    pub fn synchronize(&self) -> Result<(), MetalError> {
        let Ok(_wait) = self.0.wait_lock.lock() else {
            return Err(CommandFailed("wait interrupted".into()));
        };
        let pending = std::mem::take(&mut self.state().pending);
        for cmd in pending {
            cmd.waitUntilCompleted();
            if cmd.status() == MTLCommandBufferStatus::Error {
                let error = cmd.error();
                let msg = error.map_or_else(|| "unknown error".into(), |e| e.to_string());
                self.state().last_error.get_or_insert(msg);
            }
        }
        match self.state().last_error.clone() {
            Some(msg) => Err(CommandFailed(msg)),
            None => Ok(()),
        }
    }
}

/// An owned, untyped shared buffer. Empty allocations have no device buffer.
pub struct MetalResource {
    buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    ptr: NonNull<u8>,
    len_bytes: usize,
    ctx: MetalContext,
}
// SAFETY: Metal buffers can be retained and released across threads. The pointer
// stays in the owned allocation and moving the handle does not move its contents.
unsafe impl Send for MetalResource {}
// SAFETY: The handle is immutable. Views wait for GPU use to finish and writes
// require exclusive tensor access. In-flight commands retain their buffers.
unsafe impl Sync for MetalResource {}
impl MetalResource {
    fn alloc_raw(ctx: &MetalContext, len_bytes: usize, align: usize) -> Result<Self, MetalError> {
        let layout = Layout::from_size_align(len_bytes, align)
            .map_err(|e| AllocationFailed(e.to_string()))?;
        let device = ctx.device();
        if len_bytes > device.maxBufferLength() {
            return Err(AllocationFailed("exceeds device buffer limit".into()));
        }
        let (buffer, ptr) = if len_bytes == 0 {
            (None, layout.dangling_ptr())
        } else {
            let buffer = device
                .newBufferWithLength_options(len_bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| AllocationFailed(format!("{len_bytes} bytes")))?;
            let ptr = buffer.contents().cast::<u8>();
            if !ptr.as_ptr().addr().is_multiple_of(align) {
                return Err(AllocationFailed(format!("requires alignment {align}")));
            }
            (Some(buffer), ptr)
        };
        Ok(Self {
            buffer,
            ptr,
            len_bytes,
            ctx: ctx.clone(),
        })
    }
    fn new_shared(ctx: &MetalContext, len_bytes: usize, align: usize) -> Result<Self, MetalError> {
        let resource = Self::alloc_raw(ctx, len_bytes, align)?;
        // SAFETY: This fresh shared allocation exclusively owns len_bytes writable bytes.
        unsafe { ptr::write_bytes(resource.as_ptr(), 0, len_bytes) };
        Ok(resource)
    }
    fn into_tensor<T: MetalElement, const N: usize>(self, shape: [usize; N]) -> Tensor<T, N> {
        let storage = TensorStorage {
            ptr: self.ptr.cast(),
            len: self.len_bytes,
            alloc: metal_alloc(&self.ctx),
            owner: Box::new(self),
            _marker: Default::default(),
        };
        Tensor {
            storage,
            shape,
            strides: get_strides_from_shape(shape),
        }
    }
}
impl MemoryResource for MetalResource {
    fn as_ptr(&self) -> *mut u8 {
        debug_assert_eq!(self.buffer.is_none(), self.len_bytes == 0);
        self.ptr.as_ptr()
    }
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }
    fn domain(&self) -> MemoryDomain {
        MemoryDomain::Device { id: 0 }
    }
    fn backend(&self) -> Backend {
        Backend::Metal
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Allocates zeroed shared buffers on a Metal context.
#[derive(Clone)]
pub struct MetalAllocator(pub MetalContext);
impl TensorAllocator for MetalAllocator {
    fn allocate(&self, layout: Layout) -> Result<Box<dyn MemoryResource>, TensorAllocatorError> {
        let resource = MetalResource::new_shared(&self.0, layout.size(), layout.align())
            .map_err(|e| TensorAllocatorError::AllocationFailed(e.to_string()))?;
        Ok(Box::new(resource))
    }
}

/// Creates a shared allocator handle for this context.
pub fn metal_alloc(ctx: &MetalContext) -> AllocHandle {
    Arc::new(MetalAllocator(ctx.clone()))
}

/// Creates a contiguous, zero-filled Metal tensor.
/// # Errors
/// Fails on shape overflow or allocation failure.
pub fn zeros_metal<T: MetalElement, const N: usize>(
    shape: [usize; N],
    ctx: &MetalContext,
) -> Result<Tensor<T, N>, MetalError> {
    let bytes = checked_len_bytes::<T, N>(&shape)?;
    Ok(MetalResource::new_shared(ctx, bytes, align_of::<T>())?.into_tensor(shape))
}

impl<T: MetalElement, const N: usize> Tensor<T, N> {
    fn metal_resource(&self) -> Option<&MetalResource> {
        self.storage.owner.as_any().downcast_ref()
    }

    /// The context owning this buffer, if it is Metal-backed.
    pub fn metal_context(&self) -> Option<&MetalContext> {
        self.metal_resource().map(|r| &r.ctx)
    }

    fn contiguous_bytes(&self) -> Result<usize, TensorError> {
        let bytes = checked_len_bytes::<T, N>(&self.shape)?;
        if !self.is_standard_layout() || bytes > self.storage.len() {
            return Err(TensorError::InvalidLayout("non-contiguous or short".into()));
        }
        Ok(bytes)
    }

    /// Uploads a contiguous host tensor to a new shared buffer.
    /// # Errors
    /// Fails on invalid layout, shape overflow or allocation failure.
    /// # Panics
    /// Panics if the source is inaccessible to the host.
    pub fn to_metal(&self, ctx: &MetalContext) -> Result<Self, MetalError> {
        let bytes = self.contiguous_bytes()?;
        let src = self.as_slice();
        let resource = MetalResource::alloc_raw(ctx, bytes, align_of::<T>())?;
        if bytes != 0 {
            // SAFETY: The checked source covers bytes and the new destination is disjoint.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr().cast(), resource.as_ptr(), bytes) };
        }
        Ok(resource.into_tensor(self.shape))
    }

    fn synchronized_len(&self, write: bool) -> Result<usize, MetalError> {
        let resource = self.metal_resource().ok_or(MetalError::NotMetalBacked)?;
        if write && resource.is_readonly() {
            return Err(MetalError::ReadOnly);
        }
        let bytes = self.contiguous_bytes()?;
        let ptr = self.storage.as_ptr();
        let offset = ptr.addr().checked_sub(resource.as_ptr().addr());
        let end = offset.and_then(|n| n.checked_add(bytes));
        if !ptr.is_aligned() || end.is_none_or(|n| n > resource.len_bytes()) {
            return Err(TensorError::InvalidLayout("invalid Metal byte range".into()).into());
        }
        resource.ctx.synchronize()?;
        Ok(bytes / size_of::<T>())
    }

    /// Borrows the contiguous buffer without copying, after waiting for GPU work.
    /// # Errors
    /// Fails for non-Metal storage, invalid layouts or a failed command.
    pub fn metal_host_view(&self) -> Result<&[T], MetalError> {
        let len = self.synchronized_len(false)?;
        if len == 0 {
            return Ok(&[]);
        }
        // SAFETY: The synchronized range is aligned, in bounds and retained by self.
        // MetalElement permits every bit pattern and the shared borrow prevents writes.
        Ok(unsafe { slice::from_raw_parts(self.storage.as_ptr(), len) })
    }

    /// Exclusively borrows the synchronized buffer without copying.
    /// # Errors
    /// As for [`Self::metal_host_view`], plus [`MetalError::ReadOnly`] for protected buffers.
    pub fn metal_host_view_mut(&mut self) -> Result<&mut [T], MetalError> {
        let len = self.synchronized_len(true)?;
        if len == 0 {
            return Ok(&mut []);
        }
        // SAFETY: Same range and bit validity as metal_host_view, with an exclusive
        // borrow of the writable allocation for the entire slice lifetime.
        Ok(unsafe { slice::from_raw_parts_mut(self.storage.as_mut_ptr(), len) })
    }

    /// Copies the synchronized contents into an independent host tensor.
    /// # Errors
    /// Propagates [`Self::metal_host_view`] failures.
    pub fn metal_to_host(&self) -> Result<Self, MetalError> {
        let data = self.metal_host_view()?.to_vec();
        Ok(Self::from_shape_vec(self.shape, data)?)
    }
}

#[cfg(test)]
#[path = "metal_tests.rs"]
mod tests;
