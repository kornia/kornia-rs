//! Shared Metal buffers require macOS 15.0 (iOS 18.0) for MSL 3.2 and math modes.
//! No `Apple*` GPU family is required. The D20 host-access gate uses
//! `MemoryDomain::Device { id: 0 }` so ordinary slice access panics.
//! A failed command permanently prevents host reads of every tensor on its context.
//! Recover with a new [`MetalContext::system_default`] and [`Tensor::to_metal`] upload.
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
use objc2::rc::autoreleasepool;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus as Status, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{alloc::Layout, any::Any, ptr, ptr::NonNull, slice};
use MetalError::{AllocationFailed, CommandFailed, InvalidDispatch};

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
    /// A buffer belongs to a different queue and synchronization domain.
    #[error("Metal buffer and kernel contexts differ")]
    ContextMismatch,
    /// Source or pipeline compilation failed.
    #[error("Metal compilation failed: {0}")]
    Compile(String),
    /// The library has no function with this name.
    #[error("missing Metal function: {0}")]
    MissingFunction(String),
    /// An argument or grid cannot be encoded.
    #[error("invalid Metal dispatch: {0}")]
    InvalidDispatch(String),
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

const MAX_PENDING: usize = 64;
const MAX_BUFFER_ARGS: usize = 31;
const MAX_INLINE_BYTES: usize = 4096;
const MAX_THREADGROUP_WIDTH: usize = 64;
const MIN_PAGE_SIZE: usize = 4096;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
#[derive(Default)]
struct State {
    pending: VecDeque<CommandBuffer>,
    waiters: usize,
    last_error: Option<String>,
}
// SAFETY: Metal allows one thread at a time to use a command buffer. Only committed
// buffers move here after encoding, and a single waiter takes exclusive ownership.
unsafe impl Send for State {}
struct Inner {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: Mutex<HashMap<String, HashMap<String, Pipeline>>>,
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
            pipelines: Mutex::default(),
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
    pub(crate) fn new_command_buffer(&self) -> Result<CommandBuffer, MetalError> {
        let cmd = self.0.queue.commandBuffer();
        cmd.ok_or_else(|| CommandFailed("could not create command buffer".into()))
    }
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn pruned_state(&self) -> MutexGuard<'_, State> {
        let mut state = self.state();
        let s = &mut *state;
        s.pending
            .retain(|c| !finished(c.status(), &mut s.last_error, || message(c)));
        state
    }
    /// Transfer a committed command after ending all encoding and releasing other handles.
    pub(crate) fn record_command_buffer(&self, cmd: CommandBuffer) -> Result<(), MetalError> {
        let gate = &self.0.wait_lock;
        let mut state = self.pruned_state();
        if state.waiters == 0 && state.pending.len() < MAX_PENDING && !gate.is_poisoned() {
            state.pending.push_back(cmd);
            return Ok(());
        }
        drop(state);
        let Ok(_wait) = gate.lock() else {
            // The command was committed. Never leave an external mapping in use.
            self.wait(cmd);
            return Err(CommandFailed("wait interrupted".into()));
        };
        // Reserve the next slot while waiting without the state lock.
        struct Waiter<'a>(&'a MetalContext);
        impl Drop for Waiter<'_> {
            fn drop(&mut self) {
                self.0.state().waiters -= 1;
            }
        }
        self.state().waiters += 1;
        let _waiter = Waiter(self);
        let mut state = self.pruned_state();
        while state.pending.len() >= MAX_PENDING
            && let Some(oldest) = state.pending.pop_front()
        {
            drop(state);
            self.wait(oldest);
            state = self.pruned_state();
        }
        state.pending.push_back(cmd);
        Ok(())
    }

    fn wait(&self, cmd: CommandBuffer) {
        autoreleasepool(|_| {
            cmd.waitUntilCompleted();
            finished(cmd.status(), &mut self.state().last_error, || message(&cmd));
        });
    }

    /// Waits for all previously recorded commands, including those another caller is draining.
    /// # Errors
    /// Failure permanently blocks reads of all tensors on this context and its clones.
    /// Create a new [`Self::system_default`] and re-upload with [`Tensor::to_metal`].
    pub fn synchronize(&self) -> Result<(), MetalError> {
        // Even on poison, drain outstanding work before releasing external memory.
        let wait = self.0.wait_lock.lock();
        let mut remaining = self.state().pending.len();
        while remaining > 0 {
            remaining -= 1;
            let Some(cmd) = self.state().pending.pop_front() else {
                break;
            };
            self.wait(cmd);
        }
        if wait.is_err() {
            return Err(CommandFailed("wait interrupted".into()));
        }
        match self.state().last_error.clone() {
            Some(msg) => Err(CommandFailed(msg)),
            None => Ok(()),
        }
    }
}

fn message(cmd: &CommandBuffer) -> String {
    cmd.error()
        .map_or_else(|| "unknown error".into(), |e| e.to_string())
}

fn finished(status: Status, error: &mut Option<String>, message: impl FnOnce() -> String) -> bool {
    if status == Status::Error {
        error.get_or_insert_with(message);
        return true;
    }
    status == Status::Completed
}

/// One positional kernel binding, borrowed through command submission.
pub struct MetalArg<'a>(Binding<'a>);
enum Binding<'a> {
    Buffer(&'a MetalResource, usize),
    Bytes(&'a [u8]),
}

impl<'a> MetalArg<'a> {
    /// Binds the tensor for reading.
    /// # Errors
    /// As for [`Self::read_at_byte_offset`] with offset zero.
    pub fn read<T: MetalElement, const N: usize>(
        tensor: &'a Tensor<T, N>,
    ) -> Result<Self, MetalError> {
        Self::read_at_byte_offset(tensor, 0)
    }

    /// Binds a read starting `extra` bytes from the tensor's data pointer.
    /// # Errors
    /// Fails for non-Metal storage or an offset outside the allocation.
    pub fn read_at_byte_offset<T: MetalElement, const N: usize>(
        tensor: &'a Tensor<T, N>,
        extra: usize,
    ) -> Result<Self, MetalError> {
        let r = tensor.metal_resource().ok_or(MetalError::NotMetalBacked)?;
        let data = tensor.storage.as_ptr();
        let base = data.addr().checked_sub(r.as_ptr().addr());
        let offset = base
            .and_then(|n| n.checked_add(extra))
            .filter(|&n| n <= r.len_bytes())
            .ok_or_else(|| InvalidDispatch("buffer offset out of bounds".into()))?;
        Ok(Self(Binding::Buffer(r, offset)))
    }

    /// Binds the tensor for writing.
    /// # Errors
    /// As for [`Self::write_at_byte_offset`] with offset zero.
    pub fn write<T: MetalElement, const N: usize>(
        tensor: &'a mut Tensor<T, N>,
    ) -> Result<Self, MetalError> {
        Self::write_at_byte_offset(tensor, 0)
    }

    /// Binds a write starting `extra` bytes from the tensor's data pointer.
    /// # Errors
    /// As for [`Self::read_at_byte_offset`], plus [`MetalError::ReadOnly`].
    pub fn write_at_byte_offset<T: MetalElement, const N: usize>(
        tensor: &'a mut Tensor<T, N>,
        extra: usize,
    ) -> Result<Self, MetalError> {
        let arg = Self::read_at_byte_offset(tensor, extra)?;
        if tensor.storage.owner.is_readonly() {
            return Err(MetalError::ReadOnly);
        }
        Ok(arg)
    }

    /// Binds inline data copied during encoding.
    /// # Errors
    /// Rejects empty data and values exceeding 4096 bytes.
    pub fn bytes(data: &'a [u8]) -> Result<Self, MetalError> {
        if !(1..=MAX_INLINE_BYTES).contains(&data.len()) {
            return Err(InvalidDispatch("expected 1..=4096 inline bytes".into()));
        }
        Ok(Self(Binding::Bytes(data)))
    }
}

/// A compute pipeline cached by source and function on its context.
///
/// ```no_run
/// use kornia_tensor::{MetalArg, MetalContext, MetalKernel, zeros_metal};
/// let ctx = MetalContext::system_default()?;
/// let source = "kernel void one(device uint* x [[buffer(0)]]) { *x = 1; }";
/// let kernel = MetalKernel::compile(&ctx, source, "one")?;
/// let mut x = zeros_metal::<u32, 1>([1], &ctx)?;
/// // SAFETY: One thread writes the single exclusively borrowed u32.
/// unsafe { kernel.dispatch_1d(&[MetalArg::write(&mut x)?], 1)? };
/// assert_eq!(x.metal_host_view()?, &[1]);
/// # Ok::<(), kornia_tensor::MetalError>(())
/// ```
pub struct MetalKernel {
    ctx: MetalContext,
    pipeline: Pipeline,
}

impl MetalKernel {
    /// Compiles MSL 3.2 with safe, precise math and implicit contraction disabled.
    /// # Errors
    /// Reports compiler errors or a missing entry point.
    pub fn compile(ctx: &MetalContext, source: &str, fn_name: &str) -> Result<Self, MetalError> {
        const PRELUDE: &str =
            "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp contract(off)\n";
        let device = ctx.device();
        let pipelines = &ctx.0.pipelines;
        let cache = || pipelines.lock().unwrap_or_else(PoisonError::into_inner);
        let ctx = ctx.clone();
        let kernel = |pipeline| Self { ctx, pipeline };
        if let Some(hit) = cache().get(source).and_then(|m| m.get(fn_name)).cloned() {
            return Ok(kernel(hit));
        }
        let pipeline = autoreleasepool(|_| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            opts.setMathMode(MTLMathMode::Safe);
            opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            let src = NSString::from_str(&format!("{PRELUDE}{source}"));
            let lib = device
                .newLibraryWithSource_options_error(&src, Some(&opts))
                .map_err(|e| MetalError::Compile(e.to_string()))?;
            let f = lib
                .newFunctionWithName(&NSString::from_str(fn_name))
                .ok_or_else(|| MetalError::MissingFunction(fn_name.into()))?;
            device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| MetalError::Compile(e.to_string()))
        })?;
        let mut cache = cache();
        let functions = cache.entry(source.to_owned()).or_default();
        let entry = functions.entry(fn_name.to_owned());
        Ok(kernel(entry.or_insert(pipeline).clone()))
    }

    /// Submits a one-dimensional grid asynchronously, waiting for older work only at capacity.
    /// A zero-sized grid checks context identity without encoding.
    /// # Safety
    /// Supply valid bindings in shader order. Every written buffer must come from
    /// a `&mut Tensor` via a write binding. The kernel must stay in bounds, avoid data races
    /// and match element types, alignment and inline-byte layout at every binding.
    /// # Errors
    /// Rejects more than 31 bindings, foreign contexts, empty buffer ranges,
    /// encoding failures and interrupted waits.
    pub unsafe fn dispatch_1d(
        &self,
        args: &[MetalArg<'_>],
        threads: usize,
    ) -> Result<(), MetalError> {
        if args.len() > MAX_BUFFER_ARGS {
            return Err(InvalidDispatch("at most 31 bindings".into()));
        }
        for MetalArg(arg) in args {
            if let Binding::Buffer(r, _) = arg
                && !Arc::ptr_eq(&r.ctx.0, &self.ctx.0)
            {
                return Err(MetalError::ContextMismatch);
            }
        }
        if threads == 0 {
            return Ok(());
        }
        autoreleasepool(|_| {
            let cmd = self.ctx.new_command_buffer()?;
            let enc = cmd
                .computeCommandEncoder()
                .ok_or_else(|| CommandFailed("no encoder".into()))?;
            enc.setComputePipelineState(&self.pipeline);
            for (i, MetalArg(arg)) in args.iter().enumerate() {
                match *arg {
                    Binding::Buffer(r, offset) => {
                        let Some(buf) = r.buffer.as_deref().filter(|_| offset < r.len_bytes) else {
                            enc.endEncoding();
                            return Err(InvalidDispatch("empty buffer range".into()));
                        };
                        // SAFETY: Caller guarantees binding index, alignment, range and access.
                        unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, i) };
                    }
                    Binding::Bytes(data) => {
                        // SAFETY: Valid nonempty slice copied now, at a caller-verified index.
                        unsafe {
                            enc.setBytes_length_atIndex(NonNull::from(data).cast(), data.len(), i)
                        };
                    }
                }
            }
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            let limit = self.pipeline.maxTotalThreadsPerThreadgroup();
            let width = limit.clamp(1, MAX_THREADGROUP_WIDTH);
            enc.dispatchThreads_threadsPerThreadgroup(size(threads), size(width));
            enc.endEncoding();
            drop(enc);
            cmd.commit();
            self.ctx.record_command_buffer(cmd)
        })
    }
}

/// An untyped shared buffer. Empty allocations have no device buffer.
pub struct MetalResource {
    buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    ptr: NonNull<u8>,
    len_bytes: usize,
    ctx: MetalContext,
    keepalive: Option<Arc<dyn Any + Send + Sync>>,
}
impl Drop for MetalResource {
    fn drop(&mut self) {
        if self.buffer.is_some() && self.keepalive.is_some() {
            let _ = self.ctx.synchronize();
            drop(self.buffer.take());
            drop(self.keepalive.take());
        }
    }
}
// SAFETY: Metal buffers can be retained and released across threads. The pointer
// stays in the allocation owned or retained by the resource across moves.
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
            keepalive: None,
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

// SAFETY: Darwin's unistd.h declares getpagesize with this signature.
unsafe extern "C" {
    fn getpagesize() -> i32;
}

/// Wraps writable shared pages without copying. Empty tensors bind no buffer.
/// # Safety
/// For nonempty shapes, provide a valid, initialized, writable mapping covering the
/// whole tensor. `keepalive` must retain it until drop waits on `ctx` and releases the
/// buffer. Until then the tensor needs exclusive access: no second tensor over these
/// bytes, and no access through `keepalive` or another pointer. Wait for raw
/// Metal commands yourself before host access or drop.
/// # Errors
/// Rejects shape overflow and null or misaligned pointers (even empty tensors require
/// `align_of::<T>()`). Nonempty tensors require a page-aligned pointer, a whole-page
/// byte length and a device that can wrap the exact range.
pub unsafe fn from_metal_nocopy<T: MetalElement, const N: usize>(
    data: *mut T,
    shape: [usize; N],
    ctx: &MetalContext,
    keepalive: Arc<dyn Any + Send + Sync>,
) -> Result<Tensor<T, N>, MetalError> {
    let len_bytes = checked_len_bytes::<T, N>(&shape)?;
    let ptr = NonNull::new(data)
        .filter(|p| p.is_aligned())
        .ok_or_else(|| AllocationFailed("null or misaligned pointer".into()))?;
    let buffer = if len_bytes == 0 {
        None
    } else {
        // SAFETY: getpagesize has no preconditions.
        let page = unsafe { getpagesize() } as usize;
        let device = ctx.device();
        if page < MIN_PAGE_SIZE
            || !page.is_power_of_two()
            || !data.addr().is_multiple_of(page)
            || !len_bytes.is_multiple_of(page)
            || len_bytes > device.maxBufferLength()
        {
            return Err(AllocationFailed("invalid shared page range".into()));
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let start = ptr.cast();
        // SAFETY: Caller guarantees exclusive initialized pages retained by keepalive.
        let buf = autoreleasepool(|_| unsafe {
            device
                .newBufferWithBytesNoCopy_length_options_deallocator(start, len_bytes, shared, None)
        });
        let buf = buf
            .filter(|b| b.contents().as_ptr() == data.cast() && b.length() >= len_bytes)
            .ok_or_else(|| AllocationFailed("Metal did not preserve no-copy buffer".into()))?;
        Some(buf)
    };
    let resource = MetalResource {
        buffer,
        ptr: ptr.cast(),
        len_bytes,
        ctx: ctx.clone(),
        keepalive: Some(keepalive),
    };
    Ok(resource.into_tensor(shape))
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
