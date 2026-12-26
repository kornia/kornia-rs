use super::*;
use objc2_foundation::NSString;
use objc2_metal::{MTLCommandEncoder, MTLComputeCommandEncoder, MTLLibrary, MTLSize};
use std::{
    sync::{mpsc, Barrier},
    thread,
    time::Duration,
};

impl MetalContext {
    fn inject_failure(&self, message: &str) {
        self.state()
            .last_error
            .get_or_insert_with(|| message.into());
    }
}

fn assert_failure<T>(result: Result<T, MetalError>) {
    assert!(matches!(result, Err(MetalError::CommandFailed(msg)) if msg == "first"));
}

#[test]
fn failure_persists_across_tensors_and_access_modes() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let mut a = zeros_metal::<u8, 1>([4], &ctx)?;
    let b = zeros_metal::<f32, 1>([4], &ctx.clone())?;
    ctx.inject_failure("first");
    assert_failure(a.metal_host_view());
    ctx.inject_failure("later");
    assert_failure(b.metal_host_view());
    assert_failure(a.metal_host_view_mut());
    assert_failure(b.metal_to_host());
    Ok(())
}

#[test]
fn concurrent_waiters_observe_the_same_failure() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let cmd = ctx.new_command_buffer()?;
    cmd.commit();
    ctx.record_command_buffer(cmd)?;
    // Model an earlier waiter that has drained its batch but hasn't published
    // its failure yet. Neither caller may bypass that waiter.
    let earlier = ctx.0.wait_lock.lock().unwrap();
    let start = Barrier::new(3);
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                start.wait();
                tx.send(ctx.synchronize()).unwrap();
            });
        }
        start.wait();
        let early = rx.recv_timeout(Duration::from_millis(50));
        ctx.inject_failure("first");
        drop(earlier);
        assert!(matches!(early, Err(mpsc::RecvTimeoutError::Timeout)));
        for _ in 0..2 {
            assert_failure(rx.recv_timeout(Duration::from_secs(10)).unwrap());
        }
        assert!(ctx.state().pending.is_empty());
    });
    Ok(())
}

#[test]
fn upload_size_checks_public_shape_and_strides() {
    let mut host = Tensor::<u32, 2>::zeros([2, 3]);
    assert_eq!(host.contiguous_bytes().unwrap(), 6 * size_of::<u32>());
    for (shape, strides) in [([2, 3], [1, 2]), ([3, 3], [3, 1])] {
        host.shape = shape;
        host.strides = strides;
        assert!(matches!(
            host.contiguous_bytes(),
            Err(TensorError::InvalidLayout(_))
        ));
    }
    for shape in [[usize::MAX, 2], [usize::MAX, 1]] {
        host.shape = shape;
        host.strides = get_strides_from_shape(shape);
        assert!(matches!(
            host.contiguous_bytes(),
            Err(TensorError::ShapeOverflow(_))
        ));
    }
    host.shape = [0, usize::MAX];
    host.strides = get_strides_from_shape(host.shape);
    assert_eq!(host.contiguous_bytes().unwrap(), 0);
}

#[test]
fn views_respect_offset_alignment_and_remaining_capacity() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let mut tensor = Tensor::from_shape_vec([3], vec![1u32, 2, 3])?.to_metal(&ctx)?;
    let base = tensor.storage.ptr;
    let resource = tensor.metal_resource().unwrap();
    assert_eq!(resource.as_ptr(), base.as_ptr().cast());
    tensor.storage.ptr = NonNull::new(base.as_ptr().wrapping_add(1)).unwrap();
    assert!(matches!(
        tensor.metal_host_view(),
        Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
    ));
    tensor.shape = [2];
    assert_eq!(tensor.metal_host_view()?, &[2, 3]);
    tensor.metal_host_view_mut()?[0] = 7;
    for ptr in [
        base.as_ptr().wrapping_byte_add(1),
        base.as_ptr().wrapping_sub(1),
        base.as_ptr().wrapping_add(4),
    ] {
        tensor.storage.ptr = NonNull::new(ptr).unwrap();
        assert!(matches!(
            tensor.metal_host_view_mut(),
            Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
        ));
    }
    tensor.storage.ptr = base;
    assert_eq!(tensor.metal_host_view()?, &[1, 7]);
    Ok(())
}

#[test]
fn empty_allocation_has_no_buffer() -> Result<(), MetalError> {
    let empty = zeros_metal::<u64, 1>([0], &MetalContext::system_default()?)?;
    assert!(empty.metal_resource().unwrap().buffer.is_none());
    assert!(empty.storage.as_ptr().is_aligned());
    Ok(())
}

#[test]
fn retaining_dispatch_survives_drop_and_host_view_waits() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let source = NSString::from_str(
        r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void fill(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            out[i] = i ^ 0x5a5a5a5au;
        }
    "#,
    );
    let library = ctx
        .device()
        .newLibraryWithSource_options_error(&source, None)
        .unwrap();
    let function = library
        .newFunctionWithName(&NSString::from_str("fill"))
        .unwrap();
    let pipeline = ctx
        .device()
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    const GROUPS: usize = 4096;
    const WIDTH: usize = 64;
    let grid = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let dispatch = |out: &mut Tensor<u32, 1>| -> Result<(), MetalError> {
        let cmd = ctx.new_command_buffer()?;
        assert!(cmd.retainedReferences());
        {
            let encoder = cmd.computeCommandEncoder().unwrap();
            encoder.setComputePipelineState(&pipeline);
            let buffer = out.metal_resource().unwrap().buffer.as_deref().unwrap();
            assert_eq!(out.shape, [GROUPS * WIDTH]);
            // SAFETY: Binding 0 is the exclusive contiguous u32 output, one word per
            // thread. The command retains it and is tracked before the borrow ends.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, 0) };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(GROUPS), grid(WIDTH));
            encoder.endEncoding();
        }
        cmd.commit();
        ctx.record_command_buffer(cmd)?;
        Ok(())
    };
    let mut temporary = zeros_metal([GROUPS * WIDTH], &ctx)?;
    dispatch(&mut temporary)?;
    drop(temporary);
    ctx.synchronize()?;

    let mut output = zeros_metal([GROUPS * WIDTH], &ctx)?;
    dispatch(&mut output)?;
    assert_eq!(ctx.state().pending.len(), 1);
    for (i, &word) in output.metal_host_view()?.iter().enumerate() {
        assert_eq!(word, i as u32 ^ 0x5a5a5a5a);
    }
    assert!(ctx.state().pending.is_empty());
    Ok(())
}

const INCREMENT: &str = r"
kernel void increment(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] += 1;
}";

#[test]
fn pipeline_reused_across_context_clones() -> Result<(), MetalError> {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MetalKernel>();
    let ctx = MetalContext::system_default()?;
    let a = MetalKernel::compile(&ctx, INCREMENT, "increment")?;
    let b = MetalKernel::compile(&ctx.clone(), INCREMENT, "increment")?;
    assert_eq!(Retained::as_ptr(&a.pipeline), Retained::as_ptr(&b.pipeline));
    let cache = ctx.0.pipelines.lock().unwrap();
    assert_eq!(cache.len(), 1);
    assert_eq!(cache[INCREMENT].len(), 1);
    assert_eq!(
        Retained::as_ptr(&cache[INCREMENT]["increment"]),
        Retained::as_ptr(&a.pipeline)
    );
    Ok(())
}

#[test]
fn repeated_dispatches_bound_pending_without_host_waits() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(&ctx, INCREMENT, "increment")?;
    let mut out = zeros_metal::<u32, 1>([64], &ctx)?;
    const RUNS: usize = MAX_PENDING + 10;
    for _ in 0..RUNS {
        // SAFETY: One exclusive word per thread, ordered by the same queue.
        unsafe { kernel.dispatch_1d(&[MetalArg::write(&mut out)?], 64)? };
        let state = ctx.state();
        assert!(state.pending.len() <= MAX_PENDING);
        assert_eq!(state.waiters, 0);
    }
    assert_eq!(out.metal_host_view()?, &[RUNS as u32; 64]);
    assert!(ctx.state().pending.is_empty());
    Ok(())
}

#[test]
fn recording_prunes_already_completed_work() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    autoreleasepool(|_| {
        for _ in 0..2 {
            let cmd = ctx.new_command_buffer()?;
            cmd.commit();
            cmd.waitUntilCompleted();
            assert_eq!(cmd.status(), Status::Completed);
            ctx.record_command_buffer(cmd)?;
            assert_eq!(ctx.state().pending.len(), 1);
        }
        ctx.synchronize()
    })
}

#[test]
fn pruning_preserves_first_command_error() {
    let mut error = None;
    assert!(!finished(Status::Scheduled, &mut error, || unreachable!()));
    assert!(finished(Status::Error, &mut error, || "first".into()));
    assert!(finished(Status::Completed, &mut error, || unreachable!()));
    assert!(finished(Status::Error, &mut error, || "later".into()));
    assert_eq!(error.as_deref(), Some("first"));
}

#[test]
fn contraction_requires_explicit_fma() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(
        &ctx,
        r"
        kernel void witness(device const float* x [[buffer(0)]], device uint* out [[buffer(1)]]) {
            out[0] = as_type<uint>(x[0]*x[1]+x[2]);
            out[1] = as_type<uint>(fma(x[0],x[1],x[2]));
        }",
        "witness",
    )?;
    let e = 1.0f32 / 8192.;
    let src = Tensor::from_shape_vec([3], vec![1. + e, 1. - e, -1.])?.to_metal(&ctx)?;
    let mut dst = zeros_metal::<u32, 1>([2], &ctx)?;
    let args = [MetalArg::read(&src)?, MetalArg::write(&mut dst)?];
    // SAFETY: One thread reads three floats and writes two exclusive words.
    unsafe { kernel.dispatch_1d(&args, 1)? };
    assert_eq!(dst.metal_host_view()?, &[0, 0xb2800000]);
    Ok(())
}

#[test]
fn binding_offsets_include_storage_offset_and_check_overflow() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let mut t = zeros_metal::<u8, 1>([8], &ctx)?;
    let base = t.storage.ptr;
    t.storage.ptr = NonNull::new(base.as_ptr().wrapping_add(2)).unwrap();
    assert!(matches!(
        MetalArg::read_at_byte_offset(&t, 3)?.0,
        Binding::Buffer(_, 5)
    ));
    for extra in [7, usize::MAX] {
        assert!(matches!(
            MetalArg::write_at_byte_offset(&mut t, extra),
            Err(MetalError::InvalidDispatch(_))
        ));
    }
    t.storage.ptr = base;
    Ok(())
}

// SAFETY: These signatures match Darwin's sys/mman.h.
unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        off: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
    verified: mpsc::Sender<bool>,
}
// SAFETY: This mapping is process-wide and can be unmapped on any thread.
unsafe impl Send for Mapping {}
// SAFETY: Only the final owner reads the mapping, after synchronization.
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: Both pages remain mapped and initialized until munmap, and
        // dropping the resource must have waited for the only writer.
        let bytes = unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) };
        let words = (0xcafe0000u32..0xcafe0040).flat_map(u32::to_ne_bytes);
        let written = words.eq(bytes[..256].iter().copied());
        let guarded = bytes[256..].iter().all(|&b| b == 0x5a);
        // SAFETY: This is the original mapping and the last owner.
        let released = unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
        let _ = self.verified.send(written && guarded && released == 0);
    }
}

#[test]
fn empty_no_copy_drop_leaves_pending_work_alone() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    // SAFETY: The empty shape needs only a non-null, element-aligned pointer.
    let empty = unsafe { from_metal_nocopy(ptr::dangling_mut::<u32>(), [0], &ctx, Arc::new(()))? };
    let cmd = ctx.new_command_buffer()?;
    cmd.commit();
    ctx.record_command_buffer(cmd)?;
    drop(empty);
    assert_eq!(ctx.state().pending.len(), 1);
    ctx.synchronize()
}

#[test]
fn no_copy_drop_waits_before_unmapping() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(
        &ctx,
        r"
        kernel void store(device uint* dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            dst[i] = 0xCAFE0000u + i;
        }",
        "store",
    )?;
    // SAFETY: getpagesize has no preconditions.
    let len = 2 * usize::try_from(unsafe { getpagesize() })?;
    const PROT_READ_WRITE: i32 = 3;
    const MAP_PRIVATE_ANON: i32 = 0x1002;
    // SAFETY: Anonymous private, writable mapping, no file or fixed address.
    let raw = unsafe {
        mmap(
            ptr::null_mut(),
            len,
            PROT_READ_WRITE,
            MAP_PRIVATE_ANON,
            -1,
            0,
        )
    };
    if raw.addr() == usize::MAX {
        return Err(std::io::Error::last_os_error().into());
    }
    let (verified, rx) = mpsc::channel();
    let owner = Arc::new(Mapping {
        ptr: NonNull::new(raw.cast()).ok_or("null mapping")?,
        len,
        verified,
    });
    // SAFETY: Both writable pages are exclusively owned and not yet submitted.
    unsafe { raw.cast::<u8>().write_bytes(0x5a, len) };
    let data = raw.cast::<u32>();
    // SAFETY: The two initialized pages remain exclusively with the mapping owner.
    let mut t = unsafe { from_metal_nocopy(data, [len / size_of::<u32>()], &ctx, owner)? };
    assert!(ptr::eq(t.storage.as_ptr(), data));
    // SAFETY: Each thread writes one exclusive aligned word in the first page.
    unsafe { kernel.dispatch_1d(&[MetalArg::write(&mut t)?], 64)? };
    drop(t);
    assert!(rx.try_recv()?);
    assert!(ctx.state().pending.is_empty());
    ctx.synchronize()?;
    Ok(())
}

#[test]
fn poisoned_wait_lock_fails_closed_and_drains_committed_work() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let first = ctx.new_command_buffer()?;
    first.commit();
    ctx.record_command_buffer(first)?;
    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            let _guard = ctx.0.wait_lock.lock().unwrap();
            panic!("interrupted wait");
        });
        assert!(waiter.join().is_err());
    });
    let next = ctx.new_command_buffer()?;
    next.commit();
    assert!(matches!(
        ctx.record_command_buffer(next),
        Err(MetalError::CommandFailed(_))
    ));
    assert!(matches!(
        ctx.synchronize(),
        Err(MetalError::CommandFailed(_))
    ));
    assert!(ctx.state().pending.is_empty());
    Ok(())
}
