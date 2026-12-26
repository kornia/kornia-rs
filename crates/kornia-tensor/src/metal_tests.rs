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
    ctx.record_command_buffer(cmd);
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
        ctx.record_command_buffer(cmd);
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
