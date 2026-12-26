#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_tensor::{
    metal_alloc, zeros_metal, Backend, MemoryDomain, MetalAllocator, MetalContext, MetalError,
    MetalResource, Tensor, TensorAllocator, TensorError,
};
use std::{
    alloc::Layout,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

fn assert_device<T, const N: usize>(t: &Tensor<T, N>) {
    assert_eq!(t.storage.backend(), Backend::Metal);
    assert_eq!(t.storage.domain(), MemoryDomain::Device { id: 0 });
}

#[test]
fn default_device_and_idle_queue() -> Result<(), MetalError> {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MetalContext>();
    assert_send_sync::<MetalResource>();
    let ctx = MetalContext::system_default()?;
    assert!(!ctx.device_name().is_empty());
    ctx.synchronize()
}

#[test]
fn ordinary_access_panics_but_synchronized_views_share_memory() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let mut t = zeros_metal::<f32, 2>([2, 3], &ctx)?;
    assert_device(&t);
    assert!(t.metal_context().is_some());
    assert!(catch_unwind(AssertUnwindSafe(|| t.as_slice())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        t.as_slice_mut();
    }))
    .is_err());
    let base = t.storage.as_ptr();
    assert_eq!(t.metal_host_view()?, &[0.0; 6]);
    assert!(ptr::eq(t.metal_host_view()?.as_ptr(), base));
    let view = t.metal_host_view_mut()?;
    assert!(ptr::eq(view.as_ptr(), base));
    view[3] = -4.25;
    let host = t.metal_to_host()?;
    assert_eq!(host.storage.backend(), Backend::Host);
    assert_eq!(host.shape, [2, 3]);
    assert_eq!(host.strides, [3, 1]);
    t.metal_host_view_mut()?[3] = 1.0;
    assert_eq!(host.as_slice()[3], -4.25);
    Ok(())
}

#[test]
fn host_storage_has_no_metal_context_or_view() {
    let mut host = Tensor::<u8, 1>::zeros([1]);
    assert!(host.metal_context().is_none());
    assert!(matches!(
        host.metal_host_view(),
        Err(MetalError::NotMetalBacked)
    ));
    assert!(matches!(
        host.metal_host_view_mut(),
        Err(MetalError::NotMetalBacked)
    ));
}

#[test]
fn empty_buffers_round_trip() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let host = Tensor::<f32, 2>::zeros([0, 3]);
    for mut t in [zeros_metal([0, 3], &ctx)?, host.to_metal(&ctx)?] {
        assert_device(&t);
        assert!(t.metal_host_view()?.is_empty());
        assert!(t.metal_host_view_mut()?.is_empty());
        let copy = t.metal_to_host()?;
        assert_eq!(copy.shape, [0, 3]);
        assert!(copy.as_slice().is_empty());
    }
    Ok(())
}

#[test]
fn uploads_preserve_bytes_and_float_bits() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let bytes = Tensor::from_shape_vec([2, 2], vec![0u8, 255, 1, 128])?;
    let uploaded = bytes.to_metal(&ctx)?;
    assert_device(&uploaded);
    assert_eq!(uploaded.metal_to_host()?.as_slice(), bytes.as_slice());

    let bits = [0x80000000, 0x7fc0000a, 0x3f800000, 0xc0200000];
    let floats = Tensor::from_shape_vec([4], bits.map(f32::from_bits).to_vec())?;
    let copy = floats.to_metal(&ctx)?.metal_to_host()?;
    assert!(copy.as_slice().iter().map(|v| v.to_bits()).eq(bits));
    Ok(())
}

#[test]
fn layout_checks_precede_access() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let mut host = Tensor::from_shape_strides_vec([2, 2], [1, 2], vec![1u32; 4])?;
    assert!(matches!(
        host.to_metal(&ctx),
        Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
    ));
    host.shape = [3, 2];
    host.strides = [2, 1];
    assert!(matches!(
        host.to_metal(&ctx),
        Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
    ));
    let mut t = zeros_metal::<u8, 2>([2, 2], &ctx)?;
    t.strides = [1, 2];
    assert!(matches!(
        t.metal_host_view(),
        Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
    ));
    assert!(matches!(
        t.metal_host_view_mut(),
        Err(MetalError::Tensor(TensorError::InvalidLayout(_)))
    ));
    assert!(matches!(
        zeros_metal::<u64, 1>([usize::MAX], &ctx),
        Err(MetalError::Tensor(TensorError::ShapeOverflow(_)))
    ));
    Ok(())
}

#[test]
fn allocator_owns_zeroed_aligned_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = MetalContext::system_default()?;
    let handle = metal_alloc(&ctx);
    let allocator = MetalAllocator(ctx);
    for alloc in [&allocator as &dyn TensorAllocator, handle.as_ref()] {
        for n in [0, 8] {
            let layout = Layout::array::<u64>(n)?;
            let resource = alloc.allocate(layout)?;
            assert!(resource.as_any().is::<MetalResource>());
            assert_eq!(resource.backend(), Backend::Metal);
            assert_eq!(resource.domain(), MemoryDomain::Device { id: 0 });
            assert_eq!(resource.len_bytes(), layout.size());
            assert!(resource.as_ptr().cast::<u64>().is_aligned());
            // SAFETY: This fresh shared resource owns the full initialized range
            // and has never been submitted for GPU work.
            let data = unsafe { std::slice::from_raw_parts(resource.as_ptr(), layout.size()) };
            assert!(data.iter().all(|&byte| byte == 0));
        }
    }
    Ok(())
}

#[cfg(feature = "dlpack")]
#[test]
fn export_rejects_metal() -> Result<(), MetalError> {
    let t = zeros_metal::<f32, 1>([1], &MetalContext::system_default()?)?;
    let result = catch_unwind(AssertUnwindSafe(|| {
        kornia_tensor::dlpack::tensor_to_dlpack(t)
    }));
    assert!(result.is_err());
    Ok(())
}
