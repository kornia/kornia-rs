#![cfg(all(feature = "metal", target_vendor = "apple"))]

use kornia_tensor::{
    from_metal_nocopy, zeros_metal, MetalArg, MetalContext, MetalError, MetalKernel, Tensor,
};
use std::sync::Arc;

const GRAY: &str = r"
uchar gray(uint r, uint g, uint b) { return uchar((4899*r + 9617*g + 1868*b + 8192) >> 14); }
kernel void gray_from_rgb_u8(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint q [[thread_position_in_grid]]) {
    uint p = 4*q;
    if (p + 4 <= n) {
        device const uint* s = reinterpret_cast<device const uint*>(src) + 3*q;
        uchar4 a = as_type<uchar4>(s[0]), b = as_type<uchar4>(s[1]), c = as_type<uchar4>(s[2]);
        uchar4 out(gray(a.x,a.y,a.z), gray(a.w,b.x,b.y), gray(b.z,b.w,c.x), gray(c.y,c.z,c.w));
        reinterpret_cast<device uint*>(dst)[q] = as_type<uint>(out);
    } else {
        for (uint i = p; i < n; ++i) dst[i] = gray(src[3*i],src[3*i+1],src[3*i+2]);
    }
}";

#[test]
fn gray_from_rgb_u8_matches_every_byte_and_guard() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(&ctx, GRAY, "gray_from_rgb_u8")?;
    const G: usize = 64;
    for n in [1usize, 3, 4, 5, 17, 127 * 65, 1920 * 1080] {
        let len = 3 * n;
        let rgb: Vec<_> = (0..len).map(|i| (i * 73 + i / 17) as u8).collect();
        let mut expected = vec![0x5a; n + 2 * G];
        for (x, pixel) in expected[G..].iter_mut().zip(rgb.as_chunks::<3>().0) {
            let [r, g, b] = pixel.map(u32::from);
            *x = ((4899 * r + 9617 * g + 1868 * b + 8192) >> 14) as u8;
        }
        let mut poison = expected.clone();
        poison[G..G + n].iter_mut().for_each(|x| *x ^= 0xff);
        let src = Tensor::from_shape_vec([len], rgb)?.to_metal(&ctx)?;
        let mut dst = Tensor::from_shape_vec([poison.len()], poison)?.to_metal(&ctx)?;
        assert!(src.storage.as_ptr().cast::<u32>().is_aligned());
        assert!(dst.storage.as_ptr().cast::<u32>().is_aligned());
        let count = u32::try_from(n).unwrap().to_ne_bytes();
        let args = [
            MetalArg::read(&src)?,
            MetalArg::write_at_byte_offset(&mut dst, G)?,
            MetalArg::bytes(&count)?,
        ];
        // SAFETY: Each thread reads up to four RGB triples and writes their bytes
        // into the exclusive aligned interior. The inline count bounds the tail.
        unsafe { kernel.dispatch_1d(&args, n.div_ceil(4))? };
        assert_eq!(
            dst.metal_host_view()?,
            expected,
            "{n} pixels including guards"
        );
    }
    Ok(())
}

type Case = [f32; 17];
type Output = [u32; 11];
const FP: &str = r"
struct Case { float a,b,c,r,g,bl,m0,m1,m2,gx,gy,p00,p10,p01,p11,fx,fy; };
kernel void fp_probe(device const Case* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    Case s = src[i];
    float a = s.a, b = s.b, c = s.c, x = s.fx, y = s.fy;
    float values[] = {a*b, a+b, a-b, a*b+c, fma(a,b,c), a/b, sqrt(a),
        (0.299f*s.r + 0.587f*s.g) + 0.114f*s.bl,
        fma(s.r,0.299f,fma(s.g,0.587f,s.bl*0.114f)),
        s.m0*s.gx + (s.m1*s.gy + s.m2),
        ((1-y)*(1-x)*s.p00 + (1-y)*x*s.p10) + y*(1-x)*s.p01 + y*x*s.p11};
    for (uint j = 0; j < 11; ++j) dst[11*i+j] = as_type<uint>(values[j]);
}";

// TwoSum retains the residual when -t*t + t rounds back to t even in f64.
fn tiny(p: f64, c: f64) -> bool {
    let s = p + c;
    let v = s - p;
    let e = (p - (s - v)) + (c - v);
    let t = f32::MIN_POSITIVE as f64;
    s != 0.0 && (s.abs() < t || (s.abs() == t && e * s.signum() < 0.0))
}

fn reference(case: Case, ftz: bool, pre: bool) -> Output {
    let flush = |x: f32| match ftz && x.is_subnormal() {
        true => 0f32.copysign(x),
        false => x,
    };
    let [a, b, c, r, g, bl, m0, m1, m2, gx, gy, p, q, s, t, x, y] = case.map(flush);
    let round = |z: f32, p, c| match pre && tiny(p, c) {
        true => 0f32.copysign(z),
        false => flush(z),
    };
    let mul = |a: f32, b: f32| round(a * b, a as f64 * b as f64, 0.);
    let fma = |a: f32, b: f32, c: f32| round(a.mul_add(b, c), a as f64 * b as f64, c as f64);
    let add = |a, b| flush(a + b);
    let (u, v) = (flush(1. - x), flush(1. - y));
    let top = add(mul(mul(v, u), p), mul(mul(v, x), q));
    let blue = mul(bl, 0.114);
    [
        mul(a, b),
        add(a, b),
        flush(a - b),
        add(mul(a, b), c),
        fma(a, b, c),
        round(a / b, a as f64 / b as f64, 0.),
        flush(a.sqrt()),
        add(add(mul(r, 0.299), mul(g, 0.587)), blue),
        fma(r, 0.299, fma(g, 0.587, blue)),
        add(mul(m0, gx), add(mul(m1, gy), m2)),
        add(add(top, mul(mul(y, u), s)), mul(mul(y, x), t)),
    ]
    .map(f32::to_bits)
}

fn cases() -> (Vec<Case>, usize) {
    let mut seed = 0xdead_beef_u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    let mut rows = Vec::new();
    let bits = f32::from_bits;
    for k in 1..=64 {
        let e = k as f32 / 8192.;
        rows.push([1. + e, 1. - e, -1.]);
        let (a, b) = (bits(0x3f800000 + k * 4099), bits(0x3f800000 + k * 8191));
        rows.push([a, b, -(a * b)]);
    }
    let half = f32::EPSILON / 2.;
    for a in [1., 1. + f32::EPSILON, -1. - f32::EPSILON] {
        rows.push([a, half.copysign(a), 0.]);
    }
    for _ in 0..10000 {
        rows.push(std::array::from_fn(|_| rand() * 2000. - 1000.));
    }
    let strict = rows.len();
    let t = f32::MIN_POSITIVE;
    rows.extend([[-t, t, t], [t, 1. - half, 0.]]);
    rows.extend([[bits(0xffffff), 2., 0.], [t, 1.5, -t]]);
    let (lo, hi) = (bits(1), bits(0x7fffff));
    for a in [lo, bits(2), hi, t, -lo, -hi, -t] {
        for b in [0.5, 1., 1.5, 2., -1., 0.25, 3.] {
            rows.push([a, b, bits(1)]);
        }
    }
    let inf = f32::INFINITY;
    let (nan1, nan2) = (bits(0x7fc00001), bits(0xffc01234));
    for a in [0., -0., 1., -1., f32::MAX, inf, -inf, f32::NAN, nan1, nan2] {
        for b in [0., -0., 1., -1., 3., inf, -inf] {
            rows.push([a, b, -0.]);
        }
    }
    let mut cases = Vec::with_capacity(rows.len());
    for (i, [a, b, c]) in rows.into_iter().enumerate() {
        let [r, g, l, p, q, s, t] = std::array::from_fn(|_| rand() * 255.);
        let (u, v, w) = (0.8660254, -0.5, 123.456);
        let (j, k) = ((i % 1920) as f32, (i / 1920) as f32);
        let (x, y) = (rand(), rand());
        cases.push([a, b, c, r, g, l, u, v, w, j, k, p, q, s, t, x, y]);
    }
    (cases, strict)
}

#[test]
fn fp_probe_matches_reference() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(&ctx, FP, "fp_probe")?;
    let (rows, strict) = cases();
    let n = rows.len();
    let src = Tensor::from_shape_vec([n, 17], rows.as_flattened().to_vec())?.to_metal(&ctx)?;
    let mut dst = Tensor::from_shape_vec([n, 11], vec![u32::MAX; n * 11])?.to_metal(&ctx)?;
    let count = u32::try_from(n).unwrap().to_ne_bytes();
    let args = [
        MetalArg::read(&src)?,
        MetalArg::write(&mut dst)?,
        MetalArg::bytes(&count)?,
    ];
    // SAFETY: One packed row of 17 floats and 11 exclusive output words per
    // thread. The inline uint is the number of rows.
    unsafe { kernel.dispatch_1d(&args, n)? };
    let (out, tail) = dst.metal_host_view()?.as_chunks::<11>();
    assert!(tail.is_empty());
    assert_eq!(out.len(), n);
    let witness = &out[0][3..5];
    assert_eq!(witness, [0, 0xb2800000]);
    let (mut counts, mut raw) = ([0; 6], 0);
    for (i, (&row, &got)) in rows.iter().zip(out).enumerate() {
        let cpu = reference(row, false, false);
        let post = reference(row, true, false);
        let pre = reference(row, true, true);
        for j in (0..11).filter(|&j| cpu[j] != got[j]) {
            let g = got[j];
            let (a, b) = (f32::from_bits(cpu[j]), f32::from_bits(g));
            let nan_both = a.is_nan() && b.is_nan();
            raw += usize::from(i < strict && !nan_both);
            counts[match () {
                _ if nan_both => 0,
                _ if g == post[j] => 1,
                _ if g == pre[j] => 2,
                _ if a.classify() != b.classify() => 3,
                _ if a == 0. && b == 0. => 4,
                _ => 5,
            }] += 1;
        }
    }
    assert_eq!(raw, 0, "{counts:?}");
    assert_eq!(counts[3..], [0; 3], "{counts:?}");
    Ok(())
}

const STORE: &str = "kernel void store(device uint* dst [[buffer(0)]]) { *dst = 1; }";

#[test]
fn read_offset_shifts_gpu_input_by_bytes() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(
        &ctx,
        r"
        kernel void copy_words(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
            dst[i] = src[i];
        }",
        "copy_words",
    )?;
    let src = Tensor::from_shape_vec([8], vec![1u32, 2, 3, 4, 11, 22, 33, 44])?.to_metal(&ctx)?;
    let mut dst = zeros_metal::<u32, 1>([4], &ctx)?;
    let args = [
        MetalArg::read_at_byte_offset(&src, 4 * size_of::<u32>())?,
        MetalArg::write(&mut dst)?,
    ];
    // SAFETY: Four aligned words remain after the offset, with one exclusive output per thread.
    unsafe { kernel.dispatch_1d(&args, 4)? };
    assert_eq!(dst.metal_host_view()?, &[11, 22, 33, 44]);
    Ok(())
}

#[test]
fn dispatch_rejects_more_than_31_bindings() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(&ctx, STORE, "store")?;
    let mut dst = zeros_metal::<u32, 1>([1], &ctx)?;
    let mut args = vec![MetalArg::write(&mut dst)?];
    for _ in 1..32 {
        args.push(MetalArg::bytes(&[0; 4])?);
    }
    for threads in [0, 1] {
        // SAFETY: The only shader access is one exclusive word. Excess slots must fail before encoding.
        let result = unsafe { kernel.dispatch_1d(&args, threads) };
        assert!(matches!(result, Err(MetalError::InvalidDispatch(_))));
    }
    assert_eq!(dst.metal_host_view()?, &[0]);
    Ok(())
}

#[test]
fn context_check_precedes_empty_grid() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let kernel = MetalKernel::compile(&ctx, STORE, "store")?;
    let mut foreign = zeros_metal::<u32, 1>([1], &MetalContext::system_default()?)?;
    for threads in [0, 1] {
        let args = [MetalArg::write(&mut foreign)?];
        // SAFETY: At most one thread for one exclusive u32. Context is checked by dispatch.
        let result = unsafe { kernel.dispatch_1d(&args, threads) };
        assert!(matches!(result, Err(MetalError::ContextMismatch)));
    }
    let mut local = zeros_metal::<u32, 1>([1], &ctx)?;
    // SAFETY: An empty grid does not access the exclusive word.
    unsafe { kernel.dispatch_1d(&[MetalArg::write(&mut local)?], 0)? };
    assert_eq!(local.metal_host_view()?, &[0]);
    let mut empty = zeros_metal::<u32, 1>([0], &ctx)?;
    let args = [MetalArg::write(&mut empty)?];
    // SAFETY: No work for zero threads, and empty buffers are rejected before encoding a write.
    unsafe {
        kernel.dispatch_1d(&args, 0)?;
        assert!(matches!(
            kernel.dispatch_1d(&args, 1),
            Err(MetalError::InvalidDispatch(_))
        ));
    }
    Ok(())
}

#[test]
fn invalid_source_and_entry_point() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    assert!(matches!(
        MetalKernel::compile(&ctx, "kernel void {", "bad"),
        Err(MetalError::Compile(_))
    ));
    assert!(
        matches!(MetalKernel::compile(&ctx, STORE, "absent"), Err(MetalError::MissingFunction(name)) if name == "absent")
    );
    Ok(())
}

#[test]
fn inline_limits_and_host_storage() {
    for data in [&[][..], &[0; 4097]] {
        assert!(matches!(
            MetalArg::bytes(data),
            Err(MetalError::InvalidDispatch(_))
        ));
    }
    assert!(MetalArg::bytes(&[0; 4096]).is_ok());
    let mut host = Tensor::<u8, 1>::zeros([4]);
    assert!(matches!(
        MetalArg::read(&host),
        Err(MetalError::NotMetalBacked)
    ));
    assert!(matches!(
        MetalArg::write(&mut host),
        Err(MetalError::NotMetalBacked)
    ));
}

#[test]
fn no_copy_validates_pages_and_accepts_empty_storage() -> Result<(), MetalError> {
    let ctx = MetalContext::system_default()?;
    let misaligned = std::ptr::dangling_mut::<u32>().wrapping_byte_add(1);
    for data in [std::ptr::null_mut(), misaligned] {
        // SAFETY: Empty shapes access no memory. Pointer validation must reject both inputs.
        let result = unsafe { from_metal_nocopy(data, [0], &ctx, Arc::new(())) };
        assert!(matches!(result, Err(MetalError::AllocationFailed(_))));
    }
    // SAFETY: Darwin declares getpagesize in unistd.h.
    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    // SAFETY: No preconditions.
    let page = unsafe { getpagesize() } as usize;
    for (offset, len) in [(1, page), (0, page - 1), (0, 0)] {
        let mut owner = Arc::new(vec![0u8; page * 2 + 1]);
        let base = Arc::get_mut(&mut owner).unwrap().as_mut_ptr();
        let data = base.wrapping_add(base.align_offset(page) + offset);
        // SAFETY: The owner retains exclusive initialized storage covering len bytes.
        // Page boundaries are checked before any device call.
        let result = unsafe { from_metal_nocopy(data, [len], &ctx, owner) };
        if len == 0 {
            let empty = result?;
            assert!(empty.metal_host_view()?.is_empty());
            assert!(std::ptr::eq(empty.storage.as_ptr(), data));
        } else {
            assert!(matches!(result, Err(MetalError::AllocationFailed(_))));
        }
    }
    Ok(())
}
