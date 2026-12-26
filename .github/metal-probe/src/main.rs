//! Manual Metal correctness and capability probe for D19 in #1586.
#[cfg(not(target_vendor = "apple"))]
compile_error!("metal-probe requires an Apple target with Metal");

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::process::{Command, ExitCode};
use std::{ffi::c_void, ptr::null_mut, ptr::NonNull, slice};
type Pipe = ProtocolObject<dyn MTLComputePipelineState>;
type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = ProtocolObject<dyn MTLBuffer>;
type Check<T = ()> = Result<T, String>;
type Times = Vec<(f64, f64)>;
const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
const OFF: &str = "#pragma METAL fp contract(off)";
fn check(ok: bool, why: &str) -> Check {
    ok.then_some(()).ok_or_else(|| why.into())
}
fn upload_aligned(d: &Device, bytes: &[u8]) -> Check<Retained<Buffer>> {
    // SAFETY: Metal copies the initialized slice synchronously before returning.
    unsafe { d.newBufferWithBytes_length_options(NonNull::from(bytes).cast(), bytes.len(), SHARED) }
        .filter(|b| b.contents().cast::<u32>().is_aligned() && b.length() >= bytes.len())
        .ok_or_else(|| "failed to allocate a word-aligned buffer of the requested size".into())
}
fn pipeline(d: &Device, name: &str, source: &str, pragma: &str) -> Check<Retained<Pipe>> {
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
    opts.setMathMode(MTLMathMode::Safe);
    opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    let src = format!("#include <metal_stdlib>\nusing namespace metal;\n{pragma}\n{source}");
    let lib = d
        .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
        .map_err(|e| e.to_string())?;
    let f = lib
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or("missing kernel")?;
    d.newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| e.to_string())
}
fn dispatch(p: &Pipe, buffers: &[(&Buffer, usize)], n: usize, lanes: usize) -> Check<(f64, f64)> {
    let count = u32::try_from(n).map_err(|_| "count exceeds uint")?;
    let count = upload_aligned(&p.device(), &count.to_ne_bytes())?;
    let q = p.device().newCommandQueue().ok_or("no queue")?;
    let cmd = q.commandBuffer().ok_or("no command buffer")?;
    let enc = cmd.computeCommandEncoder().ok_or("no encoder")?;
    enc.setComputePipelineState(p);
    let bindings = buffers.iter().copied().chain([(&*count, 0)]);
    for (i, (buf, offset)) in bindings.enumerate() {
        // SAFETY: callers bind aligned, in-bounds shared buffers in shader order until wait.
        unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, i) };
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let group = size(64.min(p.maxTotalThreadsPerThreadgroup()));
    enc.dispatchThreads_threadsPerThreadgroup(size(n.div_ceil(lanes)), group);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("command {:?} {:?}", cmd.status(), cmd.error()));
    }
    Ok((cmd.GPUStartTime(), cmd.GPUEndTime()))
}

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
fn gray(d: &Device, times: &mut Times) -> Check {
    let p = pipeline(d, "gray_from_rgb_u8", GRAY, OFF)?;
    const G: usize = 64;
    for n in [1usize, 3, 4, 5, 17, 127 * 65, 1920 * 1080] {
        let len = n.checked_mul(3).ok_or("RGB overflow")?;
        u32::try_from(len).map_err(|_| "RGB exceeds uint")?;
        let rgb: Vec<_> = (0..len).map(|i| (i * 73 + i / 17) as u8).collect();
        let mut expected = vec![0x5a; n + 2 * G];
        for (x, pixel) in expected[G..].iter_mut().zip(rgb.as_chunks::<3>().0) {
            let [r, g, b] = pixel.map(u32::from);
            *x = ((4899 * r + 9617 * g + 1868 * b + 8192) >> 14) as u8;
        }
        let mut poison = expected.clone();
        poison[G..G + n].iter_mut().for_each(|x| *x ^= 0xff);
        let src = upload_aligned(d, &rgb)?;
        let dst = upload_aligned(d, &poison)?;
        times.push(dispatch(&p, &[(&src, 0), (&dst, G)], n, 4)?);
        // SAFETY: the completed command released the initialized shared output and both guards.
        let got: &[u8] =
            unsafe { slice::from_raw_parts(dst.contents().cast().as_ptr(), n + 2 * G) };
        check(got == expected, &format!("gray {n}px output or guards"))?;
        println!("gray {n}px byte-exact, guards intact");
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

fn fp(d: &Device, rows: &[Case], pragma: &str, times: &mut Times) -> Check<Vec<Output>> {
    let p = pipeline(d, "fp_probe", FP, pragma)?;
    // SAFETY: arrays of f32 contain no padding and the upload copies all bytes.
    let bytes = unsafe { slice::from_raw_parts(rows.as_ptr().cast(), std::mem::size_of_val(rows)) };
    let src = upload_aligned(d, bytes)?;
    let dst = upload_aligned(d, &vec![0xff; size_of::<Output>() * rows.len()])?;
    times.push(dispatch(&p, &[(&src, 0), (&dst, 0)], rows.len(), 1)?);
    // SAFETY: one initialized, word-aligned Output per thread, copied after completion.
    Ok(unsafe { slice::from_raw_parts(dst.contents().cast().as_ptr(), rows.len()) }.to_vec())
}
fn floats(d: &Device, times: &mut Times) -> Check {
    let (rows, strict) = cases();
    let info = fp(d, &rows[..1], "", times).map(|v| (v[0][3], v[0][4]));
    println!("Safe+Precise without pragma (mul_add, fma) {info:08x?}");
    let out = fp(d, &rows, OFF, times)?;
    let witness = &out[0][3..5];
    println!("contract(off) (mul_add, fma) {witness:08x?}");
    let (mut counts, mut raw) = ([0; 6], 0);
    for (i, (&row, &got)) in rows.iter().zip(&out).enumerate() {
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
    println!("traps+10000 CV raw={raw} [nan_both ftz_post ftz_pre cls_trans zero_sgn_unexp UNEXP]={counts:?}");
    check(witness == [0, 0xb2800000], "contraction witness")?;
    check(raw == 0 && counts[3..] == [0; 3], "f32 parity")
}

// SAFETY: Darwin libc signatures match <unistd.h> and <sys/mman.h> on Apple targets.
unsafe extern "C" {
    fn getpagesize() -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
        -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
struct PageAlignedBuf(NonNull<c_void>, usize);
impl Drop for PageAlignedBuf {
    fn drop(&mut self) {
        // SAFETY: matching mmap region, after the last Metal reference is released.
        unsafe { munmap(self.0.as_ptr(), self.1) };
    }
}
fn no_copy(d: &Device, times: &mut Times) -> Check {
    let shader = r"kernel void store(device uint* dst [[buffer(0)]], constant uint& n [[buffer(1)]],
                                    uint i [[thread_position_in_grid]]) {
        if (i >= n) return;
        dst[i] = 0xCAFE0000u + i;
    }";
    // SAFETY: getpagesize has no preconditions.
    let page = usize::try_from(unsafe { getpagesize() }).map_err(|_| "invalid page size")?;
    println!("page size={page}");
    check(page >= 4096 && page.is_power_of_two(), "invalid page size")?;
    let len = 2 * page;
    const PROT_READ_WRITE: i32 = 3;
    const MAP_PRIVATE_ANON: i32 = 0x1002;
    // SAFETY: Darwin PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, no file.
    let raw = unsafe { mmap(null_mut(), len, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
    if raw.addr() == usize::MAX {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let backing = PageAlignedBuf(NonNull::new(raw).ok_or("null mmap")?, len);
    check(raw.addr().is_multiple_of(page), "unaligned mmap")?;
    // SAFETY: a single writable mapping, exclusively initialized before GPU use.
    unsafe { raw.cast::<u8>().write_bytes(0x5a, len) };
    autoreleasepool(|_| -> Check {
        // SAFETY: both pages outlive the buffer and all commands in this pool.
        let buf = unsafe {
            d.newBufferWithBytesNoCopy_length_options_deallocator(backing.0, len, SHARED, None)
        }
        .ok_or("no-copy allocation failed")?;
        let ptr_eq = buf.contents().as_ptr() == raw;
        println!("bytesNoCopy ptr_eq={ptr_eq}");
        let valid_layout = buf.length() >= len && buf.contents().cast::<u32>().is_aligned();
        check(valid_layout, "short or unaligned no-copy buffer")?;
        check(ptr_eq, "pointer changed")?;
        let p = pipeline(d, "store", shader, OFF)?;
        times.push(dispatch(&p, &[(&buf, 0)], 64, 1)?);
        drop(buf);
        Ok(())
    })?;
    // SAFETY: mapping is initialized and live, after GPU completion and buffer release.
    let bytes = unsafe { slice::from_raw_parts(raw.cast::<u8>(), len) };
    let body = (0xcafe0000u32..0xcafe0040).flat_map(u32::to_le_bytes);
    check(body.eq(bytes[..256].iter().copied()), "u32 store")?;
    check(bytes[256..].iter().all(|&b| b == 0x5a), "trailing guard")
}

fn main() -> ExitCode {
    let _ = Command::new("sw_vers").status();
    for key in ["hw.model", "machdep.cpu.brand_string"] {
        let value = match Command::new("sysctl").args(["-n", key]).output() {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_owned(),
            _ => "unavailable".into(),
        };
        println!("{key}={value}");
    }
    let Some(d) = MTLCreateSystemDefaultDevice() else {
        eprintln!("No default Metal device available");
        return ExitCode::FAILURE;
    };
    println!("{} hasUnifiedMemory={}", d.name(), d.hasUnifiedMemory());
    let max = d.maxThreadsPerThreadgroup();
    println!("maxThreadsPerThreadgroup={max:?}");
    type F = MTLGPUFamily;
    let flags = [F::Apple7, F::Apple8, F::Apple9, F::Apple10].map(|f| d.supportsFamily(f));
    let other = [F::Mac2, F::Common3].map(|f| d.supportsFamily(f));
    println!("supportsFamily Apple7/8/9/10 {flags:?} Mac2/Common3 {other:?}");
    let times = &mut Times::new();
    let checks = [gray(&d, times), floats(&d, times), no_copy(&d, times)];
    println!("u8 / f32 / no-copy {checks:?}");
    let n = times.len();
    let nz = times.iter().filter(|&&(s, e)| s > 0.0 && e > 0.0).count();
    let (any, all) = (nz > 0, n > 0 && nz == n);
    println!("gpu_timestamps: dispatches={n}, any_nonzero={any}, all_nonzero={all}");
    ExitCode::from(u8::from(checks.iter().any(Result::is_err)))
}
