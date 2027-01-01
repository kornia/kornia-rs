use std::mem::ManuallyDrop;

use super::*;
use crate::cuda::color::test_utils::{default_stream, separate_context};
use crate::features::{hamming_distance, match_descriptors};

/// `n` descriptors; with `distinct` of them different, the rest repeat, which gives many ties.
fn descriptors(n: usize, distinct: usize, seed: u32) -> Vec<[u8; 32]> {
    let word = |i: u32| {
        let x = (i + seed).wrapping_mul(0x9E37_79B1).swap_bytes();
        x ^ x.rotate_left(13).wrapping_mul(0x85EB_CA6B)
    };
    let byte = |i: usize, b: usize| word((i % distinct * 8 + b / 4) as u32).to_le_bytes()[b % 4];
    (0..n)
        .map(|i| std::array::from_fn(|b| byte(i, b)))
        .collect()
}

/// What the kernel writes for `a` against `b`, from its definition: all first keys, then all
/// second ones.
fn nearest_two(a: &[[u8; 32]], b: &[[u8; 32]]) -> Vec<u32> {
    let row = |x: &[u8; 32]| {
        let key = |(j, y)| hamming_distance(x, y) << 23 | j as u32;
        let mut keys: Vec<u32> = b.iter().enumerate().map(key).collect();
        keys.push(u32::MAX);
        keys.sort_unstable();
        (keys[0], keys[1])
    };
    let (first, second): (Vec<_>, Vec<_>) = a.iter().map(row).unzip();
    [first, second].concat()
}

/// Compare the matches with the CPU function for every combination of `caps` and `ratios`, with and
/// without the cross-check, then the kernel's whole buffer with the definition of the keys.
fn check(
    matcher: &mut HammingMatcher,
    (a, b): (&[[u8; 32]], &[[u8; 32]]),
    caps: &[Option<u32>],
    ratios: &[Option<f32>],
) {
    const UNUSED: u32 = 0xA5A5_A5A5;
    let unused = vec![UNUSED; matcher.nearest.len()];
    matcher.nearest = matcher.stream.clone_htod(&unused).unwrap();
    let sets = [a, b].map(|set| matcher.stream.clone_htod(set).unwrap());
    let [d_a, d_b] = sets.each_ref().map(|set| set.as_view());
    let what = format!("{} x {}", a.len(), b.len());
    for (&cap, &ratio) in caps.iter().flat_map(|c| ratios.iter().map(move |r| (c, r))) {
        for cross_check in [false, true] {
            let got = matcher.match_descriptors(&d_a, &d_b, cap, cross_check, ratio);
            assert!(
                got.unwrap() == match_descriptors(a, b, cap, cross_check, ratio),
                "{what}, {cap:?}, {cross_check}, {ratio:?}",
            );
        }
    }
    let mut keys = [nearest_two(a, b), nearest_two(b, a)].concat();
    assert!(keys.len() <= unused.len(), "{what}: buffer too small");
    keys.resize(unused.len(), UNUSED);
    let written = matcher.stream.clone_dtoh(&matcher.nearest).unwrap();
    assert!(written == keys, "{what}");
}

/// Every number of descriptors around the 32 lanes, ties, the largest distance, rows whose index
/// needs more than 16 bits, and two sets that fill the matcher's buffer.
fn check_bit_exact(kernel: &CudaKernel) {
    const MANY: usize = 70_000;
    let mut matcher = HammingMatcher::new(&default_stream(), MANY).unwrap();
    matcher.kernel = kernel.clone();
    let caps = [None, Some(0), Some(100), Some(255), Some(256)];
    let ratios = [0.0, 0.1, 0.8, 0.99, 1.0, f32::NAN].map(Some);
    let ratios = [&ratios[..], &[None]].concat();
    let (zeros, ones) = ([[0; 32]; 3], [[255; 32]; 2]);
    let both = [&zeros[..], &ones[..]].concat();
    check(&mut matcher, (&zeros, &ones), &caps, &ratios);
    check(&mut matcher, (&ones, &both), &caps, &ratios);
    for distinct in [usize::MAX, 7] {
        let (a, b) = (descriptors(300, distinct, 1), descriptors(200, distinct, 5));
        check(&mut matcher, (&a, &b), &caps, &ratios);
        check(&mut matcher, (&a, &b[..1]), &caps, &ratios);
        let mut keys = |a: &[_], b: &[_]| check(&mut matcher, (a, b), &[None], &[None]);
        for n in (1..=66).chain([127, 128, 129]) {
            keys(&a[..5], &b[..n]);
            keys(&a[..n], &b[..3]);
        }
        let many = descriptors(MANY, distinct, 9);
        keys(&many[MANY - 4..], &many);
        keys(&many, &many[MANY - 4..]);
    }
    let mut full = HammingMatcher::new(&default_stream(), 33).unwrap();
    full.kernel = kernel.clone();
    let a = descriptors(33, usize::MAX, 1);
    check(&mut full, (&a, &a), &[None], &[None]);
}

#[test]
fn hamming_nearest_two_bit_exact() {
    let stream = default_stream();
    let kernel = HammingMatcher::new(&stream, 1).unwrap().kernel;
    // Otherwise the comparison would pass without the cuda-oxide kernel.
    let sm = stream.context().compute_capability().unwrap();
    let has_oxide = !oxide::IS_STUB && sm >= oxide::MIN_SM;
    let loaded = oxide::__private::kernel(&stream, entry::HAMMING_NEAREST_TWO);
    let is_oxide = loaded.is_ok_and(|k| k.cu_function() == kernel.cu_function());
    assert_eq!(is_oxide, has_oxide);
    check_bit_exact(&kernel);
}

#[test]
fn hamming_nearest_two_nvrtc_fallback_bit_exact() {
    check_bit_exact(&nvrtc_kernel(&default_stream()).unwrap());
}

/// A kernel runs only in the context that loaded it, so each matcher needs its own fallback.
#[test]
fn matchers_of_two_contexts_work_side_by_side() {
    let (a, b) = (
        descriptors(40, usize::MAX, 1),
        descriptors(50, usize::MAX, 5),
    );
    // The default context first: the cuda-oxide kernels stay in the context that asks first.
    let streams = [default_stream(), separate_context().default_stream()];
    let mut matchers = streams.map(|stream| HammingMatcher::new(&stream, 50).unwrap());
    let check_both = |matchers: &mut [HammingMatcher; 2]| {
        for matcher in matchers {
            check(matcher, (&a, &b), &[None, Some(100)], &[None, Some(0.99)]);
        }
    };
    check_both(&mut matchers);
    for matcher in &mut matchers {
        matcher.kernel = nvrtc_kernel(&matcher.stream).unwrap();
    }
    // The simulator also runs a kernel of another context, so compare the handles.
    let [first, second] = matchers.each_ref().map(|m| m.kernel.cu_function());
    assert_ne!(first, second);
    check_both(&mut matchers);
}

#[test]
fn matcher_refuses_what_the_kernel_cannot_take() {
    let stream = default_stream();
    for capacity in [0, (1 << 23) + 1] {
        let result = HammingMatcher::new(&stream, capacity);
        assert!(matches!(result, Err(HammingCudaError::Capacity(c)) if c == capacity));
    }
    let mut matcher = HammingMatcher::new(&stream, 2).unwrap();
    let sets = stream.clone_htod(&[[0u8; 32]; 3]).unwrap();
    let mut run = |a: CudaView<'_, _>, b: CudaView<'_, _>| {
        // Both orders: each set is checked.
        let mut one = |a, b| matcher.match_descriptors(a, b, None, true, None);
        (one(&a, &b), one(&b, &a))
    };
    let two = || sets.slice(..2);

    let none = run(two(), sets.slice(..0));
    assert!(matches!(none, (Ok(a), Ok(b)) if a.is_empty() && b.is_empty()));

    use HammingCudaError::{Misaligned, OtherContext, TooManyDescriptors};
    let large = run(two(), sets.as_view());
    let too_many =
        |e| matches!(e, Err(TooManyDescriptors { got, capacity }) if (got, capacity) == (3, 2));
    assert!(too_many(large.0) && too_many(large.1));

    let other = separate_context().default_stream();
    let foreign = other.clone_htod(&[[0u8; 32]; 2]).unwrap();
    let foreign = run(two(), foreign.as_view());
    assert!(matches!(foreign, (Err(OtherContext), Err(OtherContext))));

    let start = sets.device_ptr(&stream).0;
    let alias = |offset| {
        // SAFETY: two rows from byte 8 or 16 on are inside the three rows of `sets`, which outlives
        // the alias, and `ManuallyDrop` keeps the alias from freeing them.
        let rows = unsafe { stream.upgrade_device_ptr::<[u8; 32]>(start + offset, 2) };
        ManuallyDrop::new(rows)
    };
    // 16 bytes are enough.
    let half = run(two(), alias(16).as_view());
    assert!(matches!(half, (Ok(a), Ok(b)) if a == [(0, 0)] && b == [(0, 0)]));
    let shifted = run(two(), alias(8).as_view());
    let at = start + 8;
    assert!(matches!(shifted, (Err(Misaligned(a)), Err(Misaligned(b))) if a == at && b == at));
}
