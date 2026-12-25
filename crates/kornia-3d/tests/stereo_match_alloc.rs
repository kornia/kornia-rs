//! One test in a dedicated binary so the global counter sees every worker and no other tests.

mod counting_allocator;

use counting_allocator::ALLOCATIONS;
use kornia_3d::stereo::{
    StereoDescriptors, StereoKeypoints, StereoMatchConfig, StereoMatcher, StereoMatches,
};
use kornia_image::{Image, ImageSize};
use std::sync::atomic::Ordering;

#[test]
fn second_stereo_frame_does_not_allocate() -> Result<(), Box<dyn std::error::Error>> {
    let matcher = StereoMatcher::new(StereoMatchConfig::new(300.0, 0.1))?;
    let size = ImageSize {
        width: 96,
        height: 480,
    };
    let image = |shift: usize| {
        let pixels = (0..size.width * size.height)
            .map(|i| (i % size.width + shift).abs_diff(48).pow(2) as u8)
            .collect();
        Image::new(size, pixels)
    };
    let (lp, rp) = ([image(0)?], [image(6)?]);
    let xy = |x| std::array::from_fn::<_, 128, _>(|i| [x, (10 + 3 * i) as f32]);
    let (lxy, rxy) = (xy(48.0), xy(42.0));
    let left = StereoKeypoints {
        xy: &lxy,
        octaves: None,
        descriptors: StereoDescriptors::Binary {
            data: &[0; 128 * 32],
            bytes: 32,
        },
    };
    let right = StereoKeypoints { xy: &rxy, ..left };
    let mut out = StereoMatches::default();

    // Count inside the pool, excluding pool startup and job submission.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    pool.install(|| {
        matcher.match_into(&lp, &rp, &left, &right, &mut out)?;
        assert_eq!(out.num_matched(), lxy.len());
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        matcher.match_into(&lp, &rp, &left, &right, &mut out)?;
        let used = ALLOCATIONS.load(Ordering::Relaxed) - before;
        assert_eq!(used, 0, "second frame allocated {used} times");
        assert_eq!(out.num_matched(), lxy.len());
        Ok::<_, kornia_3d::stereo::StereoMatchError>(())
    })?;
    Ok(())
}
