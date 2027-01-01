//! Exercise the benchmark motion on CPU even when CUDA is unavailable.

#[path = "common/lk_motion.rs"]
mod motion;

#[test]
fn tracks_subpixel_motion_at_1080p() {
    let (frames, points) = motion::fixture();
    let cpu = motion::track(&motion::pyramids(&frames), &points);
    motion::check(&points, &cpu);

    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::CudaContext;
        let stream = CudaContext::new(0).unwrap().new_stream().unwrap();
        let gpu = frames.each_ref().map(|img| img.to_cuda(&stream).unwrap());
        let cuda = motion::track(&motion::pyramids(&gpu), &points);
        motion::check(&points, &cuda);
        assert_eq!(cpu.status, cuda.status);
        assert_eq!(cuda.error.len(), points.len());
        assert_eq!(cpu.error.len(), points.len());
        for i in 0..points.len() {
            for axis in 0..2 {
                assert!((cpu.next_pts[i][axis] - cuda.next_pts[i][axis]).abs() <= 5e-4);
            }
            assert!((cpu.error[i] - cuda.error[i]).abs() <= 5e-6);
        }
    }
}
