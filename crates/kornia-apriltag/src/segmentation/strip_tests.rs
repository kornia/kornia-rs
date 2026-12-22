//! Tests of the reusable cluster storage.

use super::*;
use kornia_image::ImageSize;

/// Quad fitting breaks slope ties by input index, so the points of one key must come
/// back in push order whatever other keys were pushed in between.
#[test]
fn strip_clusters_keep_push_order() {
    // 192 points exactly fill their last chunk, 129 start a new one with a single point.
    const COUNTS: [(ClusterKey, u32); 3] = [((0, 1), 192), ((0, 2), 129), ((3, 4), 1)];

    let mut strip = StripClusters::default();
    for round in 0..3u32 {
        strip.clear();
        // Another key order and size per round, so that stale points would show.
        let mut counts = COUNTS;
        counts.rotate_left(round as usize);
        let counts = counts.map(|(key, n)| (key, n.div_ceil(round + 1)));
        for i in 0..192 {
            for (key, _) in counts.iter().filter(|(_, n)| i < *n) {
                let info = GradientInfo {
                    pos: Point2d { x: i, y: round },
                    gx: GradientDirection::None,
                    gy: GradientDirection::None,
                    slope: 0.0,
                };
                strip.push(*key, info);
            }
        }

        assert_eq!(strip.keys().count(), counts.len());
        for (key, n) in counts {
            let got: Vec<_> = strip
                .pieces(&key)
                .flatten()
                .map(|g| (g.pos.x, g.pos.y))
                .collect();
            let want: Vec<_> = (0..n).map(|i| (i, round)).collect();
            assert_eq!(got, want, "key {key:?}, round {round}");
        }
        assert_eq!(strip.pieces(&(7, 8)).count(), 0);
    }
}

/// Rescanning a frame must not grow any buffer, a smaller thread pool must not leave
/// clusters of the larger one behind, and an image without interior must yield nothing.
#[test]
fn strips_reuse_their_buffers_across_frames_and_thread_counts(
) -> Result<(), Box<dyn std::error::Error>> {
    // Two large components side by side, on every row.
    let size = ImageSize {
        width: 32,
        height: 32,
    };
    let bin = Image::new(
        size,
        (0..32 * 32)
            .map(|i| {
                if i % 32 < 16 {
                    Pixel::Black
                } else {
                    Pixel::White
                }
            })
            .collect(),
    )?;
    let rep_cache: Vec<u32> = (0..32 * 32).map(|i| u32::from(i % 32 >= 16)).collect();
    let tiny_size = ImageSize {
        width: 2,
        height: 2,
    };
    let tiny = Image::new(tiny_size, vec![Pixel::Skip; 4])?;

    let count = |strips: &[StripClusters]| -> usize {
        strips
            .iter()
            .map(|s| s.pieces(&(0, 1)).flatten().count())
            .sum()
    };
    let capacities = |strips: &[StripClusters]| -> Vec<[usize; 3]> {
        strips
            .iter()
            .map(|s| {
                [
                    s.clusters.capacity(),
                    s.points.capacity(),
                    s.next.capacity(),
                ]
            })
            .collect()
    };

    let mut strips = Vec::new();
    let mut expected = None;
    for num_threads in [4usize, 1, 4] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?
            .install(|| {
                find_gradient_clusters_into(&bin, &rep_cache, &mut strips);
                let n = count(&strips);
                assert!(n > 0);
                assert_eq!(n, *expected.get_or_insert(n), "{num_threads} threads");

                let before = capacities(&strips);
                find_gradient_clusters_into(&bin, &rep_cache, &mut strips);
                assert_eq!(count(&strips), n);
                assert_eq!(capacities(&strips), before);

                find_gradient_clusters_into(&tiny, &[], &mut strips);
                assert!(strips.iter().all(|s| s.keys().next().is_none()));
            });
    }
    Ok(())
}
