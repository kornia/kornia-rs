//! `find_gradient_clusters_cached` must return every point of a cluster, in scan order.

use kornia_apriltag::{
    segmentation::{
        find_connected_components, find_gradient_clusters_cached, GradientDirection, GradientInfo,
    },
    union_find::UnionFind,
    utils::Pixel,
};
use kornia_image::{Image, ImageSize};
use std::collections::BTreeMap;

const BAND: usize = 32;
const WIDTH: usize = 3 * BAND;
const HEIGHT: usize = 200;

/// A point as `(x, y, gx, gy)`, because the library type cannot be compared.
fn as_tuple(point: &GradientInfo) -> (u32, u32, i16, i16) {
    let GradientInfo { pos, gx, gy, .. } = point;
    (pos.x, pos.y, *gx as i16, *gy as i16)
}

/// The points of the vertical edge right of column `x`: per interior row, the last pixel of
/// the band meets its right neighbor and then its lower right one.
fn edge(x: usize, direction: GradientDirection) -> Vec<(u32, u32, i16, i16)> {
    let (x, g, none) = (
        2 * x as u32 + 1,
        direction as i16,
        GradientDirection::None as i16,
    );
    (1..HEIGHT as u32 - 1)
        .flat_map(|y| [(x, 2 * y, g, none), (x, 2 * y + 1, g, g)])
        .collect()
}

#[test]
fn cached_clusters_keep_all_points_in_scan_order() -> Result<(), Box<dyn std::error::Error>> {
    // Black, white and black bands: two long clusters that grow in turns, row by row.
    let size = ImageSize {
        width: WIDTH,
        height: HEIGHT,
    };
    let bands = [Pixel::Black, Pixel::White, Pixel::Black];
    let data = (0..WIDTH * HEIGHT)
        .map(|i| bands[i % WIDTH / BAND])
        .collect();
    let image = Image::new(size, data)?;
    let expected = [
        edge(BAND - 1, GradientDirection::TowardsWhite),
        edge(2 * BAND - 1, GradientDirection::TowardsBlack),
    ];

    for num_threads in [1usize, 4] {
        let mut components = UnionFind::new(WIDTH * HEIGHT);
        find_connected_components(&image, &mut components)?;
        let strips = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?
            .install(|| find_gradient_clusters_cached(&image, &mut components));

        assert_eq!(strips.len(), num_threads);
        let mut clusters = BTreeMap::<_, Vec<_>>::new();
        for (key, points) in strips.iter().flatten() {
            // Long enough to need more than one chunk of the internal storage in every strip.
            assert!(points.len() > 64);
            clusters
                .entry(*key)
                .or_default()
                .extend(points.iter().map(as_tuple));
        }
        let mut clusters: Vec<_> = clusters.into_values().collect();
        clusters.sort_by_key(|points| points[0].0);
        assert_eq!(clusters, expected, "{num_threads} threads");
    }
    Ok(())
}
