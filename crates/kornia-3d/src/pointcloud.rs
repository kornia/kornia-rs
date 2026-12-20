/// Outlier removal, and the errors of index selection, on point clouds.
pub mod filter;

mod view;

use std::borrow::Cow;
use std::num::NonZero;

use crate::parallel::prelude::*;
use filter::{check_attributes, FilterError};
use kiddo::SquaredEuclidean;
use kornia_algebra::{SMatF64, SVecF64};
pub use view::PointCloudView;

/// A point cloud with points, colors, and normals.
#[derive(Debug, Clone)]
pub struct PointCloud {
    // The points in the point cloud.
    points: Vec<[f64; 3]>,
    // The colors of the points.
    colors: Option<Vec<[u8; 3]>>,
    // The normals of the points.
    normals: Option<Vec<[f64; 3]>>,
}

impl PointCloud {
    /// Create a new point cloud from points, colors (optional), and normals (optional).
    pub fn new(
        points: Vec<[f64; 3]>,
        colors: Option<Vec<[u8; 3]>>,
        normals: Option<Vec<[f64; 3]>>,
    ) -> Self {
        Self {
            points,
            colors,
            normals,
        }
    }

    /// Get the number of points in the point cloud.
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Check if the point cloud is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Get as reference the points in the point cloud.
    pub fn points(&self) -> &Vec<[f64; 3]> {
        &self.points
    }

    /// Get as reference the colors of the points in the point cloud.
    pub fn colors(&self) -> Option<&Vec<[u8; 3]>> {
        self.colors.as_ref()
    }

    /// Get as reference the normals of the points in the point cloud.
    pub fn normals(&self) -> Option<&Vec<[f64; 3]>> {
        self.normals.as_ref()
    }

    /// Fit a local tangent plane at each point by principal component analysis.
    ///
    /// Replaces normals in place. Unit normals have arbitrary sign. Ambiguous planes
    /// (e.g. collinear points) get a zero normal, skipped by
    /// [ICP](crate::registration::icp_point_to_plane).
    ///
    /// # Arguments
    ///
    /// * `k` - Nearest points to fit each plane to, including the point itself.
    ///
    /// # Errors
    ///
    /// Fails before writing for `k` outside `3..=self.len()`, non-finite points,
    /// mismatched attributes or too many points to index.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pointcloud::PointCloud;
    /// let mut cloud = PointCloud::new(vec![[0., 0., 2.], [1., 0., 2.], [0., 1., 2.]], None, None);
    /// cloud.estimate_normals(3)?;
    /// assert!(cloud.normals().is_some_and(|ns| ns[0][2].abs() > 0.999));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn estimate_normals(&mut self, k: usize) -> Result<(), FilterError> {
        let k = NonZero::new(k)
            .filter(|n| (3..=self.len()).contains(&n.get()))
            .ok_or(FilterError::InvalidNormalNeighbourhood(k, self.len()))?;
        let tree = self.search_tree()?;
        self.points
            .par_iter()
            .with_min_len(256)
            .map(|point| {
                let neighbours = tree.nearest_n::<SquaredEuclidean>(point, k);
                // Centre near the query before summing to keep small local offsets.
                let origin = SVecF64::<3>::from(*point);
                let offsets = neighbours
                    .iter()
                    .map(|hit| SVecF64::<3>::from(self.points[hit.item as usize]) - origin);
                let mean = offsets.clone().sum::<SVecF64<3>>() / k.get() as f64;
                let covariance = offsets.fold(SMatF64::<3, 3>::zeros(), |acc, v| {
                    let d = v - mean;
                    acc + d * d.transpose()
                });
                let scale = covariance.amax();
                if !scale.is_normal() || neighbours.len() != k.get() {
                    return [0.; 3];
                }
                let eig = (covariance / scale).symmetric_eigen();
                let values = eig.eigenvalues;
                let mut order = [0, 1, 2];
                order.sort_unstable_by(|&i, &j| values[i].total_cmp(&values[j]));
                let [a, b, c] = order;
                // Resolve the least axis only if the gap is significant at this scale.
                if values[b] - values[a] <= f64::EPSILON.sqrt() * values[c] {
                    return [0.; 3];
                }
                eig.eigenvectors.column(a).into_owned().into()
            })
            .collect_into_vec(self.normals.get_or_insert_default());
        Ok(())
    }

    pub(crate) fn search_tree(&self) -> Result<filter::KdTree, FilterError> {
        filter::check_len(self.len())?;
        check_attributes(self)?;
        if let Some(i) = self
            .points
            .iter()
            .position(|p| p.iter().any(|v| !v.is_finite()))
        {
            return Err(FilterError::NonFinitePoint(i));
        }
        Ok(filter::KdTree::new_from_slice(&self.points))
    }

    /// A view of the points at `indices`, with their colors and normals,
    /// borrowed from this cloud (nothing is copied).
    ///
    /// The indices and the attribute lengths are checked once here, so the
    /// view's accessors cannot fail on a valid position. Call
    /// [`PointCloudView::to_point_cloud`] for an owned copy.
    ///
    /// # Arguments
    ///
    /// * `indices` - Indices of the points to select, in view order (repeats
    ///   allowed): a `Vec<u32>` is moved into the view, a `&[u32]` (or
    ///   `&Vec<u32>`, `&[u32; N]`) is borrowed.
    ///
    /// # Returns
    ///
    /// A view with one point per index.
    ///
    /// # Errors
    ///
    /// * [`FilterError::IndexOutOfRange`] if an index is not a point of the
    ///   cloud (the first such index).
    /// * [`FilterError::AttributeLengthMismatch`] if the colors or normals do
    ///   not have one entry per point.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pointcloud::PointCloud;
    ///
    /// let cloud = PointCloud::new(vec![[0.0; 3], [1.0; 3], [2.0; 3]], None, None);
    /// let picked = cloud.select(&[2, 0])?;
    /// assert_eq!(picked.points().collect::<Vec<_>>(), vec![&[2.0; 3], &[0.0; 3]]);
    /// assert!(cloud.select(vec![3]).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn select<'a>(
        &'a self,
        indices: impl Into<Cow<'a, [u32]>>,
    ) -> Result<PointCloudView<'a>, FilterError> {
        check_attributes(self)?;
        let indices = indices.into();
        let len = self.len();
        if let Some(&index) = indices.iter().find(|&&i| i as usize >= len) {
            return Err(FilterError::IndexOutOfRange { index, len });
        }
        Ok(PointCloudView::from_checked(self, indices))
    }
}

/// Squared Euclidean distance.
#[inline(always)]
pub(crate) fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pointcloud() {
        let pointcloud = PointCloud::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            Some(vec![[255, 0, 0], [0, 255, 0]]),
            Some(vec![[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        );

        assert_eq!(pointcloud.len(), 2);
        assert_eq!(pointcloud.points().len(), 2);

        if let Some(colors) = pointcloud.colors() {
            assert_eq!(colors.len(), 2);
        }
        if let Some(normals) = pointcloud.normals() {
            assert_eq!(normals.len(), 2);
        }

        if let Some(p0) = pointcloud.points().first() {
            assert_eq!(p0[0], 0.0);
            assert_eq!(p0[1], 0.0);
            assert_eq!(p0[2], 0.0);
        }

        if let Some(p1) = pointcloud.points().last() {
            assert_eq!(p1[0], 1.0);
            assert_eq!(p1[1], 0.0);
            assert_eq!(p1[2], 0.0);
        }
    }
}
