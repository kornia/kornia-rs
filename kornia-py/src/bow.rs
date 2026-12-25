//! Train once with `vocab = K.bow.OrbVocabulary.train(descriptors)`, then compare
//! frames with `vocab.transform(query).score(vocab.transform(reference))`.

use crate::pyutils::{require_c_contig_aligned, value_err};
use kornia_bow::metric::Feature;
use kornia_bow::orb_slam3::{self as orb, pack_orb_descriptor, OrbVocabulary as Tree, ORB_WORDS};
use kornia_bow::BlockContent;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Keep the borrow guard alive until the last worker has finished reading.
fn with_descriptors<T: Send>(
    descriptors: &Bound<'_, PyAny>,
    min_rows: usize,
    op: impl FnOnce(&[Feature<u64, ORB_WORDS>]) -> PyResult<T> + Send,
) -> PyResult<T> {
    let array = descriptors
        .cast::<PyArray2<u8>>()
        .map_err(|_| PyTypeError::new_err("descriptors must be a uint8 array of shape (N, 32)"))?;
    require_c_contig_aligned(array, "descriptors")?;
    let (n, width) = (array.shape()[0], array.shape()[1]);
    if width != 32 || n > u32::MAX as usize {
        return Err(value_err("expected shape (N, 32) with N fitting in u32"));
    }
    if n < min_rows {
        return Err(value_err(format!("need at least {min_rows} rows")));
    }
    let guard = array.try_readonly().map_err(value_err)?;
    let rows = guard.as_slice().map_err(value_err)?.as_chunks::<32>().0;
    let py = array.py();
    py.detach(|| op(&rows.par_iter().map(pack_orb_descriptor).collect::<Vec<_>>()))
}

/// A vocabulary trained on C-contiguous (N, 32) uint8 descriptors.
/// Do not modify the input until the call returns. Workers read it without the GIL.
#[pyclass(module = "kornia_rs.bow")]
pub(super) struct OrbVocabulary(Option<Tree>);

impl OrbVocabulary {
    fn tree(&self) -> PyResult<&Tree> {
        self.0.as_ref().ok_or_else(|| value_err("empty vocabulary"))
    }

    fn checked(tree: Tree) -> PyResult<Self> {
        // The loaders validate indices, but weights must also be valid for scoring.
        for block in &tree.blocks {
            if let BlockContent::Leaf(leaf) = &block.content
                && leaf.weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            {
                return Err(value_err("expected finite nonnegative word weights"));
            }
        }
        Ok(Self(Some(tree)))
    }
}

#[pymethods]
impl OrbVocabulary {
    #[new]
    fn new() -> Self {
        Self(None)
    }

    /// Train the vocabulary on ORB descriptors.
    /// Args:
    ///     descriptors: A uint8 array of shape (N, 32) with N >= 10.
    ///     max_depth: Maximum levels below the root (1 to 255).
    /// Returns:
    ///     A trained visual vocabulary.
    #[staticmethod]
    #[pyo3(signature = (descriptors, max_depth=6))]
    fn train(descriptors: &Bound<'_, PyAny>, max_depth: u8) -> PyResult<Self> {
        if max_depth == 0 {
            return Err(value_err("max_depth must be positive"));
        }
        with_descriptors(descriptors, orb::ORB_BRANCHING, |rows| {
            let tree = Tree::train(rows, max_depth.into()).map_err(value_err)?;
            Ok(Self(Some(tree)))
        })
    }

    /// Load a binary .bow vocabulary. Read and decode errors raise ValueError.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| Self::checked(Tree::load(path).map_err(value_err)?))
    }

    /// Load an ORBvoc.txt vocabulary. Read and parse errors raise ValueError.
    #[staticmethod]
    fn from_orb_slam3(py: Python<'_>, path: &str) -> PyResult<Self> {
        py.detach(|| Self::checked(orb::load_orb_slam3_vocabulary(path).map_err(value_err)?))
    }

    /// Transform nonempty (N, 32) ORB descriptors into an L1-normalized histogram.
    /// Zero weights, including f32 underflows, are omitted. Empty vocabularies
    /// and weight overflow raise ValueError.
    fn transform(&self, descriptors: &Bound<'_, PyAny>) -> PyResult<BoW> {
        let tree = self.tree()?;
        with_descriptors(descriptors, 1, |rows| {
            BoW::sparse(tree.transform(rows).map_err(value_err)?)
        })
    }
}

/// Sparse visual word weights indexed by word ID.
#[pyclass(module = "kornia_rs.bow")]
pub(super) struct BoW(kornia_bow::BoW);

impl BoW {
    fn items(&self) -> &[(u32, f32)] {
        &(self.0).0
    }

    fn sparse(mut bow: kornia_bow::BoW) -> PyResult<Self> {
        if bow.0.iter().any(|p| !p.1.is_finite()) {
            return Err(value_err("word weight overflow"));
        }
        // A zero weight carries no information and log(0) is undefined in KL.
        bow.0.retain(|&(_, w)| w > 0.0);
        Ok(Self(bow))
    }

    // sqrt amplifies f32 rounding near a perfect match.
    fn norm_sq(&self) -> f64 {
        self.items().iter().map(|p| f64::from(p.1).powi(2)).sum()
    }
}

#[pymethods]
impl BoW {
    /// Allocate a new 1D uint32 array of word IDs from the interleaved pairs.
    fn words<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_iter(py, self.items().iter().map(|pair| pair.0))
    }

    /// Allocate a new 1D float32 array of weights. Use score for repeated comparisons.
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_iter(py, self.items().iter().map(|pair| pair.1))
    }

    /// Rescale the weights in place to sum to one.
    fn normalize_l1(&mut self) {
        self.0.normalize_l1();
        (self.0).0.retain(|&(_, w)| w > 0.0);
    }

    /// Rescale the weights in place to unit Euclidean norm.
    fn normalize_l2(&mut self) {
        let norm = self.norm_sq().sqrt();
        (self.0).0.retain_mut(|(_, w)| {
            *w = (f64::from(*w) / norm) as f32;
            *w > 0.0
        });
    }

    /// Return L1 similarity for L1-normalized inputs, or zero if either is empty.
    fn l1_similarity(&self, other: &Self) -> f32 {
        if self.items().is_empty() || other.items().is_empty() {
            return 0.0;
        }
        self.0.l1_similarity(&other.0)
    }

    /// Return L2 similarity regardless of the input normalization.
    fn l2_similarity(&self, other: &Self) -> f64 {
        let scale = (self.norm_sq() * other.norm_sq()).sqrt();
        if scale == 0.0 {
            return 0.0;
        }
        let mut right = other.items().iter().peekable();
        let mut dot = 0.0;
        for &(id, w) in self.items() {
            while right.next_if(|p| p.0 < id).is_some() {}
            if let Some(&(_, v)) = right.next_if(|p| p.0 == id) {
                dot += f64::from(w) * f64::from(v);
            }
        }
        1.0 - (1.0 - dot / scale).max(0.0).sqrt()
    }

    fn __matmul__(&self, other: &Self) -> f32 {
        self.0.dot_product(&other.0)
    }

    /// Return KL divergence for L1-normalized histograms. Lower is better.
    fn kl_divergence(&self, other: &Self) -> f64 {
        let score = self.0.kl_divergence(&other.0);
        if score.is_finite() {
            return score.into();
        }
        // A ratio of two positive f32 weights can overflow before the logarithm.
        self.items()
            .iter()
            .map(|&(id, w)| {
                let v = other
                    .items()
                    .binary_search_by_key(&id, |p| p.0)
                    .map_or(f32::EPSILON, |i| other.items()[i].1);
                f64::from(w) * (f64::from(w) / f64::from(v)).ln()
            })
            .sum()
    }

    /// Compare two frames.
    /// Args:
    ///     other: Histogram in the same vocabulary.
    ///     metric: l1, l2, dot, chi_square or bhattacharyya.
    /// Returns:
    ///     Higher is closer. Use L1-normalized inputs except for l2 and raw dot.
    /// Raises:
    ///     ValueError: Unknown metric. For KL distance use kl_divergence.
    #[pyo3(signature = (other, metric="l1"))]
    fn score(&self, other: &Self, metric: &str) -> PyResult<f64> {
        match metric {
            "l1" => Ok(self.l1_similarity(other).into()),
            "l2" => Ok(self.l2_similarity(other)),
            "dot" => Ok(self.__matmul__(other).into()),
            "chi_square" => Ok(self.0.chi_square(&other.0).into()),
            "bhattacharyya" => Ok(self.0.bhattacharyya(&other.0).into()),
            _ => Err(value_err(format!("unknown similarity metric: {metric}"))),
        }
    }
}
