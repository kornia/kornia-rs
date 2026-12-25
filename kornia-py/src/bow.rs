//! Train once with `vocab = K.bow.OrbVocabulary.train(descriptors)`, then compare
//! frames with `vocab.transform(query).score(vocab.transform(reference))`.
//! Use `bow, index = vocab.transform_with_direct_index(query, level=2)` to
//! group candidate matches. All three objects support pickle protocol 2 and up.

use crate::pyutils::{require_c_contig_aligned, value_err};
use kornia_bow::metric::Feature;
use kornia_bow::orb_slam3::{self as orb, pack_orb_descriptor, OrbVocabulary as Tree, ORB_WORDS};
use kornia_bow::BlockContent;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PyList, PyTuple, PyType};
use pyo3::IntoPyObjectExt;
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
pub(super) struct OrbVocabulary(Tree);

impl OrbVocabulary {
    fn checked(tree: Tree) -> PyResult<Self> {
        // The loaders validate indices, but weights must also be valid for scoring.
        for block in &tree.blocks {
            if let BlockContent::Leaf(leaf) = &block.content
                && leaf.weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            {
                return Err(value_err("expected finite nonnegative word weights"));
            }
        }
        Ok(Self(tree))
    }
}

#[pymethods]
impl OrbVocabulary {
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
            Tree::train(rows, max_depth.into())
                .map(Self)
                .map_err(value_err)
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
    /// Zero weights, including f32 underflows, are omitted. Empty inputs and
    /// nonfinite weights returned by the vocabulary raise ValueError.
    fn transform(&self, descriptors: &Bound<'_, PyAny>) -> PyResult<BoW> {
        with_descriptors(descriptors, 1, |rows| {
            BoW::sparse(self.0.transform(rows).map_err(value_err)?)
        })
    }

    /// Group matching features by vocabulary node.
    /// Args:
    ///     descriptors: Nonempty C-contiguous (N, 32) uint8 array.
    ///     level: Depth from the root (0). Shorter paths are omitted.
    /// Returns:
    ///     The histogram and a mapping from node IDs to descriptor rows.
    /// Raises:
    ///     ValueError: Empty descriptors, invalid weights or level outside the tree.
    #[pyo3(signature = (descriptors, level=2))]
    fn transform_with_direct_index(
        &self,
        descriptors: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_level)] level: usize,
    ) -> PyResult<(BoW, DirectIndex)> {
        with_descriptors(descriptors, 1, |rows| {
            let (bow, index) = self
                .0
                .transform_with_direct_index(rows, level)
                .map_err(value_err)?;
            if index.0.is_empty() && !has_level(&self.0, level) {
                return Err(value_err("level exceeds vocabulary depth"));
            }
            Ok((BoW::sparse(bow)?, DirectIndex(index)))
        })
    }

    fn __getstate__(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        py.detach(|| self.0.to_bytes()).map_err(value_err)
    }

    /// Restore pickle data with the same checks as a binary vocabulary file.
    #[classmethod]
    fn _from_bytes(cls: &Bound<'_, PyType>, state: &[u8]) -> PyResult<Self> {
        cls.py()
            .detach(|| Self::checked(Tree::from_bytes(state).map_err(value_err)?))
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Vec<u8>,))> {
        let restore = py.get_type::<Self>().getattr("_from_bytes")?.unbind();
        Ok((restore, (self.__getstate__(py)?,)))
    }
}

fn extract_level(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    value.extract::<usize>().map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(value.py()) {
            value_err("level outside vocabulary depth")
        } else {
            error
        }
    })
}

// A query may miss a deeper branch. Cache subtree heights because binary
// vocabularies can reach the same block at different depths.
fn has_level(tree: &Tree, level: usize) -> bool {
    if level > tree.blocks.len() {
        return false;
    }
    const VISITING: usize = usize::MAX;
    let mut heights = vec![0; tree.blocks.len()];
    let mut stack = vec![tree.root_idx as usize];
    while let Some(&i) = stack.last() {
        if let BlockContent::Internal(node) = &tree.blocks[i].content {
            let base = node.children_base_idx as usize;
            let children = &heights[base..base + orb::ORB_BRANCHING];
            // A reachable cycle extends to the core traversal cap checked above.
            if children.contains(&VISITING) {
                return true;
            }
            if let Some(j) = children.iter().position(|&h| h == 0) {
                heights[i] = VISITING;
                stack.push(base + j);
                continue;
            }
            heights[i] = 1 + children.iter().max().copied().unwrap_or(0);
        } else {
            heights[i] = 1;
        }
        stack.pop();
    }
    heights[tree.root_idx as usize] >= level
}

// Both core types already store sorted pairs for binary search.
macro_rules! mapping {
    ($class:ident, $doc:literal, $value:ty, $valid:expr) => {
        #[doc = $doc]
        #[pyclass(module = "kornia_rs.bow", mapping)]
        pub(super) struct $class(kornia_bow::$class);

        impl $class {
            fn lookup(&self, key: &Bound<'_, PyAny>) -> Option<&$value> {
                let id = key.extract::<u32>().ok()?;
                let i = self.items().binary_search_by_key(&id, |p| p.0).ok()?;
                Some(&self.items()[i].1)
            }
        }

        #[pymethods]
        impl $class {
            #[new]
            fn new() -> Self {
                Self(kornia_bow::$class(Vec::new()))
            }

            fn __len__(&self) -> usize {
                self.items().len()
            }

            fn __contains__(&self, key: &Bound<'_, PyAny>) -> bool {
                self.lookup(key).is_some()
            }

            fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<&$value> {
                self.lookup(key)
                    .ok_or_else(|| PyKeyError::new_err(key.clone().unbind()))
            }

            /// Look up an ID, returning default if absent.
            #[pyo3(signature = (key, default=None))]
            fn get(
                &self,
                key: &Bound<'_, PyAny>,
                default: Option<Py<PyAny>>,
            ) -> PyResult<Option<Py<PyAny>>> {
                match self.lookup(key) {
                    Some(v) => v.into_py_any(key.py()).map(Some),
                    None => Ok(default),
                }
            }

            /// Return the IDs in ascending order.
            fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                PyList::new(py, self.items().iter().map(|pair| pair.0))
            }

            fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
                self.keys(py)?.try_iter()
            }

            /// Return the values in ID order.
            fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                PyList::new(py, self.items().iter().map(|pair| &pair.1))
            }

            /// Return (ID, value) pairs in ID order.
            fn items(&self) -> &[(u32, $value)] {
                &(self.0).0
            }

            fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.items())
            }

            fn __setstate__(&mut self, entries: Vec<(u32, $value)>) -> PyResult<()> {
                let valid = entries.iter().all(|(_, v)| ($valid)(v));
                if !valid || !entries.is_sorted_by(|a, b| a.0 < b.0) {
                    return Err(value_err("invalid values or unordered or duplicate IDs"));
                }
                self.0 = kornia_bow::$class(entries);
                Ok(())
            }
        }
    };
}

mapping!(BoW, "Sparse word weights.", f32, |&w: &f32| w > 0.0
    && w <= 1.0);
mapping!(DirectIndex, "Node to rows.", Vec<u32>, |v: &[u32]| !v
    .is_empty());

impl BoW {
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
