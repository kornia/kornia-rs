//! Data parallelism with or without rayon.
//!
//! `kornia_3d` has a module of the same design; each stands in only for the
//! rayon names its own crate calls, so a kernel that moves between the crates
//! brings its stand-ins along.
//!
//! Kernels in this crate import [`prelude`] and call rayon's names
//! (`par_chunks_mut`, `par_iter`, `with_min_len`, `for_each_init`, ...) and the
//! free functions here ([`scope`], [`current_num_threads`]). With the
//! `rayon` feature these *are* rayon's. Without it the same names run on the
//! calling thread: the slice and iterator methods return the matching std
//! iterators, rayon-only adaptors become their serial equivalents and
//! [`scope`] runs each spawned closure as it is spawned. A kernel therefore
//! has one body for both builds and computes the same result, except where
//! rayon's own result already depends on how it splits the work
//! (floating-point reductions).
//!
//! Rayon's two-argument `reduce` and its `fold` (which yields one accumulator
//! per split) take different arguments from std's `Iterator::reduce` and
//! `Iterator::fold`, so kernels call them as [`ParCompat::par_reduce`] and
//! [`ParCompat::par_fold`].

use kornia_image::Image;

#[cfg(feature = "rayon")]
pub(crate) use rayon::{current_num_threads, scope};

#[cfg(not(feature = "rayon"))]
pub(crate) use serial::{current_num_threads, scope};

#[cfg(all(test, not(feature = "rayon")))]
pub(crate) use serial::current_thread_index;

#[cfg(all(test, feature = "rayon"))]
pub(crate) use rayon::ThreadPoolBuilder;

#[cfg(all(test, not(feature = "rayon")))]
pub(crate) use serial::ThreadPoolBuilder;

/// Rayon's traits, or their serial stand-ins, plus [`ParCompat`].
pub(crate) mod prelude {
    #[cfg(not(feature = "rayon"))]
    pub(crate) use super::serial::{IntoParIter, ParIterExt, ParSlice, ParSliceMut};
    pub(crate) use super::ParCompat;
    #[cfg(feature = "rayon")]
    pub(crate) use rayon::prelude::*;
}

/// Rayon reductions whose arguments differ from std's `reduce` and `fold`.
#[cfg(feature = "rayon")]
pub(crate) trait ParCompat: rayon::iter::ParallelIterator {
    /// Rayon's `reduce(identity, op)`: `identity` may be called once per split.
    fn par_reduce<ID, OP>(self, identity: ID, op: OP) -> Self::Item
    where
        ID: Fn() -> Self::Item + Sync + Send,
        OP: Fn(Self::Item, Self::Item) -> Self::Item + Sync + Send,
    {
        self.reduce(identity, op)
    }

    /// Rayon's `fold(identity, fold_op)`: one accumulator per split, in order.
    fn par_fold<T, ID, F>(self, identity: ID, fold_op: F) -> rayon::iter::Fold<Self, ID, F>
    where
        T: Send,
        ID: Fn() -> T + Sync + Send,
        F: Fn(T, Self::Item) -> T + Sync + Send,
    {
        self.fold(identity, fold_op)
    }
}

#[cfg(feature = "rayon")]
impl<I: rayon::iter::ParallelIterator> ParCompat for I {}

/// Serial versions of rayon's reductions whose arguments differ from std's.
#[cfg(not(feature = "rayon"))]
pub(crate) trait ParCompat: Iterator + Sized {
    /// `identity()` folded with `op` over every item.
    fn par_reduce<ID, OP>(self, identity: ID, op: OP) -> Self::Item
    where
        ID: Fn() -> Self::Item,
        OP: Fn(Self::Item, Self::Item) -> Self::Item,
    {
        self.fold(identity(), op)
    }

    /// A single accumulator over every item, as one split would give.
    fn par_fold<T, ID, F>(self, identity: ID, fold_op: F) -> core::iter::Once<T>
    where
        ID: Fn() -> T,
        F: Fn(T, Self::Item) -> T,
    {
        core::iter::once(self.fold(identity(), fold_op))
    }
}

#[cfg(not(feature = "rayon"))]
impl<I: Iterator> ParCompat for I {}

/// Serial stand-ins for the rayon API this crate uses.
#[cfg(not(feature = "rayon"))]
mod serial {
    use core::marker::PhantomData;

    /// The calling thread is the only worker.
    pub(crate) fn current_num_threads() -> usize {
        1
    }

    /// Never inside a rayon pool.
    #[cfg(test)]
    pub(crate) fn current_thread_index() -> Option<usize> {
        None
    }

    /// A scope whose spawned closures run as soon as they are spawned.
    pub(crate) struct Scope<'scope> {
        _scope: PhantomData<&'scope mut &'scope ()>,
    }

    impl<'scope> Scope<'scope> {
        /// Run `body` now, on the calling thread.
        pub(crate) fn spawn<F>(&self, body: F)
        where
            F: FnOnce(&Scope<'scope>) + 'scope,
        {
            body(self)
        }
    }

    /// Run `op` with a [`Scope`].
    pub(crate) fn scope<'scope, F, R>(op: F) -> R
    where
        F: FnOnce(&Scope<'scope>) -> R,
    {
        op(&Scope {
            _scope: PhantomData,
        })
    }

    /// Rayon's shared-slice methods, as std iterators.
    pub(crate) trait ParSlice<T> {
        fn par_iter(&self) -> core::slice::Iter<'_, T>;
        fn par_chunks(&self, chunk_size: usize) -> core::slice::Chunks<'_, T>;
    }

    impl<T> ParSlice<T> for [T] {
        #[inline]
        fn par_iter(&self) -> core::slice::Iter<'_, T> {
            self.iter()
        }

        #[inline]
        fn par_chunks(&self, chunk_size: usize) -> core::slice::Chunks<'_, T> {
            self.chunks(chunk_size)
        }
    }

    /// Rayon's mutable-slice methods, as std iterators.
    pub(crate) trait ParSliceMut<T> {
        fn par_iter_mut(&mut self) -> core::slice::IterMut<'_, T>;
        fn par_chunks_mut(&mut self, chunk_size: usize) -> core::slice::ChunksMut<'_, T>;
        fn par_chunks_exact_mut(&mut self, chunk_size: usize)
            -> core::slice::ChunksExactMut<'_, T>;
    }

    impl<T> ParSliceMut<T> for [T] {
        #[inline]
        fn par_iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
            self.iter_mut()
        }

        #[inline]
        fn par_chunks_mut(&mut self, chunk_size: usize) -> core::slice::ChunksMut<'_, T> {
            self.chunks_mut(chunk_size)
        }

        #[inline]
        fn par_chunks_exact_mut(
            &mut self,
            chunk_size: usize,
        ) -> core::slice::ChunksExactMut<'_, T> {
            self.chunks_exact_mut(chunk_size)
        }
    }

    /// Rayon's `into_par_iter`, as `into_iter`.
    pub(crate) trait IntoParIter: IntoIterator + Sized {
        #[inline]
        fn into_par_iter(self) -> Self::IntoIter {
            self.into_iter()
        }
    }

    impl<I: IntoIterator> IntoParIter for I {}

    /// Rayon-only iterator adaptors, as their serial equivalents.
    pub(crate) trait ParIterExt: Iterator + Sized {
        /// A split-size hint: no effect serially.
        #[inline]
        fn with_min_len(self, _min: usize) -> Self {
            self
        }

        /// One `init()` state for the whole iteration.
        #[inline]
        fn for_each_init<S, INIT, OP>(self, init: INIT, mut op: OP)
        where
            INIT: FnOnce() -> S,
            OP: FnMut(&mut S, Self::Item),
        {
            let mut state = init();
            self.for_each(|item| op(&mut state, item));
        }

        /// [`for_each_init`](Self::for_each_init) that stops at the first error.
        #[inline]
        fn try_for_each_init<S, E, INIT, OP>(self, init: INIT, mut op: OP) -> Result<(), E>
        where
            INIT: FnOnce() -> S,
            OP: FnMut(&mut S, Self::Item) -> Result<(), E>,
        {
            let mut state = init();
            let mut items = self;
            items.try_for_each(|item| op(&mut state, item))
        }

        /// `Iterator::zip`. Rayon's version panics on unequal lengths; this
        /// one checks them only in debug builds (callers zip equal splits).
        #[inline]
        fn zip_eq<B>(self, other: B) -> core::iter::Zip<Self, B::IntoIter>
        where
            B: IntoIterator,
            Self: ExactSizeIterator,
            B::IntoIter: ExactSizeIterator,
        {
            let other = other.into_iter();
            // A length check per call, as rayon's `zip_eq` panics on unequal
            // lengths in every build profile.
            assert_eq!(self.len(), other.len(), "zip_eq of unequal lengths");
            self.zip(other)
        }

        /// `Iterator::reduce`.
        #[inline]
        fn reduce_with<OP>(self, op: OP) -> Option<Self::Item>
        where
            OP: FnMut(Self::Item, Self::Item) -> Self::Item,
        {
            self.reduce(op)
        }

        /// `Iterator::flat_map`.
        #[inline]
        fn flat_map_iter<U, F>(self, f: F) -> core::iter::FlatMap<Self, U, F>
        where
            U: IntoIterator,
            F: FnMut(Self::Item) -> U,
        {
            self.flat_map(f)
        }
    }

    impl<I: Iterator> ParIterExt for I {}

    /// Test-only stand-in for `rayon::ThreadPoolBuilder`: the pool it builds
    /// runs work on the calling thread whatever size is asked for, so the
    /// tests that sweep pool sizes exercise the serial path.
    #[cfg(test)]
    #[derive(Default)]
    pub(crate) struct ThreadPoolBuilder;

    #[cfg(test)]
    impl ThreadPoolBuilder {
        pub(crate) fn new() -> Self {
            Self
        }

        pub(crate) fn num_threads(self, _threads: usize) -> Self {
            self
        }

        pub(crate) fn build(self) -> Result<ThreadPool, ThreadPoolBuildError> {
            Ok(ThreadPool)
        }
    }

    /// The pool [`ThreadPoolBuilder`] builds.
    #[cfg(test)]
    pub(crate) struct ThreadPool;

    #[cfg(test)]
    impl ThreadPool {
        /// Run `op` on the calling thread.
        pub(crate) fn install<OP, R>(&self, op: OP) -> R
        where
            OP: FnOnce() -> R,
        {
            op()
        }
    }

    /// Building the serial pool cannot fail.
    #[cfg(test)]
    #[derive(Debug)]
    pub(crate) enum ThreadPoolBuildError {}

    #[cfg(test)]
    impl core::fmt::Display for ThreadPoolBuildError {
        fn fmt(&self, _f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match *self {}
        }
    }

    #[cfg(test)]
    impl std::error::Error for ThreadPoolBuildError {}
}

use prelude::*;

// Rayon's chunk iterators, or the std ones without the `rayon` feature.
#[cfg(not(feature = "rayon"))]
use core::slice::{Chunks, ChunksExactMut, ChunksMut};
#[cfg(feature = "rayon")]
use rayon::slice::{Chunks, ChunksExactMut, ChunksMut};

/// Row-group granularity for per-pixel rayon sharding. At 1 row per task,
/// spawn overhead (~2-5 μs on the 8-core Orin pool) rivals per-row work for
/// memory-bound ops like u8→f32 normalize, killing throughput. 16-row chunks
/// put ~68 tasks on an 8-core pool for 1080p (~8 per worker) — enough for
/// work-stealing balance without drowning in task overhead.
const ROWS_PER_TASK: usize = 16;

/// Parallel mutable chunks of `rows_per_task` whole rows of `row_len`
/// elements each.
///
/// For an image buffer (`data.len()` a multiple of `row_len`), an empty
/// image — zero rows or zero-length rows — has an empty `data` and yields no
/// chunks. This is the single place that keeps rayon's `chunk_size != 0`
/// assertion from firing on empty images; callers need no guard of their own
/// for it.
#[inline]
pub(crate) fn par_row_chunks_mut<T: Send>(
    data: &mut [T],
    row_len: usize,
    rows_per_task: usize,
) -> ChunksMut<'_, T> {
    data.par_chunks_mut(row_len.saturating_mul(rows_per_task).max(1))
}

/// Shared-reference twin of [`par_row_chunks_mut`].
#[inline]
pub(crate) fn par_row_chunks<T: Sync>(
    data: &[T],
    row_len: usize,
    rows_per_task: usize,
) -> Chunks<'_, T> {
    data.par_chunks(row_len.saturating_mul(rows_per_task).max(1))
}

/// Parallel mutable rows of exactly `row_len` elements; an empty image
/// yields no rows (see [`par_row_chunks_mut`]).
#[inline]
pub(crate) fn par_rows_exact_mut<T: Send>(data: &mut [T], row_len: usize) -> ChunksExactMut<'_, T> {
    data.par_chunks_exact_mut(row_len.max(1))
}

/// Apply a function to each pixel in the image in parallel.
///
/// # Arguments
///
/// * `src` - The input image.
/// * `dst` - The output image.
/// * `f` - The function to apply to each pixel.
///
/// # Panics
///
/// If an image is in device memory, or if `dst` is read-only.
pub fn par_iter_rows<T1, const C1: usize, T2, const C2: usize>(
    src: &Image<T1, C1>,
    dst: &mut Image<T2, C2>,
    f: impl Fn(&[T1], &mut [T2]) + Send + Sync,
) where
    T1: Clone + Send + Sync,
    T2: Clone + Send + Sync,
{
    let src_row_len = C1 * src.cols();
    let dst_row_len = C2 * src.cols();
    par_row_chunks(src.as_slice(), src_row_len, ROWS_PER_TASK)
        .zip(par_row_chunks_mut(
            dst.as_slice_mut(),
            dst_row_len,
            ROWS_PER_TASK,
        ))
        .for_each(|(src_chunk, dst_chunk)| {
            src_chunk
                .chunks_exact(C1)
                .zip(dst_chunk.chunks_exact_mut(C2))
                .for_each(|(src_pixel, dst_pixel)| {
                    f(src_pixel, dst_pixel);
                });
        });
}

/// Apply a function to each pixel in the image in parallel with a value.
///
/// # Panics
///
/// If an image is in device memory, or if `dst` is read-only.
pub fn par_iter_rows_val<T1, const C1: usize, T2, const C2: usize>(
    src: &Image<T1, C1>,
    dst: &mut Image<T2, C2>,
    f: impl Fn(&T1, &mut T2) + Send + Sync,
) where
    T1: Clone + Send + Sync,
    T2: Clone + Send + Sync,
{
    let src_row_len = C1 * src.cols();
    let dst_row_len = C2 * src.cols();
    par_row_chunks(src.as_slice(), src_row_len, ROWS_PER_TASK)
        .zip(par_row_chunks_mut(
            dst.as_slice_mut(),
            dst_row_len,
            ROWS_PER_TASK,
        ))
        .for_each(|(src_chunk, dst_chunk)| {
            src_chunk
                .iter()
                .zip(dst_chunk.iter_mut())
                .for_each(|(src_pixel, dst_pixel)| {
                    f(src_pixel, dst_pixel);
                });
        });
}

/// Apply a function to each pixel in the image in parallel with two values.
///
/// # Panics
///
/// If an image is in device memory, or if `dst` is read-only.
pub fn par_iter_rows_val_two<T1, const C1: usize, T2, const C2: usize, T3, const C3: usize>(
    src1: &Image<T1, C1>,
    src2: &Image<T2, C2>,
    dst: &mut Image<T3, C3>,
    f: impl Fn(&T1, &T2, &mut T3) + Send + Sync,
) where
    T1: Clone + Send + Sync,
    T2: Clone + Send + Sync,
    T3: Clone + Send + Sync,
{
    let cols = src1.cols();
    let s1_row = C1 * cols;
    let s2_row = C2 * cols;
    let d_row = C3 * cols;
    par_row_chunks(src1.as_slice(), s1_row, ROWS_PER_TASK)
        .zip(par_row_chunks(src2.as_slice(), s2_row, ROWS_PER_TASK))
        .zip(par_row_chunks_mut(dst.as_slice_mut(), d_row, ROWS_PER_TASK))
        .for_each(|((src1_chunk, src2_chunk), dst_chunk)| {
            src1_chunk
                .iter()
                .zip(src2_chunk.iter())
                .zip(dst_chunk.iter_mut())
                .for_each(|((src1_pixel, src2_pixel), dst_pixel)| {
                    f(src1_pixel, src2_pixel, dst_pixel);
                });
        });
}

/// Apply a function to each pixel for grid sampling in parallel.
///
/// # Panics
///
/// If `dst` is in device memory or is read-only.
pub fn par_iter_rows_resample<const C: usize>(
    dst: &mut Image<f32, C>,
    map_x: &[f32],
    map_y: &[f32],
    f: impl Fn(&f32, &f32, &mut [f32]) + Send + Sync,
) {
    let cols = dst.cols();
    par_row_chunks_mut(dst.as_slice_mut(), C * cols, ROWS_PER_TASK)
        .zip(par_row_chunks(map_x, cols, ROWS_PER_TASK))
        .zip(par_row_chunks(map_y, cols, ROWS_PER_TASK))
        .for_each(|((dst_chunk, map_x_chunk), map_y_chunk)| {
            dst_chunk
                .chunks_exact_mut(C)
                .zip(map_x_chunk.iter().zip(map_y_chunk.iter()))
                .for_each(|(dst_pixel, (x, y))| f(x, y, dst_pixel))
        });
}

/// Apply a spatial mapping function to each pixel in parallel without pre-allocating coordinate tensors.
///
/// # Panics
///
/// If `dst` is in device memory or is read-only.
pub fn par_iter_rows_spatial_mapping<const C: usize>(
    dst: &mut Image<f32, C>,
    map_coord: impl Fn(usize, usize) -> (f32, f32) + Send + Sync,
    f: impl Fn(f32, f32, &mut [f32]) + Send + Sync,
) {
    let cols = dst.cols();
    let row_len = C * cols;
    par_row_chunks_mut(dst.as_slice_mut(), row_len, ROWS_PER_TASK)
        .enumerate()
        .for_each(|(chunk_idx, dst_chunk)| {
            let r_base = chunk_idx * ROWS_PER_TASK;
            dst_chunk
                .chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(dr, row)| {
                    let r = r_base + dr;
                    row.chunks_exact_mut(C)
                        .enumerate()
                        .for_each(|(c, dst_pixel)| {
                            let (x, y) = map_coord(c, r);
                            f(x, y, dst_pixel)
                        });
                });
        });
}

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use super::{current_num_threads, scope};

    /// The same assertions hold with and without the `rayon` feature: the
    /// stand-in gives rayon's names serial semantics, and rayon's own results
    /// on these inputs do not depend on the pool.
    #[test]
    fn stand_in_matches_rayon_semantics() {
        let mut v = [0u32; 10];
        v.par_chunks_mut(3)
            .enumerate()
            .for_each(|(i, c)| c.fill(i as u32));
        assert_eq!(v, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3]);

        let seen = std::sync::atomic::AtomicUsize::new(0);
        (0..5usize).into_par_iter().with_min_len(2).for_each_init(
            || 1usize,
            |step, _| {
                seen.fetch_add(*step, std::sync::atomic::Ordering::Relaxed);
            },
        );
        assert_eq!(seen.into_inner(), 5);

        let below = |limit: usize| {
            (0..5usize).into_par_iter().try_for_each_init(
                || limit,
                |limit, x| if x < *limit { Ok(()) } else { Err(x) },
            )
        };
        assert_eq!((below(5), below(4)), (Ok(()), Err(4)));

        let doubled = (0..5u32).into_par_iter().map(|x| x * 2);
        assert_eq!(doubled.par_reduce(|| 0, |a, b| a + b), 20);
        assert_eq!(
            [3u32, 1, 2].par_iter().copied().reduce_with(u32::max),
            Some(3)
        );

        let folded: Vec<Vec<u32>> = [1u32, 2, 3, 4]
            .par_iter()
            .par_fold(Vec::new, |mut acc, &x| {
                acc.push(x);
                acc
            })
            .collect();
        assert_eq!(folded.concat(), vec![1, 2, 3, 4]);

        let flat: Vec<u32> = (0..3u32)
            .into_par_iter()
            .flat_map_iter(|x| [x, x])
            .collect();
        assert_eq!(flat, vec![0, 0, 1, 1, 2, 2]);

        let mut a = 0;
        let mut b = 0;
        scope(|s| {
            s.spawn(|_| a = 1);
            s.spawn(|_| b = 2);
        });
        assert_eq!((a, b), (1, 2));
        assert!(current_num_threads() >= 1);
    }

    #[cfg(not(feature = "rayon"))]
    #[test]
    fn serial_build_reports_one_thread_outside_any_pool() {
        assert_eq!(current_num_threads(), 1);
        assert_eq!(super::current_thread_index(), None);
    }
}
