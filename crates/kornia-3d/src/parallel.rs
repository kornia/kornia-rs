//! Data parallelism with or without rayon.
//!
//! The same design as `kornia_imgproc`'s `parallel` module, but each module
//! stands in only for the rayon names its own crate calls: this one has
//! `join`, `broadcast`, `try_reduce`, `par_extend`, `par_sort_unstable` and
//! `collect_into_vec`, which imgproc does not call, and lacks imgproc's
//! `scope`, `par_chunks_exact_mut`, `zip_eq`, `reduce_with`, `flat_map_iter`
//! and two-argument `reduce`/`fold`. A kernel that moves between the crates
//! brings its stand-ins along.
//!
//! Kernels in this crate import [`prelude`] and call rayon's names
//! (`par_chunks_mut`, `par_iter`, `with_min_len`, `for_each_init`, ...) and the
//! free functions here ([`join`], [`broadcast`], [`current_num_threads`]). With
//! the `rayon` feature these *are* rayon's. Without it the same names run on
//! the calling thread: the slice and iterator methods return the matching std
//! iterators, rayon-only adaptors become their serial equivalents, [`join`]
//! runs both closures in order and [`broadcast`] runs its closure once. A
//! kernel therefore has one body for both builds and computes the same
//! result, except where rayon's own result already depends on how it splits
//! the work (floating-point reductions).
//!
//! Rayon's two-argument `reduce` and its `fold` (which yields one accumulator
//! per split) take different arguments from std's `Iterator::reduce` and
//! `Iterator::fold`, and std's `try_reduce` is unstable, so kernels call
//! rayon's `try_reduce` as [`ParCompat::par_try_reduce`].

#[cfg(feature = "rayon")]
pub(crate) use rayon::{broadcast, current_num_threads, current_thread_index, join};

#[cfg(not(feature = "rayon"))]
pub(crate) use serial::{broadcast, current_num_threads, current_thread_index, join};

#[cfg(all(test, feature = "rayon"))]
pub(crate) use rayon::{ThreadPool, ThreadPoolBuilder};

#[cfg(all(test, not(feature = "rayon")))]
pub(crate) use serial::{ThreadPool, ThreadPoolBuilder};

/// Rayon's traits, or their serial stand-ins, plus [`ParCompat`].
pub(crate) mod prelude {
    #[cfg(not(feature = "rayon"))]
    pub(crate) use super::serial::{IntoParIter, ParExtend, ParIterExt, ParSlice, ParSliceMut};
    pub(crate) use super::ParCompat;
    #[cfg(feature = "rayon")]
    pub(crate) use rayon::prelude::*;
}

/// Rayon's `try_reduce`, whose std namesake is unstable.
#[cfg(feature = "rayon")]
pub(crate) trait ParCompat: rayon::iter::ParallelIterator {
    /// Rayon's `try_reduce(identity, op)` over `Result` items: the first
    /// error found wins; `identity` may be called once per split.
    fn par_try_reduce<T, E, ID, OP>(self, identity: ID, op: OP) -> Result<T, E>
    where
        Self: rayon::iter::ParallelIterator<Item = Result<T, E>>,
        T: Send,
        E: Send,
        ID: Fn() -> T + Sync + Send,
        OP: Fn(T, T) -> Result<T, E> + Sync + Send,
    {
        self.try_reduce(identity, op)
    }
}

#[cfg(feature = "rayon")]
impl<I: rayon::iter::ParallelIterator> ParCompat for I {}

/// Serial version of rayon's `try_reduce`.
#[cfg(not(feature = "rayon"))]
pub(crate) trait ParCompat: Iterator + Sized {
    /// `identity()` folded with `op` over the `Ok` values; the first error
    /// stops the reduction and is returned.
    fn par_try_reduce<T, E, ID, OP>(self, identity: ID, op: OP) -> Result<T, E>
    where
        Self: Iterator<Item = Result<T, E>>,
        ID: Fn() -> T,
        OP: Fn(T, T) -> Result<T, E>,
    {
        let mut acc = identity();
        for item in self {
            acc = op(acc, item?)?;
        }
        Ok(acc)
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
    pub(crate) fn current_thread_index() -> Option<usize> {
        None
    }

    /// Run `a`, then `b`.
    pub(crate) fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB,
    {
        (a(), b())
    }

    /// What a [`broadcast`] closure is told about its worker.
    pub(crate) struct BroadcastContext<'a> {
        _worker: PhantomData<&'a ()>,
    }

    /// Run `op` once, on the calling thread (the only worker).
    pub(crate) fn broadcast<OP, R>(op: OP) -> Vec<R>
    where
        OP: Fn(BroadcastContext<'_>) -> R,
    {
        vec![op(BroadcastContext {
            _worker: PhantomData,
        })]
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
        fn par_sort_unstable(&mut self)
        where
            T: Ord;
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
        fn par_sort_unstable(&mut self)
        where
            T: Ord,
        {
            self.sort_unstable()
        }
    }

    /// Rayon's `par_extend`, as `extend`.
    pub(crate) trait ParExtend<T> {
        fn par_extend<I: IntoIterator<Item = T>>(&mut self, items: I);
    }

    impl<T> ParExtend<T> for Vec<T> {
        #[inline]
        fn par_extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
            self.extend(items)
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

        /// Replace `target`'s contents with the items, in order.
        #[inline]
        fn collect_into_vec(self, target: &mut Vec<Self::Item>) {
            target.clear();
            target.extend(self);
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

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use super::{broadcast, current_num_threads, join};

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

        let summed: Result<u64, ()> = [1u64, 2, 3]
            .par_iter()
            .chain([4u64].par_iter())
            .map(|&x| Ok(x))
            .par_try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(summed, Ok(10));
        let failed: Result<u64, &str> = [1u64, 2]
            .par_iter()
            .map(|&x| if x == 2 { Err("two") } else { Ok(x) })
            .par_try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(failed, Err("two"));

        let mut out = vec![99u32];
        [1u32, 2, 3]
            .par_iter()
            .map(|x| x + 1)
            .collect_into_vec(&mut out);
        assert_eq!(out, vec![2, 3, 4]);

        let mut grown = vec![1u32];
        grown.par_extend((2..4u32).into_par_iter());
        assert_eq!(grown, vec![1, 2, 3]);

        let mut unsorted = [3u32, 1, 2];
        unsorted.par_sort_unstable();
        assert_eq!(unsorted, [1, 2, 3]);

        assert_eq!(join(|| 1, || 2), (1, 2));
        assert!(broadcast(|_| true).iter().all(|&ok| ok));
        assert!(current_num_threads() >= 1);
    }

    #[cfg(not(feature = "rayon"))]
    #[test]
    fn serial_build_runs_on_the_caller_outside_any_pool() {
        assert_eq!(current_num_threads(), 1);
        assert_eq!(super::current_thread_index(), None);
        assert_eq!(broadcast(|_| 7), vec![7]);
    }
}
