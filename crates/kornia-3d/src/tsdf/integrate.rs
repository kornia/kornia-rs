//! One integration step: validation, allocation over the union of the
//! observations, then one update pass per observation in fold order. The
//! `Scalar` kernel walks an observation's blocks serially; `Simd` runs them
//! as parallel tasks (rayon) inside a pool of more than one thread and
//! serially otherwise, NEON
//! per block on aarch64 and scalar elsewhere. A block is written by one
//! task only, so every kernel stores the same bits.

use std::marker::PhantomData;

use crate::parallel::prelude::*;
use kornia_oxide_kernels::tsdf_core::{self as tc, RawDepth};

use super::alloc::{allocate, prepare, touch, touch_par, Obs};
use super::sensor::{DepthRef, SensorObservation};
use super::volume::{BlockIndex, Pools};
use super::workspace::TsdfWorkspace;
use super::{check_fp_env, IntegrateStats, StdOps, TsdfError, TsdfKernel, TsdfParams, TsdfVolume};

/// The `B³` voxels of one block; `rgbw` iff the pools store colour.
pub(crate) struct PageMut<'a> {
    pub(crate) tsdf: &'a mut [f32],
    pub(crate) weight: &'a mut [u16],
    pub(crate) rgbw: Option<&'a mut [u32]>,
}

/// The pools as raw pages, so that parallel tasks each borrow one page.
struct PagesMut<'a> {
    tsdf: *mut f32,
    weight: *mut u16,
    rgbw: Option<*mut u32>,
    pages: usize,
    _pools: PhantomData<&'a mut Pools>,
}

// SAFETY: `PagesMut` is `&mut Pools` split by page: it hands out a page only
// to a caller that holds no other borrow of it (`page`), and the pools are
// plain numbers.
#[allow(unsafe_code)]
unsafe impl Send for PagesMut<'_> {}
// SAFETY: as above; shared use only reaches disjoint pages.
#[allow(unsafe_code)]
unsafe impl Sync for PagesMut<'_> {}

impl<'a> PagesMut<'a> {
    fn new(pools: &'a mut Pools) -> Self {
        Self {
            tsdf: pools.tsdf.as_mut_ptr(),
            weight: pools.weight.as_mut_ptr(),
            rgbw: pools.color.then_some(pools.rgbw.as_mut_ptr()),
            pages: pools.pages(),
            _pools: PhantomData,
        }
    }

    /// Page `page`, `None` past the allocated pages.
    ///
    /// # Safety
    ///
    /// No other borrow of page `page` may be alive while the result is.
    #[allow(unsafe_code)]
    unsafe fn page(&self, page: u32) -> Option<PageMut<'a>> {
        let page = page as usize;
        if page >= self.pages {
            return None;
        }
        let v = tc::BLOCK_VOXELS;
        let base = page * v;
        // SAFETY: every pool holds `pages * voxels` entries, so
        // `base..base + v` is in bounds; the caller guarantees it is not
        // borrowed elsewhere.
        unsafe {
            Some(PageMut {
                tsdf: std::slice::from_raw_parts_mut(self.tsdf.add(base), v),
                weight: std::slice::from_raw_parts_mut(self.weight.add(base), v),
                rgbw: self
                    .rgbw
                    .map(|r| std::slice::from_raw_parts_mut(r.add(base), v)),
            })
        }
    }
}

/// One observation's update pass over the blocks it touched (hit pools,
/// then new pools, each pool once).
struct Pass<'a, 'o> {
    obs: &'a Obs<'o>,
    grid: &'a tc::Grid,
    params: &'a TsdfParams,
    index: &'a BlockIndex,
    hits: &'a [u32],
    new: &'a [u32],
}

impl Pass<'_, '_> {
    fn serial(&self, pools: &mut Pools, simd: bool) -> Result<u64, TsdfError> {
        let mut updated = 0;
        for &p in self.hits.iter().chain(self.new) {
            let page = pools
                .page_mut(self.index.pages[p as usize])
                .ok_or(TsdfError::CorruptIndex)?;
            updated += self.block(p, page, simd);
        }
        Ok(updated)
    }

    /// One task per block; the counts are integers, so their sum is exact.
    #[allow(unsafe_code)]
    fn parallel(&self, pools: &mut Pools) -> Result<u64, TsdfError> {
        let pages = PagesMut::new(pools);
        let task = |&p: &u32| {
            // SAFETY: `touch` and `allocate` list each pool of an
            // observation once (observation mark), hits and new pools are
            // disjoint, and the page table is injective (each new pool gets
            // a freshly appended page), so no two tasks share a page.
            let page = unsafe { pages.page(self.index.pages[p as usize]) };
            page.map(|pg| self.block(p, pg, true))
                .ok_or(TsdfError::CorruptIndex)
        };
        self.hits
            .par_iter()
            .chain(self.new.par_iter())
            .map(task)
            .par_try_reduce(|| 0, |a, b| Ok(a + b))
    }

    /// Updates the voxels of local pool `p`; returns how many it updated.
    #[inline(always)]
    fn block(&self, p: u32, page: PageMut<'_>, simd: bool) -> u64 {
        let b = Block {
            p: &self.obs.params,
            color: self.obs.color.filter(|_| page.rgbw.is_some()),
            grid: self.grid,
            params: self.params,
            key: self.index.pool_keys[p as usize],
        };
        match self.obs.depth {
            DepthRef::U16(d) => block_pass(&b, d.image().as_slice(), page, simd),
            DepthRef::F32(d) => block_pass(&b, d.image().as_slice(), page, simd),
        }
    }
}

/// One block of one observation, without its samples and storage.
pub(crate) struct Block<'a> {
    pub(crate) p: &'a tc::PinholeParams,
    /// Interleaved RGB to fold in (colour stored).
    pub(crate) color: Option<&'a [u8]>,
    pub(crate) grid: &'a tc::Grid,
    pub(crate) params: &'a TsdfParams,
    pub(crate) key: u64,
}

/// The per-voxel update over one block: NEON when `simd` on aarch64, else
/// scalar with `x` fastest.
#[inline(always)]
fn block_pass<D: RawDepth>(b: &Block<'_>, depth: &[D], page: PageMut<'_>, simd: bool) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if simd {
        return super::integrate_neon::block(b, depth, page);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let _ = simd;
    let (grid, params, color) = (b.grid, b.params, b.color);
    let e = tc::BLOCK_DIM;
    let bc = tc::unpack_block_key(b.key);
    let g0 = [bc[0] * e, bc[1] * e, bc[2] * e];
    let PageMut {
        tsdf,
        weight,
        mut rgbw,
    } = page;
    let (r, t) = (&b.p.sensor_from_volume.r, &b.p.sensor_from_volume.t);
    let (vs, hv) = (grid.voxel_size, grid.half_voxel);
    let mut updated = 0u64;
    let mut i = 0;
    for lz in 0..e {
        let cz = tc::voxel_axis::<StdOps>(g0[2] + lz, vs, hv);
        for ly in 0..e {
            // same bits as `xform` per voxel: x is its outermost fma
            let cy = tc::voxel_axis::<StdOps>(g0[1] + ly, vs, hv);
            let a = tc::xform_yz::<StdOps>(r, t, cy, cz);
            for lx in 0..e {
                let cx = tc::voxel_axis::<StdOps>(g0[0] + lx, vs, hv);
                let s = tc::xform_x::<StdOps>(r, a, cx);
                let (ok, uh, vh) = tc::pinhole_coords::<StdOps>(b.p, s);
                if ok
                    && let Some((d, idx)) = tc::pinhole_sample(b.p, depth, uh, vh, s[2])
                    && let Some(tsd) = tc::truncate(d, grid.trunc, grid.inv_trunc)
                {
                    let (t, w) =
                        tc::update_tsdf::<StdOps>(tsdf[i], weight[i], tsd, params.max_weight);
                    tsdf[i] = t;
                    weight[i] = w;
                    if let (Some(rgb), Some(rgbw)) = (color, rgbw.as_deref_mut()) {
                        let k = 3 * idx as usize;
                        rgbw[i] = tc::update_color::<StdOps>(
                            rgbw[i],
                            [rgb[k], rgb[k + 1], rgb[k + 2]],
                            params.max_color_weight,
                        );
                    }
                    updated += 1;
                }
                i += 1;
            }
        }
    }
    updated
}

/// Runs one step over `n` observations, validated by the caller, into
/// `index`/`pools`; `obs(s)` yields observation `s` in fold order.
pub(crate) fn integrate_step<'o>(
    index: &mut BlockIndex,
    pools: &mut Pools,
    grid: &tc::Grid,
    params: &TsdfParams,
    ws: &mut TsdfWorkspace,
    n: usize,
    obs: impl Fn(usize) -> Result<Obs<'o>, TsdfError>,
) -> Result<IntegrateStats, TsdfError> {
    let mut stats = IntegrateStats::default();
    ws.begin_step();
    // parallel only inside a pool of >1 thread (same output either way;
    // outside a pool rayon's injector would allocate)
    let simd = ws.kernel() == TsdfKernel::Simd;
    let par = simd
        && crate::parallel::current_thread_index().is_some()
        && crate::parallel::current_num_threads() > 1;
    for s in 0..n {
        let o = obs(s)?;
        let r = if par {
            touch_par(&o, grid, index, ws, &mut stats)
        } else {
            touch(&o, grid, index, ws, &mut stats)
        };
        ws.ranges.push(r);
    }
    stats.new_blocks = allocate(index, pools, params.growth, ws)?;
    index.epoch += 1;
    let epoch = index.epoch;
    for &p in ws.visible.iter().chain(ws.visible_new.iter()) {
        let m = &mut index.modified[p as usize];
        if *m != epoch {
            *m = epoch;
            stats.touched_blocks += 1;
        }
    }
    for (s, r) in ws.ranges.iter().enumerate() {
        let o = obs(s)?;
        let pass = Pass {
            obs: &o,
            grid,
            params,
            index,
            hits: &ws.visible[r.visible.0..r.visible.1],
            new: &ws.visible_new[r.new.0..r.new.1],
        };
        stats.updated_voxels += if par {
            pass.parallel(pools)?
        } else {
            pass.serial(pools, simd)?
        };
    }
    Ok(stats)
}

impl TsdfVolume {
    /// Integrates one step of observations.
    ///
    /// Allocation covers the union of the observations: every block within
    /// `± truncation` of a measured point is allocated, new blocks in
    /// ascending key order. Then each observation, in slice order, updates
    /// the voxels of the blocks it touched: `sdf = d - z`, skipped below
    /// `-truncation`, normalised and clamped to `[-1, 1]`, folded in with the
    /// running mean
    /// `t += (tsd - t) / (w + 1)`, `w = min(w + 1, max_weight)`. Colour (when
    /// enabled and given) is averaged the same way with its own cap.
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `observations` - The step's observations (pose in this volume's
    ///   frame).
    ///
    /// # Returns
    ///
    /// The step's counters.
    ///
    /// # Errors
    ///
    /// Validation errors ([`TsdfError::InvalidTransform`],
    /// [`TsdfError::SizeMismatch`], [`TsdfError::FpEnvironment`],
    /// [`TsdfError::Image`]) and [`TsdfError::PoolFull`]; on error the volume
    /// is unchanged. [`TsdfError::CorruptIndex`] reports an internal bug.
    /// `FpEnvironment` is checked on a pool's first parallel call only (see
    /// [`TsdfWorkspace`]).
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::camera::PinholeCamera;
    /// use kornia_3d::depth::DepthImage;
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_3d::tsdf::*;
    /// use kornia_image::ImageSize;
    ///
    /// let size = ImageSize { width: 32, height: 24 };
    /// let camera = PinholeCamera { fx: 30.0, fy: 30.0, cx: 15.5, cy: 11.5, ..PinholeCamera::IDENTITY };
    /// let sensor = PinholeSensor::new(&camera, size, DepthRange::new(0.1, 5.0)?)?;
    /// let depth = DepthImage::from_size_val(size, 1000u16, 1000.0)?;
    /// let mut volume = TsdfVolume::new(TsdfLayout::new(0.05, 4.0)?, TsdfParams { block_capacity: 256, ..Default::default() })?;
    /// let mut ws = TsdfWorkspace::new(TsdfKernel::Scalar);
    /// let obs = SensorObservation { sensor: &sensor, volume_from_sensor: Pose3d::IDENTITY, depth: (&depth).into(), color: None };
    /// let stats = volume.integrate(&mut ws, &[obs])?;
    /// assert!(stats.updated_voxels > 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn integrate(
        &mut self,
        ws: &mut TsdfWorkspace,
        observations: &[SensorObservation<'_>],
    ) -> Result<IntegrateStats, TsdfError> {
        check_fp_env()?;
        ws.check_workers_fp_env()?;
        // all-or-nothing: validate every observation before any mutation;
        // after that only `PoolFull` (in `allocate`, before writes) can fail
        for o in observations {
            prepare(o.sensor, &o.volume_from_sensor, o.depth, o.color)?;
        }
        let obs = |s: usize| {
            let o = &observations[s];
            prepare(o.sensor, &o.volume_from_sensor, o.depth, o.color)
        };
        let grid = self.layout.grid();
        integrate_step(
            &mut self.index,
            &mut self.pools,
            &grid,
            &self.params,
            ws,
            observations.len(),
            obs,
        )
    }
}
