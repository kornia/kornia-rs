//! TSDF kernels (kornia-3d `tsdf::cuda`): allocation, integration, raycast
//! and marching cubes. Every per-voxel and per-pixel formula is the shared
//! `tsdf_core` with [`PtxOps`], so each kernel stores the CPU path's bits.
//!
//! - Every pointer is a kernel parameter (a pointer loaded from memory
//!   loses its address space); per element, all loads before the stores.
//! - Atomics only as sets, counts and list appends: the miss
//!   set is built with CAS, its keys are then ranked, and a new block's
//!   pool index is `len + rank` (ascending key), never an atomic counter.
//! - Device-resident counts drive grid-stride loops, so no launch waits on
//!   the host.

use core::cell::Cell;
use core::slice;

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::{kernel, launch_contract, thread, warp, SharedArray};

use crate::tsdf_core::{self as tc, MeshVoxels, RawDepth, VoxelSampler};
use crate::tsdf_ops::PtxOps;

type O = PtxOps;

const T: u32 = tc::THREADS;
// `#[launch_contract]` takes a literal block
const _: () = assert!(T == 256);
const R: AtomicOrdering = AtomicOrdering::Relaxed;
const NONE: u32 = u32::MAX;
const FULL: u32 = 0xffff_ffff;
/// `depth_kind` of a `u16` depth image (else `f32`).
const DEPTH_U16: u32 = 0;
/// Cubes and owned edges of a block.
const CUBES: usize = tc::BLOCK_VOXELS;
const EDGES: usize = tc::BLOCK_EDGES;
const HOOD: usize = tc::HOOD_STRIDE;
/// Unused edge in the vertex-id table.
const NO_VERTEX: u16 = u16::MAX;

#[inline(always)]
fn gtid() -> u32 {
    thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()
}

#[inline(always)]
fn gstride() -> u32 {
    thread::gridDim_x() * thread::blockDim_x()
}

/// Warp sum of `v` added to `*counter` by lane 0; every lane must call.
#[inline(always)]
unsafe fn add_warp_sum(counter: *mut u64, v: u32) {
    let s = warp_sum(v);
    if warp::lane_id() == 0 && s != 0 {
        // SAFETY: `counter` is a live, 8-byte aligned device counter.
        unsafe { DeviceAtomicU64::from_ptr(counter).fetch_add(s as u64, R) };
    }
}

/// Warp sum of `v`, valid in lane 0.
#[inline(always)]
fn warp_sum(v: u32) -> u32 {
    let mut s = v;
    s += warp::shuffle_down_sync(FULL, s, 16);
    s += warp::shuffle_down_sync(FULL, s, 8);
    s += warp::shuffle_down_sync(FULL, s, 4);
    s += warp::shuffle_down_sync(FULL, s, 2);
    s += warp::shuffle_down_sync(FULL, s, 1);
    s
}

/// Warps per block.
const WARPS: usize = (T / 32) as usize;

/// Block-wide exclusive scan over warps: `(sum of earlier warps' totals,
/// block total)`. Every thread calls it with its warp's total; `half` holds
/// `WARPS` shared slots that no thread reads until the next barrier.
#[inline(always)]
unsafe fn block_scan(half: *mut u32, warp_total: u32) -> (u32, u32) {
    let w = (thread::threadIdx_x() / 32) as usize;
    // SAFETY: `w < WARPS` (`T` threads per block).
    unsafe {
        if warp::lane_id() == 0 {
            *half.add(w) = warp_total;
        }
        thread::sync_threads();
        let (mut before, mut total) = (0u32, 0u32);
        for k in 0..WARPS {
            let t = *half.add(k);
            before += if k < w { t } else { 0 };
            total += t;
        }
        (before, total)
    }
}

/// Block-wide exclusive scan of per-thread counts: `(sum over earlier
/// threads, block total)`; `half` as in [`block_scan`].
#[inline(always)]
unsafe fn thread_scan(half: *mut u32, v: u32, lane: u32) -> (u32, u32) {
    let mut inc = v;
    let mut d = 1;
    while d < 32 {
        let y = warp::shuffle_up_sync(FULL, inc, d);
        if lane >= d {
            inc += y;
        }
        d *= 2;
    }
    let warp_total = warp::shuffle_down_sync(FULL, inc, 31 - lane);
    // SAFETY: as `block_scan`.
    let (before, total) = unsafe { block_scan(half, warp_total) };
    (before + inc - v, total)
}

/// Owned edges and cubes per thread in `tsdf_mc_emit`.
const EDGES_PER_THREAD: u32 = (EDGES as u32).div_ceil(T);
const CUBES_PER_THREAD: u32 = (CUBES as u32).div_ceil(T);

/// `#{ i < n : a[i] < k }` of ascending `a`.
#[inline(always)]
unsafe fn lower_bound(a: *const u64, n: u32, k: u64) -> u32 {
    let (mut lo, mut hi) = (0u32, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // SAFETY: mid < n, within `a`.
        if unsafe { *a.add(mid as usize) } < k {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

// --------------------------------------------------------------- touch ----

/// Pointers and constants of one observation's touch pass.
#[derive(Clone, Copy)]
struct Touch {
    keys: *const u64,
    vals: *const u32,
    log2_cap: u32,
    mark: *mut u32,
    obs_mark: u32,
    miss_keys: *mut u64,
    log2_miss: u32,
    miss_mark: *mut u32,
    miss_list: *mut u32,
    hits: *mut u32,
    news: *mut u32,
    list_counts: *mut u32,
    counters: *mut u64,
}

impl Touch {
    /// Adds `key` to the observation's touched set: a hit appends its pool
    /// to `hits` once, a miss joins the step's miss set (CAS) and appends
    /// its slot to `news` once.
    #[inline(always)]
    unsafe fn key(&self, key: u64) {
        // SAFETY (whole fn): every index is a slot of its table or a pool
        // of the index (hash values), and the lists hold one entry per pool
        // or miss slot (marks make each append unique).
        unsafe {
            let keys = self.keys;
            if let Some(s) = tc::hash_find(self.log2_cap, key, |i| *keys.add(i)) {
                let p = *self.vals.add(s);
                // most keys are already marked by a neighbouring pixel: a
                // load skips the contended atomic
                let mp = self.mark.add(p as usize);
                if mp.read_volatile() != self.obs_mark
                    && DeviceAtomicU32::from_ptr(mp).swap(self.obs_mark, R) != self.obs_mark
                {
                    let pos = DeviceAtomicU32::from_ptr(self.list_counts).fetch_add(1, R);
                    *self.hits.add(pos as usize) = p;
                }
                return;
            }
            let mask = (1usize << self.log2_miss) - 1;
            let mut i = tc::hash_slot(key, self.log2_miss);
            let mut slot = NONE;
            let mut probes = 0usize;
            while probes <= mask {
                let cell = DeviceAtomicU64::from_ptr(self.miss_keys.add(i));
                let seen = self.miss_keys.add(i).read_volatile();
                if seen == key {
                    slot = i as u32;
                    break;
                }
                if seen != tc::EMPTY_KEY {
                    i = (i + 1) & mask;
                    probes += 1;
                    continue;
                }
                match cell.compare_exchange(tc::EMPTY_KEY, key, R, R) {
                    Ok(_) => {
                        let at = DeviceAtomicU64::from_ptr(self.counters.add(tc::SC_MISSES))
                            .fetch_add(1, R);
                        *self.miss_list.add(at as usize) = i as u32;
                        slot = i as u32;
                        break;
                    }
                    Err(k) if k == key => {
                        slot = i as u32;
                        break;
                    }
                    Err(_) => i = (i + 1) & mask,
                }
                probes += 1;
            }
            if slot == NONE {
                DeviceAtomicU64::from_ptr(self.counters.add(tc::SC_ABORT))
                    .fetch_or(tc::ABORT_MISS_SET, R);
                return;
            }
            let mp = self.miss_mark.add(slot as usize);
            if mp.read_volatile() != self.obs_mark
                && DeviceAtomicU32::from_ptr(mp).swap(self.obs_mark, R) != self.obs_mark
            {
                let pos = DeviceAtomicU32::from_ptr(self.list_counts.add(1)).fetch_add(1, R);
                *self.news.add(pos as usize) = slot;
            }
        }
    }

    /// Touches every block of the box `lo..=hi`.
    #[inline(always)]
    unsafe fn block_box(&self, lo: [i32; 3], hi: [i32; 3]) {
        let mut x = lo[0];
        while x <= hi[0] {
            let mut y = lo[1];
            while y <= hi[1] {
                let mut z = lo[2];
                while z <= hi[2] {
                    // SAFETY: see `key`.
                    unsafe { self.key(tc::pack_block_key([x, y, z])) };
                    z += 1;
                }
                y += 1;
            }
            x += 1;
        }
    }
}

/// A touch box as three shuffle words: the low corner's key and its extent
/// (`BOX_VALID` set), or all zero for no box.
#[inline(always)]
fn box_words(b: Option<([i32; 3], [i32; 3])>) -> [u32; 3] {
    match b {
        Some((lo, hi)) => {
            let k = tc::pack_block_key(lo);
            let ext = (hi[0] - lo[0]) as u32
                | ((hi[1] - lo[1]) as u32) << 8
                | ((hi[2] - lo[2]) as u32) << 16
                | BOX_VALID;
            [k as u32, (k >> 32) as u32, ext]
        }
        None => [0; 3],
    }
}

/// Marks a [`box_words`] extent word that holds a box.
const BOX_VALID: u32 = 1 << 31;

/// Depth sample `i` in metres (`depth_kind` picks `u16` or `f32`).
#[inline(always)]
unsafe fn depth_metres(
    depth: *const u8,
    kind: u32,
    i: u32,
    mpu: f32,
    lo: f32,
    hi: f32,
) -> Option<f32> {
    // SAFETY: `i` indexes the depth image the launcher sized.
    unsafe {
        if kind == DEPTH_U16 {
            (*(depth as *const u16).add(i as usize)).metres(mpu, lo, hi)
        } else {
            (*(depth as *const f32).add(i as usize)).metres(mpu, lo, hi)
        }
    }
}

/// Touch pass of one pinhole observation: every
/// block within `± trunc` of a kept depth sample joins the observation's
/// visible list (hits) or the step's miss set.
///
/// # Safety
///
/// `depth` holds `width * height` samples of `depth_kind`; `keys`/`vals`
/// are the block hash of `2^log2_cap` slots, `mark` one entry per pool;
/// `miss_keys`, `miss_mark`, `miss_list` hold `2^log2_miss` entries; `hits`
/// the index capacity, `news` `2^log2_miss` entries; `list_counts` 2,
/// `counters` `SC_LEN`.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_touch_pinhole(
    st: tc::StepParams,
    p: tc::PinholeParams,
    depth: *const u8,
    depth_kind: u32,
    keys: *const u64,
    vals: *const u32,
    mark: *mut u32,
    obs_mark: u32,
    miss_keys: *mut u64,
    miss_mark: *mut u32,
    miss_list: *mut u32,
    hits: *mut u32,
    news: *mut u32,
    list_counts: *mut u32,
    counters: *mut u64,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let t = Touch {
            keys,
            vals,
            log2_cap: st.log2_cap,
            mark,
            obs_mark,
            miss_keys,
            log2_miss: st.log2_miss,
            miss_mark,
            miss_list,
            hits,
            news,
            list_counts,
            counters,
        };
        let n = p.width * p.height;
        let (mut valid, mut oor) = (0u32, 0u32);
        let lane = warp::lane_id();
        // warp-uniform trip count: every lane reaches the shuffles
        let mut base = gtid() - lane;
        while base < n {
            let i = base + lane;
            let mut b = None;
            if i < n
                && let Some(d) = depth_metres(depth, depth_kind, i, p.mpu, p.range_min, p.range_max)
            {
                valid += 1;
                let ps = tc::pinhole_point(&p, i % p.width, i / p.width, d);
                let v = &p.volume_from_sensor;
                b = tc::touch_box(tc::xform::<O>(&v.r, &v.t, ps), &st.grid);
                if b.is_none() {
                    oor += 1;
                }
            }
            // a box equal to the previous lane's is touched by that lane
            let w = box_words(b);
            let prev = [
                warp::shuffle_up_sync(FULL, w[0], 1),
                warp::shuffle_up_sync(FULL, w[1], 1),
                warp::shuffle_up_sync(FULL, w[2], 1),
            ];
            if let Some((lo, hi)) = b
                && (lane == 0 || prev[0] != w[0] || prev[1] != w[1] || prev[2] != w[2])
            {
                t.block_box(lo, hi);
            }
            base += gstride();
        }
        add_warp_sum(counters.add(tc::SC_VALID), valid);
        add_warp_sum(counters.add(tc::SC_OUT_OF_RANGE), oor);
    }
}

// ---------------------------------------------------------- allocation ----

/// Linear-probe CAS insert of a key absent from the table, from slot `i`
/// (`mask + 1` slots); `None` when a full cycle finds no free slot.
#[inline(always)]
unsafe fn hash_insert(keys: *mut u64, mask: usize, mut i: usize, key: u64) -> Option<usize> {
    let mut probes = 0usize;
    while probes <= mask {
        // SAFETY: `i <= mask`, a slot of the table.
        let cell = unsafe { DeviceAtomicU64::from_ptr(keys.add(i)) };
        if cell.compare_exchange(tc::EMPTY_KEY, key, R, R).is_ok() {
            return Some(i);
        }
        i = (i + 1) & mask;
        probes += 1;
    }
    None
}

/// Sets `ABORT_HASH_FULL` in the abort word `*abort`.
#[inline(always)]
unsafe fn hash_full(abort: *mut u64) {
    // SAFETY: `abort` is a live, 8-byte aligned device word.
    unsafe { DeviceAtomicU64::from_ptr(abort).fetch_or(tc::ABORT_HASH_FULL, R) };
}

/// Ranks the step's misses: `new_keys[rank] = key` and `miss_rank[slot] =
/// rank`, `rank = #{ misses < key }` (keys are distinct, so ranks are a
/// permutation in ascending key order). Sets `ABORT_POOL_FULL` instead when
/// the misses do not fit the pool.
///
/// # Safety
///
/// `miss_keys`/`miss_rank` hold `2^log2_miss` entries, `miss_list` and
/// `new_keys` as many; `counters` `SC_LEN`.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_rank_misses(
    st: tc::StepParams,
    miss_keys: *const u64,
    miss_list: *const u32,
    miss_rank: *mut u32,
    new_keys: *mut u64,
    counters: *mut u64,
) {
    static mut TILE: SharedArray<u64, 256> = SharedArray::UNINIT;
    // SAFETY: the launcher upholds the layout above; TILE indices < T.
    unsafe {
        if *counters.add(tc::SC_ABORT) != 0 {
            return;
        }
        let m = *counters.add(tc::SC_MISSES);
        if st.len as u64 + m > st.index_cap as u64 || st.pages as u64 + m > st.arena_cap as u64 {
            if gtid() == 0 {
                DeviceAtomicU64::from_ptr(counters.add(tc::SC_ABORT))
                    .fetch_or(tc::ABORT_POOL_FULL, R);
            }
            return;
        }
        let m = m as u32;
        let tid = thread::threadIdx_x();
        let mut base = thread::blockIdx_x() * T;
        while base < m {
            let i = base + tid;
            let (key, slot) = if i < m {
                let s = *miss_list.add(i as usize);
                (*miss_keys.add(s as usize), s)
            } else {
                (tc::EMPTY_KEY, 0)
            };
            let mut rank = 0u32;
            let mut t0 = 0u32;
            while t0 < m {
                let j = t0 + tid;
                TILE[tid as usize] = if j < m {
                    *miss_keys.add(*miss_list.add(j as usize) as usize)
                } else {
                    tc::EMPTY_KEY
                };
                thread::sync_threads();
                let cnt = if m - t0 < T { m - t0 } else { T };
                let mut k = 0u32;
                while k < cnt {
                    rank += (TILE[k as usize] < key) as u32;
                    k += 1;
                }
                thread::sync_threads();
                t0 += T;
            }
            if i < m {
                *new_keys.add(rank as usize) = key;
                *miss_rank.add(slot as usize) = rank;
            }
            base += thread::gridDim_x() * T;
        }
    }
}

/// Allocates the ranked misses: pool `len + r` gets key `new_keys[r]`,
/// page `pages + r`, cleared epochs, and a hash entry (CAS insert; slots
/// may differ from the CPU's, lookups do not). Sets `ABORT_HASH_FULL` if
/// an insert finds no free slot (the launcher sizes the table at least
/// twice the capacity, so never in practice).
///
/// # Safety
///
/// `keys`/`vals` hold `2^log2_cap` slots, the pool arrays `index_cap`
/// entries; `counters` `SC_LEN`.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_assign_misses(
    st: tc::StepParams,
    new_keys: *const u64,
    keys: *mut u64,
    vals: *mut u32,
    pool_keys: *mut u64,
    pages: *mut u32,
    modified: *mut u64,
    mark: *mut u32,
    counters: *mut u64,
) {
    // SAFETY: the launcher upholds the layout above; the rank kernel
    // checked `len + m <= index_cap` and `pages + m <= arena_cap`.
    unsafe {
        if *counters.add(tc::SC_ABORT) != 0 {
            return;
        }
        let m = *counters.add(tc::SC_MISSES) as u32;
        let mask = (1usize << st.log2_cap) - 1;
        let mut r = gtid();
        while r < m {
            let key = *new_keys.add(r as usize);
            let pool = (st.len + r) as usize;
            *pool_keys.add(pool) = key;
            *pages.add(pool) = st.pages + r;
            *modified.add(pool) = 0;
            *mark.add(pool) = 0;
            match hash_insert(keys, mask, tc::hash_slot(key, st.log2_cap), key) {
                Some(i) => *vals.add(i) = pool as u32,
                None => hash_full(counters.add(tc::SC_ABORT)),
            }
            r += gstride();
        }
    }
}

/// Merges the ranked misses into the ascending `(key, pool)` list:
/// `old` (`len` entries) and `new_keys` (pools `len + r`) into `out`.
/// A no-op without misses (the host then keeps the old list).
///
/// # Safety
///
/// `old_*` hold `len`, `new_keys` the misses, `out_*` `len + misses`
/// entries; `counters` `SC_LEN`.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_merge_keys(
    st: tc::StepParams,
    new_keys: *const u64,
    old_keys: *const u64,
    old_pools: *const u32,
    out_keys: *mut u64,
    out_pools: *mut u32,
    counters: *const u64,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        if *counters.add(tc::SC_ABORT) != 0 {
            return;
        }
        let m = *counters.add(tc::SC_MISSES) as u32;
        if m == 0 {
            return;
        }
        let n = st.len;
        let mut i = gtid();
        while i < n + m {
            if i < n {
                let k = *old_keys.add(i as usize);
                let at = (i + lower_bound(new_keys, m, k)) as usize;
                *out_keys.add(at) = k;
                *out_pools.add(at) = *old_pools.add(i as usize);
            } else {
                let r = i - n;
                let k = *new_keys.add(r as usize);
                let at = (r + lower_bound(old_keys, n, k)) as usize;
                *out_keys.add(at) = k;
                *out_pools.add(at) = n + r;
            }
            i += gstride();
        }
    }
}

/// Rebuilds a block hash from `pool_keys` (`len` pools) into cleared
/// `keys`/`vals` (a grown table); sets `ABORT_HASH_FULL` in `*abort` if an
/// insert finds no free slot.
///
/// # Safety
///
/// `keys`/`vals` hold `2^log2_cap` slots, all `EMPTY_KEY`; `pool_keys`
/// `len` entries; `abort` one word.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_rehash(
    keys: *mut u64,
    vals: *mut u32,
    log2_cap: u32,
    pool_keys: *const u64,
    len: u32,
    abort: *mut u64,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let mask = (1usize << log2_cap) - 1;
        let mut p = gtid();
        while p < len {
            let key = *pool_keys.add(p as usize);
            match hash_insert(keys, mask, tc::hash_slot(key, log2_cap), key) {
                Some(i) => *vals.add(i) = p,
                None => hash_full(abort),
            }
            p += gstride();
        }
    }
}

// ----------------------------------------------------------- integrate ----

/// Pointers of one observation's update pass.
#[derive(Clone, Copy)]
struct Pass {
    tsdf: *mut f32,
    weight: *mut u16,
    rgbw: *mut u32,
    color: *const u8,
    pool_keys: *const u64,
    pages: *const u32,
    hits: *const u32,
    news: *const u32,
    list_counts: *const u32,
    miss_rank: *const u32,
    modified: *mut u64,
    counters: *mut u64,
}

impl Pass {
    /// Updates every voxel of the observation's visible blocks (one block
    /// per thread block, grid-stride), `sdf(centre)` giving the signed
    /// distance and pixel of a voxel centre.
    #[inline(always)]
    unsafe fn run(&self, st: &tc::StepParams, sdf: impl Fn([f32; 3]) -> Option<(f32, u32)>) {
        // SAFETY (whole fn): list entries are pools of the index (`len +
        // rank` for new ones), pages are within the pools, pixel indices
        // come from the gated projection, so every access is in bounds.
        unsafe {
            if *self.counters.add(tc::SC_ABORT) != 0 {
                return;
            }
            let g = &st.grid;
            let voxels = tc::BLOCK_VOXELS as u32;
            let nh = *self.list_counts;
            let total = nh + *self.list_counts.add(1);
            let tid = thread::threadIdx_x();
            let (mut updated, mut touched) = (0u32, 0u32);
            let mut e = thread::blockIdx_x();
            while e < total {
                let pool = if e < nh {
                    *self.hits.add(e as usize)
                } else {
                    st.len
                        + *self
                            .miss_rank
                            .add(*self.news.add((e - nh) as usize) as usize)
                } as usize;
                if tid == 0
                    && DeviceAtomicU64::from_ptr(self.modified.add(pool)).swap(st.epoch, R)
                        != st.epoch
                {
                    touched += 1;
                }
                let origin = tc::block_origin(*self.pool_keys.add(pool));
                let base = (*self.pages.add(pool) * voxels) as usize;
                let mut v = tid;
                while v < voxels {
                    let l = tc::local_coords(v);
                    let gv = [origin[0] + l[0], origin[1] + l[1], origin[2] + l[2]];
                    let c = tc::voxel_centre::<O>(gv, g.voxel_size, g.half_voxel);
                    if let Some((d, idx)) = sdf(c) {
                        if let Some(tsd) = tc::truncate(d, g.trunc, g.inv_trunc) {
                            let i = base + v as usize;
                            let old = *self.tsdf.add(i);
                            let w0 = *self.weight.add(i);
                            let colour = !self.color.is_null();
                            let (s0, rgb) = if colour {
                                let k = 3 * idx as usize;
                                (
                                    *self.rgbw.add(i),
                                    [
                                        *self.color.add(k),
                                        *self.color.add(k + 1),
                                        *self.color.add(k + 2),
                                    ],
                                )
                            } else {
                                (0, [0; 3])
                            };
                            let (t, w) = tc::update_tsdf::<O>(old, w0, tsd, st.max_weight as u16);
                            *self.tsdf.add(i) = t;
                            *self.weight.add(i) = w;
                            if colour {
                                *self.rgbw.add(i) =
                                    tc::update_color::<O>(s0, rgb, st.max_color_weight as u8);
                            }
                            updated += 1;
                        }
                    }
                    v += T;
                }
                e += thread::gridDim_x();
            }
            add_warp_sum(self.counters.add(tc::SC_UPDATED), updated);
            add_warp_sum(self.counters.add(tc::SC_TOUCHED), touched);
        }
    }
}

/// Update pass of one pinhole observation over its
/// visible blocks: `hits` then `news` (miss slots, pool `len + rank`).
/// `color` is null without colour.
///
/// # Safety
///
/// As the touch pass; pools hold `arena_cap * B³` voxels (`rgbw` too when
/// `color` is not null), `color` `3 * width * height` bytes.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_integrate_pinhole(
    st: tc::StepParams,
    p: tc::PinholeParams,
    depth: *const u8,
    depth_kind: u32,
    color: *const u8,
    tsdf: *mut f32,
    weight: *mut u16,
    rgbw: *mut u32,
    pool_keys: *const u64,
    pages: *const u32,
    hits: *const u32,
    news: *const u32,
    list_counts: *const u32,
    miss_rank: *const u32,
    modified: *mut u64,
    counters: *mut u64,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let pass = Pass {
            tsdf,
            weight,
            rgbw,
            color,
            pool_keys,
            pages,
            hits,
            news,
            list_counts,
            miss_rank,
            modified,
            counters,
        };
        let n = (p.width * p.height) as usize;
        if depth_kind == DEPTH_U16 {
            let d = slice::from_raw_parts(depth as *const u16, n);
            pass.run(&st, |c| tc::pinhole_sdf::<O, u16>(&p, d, c));
        } else {
            let d = slice::from_raw_parts(depth as *const f32, n);
            pass.run(&st, |c| tc::pinhole_sdf::<O, f32>(&p, d, c));
        }
    }
}

// ------------------------------------------------------------- raycast ----

/// One volume's voxels for the raycast: its hash, page table and the pools.
/// `last` caches the most recent block lookup `(key, page base)`, `NONE`
/// base for an unallocated block: a ray takes several samples per block.
struct View {
    keys: *const u64,
    vals: *const u32,
    log2_cap: u32,
    pages: *const u32,
    tsdf: *const f32,
    weight: *const u16,
    last: Cell<(u64, u32)>,
}

impl View {
    /// Pool offset of voxel `g`, `None` when its block is unallocated.
    #[inline(always)]
    unsafe fn slot(&self, g: [i32; 3]) -> Option<usize> {
        let l = tc::BLOCK_LOG2;
        let key = tc::pack_block_key([g[0] >> l, g[1] >> l, g[2] >> l]);
        let (k, b) = self.last.get();
        let base = if k == key {
            b
        } else {
            let keys = self.keys;
            // SAFETY: slots come from the hash, pages from the table.
            let b = unsafe {
                match tc::hash_find(self.log2_cap, key, |i| *keys.add(i)) {
                    Some(s) => *self.pages.add(*self.vals.add(s) as usize) << (3 * l),
                    None => NONE,
                }
            };
            self.last.set((key, b));
            b
        };
        if base == NONE {
            return None;
        }
        let m = (1 << l) - 1;
        Some(base as usize + tc::local_index([g[0] & m, g[1] & m, g[2] & m]))
    }
}

impl VoxelSampler for View {
    #[inline(always)]
    fn sample(&self, g: [i32; 3]) -> Option<(f32, u16)> {
        // SAFETY: `slot` is within the pools.
        unsafe {
            let i = self.slot(g)?;
            Some((*self.tsdf.add(i), *self.weight.add(i)))
        }
    }
}

/// Range map of `nviews` views on a `width x height` image
/// ([`tc::block_range`]): one thread per hash slot of each view, merged with
/// atomic max into `tiles` (zeroed by the launcher).
///
/// # Safety
///
/// As [`tsdf_raycast`] for the views and hash, `nviews * hash_stride`
/// fits a `u32`; `tiles` holds the `2 * tiles_x * tiles_y` words of
/// [`tc::range_tiles`].
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_ray_range(
    views: *const tc::RaycastParams,
    view_headers: *const u32,
    nviews: u32,
    keys: *const u64,
    hash_stride: u32,
    width: u32,
    height: u32,
    tiles: *mut u32,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let tw = tc::range_tiles(width, height).0;
        let n = nviews * hash_stride;
        let mut i = gtid();
        while i < n {
            let (v, slot) = (i / hash_stride, i % hash_stride);
            let h = *view_headers.add(v as usize) as usize;
            let key = *keys.add(h * hash_stride as usize + slot as usize);
            if key != tc::EMPTY_KEY {
                let rp = *views.add(v as usize);
                if let Some((r, e)) = tc::block_range::<O>(&rp, key, width, height) {
                    let mut ty = r[1];
                    while ty <= r[3] {
                        let mut tx = r[0];
                        while tx <= r[2] {
                            let t = tiles.add(tc::range_tile_index(
                                tx * tc::RANGE_TILE,
                                ty * tc::RANGE_TILE,
                                tw,
                            ));
                            DeviceAtomicU32::from_ptr(t).fetch_max(e[0], R);
                            DeviceAtomicU32::from_ptr(t.add(1)).fetch_max(e[1], R);
                            tx += 1;
                        }
                        ty += 1;
                    }
                }
            }
            i += gstride();
        }
    }
}

/// Raycasts `nviews` volumes (submaps) into one pinhole view: per pixel
/// each view marches with its own parameters over its tile's span of the
/// range map `tiles` ([`tsdf_ray_range`]), the smallest hit `z` wins (the
/// lower view on a tie). A miss writes zeros.
/// `view_headers[v]` is the header (hash and page-table block) of view
/// `v`; `out_depth`/`out_colors` may be null.
///
/// # Safety
///
/// `views`/`view_headers` hold `nviews` entries; header `h`'s hash is at
/// `keys/vals + h * hash_stride` (`2^log2_cap` slots), its page table at
/// `pages + h * pool_stride`; `tiles` is the range map
/// [`tsdf_ray_range`] wrote for this image; outputs hold `width * height`
/// pixels (3 values each for vertices, normals and colours).
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_raycast(
    views: *const tc::RaycastParams,
    view_headers: *const u32,
    nviews: u32,
    keys: *const u64,
    vals: *const u32,
    hash_stride: u32,
    log2_cap: u32,
    pages: *const u32,
    pool_stride: u32,
    tsdf: *const f32,
    weight: *const u16,
    rgbw: *const u32,
    width: u32,
    height: u32,
    tiles: *const u32,
    out_depth: *mut f32,
    out_vertices: *mut f32,
    out_normals: *mut f32,
    out_colors: *mut u8,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let view = |v: u32| {
            let h = *view_headers.add(v as usize) as usize;
            View {
                keys: keys.add(h * hash_stride as usize),
                vals: vals.add(h * hash_stride as usize),
                log2_cap,
                pages: pages.add(h * pool_stride as usize),
                tsdf,
                weight,
                last: Cell::new((tc::EMPTY_KEY, NONE)),
            }
        };
        let n = width * height;
        let tw = tc::range_tiles(width, height).0;
        let mut i = gtid();
        while i < n {
            let (px, py) = (i % width, i / width);
            let t = tc::range_tile_index(px, py, tw);
            let e = [*tiles.add(t), *tiles.add(t + 1)];
            let mut best: Option<(tc::RayHit, u32)> = None;
            let mut v = 0u32;
            while v < nviews {
                let rp = *views.add(v as usize);
                let hit = match tc::tile_span::<O>(&rp, e) {
                    Some((z0, z1)) => {
                        tc::raycast_pixel_span::<O, View>(&rp, &view(v), px, py, z0, z1)
                    }
                    None => None,
                };
                if let Some(h) = hit {
                    let better = match &best {
                        Some((b, _)) => h.z < b.z,
                        None => true,
                    };
                    if better {
                        best = Some((h, v));
                    }
                }
                v += 1;
            }
            let (z, vert, norm) = match &best {
                Some((h, _)) => (h.z, h.vertex, h.normal),
                None => (0.0, [0.0; 3], [0.0; 3]),
            };
            let mut rgb = [0u8; 3];
            if !out_colors.is_null() {
                if let Some((h, v)) = &best {
                    let rp = *views.add(*v as usize);
                    if let Some(g) = tc::voxel_from_point(h.point, rp.inv_voxel) {
                        let vw = view(*v);
                        if let Some(s) = vw.slot(g) {
                            if *weight.add(s) as u32 >= rp.weight_threshold {
                                rgb = tc::unpack_rgb(*rgbw.add(s));
                            }
                        }
                    }
                }
            }
            let k = 3 * i as usize;
            if !out_depth.is_null() {
                *out_depth.add(i as usize) = z;
            }
            *out_vertices.add(k) = vert[0];
            *out_vertices.add(k + 1) = vert[1];
            *out_vertices.add(k + 2) = vert[2];
            *out_normals.add(k) = norm[0];
            *out_normals.add(k + 1) = norm[1];
            *out_normals.add(k + 2) = norm[2];
            if !out_colors.is_null() {
                *out_colors.add(k) = rgb[0];
                *out_colors.add(k + 1) = rgb[1];
                *out_colors.add(k + 2) = rgb[2];
            }
            i += gstride();
        }
    }
}

// ------------------------------------------------------ marching cubes ----

/// The voxels `[-1, B + 1]^3` around one block: its 27 neighbour blocks'
/// pool offsets (`NONE` = unallocated, read in place from shared memory: a
/// copy indexed at runtime would live on the stack) and the pools.
#[derive(Clone, Copy)]
struct Hood {
    bases: *const u32,
    tsdf: *const f32,
    weight: *const u16,
    rgbw: *const u32,
    threshold: u32,
}

impl Hood {
    #[inline(always)]
    fn slot(&self, v: [i32; 3]) -> Option<usize> {
        let l = tc::BLOCK_LOG2;
        let ni = ((v[0] >> l) + 1) + 3 * (((v[1] >> l) + 1) + 3 * ((v[2] >> l) + 1));
        // SAFETY: `bases` holds 27 entries and `ni < 27` for `v` in
        // `[-B, 2B)^3`.
        let b = unsafe { *self.bases.add(ni as usize) };
        if b == NONE {
            return None;
        }
        let m = (1 << l) - 1;
        Some(b as usize + tc::local_index([v[0] & m, v[1] & m, v[2] & m]))
    }
}

/// Configuration of the cube with min corner `l0`, as the CPU mesher.
#[inline(always)]
fn cube_conf<G: MeshVoxels>(g: &G, l0: [i32; 3]) -> usize {
    tc::cube_index_with(|c| {
        let o = tc::CORNER[c];
        g.value([l0[0] + o[0], l0[1] + o[1], l0[2] + o[2]])
    })
}

/// Side of the staged neighbourhood: local voxels `[-1, B + 1]` per axis,
/// what cubes, edge ends and their gradients read (an owned edge starts at
/// most at `B - 1` along its axis, as `tc::EDGE_OWNER`).
const TILE_SIDE: i32 = tc::BLOCK_DIM + 3;
const TILE_LEN: usize = (TILE_SIDE * TILE_SIDE * TILE_SIDE) as usize;
/// A staged voxel below the weight threshold or unallocated (a NaN; stored
/// values are finite).
const TILE_INVALID: u32 = u32::MAX;

/// Stages the values of the block's neighbourhood into `tile`; every
/// thread calls, a barrier must follow.
#[inline(always)]
unsafe fn stage_tile(hood: &Hood, tile: *mut u32) {
    let mut i = thread::threadIdx_x() as i32;
    while i < TILE_LEN as i32 {
        let v = [
            i % TILE_SIDE - 1,
            (i / TILE_SIDE) % TILE_SIDE - 1,
            i / (TILE_SIDE * TILE_SIDE) - 1,
        ];
        // both loads unconditional, so they overlap
        let bits = match hood.slot(v) {
            // SAFETY: `slot` is within the pools.
            Some(k) => unsafe {
                let (w, f) = (*hood.weight.add(k), *hood.tsdf.add(k));
                if w as u32 >= hood.threshold {
                    f.to_bits()
                } else {
                    TILE_INVALID
                }
            },
            None => TILE_INVALID,
        };
        // SAFETY: `i < TILE_LEN`, within the tile.
        unsafe { *tile.add(i as usize) = bits };
        i += T as i32;
    }
}

/// [`Hood`] with its values read from the staged tile.
struct TileHood<'a> {
    hood: &'a Hood,
    tile: *const u32,
}

impl MeshVoxels for TileHood<'_> {
    #[inline(always)]
    fn value(&self, v: [i32; 3]) -> Option<f32> {
        let (x, y, z) = (v[0] + 1, v[1] + 1, v[2] + 1);
        let i = (x + TILE_SIDE * (y + TILE_SIDE * z)) as usize;
        // SAFETY: the mesher reads local voxels in `[-1, B + 1]^3` only (see
        // `TILE_SIDE`), inside the tile.
        let bits = unsafe { *self.tile.add(i) };
        (bits != TILE_INVALID).then(|| f32::from_bits(bits))
    }

    #[inline(always)]
    fn rgb(&self, v: [i32; 3]) -> [u8; 3] {
        self.hood.rgb(v)
    }
}

impl MeshVoxels for Hood {
    #[inline(always)]
    fn value(&self, v: [i32; 3]) -> Option<f32> {
        let i = self.slot(v)?;
        // SAFETY: `slot` is within the pools.
        unsafe { (*self.weight.add(i) as u32 >= self.threshold).then(|| *self.tsdf.add(i)) }
    }

    #[inline(always)]
    fn rgb(&self, v: [i32; 3]) -> [u8; 3] {
        match self.slot(v) {
            // SAFETY: `slot` is within the pools; `rgbw` is set with colours.
            Some(i) if !self.rgbw.is_null() => tc::unpack_rgb(unsafe { *self.rgbw.add(i) }),
            _ => [0; 3],
        }
    }
}

/// `(owner, axis)` of block edge `e` (inverse of `edge_key`).
#[inline(always)]
fn edge_of(e: u32) -> ([i32; 3], u32) {
    let q = e / 3;
    let s = tc::BLOCK_DIM as u32 + 1;
    (
        [(q % s) as i32, ((q / s) % s) as i32, (q / (s * s)) as i32],
        e % 3,
    )
}

/// Pool offset of the block `key + d` for `d = neighbour i` of `{-1, 0, 1}^3`
/// (x fastest), `NONE` when unallocated.
#[inline(always)]
unsafe fn neighbour_base(
    keys: *const u64,
    vals: *const u32,
    log2_cap: u32,
    pages: *const u32,
    key: u64,
    i: u32,
) -> u32 {
    let d = [
        (i % 3) as i32 - 1,
        ((i / 3) % 3) as i32 - 1,
        (i / 9) as i32 - 1,
    ];
    let Some(nk) = tc::neighbour_key(tc::unpack_block_key(key), d) else {
        return NONE;
    };
    // SAFETY: slots and pools come from the hash, pages from the table.
    unsafe {
        match tc::hash_find(log2_cap, nk, |s| *keys.add(s)) {
            Some(s) => *pages.add(*vals.add(s) as usize) << (3 * tc::BLOCK_LOG2),
            None => NONE,
        }
    }
}

/// Per listed block: vertex and triangle counts of its mesh, for the
/// host's prefix sum.
///
/// # Safety
///
/// `list` holds `n` pools of the index; `out_nv`/`out_nt` `n` entries,
/// `out_bases` `n * HOOD_STRIDE`, `out_conf` `n * BLOCK_VOXELS`, kept for
/// [`tsdf_mc_emit`]; hash, page table and pools as in the raycast (one
/// header).
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_mc_count(
    mp: *const tc::MeshParamsDev,
    keys: *const u64,
    vals: *const u32,
    pages: *const u32,
    pool_keys: *const u64,
    tsdf: *const f32,
    weight: *const u16,
    list: *const u32,
    n: u32,
    out_nv: *mut u32,
    out_nt: *mut u32,
    out_bases: *mut u32,
    out_conf: *mut u8,
) {
    static mut BASES: SharedArray<u32, HOOD> = SharedArray::UNINIT;
    static mut CONF: SharedArray<u8, CUBES> = SharedArray::UNINIT;
    static mut WSUM: SharedArray<u32, 16> = SharedArray::UNINIT;
    // SAFETY: the launcher upholds the layout above; shared indices are
    // below their sizes (8 warps).
    unsafe {
        let p = *mp;
        let bases = SharedArray::as_raw_mut_ptr(&raw mut BASES);
        let (cubes, edges) = (CUBES as u32, EDGES as u32);
        let tid = thread::threadIdx_x();
        let mut e = thread::blockIdx_x();
        while e < n {
            let pool = *list.add(e as usize) as usize;
            let key = *pool_keys.add(pool);
            if tid < 27 {
                let b = neighbour_base(keys, vals, p.log2_cap, pages, key, tid);
                *bases.add(tid as usize) = b;
                *out_bases.add(e as usize * tc::HOOD_STRIDE + tid as usize) = b;
            }
            thread::sync_threads();
            let hood = Hood {
                bases: bases.cast_const(),
                tsdf,
                weight,
                rgbw: core::ptr::null(),
                threshold: p.weight_threshold,
            };
            let mut nt = 0u32;
            let mut c = tid;
            while c < cubes {
                let conf = cube_conf(&hood, tc::local_coords(c));
                CONF[c as usize] = conf as u8;
                *out_conf.add(e as usize * CUBES + c as usize) = conf as u8;
                nt += tc::tri_count(conf);
                c += T;
            }
            let w = (tid / 32) as usize;
            let snt = warp_sum(nt);
            if warp::lane_id() == 0 {
                WSUM[8 + w] = snt;
            }
            thread::sync_threads();
            let mut tt = 0u32;
            for k in 0..8 {
                tt += WSUM[8 + k];
            }
            // a vertex lies on an edge some triangle uses: none without them
            let mut nv = 0u32;
            if tt != 0 {
                let conf_at = |l: [i32; 3]| CONF[tc::local_index(l)] as usize;
                let mut ei = tid;
                while ei < edges {
                    let (o, axis) = edge_of(ei);
                    nv += tc::edge_used(o, axis, conf_at) as u32;
                    ei += T;
                }
            }
            let snv = warp_sum(nv);
            if warp::lane_id() == 0 {
                WSUM[w] = snv;
            }
            thread::sync_threads();
            if tid == 0 {
                let mut tv = 0u32;
                for k in 0..8 {
                    tv += WSUM[k];
                }
                *out_nv.add(e as usize) = tv;
                *out_nt.add(e as usize) = tt;
            }
            thread::sync_threads();
            e += thread::gridDim_x();
        }
    }
}

/// Per live block `e = live[j]`, `j < n`: writes its mesh at
/// `v_off[e]`/`t_off[e]` (vertices in ascending edge index, triangles in
/// cube then table order, wound `(i0, i2, i1)`), indices global
/// (`index_base + v_off + local`) or block-local.
/// Normals and colours are written when `mp` asks for them.
///
/// # Safety
///
/// `in_bases`/`in_conf` as [`tsdf_mc_count`] left them for `list`, the
/// pools as there; `live` holds `n` indices into `list`; outputs
/// hold the counted vertices (3 values each) and triangles (3 indices) at
/// the given offsets; `rgbw` is null unless colours are requested.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_mc_emit(
    mp: *const tc::MeshParamsDev,
    pool_keys: *const u64,
    tsdf: *const f32,
    weight: *const u16,
    rgbw: *const u32,
    list: *const u32,
    live: *const u32,
    n: u32,
    v_off: *const u64,
    t_off: *const u64,
    out_vertices: *mut f32,
    out_normals: *mut f32,
    out_colors: *mut u8,
    out_triangles: *mut u32,
    in_bases: *const u32,
    in_conf: *const u8,
) {
    static mut BASES: SharedArray<u32, HOOD> = SharedArray::UNINIT;
    static mut CONF: SharedArray<u8, CUBES> = SharedArray::UNINIT;
    static mut IDS: SharedArray<u16, EDGES> = SharedArray::UNINIT;
    static mut VLIST: SharedArray<u16, EDGES> = SharedArray::UNINIT;
    static mut WSUM: SharedArray<u32, 16> = SharedArray::UNINIT;
    static mut TILE: SharedArray<u32, TILE_LEN> = SharedArray::UNINIT;
    // SAFETY: the launcher upholds the layout above; shared indices are
    // below their sizes (256 threads).
    unsafe {
        let p = *mp;
        let bases = SharedArray::as_raw_mut_ptr(&raw mut BASES);
        let wsum = SharedArray::as_raw_mut_ptr(&raw mut WSUM);
        let (cubes, edges) = (CUBES as u32, EDGES as u32);
        let tid = thread::threadIdx_x();
        let (normals, colors) = (p.normals != 0, p.colors != 0);
        let xf = p.world_from_volume;
        let mut j = thread::blockIdx_x();
        while j < n {
            let e = *live.add(j as usize);
            let pool = *list.add(e as usize) as usize;
            let key = *pool_keys.add(pool);
            let origin = tc::block_origin(key);
            let vb = *v_off.add(e as usize);
            let tb = *t_off.add(e as usize);
            // the neighbourhood and cube configurations `tsdf_mc_count` found
            if tid < 27 {
                let at = e as usize * tc::HOOD_STRIDE + tid as usize;
                *bases.add(tid as usize) = *in_bases.add(at);
            }
            let mut c = tid;
            while c < cubes {
                CONF[c as usize] = *in_conf.add(e as usize * CUBES + c as usize);
                c += T;
            }
            thread::sync_threads();
            let hood = Hood {
                bases: bases.cast_const(),
                tsdf,
                weight,
                rgbw,
                threshold: p.weight_threshold,
            };
            let tile = SharedArray::as_raw_mut_ptr(&raw mut TILE);
            stage_tile(&hood, tile);
            thread::sync_threads();
            let th = TileHood {
                hood: &hood,
                tile: tile.cast_const(),
            };

            // Vertices: one per used edge, ids in ascending edge index.
            // Thread t holds edges [t * EPT, (t + 1) * EPT): one scan gives
            // the ids, `VLIST` maps them back so vertices spread evenly.
            let lane = warp::lane_id();
            let conf_at = |l: [i32; 3]| CONF[tc::local_index(l)] as usize;
            let e0 = tid * EDGES_PER_THREAD;
            let mut mask = 0u32;
            let mut k = 0;
            while k < EDGES_PER_THREAD {
                let ei = e0 + k;
                if ei < edges {
                    let (o, axis) = edge_of(ei);
                    mask |= (tc::edge_used(o, axis, conf_at) as u32) << k;
                }
                k += 1;
            }
            let (first, nv) = thread_scan(wsum, mask.count_ones(), lane);
            let mut id = first;
            let mut k = 0;
            while k < EDGES_PER_THREAD {
                let ei = e0 + k;
                if ei < edges {
                    IDS[ei as usize] = if mask & (1 << k) != 0 {
                        VLIST[id as usize] = ei as u16;
                        id += 1;
                        (id - 1) as u16
                    } else {
                        NO_VERTEX
                    };
                }
                k += 1;
            }
            thread::sync_threads();
            let mut id = tid;
            while id < nv {
                let ei = VLIST[id as usize] as u32;
                let (o, axis) = edge_of(ei);
                let (pos, rgb, nrm) = tc::mesh_edge_point::<O, TileHood>(
                    &th,
                    origin,
                    o,
                    axis as usize,
                    p.voxel_size,
                    p.half_voxel,
                    normals,
                    colors,
                );
                let (pos, nrm) = if p.transform != 0 {
                    (tc::xform::<O>(&xf.r, &xf.t, pos), tc::rot::<O>(&xf.r, nrm))
                } else {
                    (pos, nrm)
                };
                let k = 3 * (vb + id as u64) as usize;
                *out_vertices.add(k) = pos[0];
                *out_vertices.add(k + 1) = pos[1];
                *out_vertices.add(k + 2) = pos[2];
                if normals {
                    *out_normals.add(k) = nrm[0];
                    *out_normals.add(k + 1) = nrm[1];
                    *out_normals.add(k + 2) = nrm[2];
                }
                if colors {
                    *out_colors.add(k) = rgb[0];
                    *out_colors.add(k + 1) = rgb[1];
                    *out_colors.add(k + 2) = rgb[2];
                }
                id += T;
            }

            // Triangles in cube order, then table order; thread t holds
            // cubes [t * CPT, (t + 1) * CPT).
            let ib = if p.global_index != 0 {
                p.index_base + vb as u32
            } else {
                0
            };
            let c0 = tid * CUBES_PER_THREAD;
            let mut cnt = 0u32;
            let mut k = 0;
            while k < CUBES_PER_THREAD {
                cnt += tc::tri_count(CONF[(c0 + k) as usize] as usize);
                k += 1;
            }
            let (first, _) = thread_scan(wsum.add(WARPS), cnt, lane);
            let mut ti = tb + first as u64;
            let mut k = 0;
            while k < CUBES_PER_THREAD {
                let c = c0 + k;
                let conf = CONF[c as usize] as usize;
                let l0 = tc::local_coords(c);
                let row = &tc::TRI_TABLE[conf];
                let vid = |ek: i8| {
                    let ek = ek as usize;
                    let ow = tc::EDGE_OWNER[ek];
                    let o = [l0[0] + ow[0], l0[1] + ow[1], l0[2] + ow[2]];
                    ib + IDS[tc::edge_key(o, tc::EDGE_AXIS[ek])] as u32
                };
                let mut j = 0;
                while j + 2 < 16 && row[j] >= 0 {
                    let q = 3 * ti as usize;
                    *out_triangles.add(q) = vid(row[j]);
                    *out_triangles.add(q + 1) = vid(row[j + 2]);
                    *out_triangles.add(q + 2) = vid(row[j + 1]);
                    ti += 1;
                    j += 3;
                }
                k += 1;
            }
            thread::sync_threads();
            j += thread::gridDim_x();
        }
    }
}

/// Incremental meshing: lists every allocated block whose mesh may have
/// changed since the cache epoch, i.e. the neighbours (`{-1, 0, 1}^3` with
/// normals, `{-1, 0}^3` without) of blocks modified after `cache_epoch`
/// or allocated at or after pool `cache_len`.
/// `dirty_mark` makes each block appear once; order is free.
///
/// # Safety
///
/// Hash as in the raycast (one header); `pool_keys`/`modified`/
/// `dirty_mark`/`dirty_list` hold `len` entries; `dirty_count` one.
///
/// The block is exactly `(256, 1, 1)` (`.reqntid`; the launch fails
/// otherwise).
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn tsdf_mc_dirty(
    keys: *const u64,
    vals: *const u32,
    log2_cap: u32,
    pool_keys: *const u64,
    modified: *const u64,
    len: u32,
    cache_epoch: u64,
    cache_len: u32,
    normals: u32,
    dirty_mark: *mut u32,
    mark: u32,
    dirty_list: *mut u32,
    dirty_count: *mut u32,
) {
    // SAFETY: the launcher upholds the layout above.
    unsafe {
        let mut p = gtid();
        while p < len {
            if *modified.add(p as usize) > cache_epoch || p >= cache_len {
                let bc = tc::unpack_block_key(*pool_keys.add(p as usize));
                let n = if normals != 0 { 27 } else { 8 };
                for i in 0..n {
                    let d = if normals != 0 {
                        [
                            (i % 3) as i32 - 1,
                            ((i / 3) % 3) as i32 - 1,
                            (i / 9) as i32 - 1,
                        ]
                    } else {
                        [
                            -((i & 1) as i32),
                            -(((i >> 1) & 1) as i32),
                            -((i >> 2) as i32),
                        ]
                    };
                    let Some(nk) = tc::neighbour_key(bc, d) else {
                        continue;
                    };
                    if let Some(s) = tc::hash_find(log2_cap, nk, |s| *keys.add(s)) {
                        let q = *vals.add(s);
                        if DeviceAtomicU32::from_ptr(dirty_mark.add(q as usize)).swap(mark, R)
                            != mark
                        {
                            let at = DeviceAtomicU32::from_ptr(dirty_count).fetch_add(1, R);
                            *dirty_list.add(at as usize) = q;
                        }
                    }
                }
            }
            p += gstride();
        }
    }
}
