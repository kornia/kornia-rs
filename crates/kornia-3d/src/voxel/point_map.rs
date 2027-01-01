//! A local map of points in a voxel hash, for scan-to-map registration.

use kornia_oxide_kernels::tsdf_core as tc;

use super::{VoxelError, VoxelLayout};
use crate::pointcloud::dist2;

/// Largest per-voxel cap of [`VoxelPointMap`]: every voxel preallocates its
/// cap, 24 B a point, so this bounds a voxel at 1.5 MB.
pub const MAX_POINTS_PER_VOXEL: usize = 1 << 16;

/// Slack of the pruning bound in `closest_within`, in voxel sides: far above
/// the rounding of `query - c·s` and of voxel membership (under `2⁻³³·s`
/// inside the key range), far below any spacing that matters.
const PRUNE_SLACK: f64 = 1e-9;

/// The 27 neighbour offsets in visiting order: the centre, then the 6 face,
/// 12 edge and 8 corner neighbours. Nearest-first (unlike the lexicographic
/// `neighbour_offsets`) so the lower-bound pruning skips more voxels.
const SHIFTS: [[i32; 3]; 27] = {
    let mut out = [[0; 3]; 27];
    let mut n = 0;
    let mut ring = 0;
    while ring <= 3 {
        let mut i = 0;
        while i < 27 {
            let d = [i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1];
            let nz = (d[0] != 0) as i32 + (d[1] != 0) as i32 + (d[2] != 0) as i32;
            if nz == ring {
                out[n] = d;
                n += 1;
            }
            i += 1;
        }
        ring += 1;
    }
    out
};

/// Slab ids of the 27 voxels around `centre`, in [`SHIFTS`] order, for
/// [`VoxelPointMap::closest_within_cached`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct NeighbourIds {
    centre: [i32; 3],
    ids: [u32; 27],
    /// Last full search from this voxel: the query, the flat index of its
    /// nearest point ([`NO_NN`] if none), that distance, and a lower bound of
    /// the distance to every other candidate.
    last: [f64; 3],
    nn: u32,
    d1: f64,
    rest: f64,
}

/// [`NeighbourIds::nn`] when the last search found no point.
const NO_NN: u32 = u32::MAX;

/// Relative slack of the nearest-point reuse test in
/// [`VoxelPointMap::closest_within_cached`]: far above the rounding of a few
/// square roots, far below any gap that matters.
const REUSE_SLACK: f64 = 1e-9;

/// A [`VoxelPointMap::closest_within`] search result.
struct Nearest {
    /// Nearest point and squared distance.
    best: Option<([f64; 3], f64)>,
    /// Flat index of `best` in the slabs.
    at: usize,
    /// Lower bound of the squared distance to every other point of the 27
    /// voxels (only with `REST`).
    rest: f64,
}

/// A [`NeighbourIds`] slot not looked up yet.
const UNKNOWN: u32 = u32::MAX;
/// A [`NeighbourIds`] slot whose voxel holds no slab.
const ABSENT: u32 = u32::MAX - 1;

impl NeighbourIds {
    /// A cache that holds no voxel.
    pub(crate) const EMPTY: Self = Self {
        centre: [i32::MIN; 3],
        ids: [UNKNOWN; 27],
        last: [0.0; 3],
        nn: NO_NN,
        d1: 0.0,
        rest: 0.0,
    };
}

/// The local map of KISS-ICP-style lidar odometry (Vizzo et al., RA-L 2023;
/// `kiss_icp::VoxelHashMap`): points in a voxel hash, at most `max_points`
/// per voxel and, within a voxel, no two closer than
/// `sqrt(voxel_size² / max_points)`.
///
/// Voxel keys are `floor(p / voxel_size)` per axis (grid origin at 0, a
/// division as in the module's indexing rule and KISS-ICP), limited to
/// `±2²⁰` voxels per axis; points outside that range or not finite are
/// skipped (lidar returns carry NaNs). Each voxel's points live in one
/// preallocated slab, so a query touches at most 27 slabs and never
/// allocates, and evicted slabs are reused.
///
/// ```
/// use kornia_3d::voxel::VoxelPointMap;
///
/// let mut map = VoxelPointMap::new(1.0, 20)?;
/// map.add_points(&[[0.2, 0.2, 0.2], [5.5, 0.0, 0.0], [f64::NAN, 0.0, 0.0]]);
/// assert_eq!(map.num_points(), 2);
///
/// let (p, d2) = map.closest_within(&[0.9, 0.2, 0.2], 1.0).unwrap();
/// assert_eq!(p, [0.2, 0.2, 0.2]);
/// assert!((d2 - 0.49).abs() < 1e-12);
///
/// map.remove_far(&[0.0; 3], 3.0); // drops the voxel at x = 5.5
/// assert_eq!(map.num_voxels(), 1);
/// # Ok::<(), kornia_3d::voxel::VoxelError>(())
/// ```
#[derive(Debug, Clone)]
pub struct VoxelPointMap {
    layout: VoxelLayout,
    voxel_size: f64,
    max_points: usize,
    min_dist2: f64,
    // Linear-probe table: key -> voxel id (backward-shift deletion).
    keys: Vec<u64>,
    vals: Vec<u32>,
    log2_cap: u32,
    // Occupied voxels.
    len: usize,
    // Per voxel id: key, point count (0 = free id), first point (dense, so
    // eviction scans 24 B a voxel, not a slab), `max_points` slots.
    voxel_keys: Vec<u64>,
    counts: Vec<u32>,
    anchors: Vec<[f64; 3]>,
    points: Vec<[f64; 3]>,
    // Free voxel ids, reused before new ones.
    free: Vec<u32>,
}

impl VoxelPointMap {
    /// An empty map of voxels of side `voxel_size` holding at most
    /// `max_points` points each (KISS-ICP uses 1.0 m and 20).
    ///
    /// # Errors
    ///
    /// [`VoxelError::InvalidVoxelSize`] if `voxel_size` is not finite and
    /// positive; [`VoxelError::InvalidMaxPoints`] unless
    /// `1 <= max_points <=` [`MAX_POINTS_PER_VOXEL`].
    pub fn new(voxel_size: f64, max_points: usize) -> Result<Self, VoxelError> {
        if !(voxel_size.is_finite() && voxel_size > 0.0) {
            return Err(VoxelError::InvalidVoxelSize(voxel_size));
        }
        if !(1..=MAX_POINTS_PER_VOXEL).contains(&max_points) {
            return Err(VoxelError::InvalidMaxPoints {
                got: max_points,
                max: MAX_POINTS_PER_VOXEL,
            });
        }
        Ok(Self {
            layout: VoxelLayout::new(voxel_size, [0.0; 3])?,
            voxel_size,
            max_points,
            min_dist2: voxel_size * voxel_size / max_points as f64,
            keys: vec![tc::EMPTY_KEY; 2],
            vals: vec![0; 2],
            log2_cap: 1,
            len: 0,
            voxel_keys: Vec::new(),
            counts: Vec::new(),
            anchors: Vec::new(),
            points: Vec::new(),
            free: Vec::new(),
        })
    }

    /// Voxel side, in the units of the points.
    pub fn voxel_size(&self) -> f64 {
        self.voxel_size
    }

    /// Number of occupied voxels.
    pub fn num_voxels(&self) -> usize {
        self.len
    }

    /// `true` without points.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes every voxel, keeping the allocations: refilling the map then
    /// gives the same map as a new one, without regrowing it.
    pub fn clear(&mut self) {
        self.keys.fill(tc::EMPTY_KEY);
        self.len = 0;
        self.voxel_keys.clear();
        self.counts.clear();
        self.anchors.clear();
        self.points.clear();
        self.free.clear();
    }

    /// Number of stored points (a pass over the voxels).
    pub fn num_points(&self) -> usize {
        self.counts.iter().map(|&c| c as usize).sum()
    }

    /// A copy of every stored point, voxel by voxel in slab order, each
    /// voxel's points in insertion order.
    pub fn points(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.num_points());
        for (v, &c) in self.counts.iter().enumerate() {
            // Free ids have count 0 and add nothing.
            out.extend_from_slice(self.slab(v, c));
        }
        out
    }

    /// The module's key rule (`VoxelLayout::key_from_point`), limited to
    /// the hash's key range.
    #[inline(always)]
    fn voxel_of(&self, p: &[f64; 3]) -> Option<[i32; 3]> {
        hash_voxel(&self.layout, p)
    }

    #[inline(always)]
    fn find(&self, key: u64) -> Option<usize> {
        tc::hash_lookup(&self.keys, &self.vals, self.log2_cap, key).map(|v| v as usize)
    }

    #[inline(always)]
    fn slab(&self, v: usize, count: u32) -> &[[f64; 3]] {
        let s = v * self.max_points;
        &self.points[s..s + count as usize]
    }

    fn grow(&mut self) {
        let slots = self.keys.len() * 2;
        let (keys, vals) = (
            std::mem::take(&mut self.keys),
            std::mem::take(&mut self.vals),
        );
        self.keys = vec![tc::EMPTY_KEY; slots];
        self.vals = vec![0; slots];
        self.log2_cap = slots.trailing_zeros();
        for (k, v) in keys.into_iter().zip(vals) {
            if k != tc::EMPTY_KEY {
                tc::hash_insert(&mut self.keys, &mut self.vals, self.log2_cap, k, v);
            }
        }
    }

    /// Removes `key` from the table (backward-shift deletion: no tombstones,
    /// so probe chains stay short).
    fn unlink(&mut self, key: u64) {
        let Some(mut i) = tc::hash_find(self.log2_cap, key, |k| self.keys[k]) else {
            return;
        };
        let mask = self.keys.len() - 1;
        let mut j = i;
        loop {
            j = (j + 1) & mask;
            let k = self.keys[j];
            if k == tc::EMPTY_KEY {
                break;
            }
            let home = tc::hash_slot(k, self.log2_cap);
            // Move `j` back to the hole at `i` unless its home lies in (i, j].
            let stays = if i <= j {
                i < home && home <= j
            } else {
                i < home || home <= j
            };
            if !stays {
                self.keys[i] = k;
                self.vals[i] = self.vals[j];
                i = j;
            }
        }
        self.keys[i] = tc::EMPTY_KEY;
    }

    /// Adds points (map frame) in order, as KISS-ICP's `AddPoints`: a point
    /// goes to its voxel unless the voxel is full or holds a point closer
    /// than `sqrt(voxel_size² / max_points)` (compared squared, so a point a few
    /// ulps from that radius may go the other way than in KISS-ICP). Points
    /// outside the key range or not finite are skipped.
    pub fn add_points(&mut self, points: &[[f64; 3]]) {
        let m = self.max_points;
        for p in points {
            let Some(v) = self.voxel_of(p) else { continue };
            let key = tc::pack_block_key(v);
            if let Some(id) = self.find(key) {
                let c = self.counts[id];
                if c as usize == m {
                    continue;
                }
                let near = self
                    .slab(id, c)
                    .iter()
                    .any(|q| dist2(p, q) < self.min_dist2);
                if !near {
                    self.points[id * m + c as usize] = *p;
                    self.counts[id] = c + 1;
                }
                continue;
            }
            let id = match self.free.pop() {
                Some(id) => {
                    let id = id as usize;
                    self.voxel_keys[id] = key;
                    self.counts[id] = 1;
                    self.anchors[id] = *p;
                    id
                }
                None => {
                    let id = self.voxel_keys.len();
                    // Ids are u32 below the cache sentinels; 2³² voxels
                    // would need terabytes of slabs first.
                    debug_assert!(id < ABSENT as usize);
                    self.voxel_keys.push(key);
                    self.counts.push(1);
                    self.anchors.push(*p);
                    self.points.resize((id + 1) * m, [0.0; 3]);
                    id
                }
            };
            self.points[id * m] = *p;
            if 2 * (self.len + 1) > self.keys.len() {
                self.grow();
            }
            let inserted = tc::hash_insert(
                &mut self.keys,
                &mut self.vals,
                self.log2_cap,
                key,
                id as u32,
            );
            // The load stays at most 1/2, so a free slot always exists.
            debug_assert!(inserted);
            self.len += 1;
        }
    }

    /// Drops every voxel whose first point is `max_distance` or more from
    /// `origin`, as KISS-ICP's `RemovePointsFarFromLocation` (so a NaN
    /// argument drops nothing; a negative one acts as its magnitude). Freed
    /// slabs are reused by later voxels.
    pub fn remove_far(&mut self, origin: &[f64; 3], max_distance: f64) {
        let max2 = max_distance * max_distance;
        for id in 0..self.voxel_keys.len() {
            if self.counts[id] > 0 && dist2(&self.anchors[id], origin) >= max2 {
                self.unlink(self.voxel_keys[id]);
                self.counts[id] = 0;
                self.free.push(id as u32);
                self.len -= 1;
            }
        }
    }

    /// The stored point closest to `query` among the 27 voxels around it
    /// (KISS-ICP's neighbourhood), if one is closer than `max_distance`, with
    /// its squared distance. Ties keep the first point met, centre voxel
    /// first. `None` for a query outside the key range or not finite, or a
    /// NaN `max_distance`; a negative `max_distance` acts as its magnitude.
    ///
    /// Voxels whose box is already farther than the best point so far are
    /// skipped, so a small `max_distance` makes the query cheaper.
    #[inline]
    pub fn closest_within(&self, query: &[f64; 3], max_distance: f64) -> Option<([f64; 3], f64)> {
        let c = self.voxel_of(query)?;
        self.closest_with::<false>(query, c, max_distance, |i| {
            tc::neighbour_key(c, SHIFTS[i]).and_then(|key| self.find(key))
        })
        .best
    }

    /// [`Self::closest_within`], reusing the neighbour slab ids `cache` holds
    /// for the query's voxel (looked up on first use, cleared when the voxel
    /// changes), and its last nearest point while the query has provably not
    /// moved past another one. The map must not change while a cache is in
    /// use. Same result as [`Self::closest_within`].
    #[inline]
    pub(crate) fn closest_within_cached(
        &self,
        query: &[f64; 3],
        max_distance: f64,
        cache: &mut NeighbourIds,
    ) -> Option<([f64; 3], f64)> {
        let c = self.voxel_of(query)?;
        if cache.centre != c {
            *cache = NeighbourIds {
                centre: c,
                ..NeighbourIds::EMPTY
            };
        } else if cache.nn != NO_NN {
            // Moved by delta: the old nearest is within d1 + delta, every
            // other candidate at least rest - delta away. A strict gap, with
            // slack for rounding, leaves the old nearest the answer.
            let delta = dist2(query, &cache.last).sqrt();
            if cache.d1 + delta < (cache.rest - delta) * (1.0 - REUSE_SLACK) {
                let q = self.points[cache.nn as usize];
                let d2 = dist2(query, &q);
                if d2 < max_distance * max_distance {
                    return Some((q, d2));
                }
            }
        }
        let ids = &mut cache.ids;
        let found = self.closest_with::<true>(query, c, max_distance, |i| {
            if ids[i] == UNKNOWN {
                ids[i] = tc::neighbour_key(c, SHIFTS[i])
                    .and_then(|key| self.find(key))
                    .map_or(ABSENT, |id| id as u32);
            }
            (ids[i] != ABSENT).then_some(ids[i] as usize)
        });
        cache.nn = NO_NN;
        if let Some((_, d2)) = found.best {
            cache.last = *query;
            // An index past u32 (or an infinite bound, a lone candidate or an
            // overflowed distance) leaves reuse off.
            cache.nn = u32::try_from(found.at)
                .ok()
                .filter(|&at| at != NO_NN && found.rest.is_finite())
                .unwrap_or(NO_NN);
            cache.d1 = d2.sqrt();
            cache.rest = found.rest.sqrt();
        }
        found.best
    }

    /// `closest_within` around voxel `c`, with the slab id of neighbour `i`
    /// from `slab_id`. With `REST`, also a lower bound of the squared
    /// distance to every other candidate.
    #[inline(always)]
    fn closest_with<const REST: bool>(
        &self,
        query: &[f64; 3],
        c: [i32; 3],
        max_distance: f64,
        mut slab_id: impl FnMut(usize) -> Option<usize>,
    ) -> Nearest {
        let s = self.voxel_size;
        let mut best_d2 = max_distance * max_distance;
        let mut best = None;
        let (mut at, mut rest) = (0, f64::INFINITY);
        // Query offset from its voxel's min corner, clamped so the bounds
        // below never overestimate (`floor` and `c · s` round separately).
        let slack = PRUNE_SLACK * s;
        let lo: [f64; 3] = std::array::from_fn(|k| (query[k] - c[k] as f64 * s).clamp(0.0, s));
        for (i, d) in SHIFTS.into_iter().enumerate() {
            // Lower bound of the distance from the query to voxel c + d,
            // each gap shrunk by the slack so rounding never prunes a point
            // that is closer.
            let mut lb = 0.0;
            for k in 0..3 {
                let g = match d[k] {
                    -1 => lo[k],
                    1 => s - lo[k],
                    _ => 0.0,
                };
                let g = (g - slack).max(0.0);
                lb += g * g;
            }
            if lb >= best_d2 {
                if REST {
                    rest = rest.min(lb);
                }
                continue;
            }
            let Some(id) = slab_id(i) else { continue };
            for (j, q) in self.slab(id, self.counts[id]).iter().enumerate() {
                let d2 = dist2(query, q);
                if d2 < best_d2 {
                    if REST && best.is_some() {
                        rest = rest.min(best_d2);
                    }
                    best_d2 = d2;
                    best = Some(*q);
                    at = id * self.max_points + j;
                } else if REST {
                    rest = rest.min(d2);
                }
            }
        }
        Nearest {
            best: best.map(|q| (q, best_d2)),
            at,
            rest,
        }
    }
}

/// `layout`'s key of `p`, if the hash can pack it.
#[inline(always)]
fn hash_voxel(layout: &VoxelLayout, p: &[f64; 3]) -> Option<[i32; 3]> {
    let v = layout.key_from_point(p)?;
    let ok = |k: i32| (-tc::KEY_BIAS..tc::KEY_BIAS).contains(&k);
    (ok(v[0]) && ok(v[1]) && ok(v[2])).then_some(v)
}

/// The first point (input order) of each voxel of side `voxel_size` (grid
/// origin at 0, keys as [`VoxelLayout::key_from_point`]), returned in
/// hash-table order: deterministic and spatially decorrelated, like KISS-ICP's
/// downsampling. A sorted order (such as [`super::voxel_downsample`]'s) biases
/// a second, coarser pass towards one voxel edge and raises odometry drift
/// (measured in `docs/benchmark-lidar.md`). Points outside the key range or not
/// finite are dropped.
///
/// # Arguments
///
/// * `points` - Input points; the first one met in a voxel is kept.
/// * `voxel_size` - Voxel side, metres.
///
/// # Returns
///
/// One point per occupied voxel, in hash-table order.
///
/// # Example
///
/// ```
/// use kornia_3d::voxel::first_per_voxel;
///
/// let pts = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [5.0, 0.0, 0.0]];
/// let mut out = first_per_voxel(&pts, 1.0).unwrap();
/// // The first point of each voxel; the order is the hash table's.
/// out.sort_by(|a, b| a[0].total_cmp(&b[0]));
/// assert_eq!(out, vec![[0.1, 0.1, 0.1], [5.0, 0.0, 0.0]]);
/// ```
///
/// # Errors
///
/// [`VoxelError::InvalidVoxelSize`] if `voxel_size` is not finite and positive.
pub fn first_per_voxel(points: &[[f64; 3]], voxel_size: f64) -> Result<Vec<[f64; 3]>, VoxelError> {
    // `vec![0; n]` takes calloc's zero pages; `_into` then skips the fill.
    let slots = (2 * points.len()).next_power_of_two().max(2);
    let mut ws = FirstPerVoxelWorkspace {
        keys: Vec::new(),
        first: vec![0; slots],
    };
    let mut out = Vec::new();
    first_per_voxel_into(points, voxel_size, &mut ws, &mut out)?;
    Ok(out)
}

/// Buffers [`first_per_voxel_into`] reuses across calls.
#[derive(Debug, Default, Clone)]
pub struct FirstPerVoxelWorkspace {
    keys: Vec<u64>,
    first: Vec<usize>,
}

/// [`first_per_voxel`] into `out` (always cleared first), reusing `ws`'s tables:
/// the same points in the same order, without per-call allocations once the
/// buffers have grown. For a loop that downsamples a scan per frame.
///
/// # Example
///
/// ```
/// use kornia_3d::voxel::{first_per_voxel, first_per_voxel_into, FirstPerVoxelWorkspace};
///
/// let (mut ws, mut out) = (FirstPerVoxelWorkspace::default(), Vec::new());
/// for pts in [[[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]], [[5.0, 0.0, 0.0], [0.3, 0.0, 0.0]]] {
///     first_per_voxel_into(&pts, 1.0, &mut ws, &mut out)?;
///     assert_eq!(out, first_per_voxel(&pts, 1.0)?);
/// }
/// # Ok::<(), kornia_3d::voxel::VoxelError>(())
/// ```
///
/// # Errors
///
/// [`VoxelError::InvalidVoxelSize`] if `voxel_size` is not finite and positive.
pub fn first_per_voxel_into(
    points: &[[f64; 3]],
    voxel_size: f64,
    ws: &mut FirstPerVoxelWorkspace,
    out: &mut Vec<[f64; 3]>,
) -> Result<(), VoxelError> {
    out.clear();
    // Not routed through `first_slots`: its iterator input measured 3-14 %
    // slower at 100k.
    let layout = VoxelLayout::new(voxel_size, [0.0; 3])?;
    let slots = (2 * points.len()).next_power_of_two().max(2);
    let log2 = slots.trailing_zeros();
    let mask = slots - 1;
    ws.keys.clear();
    ws.keys.resize(slots, tc::EMPTY_KEY);
    ws.first.resize(slots, 0);
    let (keys, first) = (&mut ws.keys, &mut ws.first);
    for (n, p) in points.iter().enumerate() {
        let Some(v) = hash_voxel(&layout, p) else {
            continue;
        };
        if let Some(i) = claim_slot(keys, log2, mask, tc::pack_block_key(v)) {
            first[i] = n;
        }
    }
    out.extend(
        keys.iter()
            .zip(first.iter())
            .filter(|(k, _)| **k != tc::EMPTY_KEY)
            .map(|(_, &n)| points[n]),
    );
    Ok(())
}

/// Inserts `key` into the linear-probed table `keys`: the slot it took,
/// `None` if it was already there.
#[inline(always)]
pub(crate) fn claim_slot(keys: &mut [u64], log2: u32, mask: usize, key: u64) -> Option<usize> {
    let mut i = tc::hash_slot(key, log2);
    while keys[i] != key {
        if keys[i] == tc::EMPTY_KEY {
            keys[i] = key;
            return Some(i);
        }
        i = (i + 1) & mask;
    }
    None
}

/// [`first_per_voxel_into`]'s table (same probing, same slot order) over
/// `(voxel key, index)` pairs in input order, for an input of `len` points:
/// the first index of each key, in slot order. A pair whose key came earlier
/// changes nothing, so any subsequence keeping each key's first pair gives
/// the same result.
pub(crate) fn first_slots(
    len: usize,
    keyed: impl IntoIterator<Item = (u64, usize)>,
) -> impl Iterator<Item = usize> {
    let slots = (2 * len).next_power_of_two().max(2);
    let log2 = slots.trailing_zeros();
    let mask = slots - 1;
    let mut keys = vec![tc::EMPTY_KEY; slots];
    let mut first = vec![0usize; slots];
    for (key, n) in keyed {
        if let Some(i) = claim_slot(&mut keys, log2, mask, key) {
            first[i] = n;
        }
    }
    keys.into_iter()
        .zip(first)
        .filter(|(k, _)| *k != tc::EMPTY_KEY)
        .map(|(_, n)| n)
}

/// [`first_slots`] for few pairs against the table: only the taken slots
/// are stored (slot -> key, probing replayed) and the result is sorted by
/// slot. Same output.
pub(crate) fn first_slots_sparse(len: usize, keyed: &[(u64, usize)]) -> Vec<usize> {
    let slots = (2 * len).next_power_of_two().max(2);
    let log2 = slots.trailing_zeros();
    let mask = slots - 1;
    // The taken slots, open-addressed by slot.
    let cap = (2 * keyed.len()).next_power_of_two().max(2);
    let (clog2, cmask) = (cap.trailing_zeros(), cap - 1);
    let mut taken = vec![(usize::MAX, 0u64); cap];
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(keyed.len());
    for &(key, n) in keyed {
        let mut i = tc::hash_slot(key, log2);
        loop {
            let mut e = tc::hash_slot(i as u64, clog2);
            while taken[e].0 != usize::MAX && taken[e].0 != i {
                e = (e + 1) & cmask;
            }
            if taken[e].0 == usize::MAX {
                taken[e] = (i, key);
                out.push((i, n));
                break;
            }
            if taken[e].1 == key {
                break;
            }
            i = (i + 1) & mask;
        }
    }
    out.sort_unstable_by_key(|&(i, _)| i);
    out.into_iter().map(|(_, n)| n).collect()
}

/// [`first_per_voxel`]'s packed voxel key of `p`, `None` outside the key
/// range.
#[inline(always)]
pub(crate) fn voxel_key(layout: &VoxelLayout, p: &[f64; 3]) -> Option<u64> {
    hash_voxel(layout, p).map(tc::pack_block_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(mut s: u64) -> impl FnMut() -> f64 {
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn sq(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
    }

    fn norm(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        sq(a, b).sqrt()
    }

    /// KISS-ICP's `VoxelHashMap`, written independently: `floor(p / s)`
    /// keys, Euclidean `norm < resolution` spacing, first-point eviction.
    #[derive(Default)]
    struct Kiss {
        voxels: Vec<([i64; 3], Vec<[f64; 3]>)>,
    }

    impl Kiss {
        fn key(p: &[f64; 3], s: f64) -> [i64; 3] {
            [
                (p[0] / s).floor() as i64,
                (p[1] / s).floor() as i64,
                (p[2] / s).floor() as i64,
            ]
        }
        fn add(&mut self, pts: &[[f64; 3]], s: f64, cap: usize) {
            let res = (s * s / cap as f64).sqrt();
            for p in pts {
                let k = Self::key(p, s);
                match self.voxels.iter_mut().find(|(vk, _)| *vk == k) {
                    Some((_, v)) => {
                        let near = v.iter().any(|q| norm(p, q) < res);
                        if v.len() < cap && !near {
                            v.push(*p);
                        }
                    }
                    None => self.voxels.push((k, vec![*p])),
                }
            }
        }
        fn remove_far(&mut self, o: &[f64; 3], max: f64) {
            self.voxels.retain(|(_, v)| sq(&v[0], o) < max * max);
        }
        fn points(&self) -> Vec<[f64; 3]> {
            self.voxels.iter().flat_map(|(_, v)| v.clone()).collect()
        }
        fn closest(&self, q: &[f64; 3], s: f64, max: f64) -> Option<f64> {
            let c = Self::key(q, s);
            let mut best: Option<f64> = None;
            for (k, v) in &self.voxels {
                if (0..3).all(|a| (k[a] - c[a]).abs() <= 1) {
                    for p in v {
                        let d2 = sq(p, q);
                        if d2 < max * max && best.is_none_or(|b| d2 < b) {
                            best = Some(d2);
                        }
                    }
                }
            }
            best
        }
    }

    fn sorted(mut v: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    /// Every live voxel is reachable through the table, and only those.
    fn check_table(map: &VoxelPointMap) {
        let live = (0..map.voxel_keys.len()).filter(|&i| map.counts[i] > 0);
        for id in live {
            assert_eq!(map.find(map.voxel_keys[id]), Some(id));
        }
        let used = map.keys.iter().filter(|&&k| k != tc::EMPTY_KEY).count();
        assert_eq!(used, map.len);
    }

    /// A cleared, refilled map equals a new map filled the same way.
    #[test]
    fn clear_then_refill_matches_new() -> Result<(), VoxelError> {
        let a: Vec<[f64; 3]> = (0..500)
            .map(|i| {
                let t = i as f64 * 0.37;
                [t.sin() * 3.0, t.cos() * 2.0, (t * 0.3).sin()]
            })
            .collect();
        let b: Vec<[f64; 3]> = a.iter().map(|p| [p[1], p[2], p[0] + 0.1]).collect();
        let mut map = VoxelPointMap::new(0.2, 5)?;
        map.add_points(&a);
        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.num_points(), 0);
        map.add_points(&b);
        let mut fresh = VoxelPointMap::new(0.2, 5)?;
        fresh.add_points(&b);
        assert_eq!(map.points(), fresh.points());
        let q = [0.3, -0.2, 0.1];
        assert_eq!(map.closest_within(&q, 1.0), fresh.closest_within(&q, 1.0));
        Ok(())
    }

    #[test]
    fn new_checks_arguments() {
        assert!(matches!(
            VoxelPointMap::new(1.0, 0),
            Err(VoxelError::InvalidMaxPoints { got: 0, .. })
        ));
        assert!(matches!(
            VoxelPointMap::new(1.0, MAX_POINTS_PER_VOXEL + 1),
            Err(VoxelError::InvalidMaxPoints { .. })
        ));
        for s in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                VoxelPointMap::new(s, 5),
                Err(VoxelError::InvalidVoxelSize(_))
            ));
        }
    }

    /// Spacing and cap, pinned by hand (voxel 1 m, cap 4: resolution 0.5 m).
    #[test]
    fn spacing_and_cap_follow_kiss() {
        let mut map = VoxelPointMap::new(1.0, 4).unwrap();
        map.add_points(&[[0.1, 0.1, 0.1]]);
        map.add_points(&[[0.1 + 0.4999, 0.1, 0.1]]); // too close: dropped
        assert_eq!(map.num_points(), 1);
        map.add_points(&[[0.1 + 0.5001, 0.1, 0.1]]); // just beyond: kept
        assert_eq!(map.num_points(), 2);
        map.add_points(&[[0.1, 0.7, 0.1], [0.1, 0.1, 0.7], [0.7, 0.7, 0.7]]);
        // The cap drops the 5th.
        assert_eq!(map.num_points(), 4);
        // NaN and out-of-range points are skipped.
        map.add_points(&[[f64::NAN, 0.0, 0.0], [1e300, 0.0, 0.0]]);
        assert_eq!((map.num_points(), map.num_voxels()), (4, 1));
    }

    /// A point exactly at the resolution is kept (KISS: `norm < res`).
    #[test]
    fn spacing_exactly_at_resolution_is_kept() {
        let mut map = VoxelPointMap::new(1.0, 4).unwrap();
        map.add_points(&[[0.25, 0.25, 0.25], [0.75, 0.25, 0.25]]);
        assert_eq!(map.num_points(), 2);
    }

    /// Keys divide, as KISS-ICP: 0.3 with 0.1 m voxels is voxel 2
    /// (0.3 / 0.1 = 2.999…), where a multiply by 1 / 0.1 would give 3.
    #[test]
    fn keys_divide_like_kiss() {
        let map = VoxelPointMap::new(0.1, 5).unwrap();
        assert_eq!(map.voxel_of(&[0.3, -0.05, 0.0]), Some([2, -1, 0]));
        assert_eq!(Kiss::key(&[0.3, -0.05, 0.0], 0.1), [2, -1, 0]);
    }

    /// Against the independent model: same points after every add/evict
    /// round, same nearest distances, and a consistent table.
    #[test]
    fn matches_an_independent_kiss_model() {
        let mut rnd = rng(99);
        for (s, cap) in [(0.5, 3), (1.0, 20)] {
            let mut map = VoxelPointMap::new(s, cap).unwrap();
            let mut kiss = Kiss::default();
            for round in 0..30 {
                let ox = round as f64 * 0.7;
                let batch: Vec<[f64; 3]> = (0..600)
                    .map(|_| [ox + rnd() * 16.0 - 8.0, rnd() * 16.0 - 8.0, rnd() * 2.0])
                    .collect();
                map.add_points(&batch);
                kiss.add(&batch, s, cap);
                map.remove_far(&[ox, 0.0, 0.0], 6.0);
                kiss.remove_far(&[ox, 0.0, 0.0], 6.0);
                assert_eq!(sorted(map.points()), sorted(kiss.points()), "round {round}");
                assert_eq!(map.num_voxels(), kiss.voxels.len());
                check_table(&map);
                for _ in 0..100 {
                    let q = [ox + rnd() * 14.0 - 7.0, rnd() * 14.0 - 7.0, rnd() * 2.0];
                    let got = map.closest_within(&q, s).map(|(_, d)| d);
                    assert_eq!(got, kiss.closest(&q, s, s));
                }
            }
            // Slabs were reused, not appended forever.
            assert!(map.voxel_keys.len() < 3 * map.num_voxels());
        }
    }

    /// Queries that drift through voxels, one cache reused throughout as
    /// one scan point across ICP steps, match the plain lookups.
    #[test]
    fn cached_neighbours_match_plain_lookups() {
        let mut s = 5u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let pts: Vec<[f64; 3]> = (0..20000)
            .map(|_| [rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0, rnd() * 2.0])
            .collect();
        let mut map = VoxelPointMap::new(0.5, 20).unwrap();
        map.add_points(&pts);
        for max in [0.1, 0.5, 1.5] {
            let mut cache = NeighbourIds::EMPTY;
            let mut q = [rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0, rnd() * 2.0];
            for _ in 0..3000 {
                for (k, v) in q.iter_mut().enumerate() {
                    *v += (rnd() - 0.5) * [0.02, 0.3, 0.02][k];
                }
                assert_eq!(
                    map.closest_within_cached(&q, max, &mut cache),
                    map.closest_within(&q, max),
                    "{q:?} {max}"
                );
            }
        }
    }

    /// A query stepping across the bisector of two points, in steps far
    /// below their gap, with one cache: the reused nearest point must hand
    /// over exactly where the plain lookup does.
    #[test]
    fn cached_nearest_hands_over_at_the_bisector() {
        // 100 points a voxel: spacing 0.1, so all three are kept.
        let mut map = VoxelPointMap::new(1.0, 100).unwrap();
        map.add_points(&[[0.40, 0.5, 0.5], [0.60, 0.5, 0.5], [0.5, 0.9, 0.5]]);
        assert_eq!(map.num_points(), 3);
        for step in [1e-3, 1e-7, 1e-12] {
            for dir in [1.0, -1.0] {
                let mut cache = NeighbourIds::EMPTY;
                let mut previous = None;
                let mut changes = 0;
                let mut reused = false;
                let mut check = |x: f64| {
                    let q = [x, 0.5, 0.5];
                    let found = map.closest_within_cached(&q, 1.0, &mut cache);
                    assert_eq!(found, map.closest_within(&q, 1.0), "{q:?}");
                    let nearest = found.unwrap().0;
                    if previous.replace(nearest).is_some_and(|p| p != nearest) {
                        changes += 1;
                    }
                    // A full search records its query; a reuse does not.
                    reused |= cache.last != q;
                };
                if cfg!(debug_assertions) {
                    // Sample both sides, including the tie and its immediate neighbours.
                    let mut samples = vec![0.49, 0.5_f64.next_down(), 0.5, 0.5_f64.next_up(), 0.51];
                    for i in 1..=128 {
                        let offset = i as f64 * step;
                        if offset < 0.01 {
                            samples.extend([0.5 - offset, 0.5 + offset]);
                        }
                    }
                    samples.sort_by(f64::total_cmp);
                    if dir < 0.0 {
                        samples.reverse();
                    }
                    samples.into_iter().for_each(check);
                } else {
                    let mut x = 0.5 - 0.01 * dir;
                    while (x - 0.5) * dir < 0.01 {
                        check(x);
                        x += dir * if (x - 0.5).abs() < 1e-6 { step } else { 1e-4 };
                    }
                }
                assert_eq!(changes, 1, "step {step}, direction {dir}");
                assert!(reused, "step {step}, direction {dir}");
            }
        }
    }

    /// Squared distances that overflow to infinity give no bound: no reuse.
    #[test]
    fn cached_nearest_is_not_reused_past_an_overflowed_bound() {
        let mut map = VoxelPointMap::new(1e155, 20).unwrap();
        let a = [8.5e154, 5e154, 5e154];
        let b = [1.05e155, 5e154, 5e154];
        map.add_points(&[a, b]);
        let mut cache = NeighbourIds::EMPTY;
        for q in [a, [9.7e154, 5e154, 5e154]] {
            assert_eq!(
                map.closest_within_cached(&q, f64::MAX, &mut cache),
                map.closest_within(&q, f64::MAX)
            );
        }
    }

    /// Grid-quantised points and queries on voxel faces (where `floor` and
    /// the pruning bounds round), compared point and distance.
    #[test]
    fn closest_within_on_voxel_boundaries() {
        let s = 0.1;
        let pts: Vec<[f64; 3]> = (0..12)
            .flat_map(|i| {
                (0..12).map(move |j| [i as f64 * 0.1, j as f64 * 0.1, (i * j % 3) as f64 * 0.1])
            })
            .collect();
        let mut map = VoxelPointMap::new(s, 100).unwrap();
        let mut kiss = Kiss::default();
        map.add_points(&pts);
        kiss.add(&pts, s, 100);
        for i in 0..24 {
            for j in 0..24 {
                let q = [i as f64 * 0.05, j as f64 * 0.05, 0.1];
                for max_d in [s, 0.5 * s, 2.0 * s] {
                    let got = map.closest_within(&q, max_d);
                    let want = kiss.closest(&q, s, max_d);
                    assert_eq!(got.map(|(_, d)| d), want, "query {q:?} max {max_d}");
                    if let Some((p, d)) = got {
                        assert_eq!(dist2(&p, &q), d);
                    }
                }
            }
        }
        assert_eq!(map.closest_within(&[f64::NAN, 0.0, 0.0], 1.0), None);
    }

    /// Far from the origin `query - c·s` rounds by ~1e-11 m, more than the gap
    /// to a face a few nm away: the nearest point just across the face must
    /// still win over one in the query's own voxel.
    #[test]
    fn closest_within_across_faces_far_from_origin() {
        let s = 0.1;
        let mut rnd = rng(7);
        for _ in 0..2000 {
            let face = 104_000.0 + (rnd() * 500.0).floor() * s;
            let g = 1e-9 + rnd() * 1e-8;
            let h = 1e-9 + rnd() * 1e-8;
            let q = [face - g, 0.05, 0.05];
            let b = [face + h, 0.05, 0.05];
            // A in the query's voxel, farther than B by less than the
            // rounding of `lo` (y has fine resolution near 0.05).
            let d_b = b[0] - q[0];
            let a = [q[0], 0.05 + d_b + 1e-13 + rnd() * 3e-11, 0.05];
            let mut map = VoxelPointMap::new(s, 20).unwrap();
            let mut kiss = Kiss::default();
            map.add_points(&[a, b]);
            kiss.add(&[a, b], s, 20);
            let got = map.closest_within(&q, s).map(|(_, d)| d);
            assert_eq!(got, kiss.closest(&q, s, s), "face {face} g {g} h {h}");
        }
    }

    /// NaN arguments drop nothing (KISS's `>=` with NaN is false).
    #[test]
    fn remove_far_with_nan_keeps_everything() {
        let mut map = VoxelPointMap::new(1.0, 5).unwrap();
        map.add_points(&[[0.5, 0.5, 0.5], [9.5, 0.5, 0.5]]);
        map.remove_far(&[0.0; 3], f64::NAN);
        map.remove_far(&[f64::NAN, 0.0, 0.0], 1.0);
        assert_eq!(map.num_voxels(), 2);
    }

    /// The sparse table replay equals the dense table: repeated keys, probe
    /// chains, and keys homed at the last slot (wraparound).
    #[test]
    fn first_slots_sparse_matches_the_dense_table() {
        let mut rnd = rng(11);
        // Every row keeps distinct + 2 (the wraparound keys) <= len, so the
        // 2 * len table never fills.
        for (len, distinct) in [(4usize, 1usize), (64, 20), (4096, 300), (100_000, 5000)] {
            let slots = (2 * len).next_power_of_two();
            let log2 = slots.trailing_zeros();
            let mut keys: Vec<u64> = (0..distinct)
                .map(|_| tc::pack_block_key([(rnd() * 1e4) as i32, (rnd() * 1e4) as i32, 0]))
                .collect();
            let end: Vec<u64> = (0..200_000)
                .map(|x| tc::pack_block_key([x, 7, 7]))
                .filter(|&k| tc::hash_slot(k, log2) == slots - 1)
                .take(2)
                .collect();
            keys.extend(end);
            let keyed: Vec<(u64, usize)> = (0..3 * keys.len())
                .map(|j| (keys[(rnd() * keys.len() as f64) as usize], j))
                .collect();
            assert_eq!(
                first_slots_sparse(len, &keyed),
                first_slots(len, keyed.iter().copied()).collect::<Vec<_>>(),
                "{len}"
            );
        }
    }

    /// A workspace reused across scans of growing and shrinking sizes gives
    /// what a fresh one gives, bit for bit, and in the same order; a bad voxel
    /// size is still an error.
    #[test]
    fn first_per_voxel_into_reuses_without_stale_state() {
        let scan = |n: usize, s: f64| -> Vec<[f64; 3]> {
            (0..n)
                .map(|i| {
                    let t = i as f64 * 0.37 + s;
                    [t.sin() * 3.0, (t * 1.3).cos() * 3.0, (t * 0.7).sin()]
                })
                .collect()
        };
        let (mut ws, mut out) = (FirstPerVoxelWorkspace::default(), Vec::new());
        for (n, s) in [(5000, 0.0), (37, 1.0), (0, 0.0), (9000, 2.0), (1, 3.0)] {
            let pts = scan(n, s);
            first_per_voxel_into(&pts, 0.2, &mut ws, &mut out).unwrap();
            let fresh = first_per_voxel(&pts, 0.2).unwrap();
            let bits = |v: &[[f64; 3]]| -> Vec<[u64; 3]> {
                v.iter().map(|p| p.map(f64::to_bits)).collect()
            };
            assert_eq!(bits(&out), bits(&fresh), "n {n}");
        }
        assert!(first_per_voxel_into(&scan(3, 0.0), 0.0, &mut ws, &mut out).is_err());
    }

    #[test]
    fn first_per_voxel_keeps_the_first_point_of_each_voxel() {
        let pts = [
            [0.1, 0.1, 0.1],
            [5.0, 0.0, 0.0],
            [0.4, 0.2, 0.3],
            [-0.1, 0.0, 0.0],
            [5.2, 0.1, 0.0],
            [f64::NAN, 0.0, 0.0],
            [-0.3, 0.0, 0.0],
        ];
        assert_eq!(
            sorted(first_per_voxel(&pts, 0.5).unwrap()),
            sorted(vec![[0.1, 0.1, 0.1], [5.0, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        );
        // Hash-table order is the contract (it changes KITTI drift): pinned.
        assert_eq!(
            first_per_voxel(&pts, 0.5).unwrap(),
            vec![[5.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.1, 0.1, 0.1]]
        );
        assert!(first_per_voxel(&pts, 0.0).is_err());
        assert!(first_per_voxel(&[], 1.0).unwrap().is_empty());
    }
}
