//! A local map of points in a voxel hash, for scan-to-map registration.

use kornia_oxide_kernels::tsdf_core as tc;

use super::VoxelError;

/// Largest per-voxel cap of [`VoxelPointMap`] (slabs are preallocated).
const MAX_POINTS_PER_VOXEL: usize = 1 << 16;

/// Neighbour voxels in visiting order: the centre first, then the 6 face,
/// 12 edge and 8 corner neighbours (nearest voxels first).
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

/// Points kept in a voxel hash with at most `max_points` per voxel and a
/// minimum spacing between them, the local map of KISS-ICP-style odometry.
///
/// Voxels are keyed in the TSDF block-key range (±2²⁰ voxels per axis). Each
/// voxel's points live in one contiguous slab, so a neighbour query touches
/// at most 27 slabs and never allocates.
#[derive(Debug, Clone)]
pub struct VoxelPointMap {
    voxel_size: f64,
    inv_size: f64,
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
    /// An empty map.
    ///
    /// `max_points` points at most per voxel of side `voxel_size`; a new point
    /// closer than `sqrt(voxel_size² / max_points)` to a stored one in its
    /// voxel is dropped (KISS-ICP's map resolution). Each voxel reserves
    /// `max_points` slots (24 B each) up front.
    ///
    /// # Errors
    ///
    /// [`VoxelError::InvalidVoxelSize`] if `voxel_size` is not finite and
    /// positive; [`VoxelError::InvalidMaxPoints`] unless `1 <= max_points <=
    /// 65536`.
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
            voxel_size,
            inv_size: 1.0 / voxel_size,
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

    /// Voxel side, metres.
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

    /// Number of stored points.
    pub fn num_points(&self) -> usize {
        self.counts.iter().map(|&c| c as usize).sum()
    }

    /// Every stored point, voxel by voxel.
    pub fn points(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.num_points());
        for (v, &c) in self.counts.iter().enumerate() {
            // Free ids have count 0 and add nothing.
            out.extend_from_slice(self.slab(v, c));
        }
        out
    }

    #[inline(always)]
    fn voxel_of(&self, p: &[f64; 3]) -> Option<[i32; 3]> {
        let mut v = [0i32; 3];
        for k in 0..3 {
            let f = (p[k] * self.inv_size).floor();
            if !(f >= -(tc::KEY_BIAS as f64) && f < tc::KEY_BIAS as f64) {
                return None;
            }
            v[k] = f as i32;
        }
        Some(v)
    }

    #[inline(always)]
    fn find(&self, key: u64) -> Option<usize> {
        tc::hash_find(self.log2_cap, key, |i| self.keys[i]).map(|i| self.vals[i] as usize)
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

    /// Adds points (map frame), in order; points outside the key range or not
    /// finite are skipped.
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
            tc::hash_insert(
                &mut self.keys,
                &mut self.vals,
                self.log2_cap,
                key,
                id as u32,
            );
            self.len += 1;
        }
    }

    /// Drops every voxel whose first point is `max_distance` or more from
    /// `origin` (KISS-ICP's rule). Freed slabs are reused by later voxels.
    pub fn remove_far(&mut self, origin: &[f64; 3], max_distance: f64) {
        let max2 = max_distance * max_distance;
        for id in 0..self.voxel_keys.len() {
            if self.counts[id] == 0 || dist2(&self.anchors[id], origin) < max2 {
                continue;
            }
            self.unlink(self.voxel_keys[id]);
            self.counts[id] = 0;
            self.free.push(id as u32);
            self.len -= 1;
        }
    }

    /// The stored point closest to `query` among the 27 voxels around it,
    /// if one is closer than `max_distance`, with its squared distance.
    ///
    /// Voxels that cannot hold a point closer than the best so far are
    /// skipped, so a small `max_distance` makes the query cheaper.
    #[inline]
    pub fn closest_within(&self, query: &[f64; 3], max_distance: f64) -> Option<([f64; 3], f64)> {
        let c = self.voxel_of(query)?;
        let mut best_d2 = max_distance * max_distance;
        let mut best = None;
        // Offset of the query inside its voxel, in metres from the min corner.
        let lo = [
            query[0] - c[0] as f64 * self.voxel_size,
            query[1] - c[1] as f64 * self.voxel_size,
            query[2] - c[2] as f64 * self.voxel_size,
        ];
        for d in SHIFTS {
            // Lower bound of the distance from the query to voxel c + d.
            let mut lb = 0.0;
            for k in 0..3 {
                let g = match d[k] {
                    -1 => lo[k],
                    1 => self.voxel_size - lo[k],
                    _ => 0.0,
                };
                lb += g * g;
            }
            if lb >= best_d2 {
                continue;
            }
            let Some(key) = tc::neighbour_key(c, d) else {
                continue;
            };
            let Some(id) = self.find(key) else { continue };
            for q in self.slab(id, self.counts[id]) {
                let d2 = dist2(query, q);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(*q);
                }
            }
        }
        best.map(|q| (q, best_d2))
    }
}

/// The first point (input order) of each voxel of side `voxel_size` (grid
/// origin at 0), returned in hash-table order: deterministic and spatially
/// decorrelated, as KISS-ICP's downsampling. Input order would bias a second,
/// coarser pass towards the voxel edge the scan enters first (KITTI 07 drift
/// 0.79 % vs 0.75 %). Points outside the key range or not finite are dropped.
///
/// # Errors
///
/// [`VoxelError::InvalidVoxelSize`] if `voxel_size` is not finite and positive.
pub fn first_per_voxel(points: &[[f64; 3]], voxel_size: f64) -> Result<Vec<[f64; 3]>, VoxelError> {
    if !(voxel_size.is_finite() && voxel_size > 0.0) {
        return Err(VoxelError::InvalidVoxelSize(voxel_size));
    }
    let inv = 1.0 / voxel_size;
    let slots = (2 * points.len()).next_power_of_two().max(2);
    let log2 = slots.trailing_zeros();
    let mut keys = vec![tc::EMPTY_KEY; slots];
    let mut first = vec![0usize; slots];
    let mask = slots - 1;
    'points: for (n, p) in points.iter().enumerate() {
        let mut v = [0i32; 3];
        for k in 0..3 {
            let f = (p[k] * inv).floor();
            if !(f >= -(tc::KEY_BIAS as f64) && f < tc::KEY_BIAS as f64) {
                continue 'points;
            }
            v[k] = f as i32;
        }
        let key = tc::pack_block_key(v);
        let mut i = tc::hash_slot(key, log2);
        loop {
            let k = keys[i];
            if k == key {
                continue 'points;
            }
            if k == tc::EMPTY_KEY {
                keys[i] = key;
                first[i] = n;
                continue 'points;
            }
            i = (i + 1) & mask;
        }
    }
    Ok(keys
        .iter()
        .zip(&first)
        .filter(|(k, _)| **k != tc::EMPTY_KEY)
        .map(|(_, &n)| points[n])
        .collect())
}

#[inline(always)]
fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KISS-ICP semantics without pruning: closest point over the 27 voxels.
    fn brute(map: &VoxelPointMap, pts: &[[f64; 3]], q: &[f64; 3], max_d: f64) -> Option<f64> {
        let c = map.voxel_of(q)?;
        let mut best: Option<f64> = None;
        for p in pts {
            let v = map.voxel_of(p)?;
            if (0..3).all(|k| (v[k] - c[k]).abs() <= 1) {
                let d2 = dist2(p, q);
                if d2 < max_d * max_d && best.is_none_or(|b| d2 < b) {
                    best = Some(d2);
                }
            }
        }
        best
    }

    #[test]
    fn closest_within_matches_brute_force() {
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let pts: Vec<[f64; 3]> = (0..4000)
            .map(|_| [rnd() * 20.0 - 10.0, rnd() * 20.0 - 10.0, rnd() * 4.0 - 2.0])
            .collect();
        let mut map = VoxelPointMap::new(1.0, 1000).unwrap();
        map.min_dist2 = 0.0;
        assert!(matches!(
            VoxelPointMap::new(1.0, 0),
            Err(VoxelError::InvalidMaxPoints { got: 0, .. })
        ));
        assert!(VoxelPointMap::new(f64::NAN, 5).is_err());
        map.add_points(&pts);
        assert_eq!(map.num_points(), pts.len());
        for _ in 0..3000 {
            let q = [rnd() * 22.0 - 11.0, rnd() * 22.0 - 11.0, rnd() * 5.0 - 2.5];
            for max_d in [0.3, 1.0, 3.0] {
                let got = map.closest_within(&q, max_d).map(|(_, d)| d);
                let want = brute(&map, &pts, &q, max_d);
                assert_eq!(got, want, "query {q:?} max {max_d}");
            }
        }
    }

    fn sorted(mut v: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    /// Eviction rounds with slab reuse and backward-shift deletion keep the
    /// map equal to a fresh map of the surviving points.
    #[test]
    fn remove_far_matches_a_rebuilt_map() {
        let mut s = 99u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut map = VoxelPointMap::new(0.5, 3).unwrap();
        let mut origin = [0.0; 3];
        for round in 0..40 {
            origin[0] = round as f64 * 0.7;
            let batch: Vec<[f64; 3]> = (0..800)
                .map(|_| {
                    [
                        origin[0] + rnd() * 16.0 - 8.0,
                        rnd() * 16.0 - 8.0,
                        rnd() * 2.0,
                    ]
                })
                .collect();
            map.add_points(&batch);
            map.remove_far(&origin, 6.0);
            let mut fresh = VoxelPointMap::new(0.5, 3).unwrap();
            fresh.add_points(&map.points());
            assert_eq!(fresh.num_voxels(), map.num_voxels(), "round {round}");
            assert_eq!(
                sorted(fresh.points()),
                sorted(map.points()),
                "round {round}"
            );
            for _ in 0..200 {
                let q = [
                    origin[0] + rnd() * 14.0 - 7.0,
                    rnd() * 14.0 - 7.0,
                    rnd() * 2.0,
                ];
                assert_eq!(map.closest_within(&q, 1.0), fresh.closest_within(&q, 1.0));
            }
        }
        // Slabs were reused, not appended forever.
        assert!(map.voxel_keys.len() < 3 * map.num_voxels());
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
        // Deterministic.
        assert_eq!(
            first_per_voxel(&pts, 0.5).unwrap(),
            first_per_voxel(&pts, 0.5).unwrap()
        );
        assert!(first_per_voxel(&pts, 0.0).is_err());
        assert!(first_per_voxel(&[], 1.0).unwrap().is_empty());
    }
}
