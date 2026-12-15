//! Marching cubes per block, full and incremental (dirty-block) extraction.
//!
//! Block `K`'s mesh is a pure function of its `3x3x3` block neighbourhood:
//! cubes with their min corner in `K`, one vertex per crossed edge they
//! use (face vertices are repeated in the neighbouring block, as nvblox
//! does), triangles in cube order. Full extraction concatenates blocks in
//! ascending key order, so it equals an incremental cache rebuilt from
//! empty, byte for byte.

use kornia_oxide_kernels::tsdf_core as tc;

use super::volume::VolumeRef;
use super::workspace::TsdfWorkspace;
use super::{check_fp_env, StdOps, TsdfError, TsdfVolume};
use crate::mesh::TriangleMesh;

/// Meshing parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshParams {
    /// Smallest weight of a valid voxel, `>= 1` (a cube is meshed only when
    /// its 8 corners are valid).
    pub weight_threshold: u16,
    /// Output per-vertex normals (the interpolated TSDF gradient, pointing
    /// into free space).
    pub normals: bool,
    /// Output per-vertex colours (needs colour storage).
    pub colors: bool,
}

impl Default for MeshParams {
    fn default() -> Self {
        Self {
            weight_threshold: 1,
            normals: true,
            colors: false,
        }
    }
}

impl MeshParams {
    pub(crate) fn validate(&self, has_color: bool) -> Result<(), TsdfError> {
        if self.weight_threshold == 0 {
            return Err(TsdfError::InvalidParameter {
                field: "weight_threshold",
                value: 0.0,
            });
        }
        if self.colors && !has_color {
            return Err(TsdfError::InvalidParameter {
                field: "colors",
                value: 1.0,
            });
        }
        Ok(())
    }
}

/// Counters of [`TsdfVolume::update_mesh_cache`] (summed over the submaps
/// for [`super::SubmapTsdf::update_mesh_cache`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshUpdateStats {
    /// Blocks re-meshed by this update.
    pub remeshed_blocks: u32,
    /// Vertices in the cache after the update.
    pub vertices: u64,
    /// Triangles in the cache after the update.
    pub triangles: u64,
}

impl MeshUpdateStats {
    pub(crate) fn accumulate(&mut self, o: &MeshUpdateStats) {
        self.remeshed_blocks = self.remeshed_blocks.saturating_add(o.remeshed_blocks);
        self.vertices = self.vertices.saturating_add(o.vertices);
        self.triangles = self.triangles.saturating_add(o.triangles);
    }
}

/// Block offsets whose meshes read a block: `{-1, 0, 1}^3` with normals
/// (gradients read `±1`), `{-1, 0}^3` without.
fn affected_offsets(normals: bool) -> &'static [[i32; 3]] {
    const NB27: [[i32; 3]; 27] = {
        let mut o = [[0i32; 3]; 27];
        let mut i = 0;
        while i < 27 {
            o[i] = [
                (i % 3) as i32 - 1,
                ((i / 3) % 3) as i32 - 1,
                (i / 9) as i32 - 1,
            ];
            i += 1;
        }
        o
    };
    const NB8: [[i32; 3]; 8] = {
        let mut o = [[0i32; 3]; 8];
        let mut i = 0;
        while i < 8 {
            o[i] = [
                -((i & 1) as i32),
                -(((i >> 1) & 1) as i32),
                -((i >> 2) as i32),
            ];
            i += 1;
        }
        o
    };
    if normals {
        &NB27
    } else {
        &NB8
    }
}

/// Loads the voxels `[-1, B + 1]^3` around block `bc` into the workspace
/// grid (value, validity, colour).
fn load_neighbourhood(
    view: &VolumeRef<'_>,
    bc: [i32; 3],
    threshold: u16,
    colors: bool,
    ws: &mut TsdfWorkspace,
) {
    let l = tc::BLOCK_LOG2;
    let b = tc::BLOCK_DIM;
    let n = (b + 3) as usize;
    let mut bases = [None; 27];
    for (i, base) in bases.iter_mut().enumerate() {
        let d = [
            (i % 3) as i32 - 1,
            ((i / 3) % 3) as i32 - 1,
            (i / 9) as i32 - 1,
        ];
        *base = tc::neighbour_key(bc, d).and_then(|k| view.index.block_base(k));
    }
    let len = n * n * n;
    if ws.grid_f.len() < len {
        ws.grid_f.resize(len, 0.0);
        ws.grid_ok.resize(len, false);
        ws.grid_rgb.resize(len, [0; 3]);
    }
    let mask = b - 1;
    let mut gi = 0;
    for z in -1..=b + 1 {
        for y in -1..=b + 1 {
            for x in -1..=b + 1 {
                let ni = ((x >> l) + 1) + 3 * (((y >> l) + 1) + 3 * ((z >> l) + 1));
                let slot = bases[ni as usize]
                    .map(|base| base + tc::local_index([x & mask, y & mask, z & mask]));
                let valid = match slot {
                    Some(i) if view.pools.weight[i] >= threshold => {
                        ws.grid_f[gi] = view.pools.tsdf[i];
                        if colors {
                            ws.grid_rgb[gi] = tc::unpack_rgb(view.pools.rgbw[i]);
                        }
                        true
                    }
                    _ => false,
                };
                ws.grid_ok[gi] = valid;
                gi += 1;
            }
        }
    }
}

/// Index into the loaded grid of local voxel `v` in `[-1, B + 1]^3`.
#[inline(always)]
fn gidx(v: [i32; 3], n: i32) -> usize {
    ((v[0] + 1) + n * ((v[1] + 1) + n * (v[2] + 1))) as usize
}

fn add(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// The loaded grid of one block as the shared core's mesher reads it.
struct LoadedGrid<'a> {
    ws: &'a TsdfWorkspace,
    n: i32,
}

impl tc::MeshVoxels for LoadedGrid<'_> {
    #[inline(always)]
    fn value(&self, v: [i32; 3]) -> Option<f32> {
        let i = gidx(v, self.n);
        self.ws.grid_ok[i].then(|| self.ws.grid_f[i])
    }

    #[inline(always)]
    fn rgb(&self, v: [i32; 3]) -> [u8; 3] {
        self.ws.grid_rgb[gidx(v, self.n)]
    }
}

/// Edge vertex (position, colour, normal) from owner `a` along `k`.
fn edge_point(
    view: &VolumeRef<'_>,
    ws: &TsdfWorkspace,
    g0: [i32; 3],
    a: [i32; 3],
    k: u32,
    normals: bool,
    colors: bool,
) -> ([f32; 3], [u8; 3], [f32; 3]) {
    let grid = LoadedGrid {
        ws,
        n: tc::BLOCK_DIM + 3,
    };
    let g = &view.grid;
    tc::mesh_edge_point::<StdOps, _>(
        &grid,
        g0,
        a,
        k as usize,
        g.voxel_size,
        g.half_voxel,
        normals,
        colors,
    )
}

/// Meshes block `key` into the workspace's block buffers (block-local
/// vertex indices).
pub(crate) fn mesh_block(
    view: &VolumeRef<'_>,
    key: u64,
    params: &MeshParams,
    ws: &mut TsdfWorkspace,
) {
    let l = tc::BLOCK_LOG2;
    let b = tc::BLOCK_DIM;
    let n = b + 3;
    let bc = tc::unpack_block_key(key);
    ws.reserve_block_mesh(params.normals, params.colors);
    // every cube has its first corner in the block: none without a valid voxel
    let Some(base) = view.index.block_base(key) else {
        return;
    };
    let weights = &view.pools.weight[base..base + tc::BLOCK_VOXELS];
    if weights.iter().all(|&w| w < params.weight_threshold) {
        return;
    }
    load_neighbourhood(view, bc, params.weight_threshold, params.colors, ws);

    let edges = tc::BLOCK_EDGES;
    if ws.edge_mark.len() < edges {
        ws.edge_mark.resize(edges, 0);
        ws.edge_vid.resize(edges, 0);
    }
    if ws.edge_epoch == u32::MAX {
        ws.edge_mark.fill(0);
        ws.edge_epoch = 0;
    }
    ws.edge_epoch += 1;
    let epoch = ws.edge_epoch;

    // cubes in ascending lx + B * (ly + B * lz); mark the edges they use
    let mut cube = 0u32;
    for lz in 0..b {
        for ly in 0..b {
            for lx in 0..b {
                let l0 = [lx, ly, lz];
                let ci = tc::cube_index_with(|c| {
                    let i = gidx(add(l0, tc::CORNER[c]), n);
                    ws.grid_ok[i].then(|| ws.grid_f[i])
                });
                let et = tc::EDGE_TABLE[ci];
                if et != 0 {
                    for k in 0..12 {
                        if et & (1 << k) != 0 {
                            let o = add(l0, tc::EDGE_OWNER[k]);
                            ws.edge_mark[tc::edge_key(o, tc::EDGE_AXIS[k])] = epoch;
                        }
                    }
                    ws.cubes.push((cube, ci as u8));
                }
                cube += 1;
            }
        }
    }

    if ws.cubes.is_empty() {
        return;
    }

    // one vertex per used edge, ascending edge index
    let g0 = [bc[0] * b, bc[1] * b, bc[2] * b];
    for oz in 0..=b {
        for oy in 0..=b {
            for ox in 0..=b {
                for k in 0..3u32 {
                    let o = [ox, oy, oz];
                    let e = tc::edge_key(o, k);
                    if ws.edge_mark[e] != epoch {
                        continue;
                    }
                    let (p, c, nrm) = edge_point(view, ws, g0, o, k, params.normals, params.colors);
                    ws.edge_vid[e] = ws.block_vertices.len() as u32;
                    ws.block_vertices.push(p);
                    if params.colors {
                        ws.block_colors.push(c);
                    }
                    if params.normals {
                        ws.block_normals.push(nrm);
                    }
                }
            }
        }
    }

    // triangles in cube order; Bourke's triples are wound clockwise seen
    // from free space, so emit (i0, i2, i1)
    for ci in 0..ws.cubes.len() {
        let (lin, conf) = ws.cubes[ci];
        let lin = lin as i32;
        let l0 = [lin & (b - 1), (lin >> l) & (b - 1), lin >> (2 * l)];
        let row = &tc::TRI_TABLE[conf as usize];
        let mut j = 0;
        while j + 2 < 16 && row[j] >= 0 {
            let vid = |ek: i8| {
                let ek = ek as usize;
                let o = add(l0, tc::EDGE_OWNER[ek]);
                ws.edge_vid[tc::edge_key(o, tc::EDGE_AXIS[ek])]
            };
            let tri = [vid(row[j]), vid(row[j + 2]), vid(row[j + 1])];
            ws.block_triangles.push(tri);
            j += 3;
        }
    }
}

/// Appends the workspace's block mesh to `mesh`, mapped by `xf` when given.
fn append_block(
    mesh: &mut TriangleMesh,
    ws: &TsdfWorkspace,
    xf: Option<&tc::Rigid>,
) -> Result<(), TsdfError> {
    append_parts(
        mesh,
        &ws.block_vertices,
        &ws.block_normals,
        &ws.block_colors,
        &ws.block_triangles,
        xf,
    )
}

/// Appends one mesh, mapped by `xf` (`v = R v + t`, `n = R n`) when given.
fn append_parts(
    mesh: &mut TriangleMesh,
    vertices: &[[f32; 3]],
    normals: &[[f32; 3]],
    colors: &[[u8; 3]],
    triangles: &[[u32; 3]],
    xf: Option<&tc::Rigid>,
) -> Result<(), TsdfError> {
    if vertices.is_empty() {
        return Ok(());
    }
    let base = mesh.vertices.len();
    let total = base + vertices.len();
    // the last index, total - 1, must fit in u32
    if total - 1 > u32::MAX as usize {
        return Err(TsdfError::MeshTooLarge { vertices: total });
    }
    match xf {
        None => {
            mesh.vertices.extend_from_slice(vertices);
            mesh.normals.extend_from_slice(normals);
        }
        Some(x) => {
            mesh.vertices
                .extend(vertices.iter().map(|&v| tc::xform::<StdOps>(&x.r, &x.t, v)));
            mesh.normals
                .extend(normals.iter().map(|&n| tc::rot::<StdOps>(&x.r, n)));
        }
    }
    mesh.colors.extend_from_slice(colors);
    let b = base as u32;
    mesh.triangles
        .extend(triangles.iter().map(|t| [t[0] + b, t[1] + b, t[2] + b]));
    Ok(())
}

/// Full extraction of one volume, blocks in ascending key order, mapped by
/// `xf` when given.
pub(crate) fn extract_view(
    view: &VolumeRef<'_>,
    params: &MeshParams,
    ws: &mut TsdfWorkspace,
    mesh: &mut TriangleMesh,
    xf: Option<&tc::Rigid>,
) -> Result<(), TsdfError> {
    for &(key, _) in &view.index.sorted {
        mesh_block(view, key, params, ws);
        append_block(mesh, ws, xf)?;
    }
    Ok(())
}

/// Offsets of one block's mesh in the cache slab.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    v_off: usize,
    v_len: usize,
    v_cap: usize,
    t_off: usize,
    t_len: usize,
    t_cap: usize,
}

/// Slack below which the slab is never compacted.
const COMPACT_SLACK: usize = 1 << 16;

/// Per-block mesh cache for incremental meshing: each block's mesh lives
/// at an `(offset, len)` in shared arrays; a re-meshed block that still
/// fits stays in place, otherwise it is appended (compaction is a cold
/// operation). Use one cache per volume.
#[derive(Debug, Clone, Default)]
pub struct BlockMeshCache {
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[u8; 3]>,
    triangles: Vec<[u32; 3]>,
    slots: Vec<Slot>,
    order: Vec<(u64, u32)>,
    /// Compaction scratch: live slots by slab offset.
    by_offset: Vec<u32>,
    epoch: u64,
    /// The volume's content lineage (`BlockIndex::source`), 0 when empty.
    source: u64,
    params: Option<MeshParams>,
    live_vertices: usize,
    live_triangles: usize,
}

impl BlockMeshCache {
    /// An empty cache.
    ///
    /// # Returns
    ///
    /// The cache; buffers grow on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty cache with reserved slab space.
    ///
    /// # Arguments
    ///
    /// * `vertices` - Vertex capacity, reserved for normals and colours too.
    /// * `triangles` - Triangle capacity.
    /// * `blocks` - Block capacity.
    ///
    /// # Returns
    ///
    /// The cache.
    pub fn with_capacity(vertices: usize, triangles: usize, blocks: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(vertices),
            normals: Vec::with_capacity(vertices),
            colors: Vec::with_capacity(vertices),
            triangles: Vec::with_capacity(triangles),
            slots: Vec::with_capacity(blocks),
            order: Vec::with_capacity(blocks),
            by_offset: Vec::with_capacity(blocks),
            ..Self::default()
        }
    }

    /// Starts an update from a volume of `len` blocks at step `epoch`:
    /// resets the cache on new params, another content `source` or an older
    /// volume, then sizes the slots. Returns the cache's epoch and block count before the update
    /// (blocks modified after that epoch, or at or past that count, are
    /// dirty).
    pub(crate) fn begin_update(
        &mut self,
        params: &MeshParams,
        source: u64,
        epoch: u64,
        len: usize,
    ) -> (u64, usize) {
        if self.params != Some(*params)
            || self.source != source
            || self.epoch > epoch
            || self.slots.len() > len
        {
            self.reset(*params);
            self.source = source;
        }
        let before = (self.epoch, self.slots.len());
        self.slots.resize(len, Slot::default());
        before
    }

    /// Ends an update: block order from the volume's ascending `(key,
    /// pool)` list, compaction if the slab is mostly garbage, the epoch.
    pub(crate) fn finish_update(
        &mut self,
        sorted: &[(u64, u32)],
        epoch: u64,
        remeshed: u32,
    ) -> MeshUpdateStats {
        self.order.clear();
        self.order.extend_from_slice(sorted);
        let garbage =
            self.vertices.len() - self.live_vertices + self.triangles.len() - self.live_triangles;
        if garbage > COMPACT_SLACK && garbage > self.live_vertices + self.live_triangles {
            self.compact();
        }
        self.epoch = epoch;
        MeshUpdateStats {
            remeshed_blocks: remeshed,
            vertices: self.live_vertices as u64,
            triangles: self.live_triangles as u64,
        }
    }

    fn reset(&mut self, params: MeshParams) {
        self.vertices.clear();
        self.normals.clear();
        self.colors.clear();
        self.triangles.clear();
        self.slots.clear();
        self.order.clear();
        self.epoch = 0;
        self.params = Some(params);
        self.live_vertices = 0;
        self.live_triangles = 0;
    }

    /// Stores the workspace's block mesh (block-local triangle indices) as
    /// block `p`'s.
    fn store(&mut self, p: usize, ws: &TsdfWorkspace, params: &MeshParams) {
        self.store_parts(
            p,
            &ws.block_vertices,
            &ws.block_normals,
            &ws.block_colors,
            &ws.block_triangles,
            params,
        );
    }

    /// Stores one block's mesh (block-local triangle indices) as block
    /// `p`'s; `normals`/`colors` are empty unless `params` asks for them.
    pub(crate) fn store_parts(
        &mut self,
        p: usize,
        vertices: &[[f32; 3]],
        normals: &[[f32; 3]],
        colors: &[[u8; 3]],
        triangles: &[[u32; 3]],
        params: &MeshParams,
    ) {
        let s = &mut self.slots[p];
        let nv = vertices.len();
        let nt = triangles.len();
        if nv > s.v_cap {
            s.v_off = self.vertices.len();
            s.v_cap = nv;
            let end = s.v_off + nv;
            self.vertices.resize(end, [0.0; 3]);
            if params.normals {
                self.normals.resize(end, [0.0; 3]);
            }
            if params.colors {
                self.colors.resize(end, [0; 3]);
            }
        }
        if nt > s.t_cap {
            s.t_off = self.triangles.len();
            s.t_cap = nt;
            self.triangles.resize(s.t_off + nt, [0; 3]);
        }
        let vr = s.v_off..s.v_off + nv;
        self.vertices[vr.clone()].copy_from_slice(vertices);
        if params.normals {
            self.normals[vr.clone()].copy_from_slice(normals);
        }
        if params.colors {
            self.colors[vr].copy_from_slice(colors);
        }
        self.triangles[s.t_off..s.t_off + nt].copy_from_slice(triangles);
        self.live_vertices = self.live_vertices + nv - s.v_len;
        self.live_triangles = self.live_triangles + nt - s.t_len;
        s.v_len = nv;
        s.t_len = nt;
    }

    /// Repacks the live meshes densely, in place: live ranges move toward
    /// the front in slab order, so a move never overwrites a live row, and
    /// the slab keeps its capacity. Allocates only if `by_offset` must grow
    /// past the block capacity.
    fn compact(&mut self) {
        self.by_offset.clear();
        self.by_offset.extend(self.order.iter().map(|&(_, p)| p));
        let slots = &mut self.slots;
        self.by_offset
            .sort_unstable_by_key(|&p| slots[p as usize].v_off);
        let mut dst = 0;
        for &p in &self.by_offset {
            let s = &mut slots[p as usize];
            let src = s.v_off..s.v_off + s.v_len;
            self.vertices.copy_within(src.clone(), dst);
            if !self.normals.is_empty() {
                self.normals.copy_within(src.clone(), dst);
            }
            if !self.colors.is_empty() {
                self.colors.copy_within(src, dst);
            }
            (s.v_off, s.v_cap) = (dst, s.v_len);
            dst += s.v_len;
        }
        self.vertices.truncate(dst);
        self.normals
            .truncate(if self.normals.is_empty() { 0 } else { dst });
        self.colors
            .truncate(if self.colors.is_empty() { 0 } else { dst });
        self.by_offset
            .sort_unstable_by_key(|&p| slots[p as usize].t_off);
        let mut dst = 0;
        for &p in &self.by_offset {
            let s = &mut slots[p as usize];
            self.triangles.copy_within(s.t_off..s.t_off + s.t_len, dst);
            (s.t_off, s.t_cap) = (dst, s.t_len);
            dst += s.t_len;
        }
        self.triangles.truncate(dst);
    }

    /// Writes the cached mesh, blocks in ascending key order, in the volume
    /// frame and metres like [`TsdfVolume::extract_mesh_into`].
    ///
    /// # Arguments
    ///
    /// * `mesh` - Output mesh (cleared first; grows only past its capacity).
    ///
    /// # Returns
    ///
    /// `Ok(())` once `mesh` holds the cached mesh.
    ///
    /// # Errors
    ///
    /// [`TsdfError::MeshTooLarge`] beyond `u32` vertex indices.
    pub fn write_into(&self, mesh: &mut TriangleMesh) -> Result<(), TsdfError> {
        mesh.clear();
        self.append_to(mesh, None)
    }

    /// Appends the cached mesh to `mesh`, mapped by `xf` when given.
    pub(crate) fn append_to(
        &self,
        mesh: &mut TriangleMesh,
        xf: Option<&tc::Rigid>,
    ) -> Result<(), TsdfError> {
        for &(_, p) in &self.order {
            let s = &self.slots[p as usize];
            let vr = s.v_off..s.v_off + s.v_len;
            let normals = if self.normals.is_empty() {
                &[][..]
            } else {
                &self.normals[vr.clone()]
            };
            let colors = if self.colors.is_empty() {
                &[][..]
            } else {
                &self.colors[vr.clone()]
            };
            append_parts(
                mesh,
                &self.vertices[vr],
                normals,
                colors,
                &self.triangles[s.t_off..s.t_off + s.t_len],
                xf,
            )?;
        }
        Ok(())
    }
}

/// Re-meshes the blocks of `view` modified since `cache`'s last update and
/// their affected neighbours.
pub(crate) fn update_cache(
    view: &VolumeRef<'_>,
    ws: &mut TsdfWorkspace,
    params: &MeshParams,
    cache: &mut BlockMeshCache,
) -> MeshUpdateStats {
    let index = view.index;
    let (cache_epoch, cache_len) =
        cache.begin_update(params, index.source, index.epoch, index.len());
    ws.dirty.clear();
    if ws.dirty_mark.len() < index.len() {
        ws.dirty_mark.resize(index.len(), 0);
    }
    if ws.dirty_epoch == u32::MAX {
        ws.dirty_mark.fill(0);
        ws.dirty_epoch = 0;
    }
    ws.dirty_epoch += 1;
    let mark = ws.dirty_epoch;
    let offsets = affected_offsets(params.normals);
    for &(key, p) in &index.sorted {
        if index.modified[p as usize] <= cache_epoch && (p as usize) < cache_len {
            continue;
        }
        let bc = tc::unpack_block_key(key);
        for d in offsets {
            let Some(q) = tc::neighbour_key(bc, *d).and_then(|k| index.lookup(k)) else {
                continue;
            };
            let m = &mut ws.dirty_mark[q as usize];
            if *m != mark {
                *m = mark;
                ws.dirty.push(q);
            }
        }
    }
    for i in 0..ws.dirty.len() {
        let q = ws.dirty[i] as usize;
        mesh_block(view, index.pool_keys[q], params, ws);
        cache.store(q, ws, params);
    }
    cache.finish_update(&index.sorted, index.epoch, ws.dirty.len() as u32)
}

impl TsdfVolume {
    /// Extracts the full triangle mesh (marching cubes per block, blocks in
    /// ascending key order, counter-clockwise seen from free space).
    ///
    /// Positions are in the volume frame, in metres (raycast vertices are in
    /// the camera frame). Normals are unit vectors in the volume frame where
    /// the interpolated gradient can be normalised, and `[0.0; 3]` where it
    /// is zero (for example a field alternating sign voxel to voxel).
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `params` - Weight threshold, normals, colours.
    /// * `mesh` - Output mesh (cleared first; grows only past its capacity).
    ///
    /// # Returns
    ///
    /// `Ok(())` once `mesh` holds the surface.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`] (threshold 0, colours without colour
    /// storage), [`TsdfError::MeshTooLarge`], [`TsdfError::FpEnvironment`].
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::camera::PinholeCamera;
    /// use kornia_3d::depth::DepthImage;
    /// use kornia_3d::mesh::TriangleMesh;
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
    /// let obs = [SensorObservation { sensor: &sensor, volume_from_sensor: Pose3d::IDENTITY, depth: (&depth).into(), color: None }];
    /// let params = MeshParams::default();
    /// let (mut full, mut cached) = (TriangleMesh::new(), TriangleMesh::new());
    /// let mut cache = BlockMeshCache::new();
    /// for _ in 0..2 {
    ///     volume.integrate(&mut ws, &obs)?;
    ///     // full extraction, or the incremental cache: the same bytes
    ///     volume.extract_mesh_into(&mut ws, &params, &mut full)?;
    ///     volume.update_mesh_cache(&mut ws, &params, &mut cache)?;
    ///     cache.write_into(&mut cached)?;
    ///     assert_eq!(full.vertices, cached.vertices);
    ///     assert_eq!(full.triangles, cached.triangles);
    /// }
    /// assert!(!full.triangles.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn extract_mesh_into(
        &self,
        ws: &mut TsdfWorkspace,
        params: &MeshParams,
        mesh: &mut TriangleMesh,
    ) -> Result<(), TsdfError> {
        check_fp_env()?;
        params.validate(self.pools.color)?;
        mesh.clear();
        extract_view(&self.view(), params, ws, mesh, None)
    }

    /// Re-meshes only the blocks whose mesh may have changed since the
    /// cache's last update (blocks modified since, and their neighbours);
    /// [`BlockMeshCache::write_into`] then gives the same bytes as
    /// [`TsdfVolume::extract_mesh_into`]. Changing `params` rebuilds the
    /// cache.
    ///
    /// A warmed update allocates nothing while the volume, the workspace,
    /// the cache's slab ([`BlockMeshCache::with_capacity`]) and its slot
    /// list cover it; a block that outgrows its slab slot grows the slab.
    /// Compacting a mostly-garbage slab moves rows in place.
    ///
    /// # Arguments
    ///
    /// * `ws` - Reused scratch.
    /// * `params` - Weight threshold, normals, colours.
    /// * `cache` - This volume's cache.
    ///
    /// # Returns
    ///
    /// The update's counters.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`] (threshold 0, colours without colour
    /// storage), [`TsdfError::FpEnvironment`]. The vertex-count limit
    /// ([`TsdfError::MeshTooLarge`]) is checked by
    /// [`BlockMeshCache::write_into`].
    pub fn update_mesh_cache(
        &self,
        ws: &mut TsdfWorkspace,
        params: &MeshParams,
        cache: &mut BlockMeshCache,
    ) -> Result<MeshUpdateStats, TsdfError> {
        check_fp_env()?;
        params.validate(self.pools.color)?;
        Ok(update_cache(&self.view(), ws, params, cache))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsdf_compact_keeps_the_slab_capacity() {
        let mut c = BlockMeshCache::with_capacity(64, 64, 2);
        // a block meshed at offset 10 (rows 0..10 are garbage), 3 vertices and 1 triangle at 5
        // fill the vectors with_capacity reserved, so compact must keep it
        c.vertices.extend((0..13).map(|i| [i as f32; 3]));
        c.normals.extend((0..13).map(|i| [i as f32; 3]));
        c.triangles.extend((0..6).map(|i| [i; 3]));
        c.slots = vec![Slot {
            v_off: 10,
            v_len: 3,
            v_cap: 3,
            t_off: 5,
            t_len: 1,
            t_cap: 1,
        }];
        c.order = vec![(0, 0)];
        (c.live_vertices, c.live_triangles) = (3, 1);
        let (cv, cn, ct) = (
            c.vertices.capacity(),
            c.normals.capacity(),
            c.triangles.capacity(),
        );
        assert!(cv >= 64 && cn >= 64 && ct >= 64);
        let (pv, pt) = (c.vertices.as_ptr(), c.triangles.as_ptr());
        c.compact();
        // in place: the same buffers
        assert_eq!((c.vertices.as_ptr(), c.triangles.as_ptr()), (pv, pt));
        assert_eq!(c.vertices, [[10.0; 3], [11.0; 3], [12.0; 3]]);
        assert_eq!(c.normals, c.vertices);
        assert_eq!(c.triangles, [[5; 3]]);
        assert_eq!((c.slots[0].v_off, c.slots[0].t_off), (0, 0));
        assert!(c.vertices.capacity() >= cv && c.normals.capacity() >= cn);
        assert!(c.triangles.capacity() >= ct);
    }
}
