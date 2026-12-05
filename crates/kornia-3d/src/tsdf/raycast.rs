//! Raycasting: depth, vertex, normal and colour maps of a pinhole view,
//! in the layout of the RGB-D ICP's [`RgbdLevel`].

use kornia_image::{Image, ImageSize};
use kornia_oxide_kernels::tsdf_core::{self as tc, VoxelSampler};

use super::sensor::{check_image_size, pinhole_constants};
use super::volume::{RaySampler, VolumeRef};
use super::workspace::check_pool_fp_env;
use super::{check_fp_env, check_pose, rigid_from_pose, StdOps, TsdfError, TsdfLayout, TsdfVolume};
use crate::camera::PinholeCamera;
use crate::depth::check_host;
use crate::depth::kernels::Intrinsics32;
use crate::pose::Pose3d;
use crate::registration::{RgbdLevel, RgbdPyramid};

/// Steps beyond `2 * ceil((depth_max - depth_min) / voxel_size)` in the default
/// cap.
const EXTRA_STEPS: f64 = 2.0;

/// Raycast parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastParams {
    /// Nearest camera z a ray marches, metres, `>= 0`.
    pub depth_min: f32,
    /// Farthest camera z a ray marches (exclusive), metres, `> depth_min`.
    pub depth_max: f32,
    /// Smallest weight of a voxel the ray may use, `>= 1`.
    pub weight_threshold: u16,
    /// Hard cap on march steps, `>= 1`.
    pub max_steps: u32,
    /// Also output colours.
    pub colors: bool,
}

impl RaycastParams {
    /// Weight threshold 1, no colour, and the step cap
    /// `2 * ceil((depth_max - depth_min) / voxel_size) + 2`.
    ///
    /// # Arguments
    ///
    /// * `layout` - The volume's layout (voxel size).
    /// * `depth_min` - Nearest camera z a ray marches (metres), finite, `>= 0`.
    /// * `depth_max` - Farthest camera z a ray marches (exclusive, metres),
    ///   finite, `> depth_min`.
    ///
    /// # Returns
    ///
    /// The parameters.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`] for an invalid range.
    pub fn new(layout: &TsdfLayout, depth_min: f32, depth_max: f32) -> Result<Self, TsdfError> {
        let span = (depth_max as f64 - depth_min as f64) / layout.voxel_size() as f64;
        // the factor 2 covers block exits that land short by rounding
        let steps = 2.0 * span.ceil() + EXTRA_STEPS;
        let p = Self {
            depth_min,
            depth_max,
            weight_threshold: 1,
            max_steps: if steps < u32::MAX as f64 {
                steps as u32
            } else {
                u32::MAX
            },
            colors: false,
        };
        p.validate()?;
        Ok(p)
    }

    fn validate(&self) -> Result<(), TsdfError> {
        let bad =
            |field: &'static str, value: f64| Err(TsdfError::InvalidParameter { field, value });
        if !(self.depth_min >= 0.0 && self.depth_min < f32::INFINITY) {
            return bad("depth_min", self.depth_min as f64);
        }
        if !(self.depth_max > self.depth_min && self.depth_max < f32::INFINITY) {
            return bad("depth_max", self.depth_max as f64);
        }
        if self.weight_threshold == 0 {
            return bad("weight_threshold", 0.0);
        }
        if self.max_steps == 0 {
            return bad("max_steps", 0.0);
        }
        Ok(())
    }
}

/// Raycast outputs of one view; pixels without a hit are zero.
#[derive(Clone)]
pub struct RaycastMaps {
    pub(crate) depth: Image<f32, 1>,
    pub(crate) vertices: Image<f32, 3>,
    pub(crate) normals: Image<f32, 3>,
    pub(crate) colors: Option<Image<u8, 3>>,
    /// Range-map scratch of a CPU raycast.
    pub(crate) tiles: Vec<u32>,
}

impl RaycastMaps {
    /// Zeroed maps.
    ///
    /// # Arguments
    ///
    /// * `size` - View size.
    /// * `colors` - Also hold a colour map.
    ///
    /// # Returns
    ///
    /// The maps.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidParameter`] for an oversized view,
    /// [`TsdfError::Image`] if an image cannot be allocated.
    pub fn new(size: ImageSize, colors: bool) -> Result<Self, TsdfError> {
        check_image_size(size)?;
        Ok(Self {
            depth: Image::from_size_val(size, 0.0)?,
            vertices: Image::from_size_val(size, 0.0)?,
            normals: Image::from_size_val(size, 0.0)?,
            colors: if colors {
                Some(Image::from_size_val(size, 0)?)
            } else {
                None
            },
            tiles: vec![0; range_tile_words(size)],
        })
    }

    /// View size.
    pub fn size(&self) -> ImageSize {
        self.depth.size()
    }

    /// Camera z of the hit (metres), `0` = miss.
    pub fn depth(&self) -> &Image<f32, 1> {
        &self.depth
    }

    /// Camera-frame hit points (metres), `[0, 0, 0]` = miss.
    pub fn vertices(&self) -> &Image<f32, 3> {
        &self.vertices
    }

    /// Camera-frame unit normals facing the camera, `[0, 0, 0]` = invalid.
    pub fn normals(&self) -> &Image<f32, 3> {
        &self.normals
    }

    /// Colour of the hit voxel, when requested.
    pub fn colors(&self) -> Option<&Image<u8, 3>> {
        self.colors.as_ref()
    }
}

/// Output slices of one raycast, and its range-map scratch.
pub(crate) struct RayOut<'a> {
    pub(crate) depth: Option<&'a mut [f32]>,
    pub(crate) vertices: &'a mut [f32],
    pub(crate) normals: &'a mut [f32],
    pub(crate) colors: Option<&'a mut [u8]>,
    pub(crate) tiles: &'a mut Vec<u32>,
}

/// The output slices of a band of rows.
struct Rows<'a> {
    depth: Option<&'a mut [f32]>,
    vertices: &'a mut [f32],
    normals: &'a mut [f32],
    colors: Option<&'a mut [u8]>,
}

/// `u32` words of the range map of a `size` image.
pub(crate) fn range_tile_words(size: ImageSize) -> usize {
    let (tw, th) = tc::range_tiles(size.width as u32, size.height as u32);
    2 * tw as usize * th as usize
}

/// Core constants of a view of one volume.
fn core_params(
    layout: &TsdfLayout,
    k: &Intrinsics32,
    volume_from_camera: &Pose3d,
    p: &RaycastParams,
) -> Result<tc::RaycastParams, TsdfError> {
    check_pose(volume_from_camera)?;
    core_params_composed(layout, k, volume_from_camera, p)
}

/// [`core_params`] of a pose composed from validated factors: only its
/// `f32` rows are checked, as in integration.
pub(crate) fn core_params_composed(
    layout: &TsdfLayout,
    k: &Intrinsics32,
    volume_from_camera: &Pose3d,
    p: &RaycastParams,
) -> Result<tc::RaycastParams, TsdfError> {
    let vfc = rigid_from_pose(volume_from_camera)?;
    let cfv = rigid_from_pose(&volume_from_camera.inverse())?;
    let vs = layout.voxel_size();
    Ok(tc::RaycastParams {
        volume_from_camera: vfc,
        camera_from_volume_r: cfv.r,
        cx: k.cx,
        cy: k.cy,
        inv_fx: k.inv_fx,
        inv_fy: k.inv_fy,
        depth_min: p.depth_min,
        depth_max: p.depth_max,
        voxel_size: vs,
        inv_voxel: layout.grid().inv_voxel,
        trunc: layout.truncation(),
        block_log2: tc::BLOCK_LOG2,
        weight_threshold: p.weight_threshold as u32,
        max_steps: p.max_steps,
    })
}

/// Rows per serial task of the parallel raycast.
const RAY_ROWS: usize = 8;

/// Raycasts volumes `view(v)`, with constants `rps[v]`, into `out`: per
/// pixel the smallest hit `z` wins, the lower `v` on a tie; pixels without
/// a hit are zero. A ray marches only the camera-z range of the blocks
/// projecting onto its tile ([`tc::block_range`], all views merged). Rows
/// run in parallel inside a rayon pool of more than one thread (same bits
/// either way; `crate::parallel::join` does not allocate here).
///
/// # Errors
///
/// [`TsdfError::FpEnvironment`] when a pool worker's FP environment is not
/// the default.
pub(crate) fn raycast_views<'v>(
    size: ImageSize,
    rps: &[tc::RaycastParams],
    view: impl Fn(usize) -> VolumeRef<'v> + Sync,
    out: RayOut<'_>,
) -> Result<(), TsdfError> {
    let par = crate::parallel::current_thread_index().is_some()
        && crate::parallel::current_num_threads() > 1;
    if par {
        check_pool_fp_env()?;
    }
    let RayOut {
        depth,
        vertices,
        normals,
        colors,
        tiles,
    } = out;
    range_map(size, rps, &view, tiles);
    let grain = if par { RAY_ROWS } else { size.height };
    let rows = Rows {
        depth,
        vertices,
        normals,
        colors,
    };
    ray_rows(size.width, 0, size.height, grain, rps, tiles, &view, rows);
    Ok(())
}

/// Range map of views `rps` on a `size` image into `tiles`.
fn range_map<'v>(
    size: ImageSize,
    rps: &[tc::RaycastParams],
    view: &impl Fn(usize) -> VolumeRef<'v>,
    tiles: &mut Vec<u32>,
) {
    let (w, h) = (size.width as u32, size.height as u32);
    let tw = tc::range_tiles(w, h).0;
    tiles.clear();
    tiles.resize(range_tile_words(size), 0);
    for (v, rp) in rps.iter().enumerate() {
        for &(key, _) in &view(v).index.sorted {
            let Some((r, e)) = tc::block_range::<StdOps>(rp, key, w, h) else {
                continue;
            };
            for ty in r[1]..=r[3] {
                for tx in r[0]..=r[2] {
                    let i = tc::range_tile_index(tx * tc::RANGE_TILE, ty * tc::RANGE_TILE, tw);
                    let t = &mut tiles[i..i + 2];
                    t[0] = t[0].max(e[0]);
                    t[1] = t[1].max(e[1]);
                }
            }
        }
    }
}

/// Rows `[y0, y0 + h)` into `out` (which holds exactly those rows), halved
/// with `crate::parallel::join` down to `grain` rows.
#[allow(clippy::too_many_arguments)]
fn ray_rows<'v>(
    w: usize,
    y0: usize,
    h: usize,
    grain: usize,
    rps: &[tc::RaycastParams],
    tiles: &[u32],
    view: &(impl Fn(usize) -> VolumeRef<'v> + Sync),
    out: Rows<'_>,
) {
    if h > grain {
        let m = h / 2;
        let (a, b) = out.split_at(m * w);
        crate::parallel::join(
            || ray_rows(w, y0, m, grain, rps, tiles, view, a),
            || ray_rows(w, y0 + m, h - m, grain, rps, tiles, view, b),
        );
        return;
    }
    let Rows {
        mut depth,
        vertices,
        normals,
        mut colors,
    } = out;
    let tw = tc::range_tiles(w as u32, 1).0;
    let px_of = |i: usize| {
        let g = y0 * w + i;
        ((g % w) as u32, (g / w) as u32)
    };
    // The ray of pixel `i` in the first view at or after `v` whose tile
    // span is not empty.
    let ray_from = |i: usize, v: usize| -> Option<Lane<'v>> {
        let (px, py) = px_of(i);
        let t = tc::range_tile_index(px, py, tw);
        let e = [tiles[t], tiles[t + 1]];
        (v..rps.len()).find_map(|v| {
            let (z0, z1) = tc::tile_span::<StdOps>(&rps[v], e)?;
            Some(Lane {
                pixel: i,
                view: v,
                ray: tc::RayState::new::<StdOps>(&rps[v], px, py, z0, z1),
                sampler: RaySampler::new(view(v)),
                best: None,
            })
        })
    };
    let mut emit = |i: usize, best: Option<(tc::RayHit, usize)>| {
        let (z, vert, norm) = match &best {
            Some((hit, _)) => (hit.z, hit.vertex, hit.normal),
            None => (0.0, [0.0; 3], [0.0; 3]),
        };
        if let Some(d) = depth.as_deref_mut() {
            d[i] = z;
        }
        vertices[3 * i..3 * i + 3].copy_from_slice(&vert);
        normals[3 * i..3 * i + 3].copy_from_slice(&norm);
        if let Some(c) = colors.as_deref_mut() {
            let rgb = match &best {
                Some((hit, v)) => hit_color(&view(*v), &rps[*v], hit.point),
                None => [0; 3],
            };
            c[3 * i..3 * i + 3].copy_from_slice(&rgb);
        }
    };
    // `LANES` independent rays marched a step each in turn, so their
    // dependent voxel loads overlap; each pixel's views run in order in
    // one lane, so the result is the per-pixel serial march's.
    let n = w * h;
    let mut next = 0;
    let start = |next: &mut usize, emit: &mut dyn FnMut(usize, Option<(tc::RayHit, usize)>)| {
        while *next < n {
            let i = *next;
            *next += 1;
            match ray_from(i, 0) {
                Some(l) => return Some(l),
                None => emit(i, None),
            }
        }
        None
    };
    let mut lanes: [Option<Lane<'v>>; LANES] = Default::default();
    for l in lanes.iter_mut() {
        *l = start(&mut next, &mut emit);
    }
    while lanes.iter().any(Option::is_some) {
        for slot in lanes.iter_mut() {
            let Some(l) = slot else { continue };
            let hit = match tc::ray_step::<StdOps, _>(&rps[l.view], &l.sampler, &mut l.ray) {
                tc::RayStatus::Marching => continue,
                tc::RayStatus::Miss => None,
                tc::RayStatus::Hit(hit) => Some(hit),
            };
            if let Some(hit) = hit
                && l.best.as_ref().is_none_or(|(b, _)| hit.z < b.z)
            {
                l.best = Some((hit, l.view));
            }
            let (i, v, best) = (l.pixel, l.view, l.best);
            *slot = match ray_from(i, v + 1) {
                Some(mut nl) => {
                    nl.best = best;
                    Some(nl)
                }
                None => {
                    emit(i, best);
                    start(&mut next, &mut emit)
                }
            };
        }
    }
}

/// Rays marched together by one [`ray_rows`] leaf.
const LANES: usize = 2;

/// One in-flight ray of [`ray_rows`]: `pixel` (leaf index) in `view`.
struct Lane<'v> {
    pixel: usize,
    view: usize,
    ray: tc::RayState,
    sampler: RaySampler<'v>,
    best: Option<(tc::RayHit, usize)>,
}

impl<'a> Rows<'a> {
    /// The first `px` pixels and the rest.
    fn split_at(self, px: usize) -> (Rows<'a>, Rows<'a>) {
        let (d0, d1) = match self.depth {
            Some(d) => {
                let (a, b) = d.split_at_mut(px);
                (Some(a), Some(b))
            }
            None => (None, None),
        };
        let (v0, v1) = self.vertices.split_at_mut(3 * px);
        let (n0, n1) = self.normals.split_at_mut(3 * px);
        let (c0, c1) = match self.colors {
            Some(c) => {
                let (a, b) = c.split_at_mut(3 * px);
                (Some(a), Some(b))
            }
            None => (None, None),
        };
        (
            Rows {
                depth: d0,
                vertices: v0,
                normals: n0,
                colors: c0,
            },
            Rows {
                depth: d1,
                vertices: v1,
                normals: n1,
                colors: c1,
            },
        )
    }
}

/// Colour of the voxel containing `p` if it is valid, else zero.
pub(crate) fn hit_color(view: &VolumeRef<'_>, rp: &tc::RaycastParams, p: [f32; 3]) -> [u8; 3] {
    if !view.pools.color {
        return [0; 3];
    }
    let Some(g) = tc::voxel_from_point(p, rp.inv_voxel) else {
        return [0; 3];
    };
    match (view.sample(g), view.index.voxel_slot(g)) {
        (Some((_, w)), Some(i)) if w as u32 >= rp.weight_threshold => {
            tc::unpack_rgb(view.pools.rgbw[i])
        }
        _ => [0; 3],
    }
}

/// Shared checks of a raycast call; returns the camera constants.
pub(crate) fn check_raycast(
    camera: &PinholeCamera,
    size: ImageSize,
    params: &RaycastParams,
    has_color: bool,
) -> Result<Intrinsics32, TsdfError> {
    check_fp_env()?;
    params.validate()?;
    if params.colors && !has_color {
        return Err(TsdfError::InvalidParameter {
            field: "colors",
            value: 1.0,
        });
    }
    check_image_size(size)?;
    pinhole_constants(camera)
}

/// Splits `maps` (host images, built by [`RaycastMaps::new`]) into output
/// slices.
pub(crate) fn maps_out<'a>(
    params: &RaycastParams,
    maps: &'a mut RaycastMaps,
) -> Result<RayOut<'a>, TsdfError> {
    if params.colors && maps.colors.is_none() {
        return Err(TsdfError::InvalidParameter {
            field: "colors",
            value: 0.0,
        });
    }
    let colors = match maps.colors.as_mut() {
        Some(c) => {
            let s = c.as_slice_mut();
            if params.colors {
                Some(s)
            } else {
                s.fill(0);
                None
            }
        }
        None => None,
    };
    Ok(RayOut {
        depth: Some(maps.depth.as_slice_mut()),
        vertices: maps.vertices.as_slice_mut(),
        normals: maps.normals.as_slice_mut(),
        colors,
        tiles: &mut maps.tiles,
    })
}

/// Output slices of an ICP level (vertices and normals only); drops its
/// sensor depth sigmas, which do not describe the model view.
pub(crate) fn level_out(level: &mut RgbdLevel) -> Result<RayOut<'_>, TsdfError> {
    level.depth_sigmas = None;
    check_host(&level.vertices)?;
    check_host(&level.normals)?;
    Ok(RayOut {
        depth: None,
        vertices: level.vertices.as_slice_mut(),
        normals: level.normals.as_slice_mut(),
        colors: None,
        tiles: &mut level.ray_tiles,
    })
}

impl TsdfVolume {
    /// Raycasts a pinhole view of the volume.
    ///
    /// Before marching, every allocated block marks its camera-z range in
    /// the 8x8-pixel tiles it projects onto; each ray marches its tile's
    /// range widened by a voxel, within `[depth_min, depth_max)`, and an
    /// empty tile misses. All views of one call share the map, so a view's
    /// hit bits can depend on the others (within a voxel). Along the ray it
    /// steps: in an
    /// unallocated block, to the first one-voxel step past it (at least
    /// one step), so it never jumps a block the ray crosses; one voxel
    /// over voxels below the weight threshold, else
    /// `max(tsdf * truncation, voxel_size)`. The first `tsdf >= 0 -> tsdf < 0`
    /// crossing of consecutive valid samples is the hit, refined linearly.
    /// The normal is the trilinear gradient of the 8 surrounding voxels
    /// (zero unless all are valid), in the camera frame, facing the camera.
    ///
    /// Inside a rayon pool of more than one thread (`pool.install`) the
    /// rows run in parallel, with the same bits; elsewhere serially. Each
    /// pool's workers are checked once, on its first call, so they must
    /// keep the default FP environment for the pool's lifetime (any
    /// `TsdfKernel`).
    ///
    /// # Arguments
    ///
    /// * `camera` - Intrinsics of the view, without distortion; the maps
    ///   set its size.
    /// * `volume_from_camera` - Camera pose in the volume frame.
    /// * `params` - March range, weight threshold, step cap, colour.
    /// * `maps` - Output maps.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the maps hold the view.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidIntrinsics`], [`TsdfError::DistortedCamera`],
    /// [`TsdfError::InvalidTransform`], [`TsdfError::InvalidParameter`]
    /// (params, colours requested without colour storage, or maps without
    /// a colour map), [`TsdfError::FpEnvironment`].
    pub fn raycast_into(
        &self,
        camera: &PinholeCamera,
        volume_from_camera: &Pose3d,
        params: &RaycastParams,
        maps: &mut RaycastMaps,
    ) -> Result<(), TsdfError> {
        let size = maps.size();
        let k = check_raycast(camera, size, params, self.pools.color)?;
        let rp = core_params(&self.layout, &k, volume_from_camera, params)?;
        let out = maps_out(params, maps)?;
        let view = self.view();
        raycast_views(size, &[rp], |_| view, out)
    }

    /// Raycasts into an RGB-D ICP level (vertex and normal maps, at the
    /// level's camera), so frame-to-model ICP consumes the model view. The
    /// level's depth sigmas are dropped.
    ///
    /// Rows run in parallel inside a rayon pool, as in [`Self::raycast_into`].
    ///
    /// # Arguments
    ///
    /// * `volume_from_camera` - Camera pose in the volume frame.
    /// * `params` - March parameters (`colors` is ignored).
    /// * `level` - Level to refill, e.g. from [`RgbdLevel::zeroed`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once the level holds the view.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidIntrinsics`], [`TsdfError::DistortedCamera`],
    /// [`TsdfError::InvalidTransform`], [`TsdfError::InvalidParameter`]
    /// (params), [`TsdfError::FpEnvironment`], [`TsdfError::Image`] for
    /// level maps not in host memory.
    pub fn raycast_level_into(
        &self,
        volume_from_camera: &Pose3d,
        params: &RaycastParams,
        level: &mut RgbdLevel,
    ) -> Result<(), TsdfError> {
        let params = RaycastParams {
            colors: false,
            ..*params
        };
        let size = level.size();
        let k = check_raycast(level.camera(), size, &params, self.pools.color)?;
        let rp = core_params(&self.layout, &k, volume_from_camera, &params)?;
        let view = self.view();
        raycast_views(size, &[rp], |_| view, level_out(level)?)
    }

    /// Raycasts every level of an RGB-D ICP pyramid at its own camera.
    ///
    /// Rows run in parallel inside a rayon pool, as in [`Self::raycast_into`].
    ///
    /// # Arguments
    ///
    /// * `volume_from_camera` - Camera pose in the volume frame.
    /// * `params` - March parameters (`colors` is ignored).
    /// * `pyramid` - Pyramid to refill, e.g. from [`RgbdPyramid::zeroed`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once every level holds the view.
    ///
    /// # Errors
    ///
    /// As [`TsdfVolume::raycast_level_into`].
    pub fn raycast_pyramid_into(
        &self,
        volume_from_camera: &Pose3d,
        params: &RaycastParams,
        pyramid: &mut RgbdPyramid,
    ) -> Result<(), TsdfError> {
        for level in pyramid.levels.iter_mut() {
            self.raycast_level_into(volume_from_camera, params, level)?;
        }
        Ok(())
    }
}
