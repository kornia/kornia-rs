//! Shared per-voxel and per-pixel TSDF math. The host lib loads this file
//! through `#[path]` (stable, `no_std`); every backend that keeps the rules
//! below gives the same bits. The op order is normative:
//! each `+ - * /` is one IEEE binary32 op, fma comes only from `F32Ops` (one
//! lane) or `LaneOps` (a SIMD register, same bits per lane).
//!
//! Rules for this file:
//! - no `std`, no `alloc`, no `unsafe`, no nested file modules (a `#[path]`
//!   load resolves them differently), edition-neutral code;
//! - no inherent `f32::{mul_add, floor, min, max, clamp}`;
//! - every fn `#[inline(always)]`.

// Every gate is an ordered compare written so that NaN fails it; rewriting
// them as `contains`/`clamp`/iterators would change the op order.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::manual_range_contains,
    clippy::manual_clamp,
    clippy::needless_range_loop
)]

use core::ops::{Add, BitAnd, Div, Mul, Sub};

/// Float ops the shared core cannot spell itself (stable `no_std` has no
/// `f32::mul_add`). Every impl must be correctly rounded.
pub trait F32Ops {
    /// `RN(a * b + c)`, one rounding.
    fn fma(a: f32, b: f32, c: f32) -> f32;
}

/// Exact floor for finite `|x| < 2^31`; callers range-check first.
#[inline(always)]
pub fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    t - (((t as f32) > x) as i32)
}

// --------------------------------------------------------------- lanes ----

/// A register of lanes with the core's ops that need no fma,
/// lane by lane: IEEE `+ - * /`, ordered compares (false on NaN), selects,
/// exact int-to-float conversions. `f32` is the
/// one-lane case (mask `bool`); a SIMD backend supplies a vector type with
/// the same bits in every lane, so the per-voxel math below is written once.
pub trait Lanes:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    /// Lane mask.
    type M: Copy + BitAnd<Output = Self::M>;
    /// `u32` lanes; callers keep sums in range.
    type U: Copy + Add<Output = Self::U>;
    /// `i32` lanes.
    type I: Copy;
    /// `x` in every lane.
    fn splat(x: f32) -> Self;
    /// `x` in every lane.
    fn splat_u(x: u32) -> Self::U;
    /// `a < b`.
    fn lt(a: Self, b: Self) -> Self::M;
    /// `a > b`.
    fn gt(a: Self, b: Self) -> Self::M;
    /// `a >= b`.
    fn ge(a: Self, b: Self) -> Self::M;
    /// `a > b` on `u32` lanes.
    fn gt_u(a: Self::U, b: Self::U) -> Self::M;
    /// `a` where `m` is set, else `b`.
    fn select(m: Self::M, a: Self, b: Self) -> Self;
    /// `a` where `m` is set, else `b`.
    fn select_u(m: Self::M, a: Self::U, b: Self::U) -> Self::U;
    /// `x as f32`, exact below `2^24`.
    fn from_u32(x: Self::U) -> Self;
    /// `x as f32`, exact for `|x| <= 2^24`.
    fn from_i32(x: Self::I) -> Self;
}

impl Lanes for f32 {
    type M = bool;
    type U = u32;
    type I = i32;

    #[inline(always)]
    fn splat(x: f32) -> f32 {
        x
    }

    #[inline(always)]
    fn splat_u(x: u32) -> u32 {
        x
    }

    #[inline(always)]
    fn lt(a: f32, b: f32) -> bool {
        a < b
    }

    #[inline(always)]
    fn gt(a: f32, b: f32) -> bool {
        a > b
    }

    #[inline(always)]
    fn ge(a: f32, b: f32) -> bool {
        a >= b
    }

    #[inline(always)]
    fn gt_u(a: u32, b: u32) -> bool {
        a > b
    }

    #[inline(always)]
    fn select(m: bool, a: f32, b: f32) -> f32 {
        if m {
            a
        } else {
            b
        }
    }

    #[inline(always)]
    fn select_u(m: bool, a: u32, b: u32) -> u32 {
        if m {
            a
        } else {
            b
        }
    }

    #[inline(always)]
    fn from_u32(x: u32) -> f32 {
        x as f32
    }

    #[inline(always)]
    fn from_i32(x: i32) -> f32 {
        x as f32
    }
}

/// Correctly rounded fma over the lanes `V`; every [`F32Ops`] is the
/// one-lane case.
pub trait LaneOps {
    /// The lane register.
    type V: Lanes;
    /// `RN(a * b + c)` per lane, one rounding.
    fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
}

impl<O: F32Ops> LaneOps for O {
    type V = f32;

    #[inline(always)]
    fn fma(a: f32, b: f32, c: f32) -> f32 {
        O::fma(a, b, c)
    }
}

/// Lane mask of [`LaneOps`] `O`.
pub type Mask<O> = <<O as LaneOps>::V as Lanes>::M;

// ---------------------------------------------------------------- grid ----

/// Voxel coordinates lie in `[-VOXEL_LIMIT, VOXEL_LIMIT)` on every axis.
pub const VOXEL_LIMIT: i32 = 1 << 22;
/// `VOXEL_LIMIT` as `f32` (exact).
pub const G_F: f32 = 4_194_304.0;
/// Bits per packed block coordinate.
pub const KEY_BITS: u32 = 21;
/// Bias that maps a block coordinate in `[-2^20, 2^20)` to `[0, 2^21)`.
pub const KEY_BIAS: i32 = 1 << 20;
/// Mask of one packed coordinate.
pub const KEY_MASK: u64 = (1 << KEY_BITS) - 1;
/// Empty hash slot; bit 63 is never set in a valid key.
pub const EMPTY_KEY: u64 = u64::MAX;
/// `log2` of the block edge `B` in voxels.
pub const BLOCK_LOG2: u32 = 3;
/// Block edge `B` in voxels.
pub const BLOCK_DIM: i32 = 1 << BLOCK_LOG2;
/// Voxels per block, `B³`.
pub const BLOCK_VOXELS: usize = 1 << (3 * BLOCK_LOG2);
/// Fibonacci hashing multiplier of the block hash.
pub const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

/// Grid constants, derived once on the host (`inv_*` in `f32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// Voxel edge in metres.
    pub voxel_size: f32,
    /// `voxel_size * 0.5` (exact).
    pub half_voxel: f32,
    /// `1.0 / voxel_size`.
    pub inv_voxel: f32,
    /// Truncation distance in metres.
    pub trunc: f32,
    /// `1.0 / trunc`.
    pub inv_trunc: f32,
}

/// Packs block coordinates in `[-2^20, 2^20)`; ascending keys are ascending
/// lexicographic `(x, y, z)`.
#[inline(always)]
pub fn pack_block_key(b: [i32; 3]) -> u64 {
    let f = |v: i32| ((v + KEY_BIAS) as u32 as u64) & KEY_MASK;
    (f(b[0]) << (2 * KEY_BITS)) | (f(b[1]) << KEY_BITS) | f(b[2])
}

/// Inverse of [`pack_block_key`].
#[inline(always)]
pub fn unpack_block_key(k: u64) -> [i32; 3] {
    let g = |s: u32| (((k >> s) & KEY_MASK) as i32) - KEY_BIAS;
    [g(2 * KEY_BITS), g(KEY_BITS), g(0)]
}

/// Centre of voxel `g`: `fma(g, voxel_size, half_voxel)` per axis, equal to
/// `(g + 0.5) * voxel_size` bit for bit under `|g| < 2^22`.
#[inline(always)]
pub fn voxel_centre<O: F32Ops>(g: [i32; 3], voxel_size: f32, half_voxel: f32) -> [f32; 3] {
    [
        voxel_axis::<O>(g[0], voxel_size, half_voxel),
        voxel_axis::<O>(g[1], voxel_size, half_voxel),
        voxel_axis::<O>(g[2], voxel_size, half_voxel),
    ]
}

/// One centre coordinate of voxel coordinates `g`:
/// `fma(g, voxel_size, half_voxel)`.
#[inline(always)]
pub fn voxel_axis<O: LaneOps>(g: <O::V as Lanes>::I, voxel_size: f32, half_voxel: f32) -> O::V {
    let s = O::V::splat;
    O::fma(O::V::from_i32(g), s(voxel_size), s(half_voxel))
}

/// In-block index `lx + B * (ly + B * lz)` of local coordinates, each in
/// `[0, B)`.
#[inline(always)]
pub fn local_index(l: [i32; 3]) -> usize {
    (l[0] | ((l[1] | (l[2] << BLOCK_LOG2)) << BLOCK_LOG2)) as usize
}

// ---------------------------------------------------------- transforms ----

/// Rigid transform in `f32`: row-major rotation and translation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rigid {
    /// Row-major rotation, `r[3 * i + j] = R[i][j]`.
    pub r: [f32; 9],
    /// Translation.
    pub t: [f32; 3],
}

/// `R * p + t`; x (the fastest voxel index) is the outermost fma, so a
/// hoisted per-row partial gives the same bits.
#[inline(always)]
pub fn xform<O: LaneOps>(r: &[f32; 9], t: &[f32; 3], p: [O::V; 3]) -> [O::V; 3] {
    xform_x::<O>(r, xform_yz::<O>(r, t, p[1], p[2]), p[0])
}

/// The inner part of [`xform`] per row, `fma(r[3i+1], p1, fma(r[3i+2], p2,
/// t[i]))`: constant along a voxel x-row, so callers may hoist it.
#[inline(always)]
pub fn xform_yz<O: LaneOps>(r: &[f32; 9], t: &[f32; 3], p1: O::V, p2: O::V) -> [O::V; 3] {
    let s = O::V::splat;
    [
        O::fma(s(r[1]), p1, O::fma(s(r[2]), p2, s(t[0]))),
        O::fma(s(r[4]), p1, O::fma(s(r[5]), p2, s(t[1]))),
        O::fma(s(r[7]), p1, O::fma(s(r[8]), p2, s(t[2]))),
    ]
}

/// Finishes [`xform`] from its inner part `a`: `fma(r[3i], p0, a[i])`.
#[inline(always)]
pub fn xform_x<O: LaneOps>(r: &[f32; 9], a: [O::V; 3], p0: O::V) -> [O::V; 3] {
    let s = O::V::splat;
    [
        O::fma(s(r[0]), p0, a[0]),
        O::fma(s(r[3]), p0, a[1]),
        O::fma(s(r[6]), p0, a[2]),
    ]
}

// --------------------------------------------------------------- depth ----

/// A raw depth sample (`u16` units or `f32`).
pub trait RawDepth: Copy {
    /// The sample in metres if it is a measurement inside
    /// `[range_min, range_max)`.
    fn metres(self, mpu: f32, range_min: f32, range_max: f32) -> Option<f32>;
}

impl RawDepth for u16 {
    #[inline(always)]
    fn metres(self, mpu: f32, range_min: f32, range_max: f32) -> Option<f32> {
        if self == 0 {
            return None;
        }
        let d = (self as f32) * mpu;
        if d >= range_min && d < range_max {
            Some(d)
        } else {
            None
        }
    }
}

impl RawDepth for f32 {
    #[inline(always)]
    fn metres(self, mpu: f32, range_min: f32, range_max: f32) -> Option<f32> {
        let d = self * mpu;
        // finite and positive, NaN-false
        if !(d > 0.0 && d < f32::INFINITY) {
            return None;
        }
        if d >= range_min && d < range_max {
            Some(d)
        } else {
            None
        }
    }
}

// ------------------------------------------------------------- pinhole ----

/// Per-observation pinhole constants (host-derived, passed verbatim).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinholeParams {
    /// Volume to sensor.
    pub sensor_from_volume: Rigid,
    /// Sensor to volume.
    pub volume_from_sensor: Rigid,
    /// Focal length x (pixels).
    pub fx: f32,
    /// Focal length y (pixels).
    pub fy: f32,
    /// Principal point x (pixels).
    pub cx: f32,
    /// Principal point y (pixels).
    pub cy: f32,
    /// `(1 / fx) as f32`, from `f64`.
    pub inv_fx: f32,
    /// `(1 / fy) as f32`, from `f64`.
    pub inv_fy: f32,
    /// Image width.
    pub width: u32,
    /// `width as f32` (exact).
    pub width_f: f32,
    /// `height as f32` (exact).
    pub height_f: f32,
    /// Metres per depth unit.
    pub mpu: f32,
    /// Smallest kept depth (metres, `> 0`).
    pub range_min: f32,
    /// Depth upper bound (metres, exclusive).
    pub range_max: f32,
}

/// The gates and `coord + 0.5` of sensor-frame points `s`: the mask of
/// `z >= range_min` and inside the image, and `(uh, vh)`. Lanes failing
/// cheirality divide `1 / 1`, never by their own `z`.
#[inline(always)]
pub fn pinhole_coords<O: LaneOps>(p: &PinholeParams, s: [O::V; 3]) -> (Mask<O>, O::V, O::V) {
    let f = O::V::splat;
    let ok = O::V::ge(s[2], f(p.range_min));
    let iz = f(1.0) / O::V::select(ok, s[2], f(1.0));
    let u = O::fma(f(p.fx), s[0] * iz, f(p.cx));
    let v = O::fma(f(p.fy), s[1] * iz, f(p.cy));
    let uh = u + f(0.5);
    let vh = v + f(0.5);
    let inside = O::V::ge(uh, f(0.0))
        & O::V::lt(uh, f(p.width_f))
        & O::V::ge(vh, f(0.0))
        & O::V::lt(vh, f(p.height_f));
    (ok & inside, uh, vh)
}

/// Pixel index of gated `(uh, vh)`: trunc == floor for these non-negative,
/// range-checked values.
#[inline(always)]
pub fn pinhole_index(p: &PinholeParams, uh: f32, vh: f32) -> u32 {
    let (px, py) = (uh as i32, vh as i32);
    (py as u32) * p.width + (px as u32)
}

/// Projective signed distance `d - z` of the voxel centre `c` (volume frame)
/// and its depth-pixel index.
///
/// # Panics
///
/// If `depth.len() < p.width * height` of the sensor (out-of-bounds index).
#[inline(always)]
pub fn pinhole_sdf<O: F32Ops, D: RawDepth>(
    p: &PinholeParams,
    depth: &[D],
    c: [f32; 3],
) -> Option<(f32, u32)> {
    let s = xform::<O>(&p.sensor_from_volume.r, &p.sensor_from_volume.t, c);
    let (ok, uh, vh) = pinhole_coords::<O>(p, s);
    if !ok {
        return None;
    }
    pinhole_sample(p, depth, uh, vh, s[2])
}

/// The depth sample of a gated point (`uh`, `vh` from [`pinhole_coords`],
/// camera z `z`): `(d - z, pixel index)`, `None` without a kept sample.
///
/// # Panics
///
/// If `depth` does not cover the sensor image (out-of-bounds index).
#[inline(always)]
pub fn pinhole_sample<D: RawDepth>(
    p: &PinholeParams,
    depth: &[D],
    uh: f32,
    vh: f32,
    z: f32,
) -> Option<(f32, u32)> {
    let idx = pinhole_index(p, uh, vh);
    let d = depth[idx as usize].metres(p.mpu, p.range_min, p.range_max)?;
    Some((d - z, idx))
}

/// Sensor-frame point of pixel `(px, py)` at depth `d`.
#[inline(always)]
pub fn pinhole_point(p: &PinholeParams, px: u32, py: u32, d: f32) -> [f32; 3] {
    let xn = (px as f32 - p.cx) * p.inv_fx;
    let yn = (py as f32 - p.cy) * p.inv_fy;
    [xn * d, yn * d, d]
}

// --------------------------------------------------------------- touch ----

/// Block-coordinate box `[lo, hi]` touched by the band `pv ± trunc` of a
/// measured volume-frame point, `None` when it leaves the voxel domain.
#[inline(always)]
pub fn touch_box(pv: [f32; 3], g: &Grid) -> Option<([i32; 3], [i32; 3])> {
    let mut blo = [0i32; 3];
    let mut bhi = [0i32; 3];
    for a in 0..3 {
        let lo = (pv[a] - g.trunc) * g.inv_voxel;
        let hi = (pv[a] + g.trunc) * g.inv_voxel;
        if !(lo >= -G_F && hi < G_F) {
            return None;
        }
        blo[a] = floor_i32(lo) >> BLOCK_LOG2;
        bhi[a] = floor_i32(hi) >> BLOCK_LOG2;
    }
    Some((blo, bhi))
}

// -------------------------------------------------------------- update ----

/// Truncated, normalised distance in `[-1, 1]`; `None` behind the band
/// (`sdf < -trunc`) or NaN. Free space (`sdf >= trunc`) is exactly `1.0`.
#[inline(always)]
pub fn truncate(sdf: f32, trunc: f32, inv_trunc: f32) -> Option<f32> {
    let (ok, x) = truncate_lanes::<f32>(sdf, trunc, inv_trunc);
    if ok {
        Some(x)
    } else {
        None
    }
}

/// [`truncate`] per lane: the mask of `sdf >= -trunc` and the clamped value.
#[inline(always)]
pub fn truncate_lanes<V: Lanes>(sdf: V, trunc: f32, inv_trunc: f32) -> (V::M, V) {
    let one = V::splat(1.0);
    let ok = V::ge(sdf, V::splat(-trunc));
    let x = V::select(V::lt(sdf, V::splat(trunc)), sdf * V::splat(inv_trunc), one);
    let x = V::select(V::gt(x, one), one, x);
    let x = V::select(V::lt(x, V::splat(-1.0)), V::splat(-1.0), x);
    (ok, x)
}

/// Running mean with the uncapped count `n = w0 + 1`:
/// `fma(tsd - old, 1 / n, old)`, weight capped at `max_weight`.
#[inline(always)]
pub fn update_tsdf<O: F32Ops>(old: f32, w0: u16, tsd: f32, max_weight: u16) -> (f32, u16) {
    let (t, w) = update_tsdf_lanes::<O>(old, w0 as u32, tsd, max_weight);
    // w <= max_weight
    (t, w as u16)
}

/// [`update_tsdf`] per lane, weights as `u32` lanes.
#[inline(always)]
pub fn update_tsdf_lanes<O: LaneOps>(
    old: O::V,
    w0: <O::V as Lanes>::U,
    tsd: O::V,
    max_weight: u16,
) -> (O::V, <O::V as Lanes>::U) {
    let n = w0 + O::V::splat_u(1);
    let rc = O::V::splat(1.0) / O::V::from_u32(n);
    let t = O::fma(tsd - old, rc, old);
    let cap = O::V::splat_u(max_weight as u32);
    (t, O::V::select_u(O::V::gt_u(n, cap), cap, n))
}

/// `c + 0.5` rounded down, clamped to 255 explicitly (`c` in `[0, 255]`).
#[inline(always)]
pub fn round_u8(c: f32) -> u8 {
    let hc = c + 0.5;
    if hc >= 255.0 {
        255
    } else {
        (hc as u32) as u8
    }
}

/// Colour running mean on packed `r | g << 8 | b << 16 | weight << 24`.
#[inline(always)]
pub fn update_color<O: F32Ops>(s: u32, rgb: [u8; 3], max_color_weight: u8) -> u32 {
    let cw0 = s >> 24;
    let rc = 1.0 / ((cw0 + 1) as f32);
    let mut out = 0u32;
    for ch in 0..3 {
        let c_old = ((s >> (8 * ch)) & 0xff) as f32;
        let c_obs = rgb[ch] as f32;
        let c = O::fma(c_obs - c_old, rc, c_old);
        out |= (round_u8(c) as u32) << (8 * ch);
    }
    let cw = if cw0 + 1 > max_color_weight as u32 {
        max_color_weight as u32
    } else {
        cw0 + 1
    };
    out | (cw << 24)
}

/// RGB bytes of a packed colour.
#[inline(always)]
pub fn unpack_rgb(s: u32) -> [u8; 3] {
    [
        (s & 0xff) as u8,
        ((s >> 8) & 0xff) as u8,
        ((s >> 16) & 0xff) as u8,
    ]
}

// ---------------------------------------------------------------- hash ----

/// First probe slot of `key` in a table of `2^log2_cap` slots
/// (`1 <= log2_cap <= 63`).
#[inline(always)]
pub fn hash_slot(key: u64, log2_cap: u32) -> usize {
    (key.wrapping_mul(HASH_MUL) >> (64 - log2_cap)) as usize
}

/// Linear-probe lookup; `keys.len() == vals.len() == 2^log2_cap`,
/// `1 <= log2_cap <= 63`. `None` at an empty slot, after a full cycle, or
/// for [`EMPTY_KEY`] (never stored).
///
/// # Panics
///
/// If the slices are shorter than `2^log2_cap`.
#[inline(always)]
pub fn hash_lookup(keys: &[u64], vals: &[u32], log2_cap: u32, key: u64) -> Option<u32> {
    let n = 1usize << log2_cap;
    let mask = n - 1;
    let mut i = hash_slot(key, log2_cap);
    for _ in 0..n {
        let k = keys[i];
        if k == EMPTY_KEY {
            return None;
        }
        if k == key {
            return Some(vals[i]);
        }
        i = (i + 1) & mask;
    }
    None
}

/// Linear-probe insert of a key not in the table; `false` if it is full or
/// `key` is [`EMPTY_KEY`]. `keys.len() == vals.len() == 2^log2_cap`, a
/// power of two.
#[inline(always)]
pub fn hash_insert(keys: &mut [u64], vals: &mut [u32], log2_cap: u32, key: u64, val: u32) -> bool {
    if key == EMPTY_KEY {
        return false;
    }
    let mask = keys.len() - 1;
    let mut i = hash_slot(key, log2_cap);
    for _ in 0..keys.len() {
        if keys[i] == EMPTY_KEY {
            keys[i] = key;
            vals[i] = val;
            return true;
        }
        i = (i + 1) & mask;
    }
    false
}
