//! `kornia_rs.k3d.TsdfVolume` / `SubmapTsdf` — TSDF fusion, raycast and
//! meshing, on the CPU or (with a `stream`) on CUDA.

use std::collections::HashMap;

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::mesh::TriangleMesh;
use kornia_3d::pose::Pose3d;
use kornia_3d::tsdf::{
    AgentId, AgentStep, DepthRange, DepthRef, IntegrateStats, MeshParams, PinholeSensor,
    PoolGrowth, RaycastMaps, RaycastParams, RigSensor, SensorFrame, SensorId, SensorObservation,
    SensorRig, SpawnPolicy, SubmapFilter, SubmapFrame, SubmapId, SubmapParams, SubmapPose,
    SubmapTsdf, TsdfError, TsdfKernel, TsdfLayout, TsdfParams, TsdfVolume, TsdfWorkspace,
};
#[cfg(feature = "cuda")]
use kornia_3d::tsdf::{CudaSubmapTsdf, CudaTsdfVolume};
use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_image::{Image, ImageSize};

use crate::image::PyStream;
use crate::pyutils::{c_slice, rows_to_numpy};

/// Maps a [`TsdfError`]: bad input -> `ValueError`, capacity -> `MemoryError`,
/// device hash overflow, device and environment failures -> `RuntimeError`.
fn tsdf_err(e: TsdfError) -> PyErr {
    let msg = e.to_string();
    match e {
        TsdfError::PoolFull { .. }
        | TsdfError::TooManySubmaps { .. }
        | TsdfError::MeshTooLarge { .. } => PyMemoryError::new_err(msg),
        TsdfError::FpEnvironment | TsdfError::CorruptIndex => PyRuntimeError::new_err(msg),
        #[cfg(feature = "cuda")]
        TsdfError::Cuda(_)
        | TsdfError::UnsupportedComputeCapability { .. }
        | TsdfError::KernelsUnavailable
        | TsdfError::HashFull { .. } => PyRuntimeError::new_err(msg),
        _ => PyValueError::new_err(msg),
    }
}

fn parse_kernel(kernel: &str) -> PyResult<TsdfKernel> {
    match kernel {
        "simd" => Ok(TsdfKernel::Simd),
        "scalar" => Ok(TsdfKernel::Scalar),
        k => Err(PyValueError::new_err(format!(
            "kernel must be 'simd' or 'scalar', got '{k}'"
        ))),
    }
}

fn parse_growth(growth: &str) -> PyResult<PoolGrowth> {
    match growth {
        "geometric" => Ok(PoolGrowth::Geometric),
        "fixed" => Ok(PoolGrowth::Fixed),
        g => Err(PyValueError::new_err(format!(
            "growth must be 'geometric' or 'fixed', got '{g}'"
        ))),
    }
}

/// A `(3, 3)` float64 K (zero skew, last row `[0, 0, 1]`) as a pinhole.
fn camera_from_k(k: &Bound<'_, PyArray2<f64>>) -> PyResult<PinholeCamera> {
    let d = c_slice(k, "k")?;
    if d.len() != 9 || k.shape()[0] != 3 {
        return Err(PyValueError::new_err("k must be a (3, 3) float64 array"));
    }
    if d[1] != 0.0 || d[3] != 0.0 || d[6] != 0.0 || d[7] != 0.0 || d[8] != 1.0 {
        return Err(PyValueError::new_err(
            "k must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]",
        ));
    }
    Ok(PinholeCamera {
        fx: d[0],
        fy: d[4],
        cx: d[2],
        cy: d[5],
        ..PinholeCamera::IDENTITY
    })
}

/// A row-major `(4, 4)` float64 `a_from_b` with last row `[0, 0, 0, 1]`.
pub(crate) fn pose_from_matrix(m: &Bound<'_, PyArray2<f64>>, what: &str) -> PyResult<Pose3d> {
    let d = c_slice(m, what)?;
    if d.len() != 16 || m.shape()[0] != 4 || d[12..] != [0.0, 0.0, 0.0, 1.0] {
        return Err(PyValueError::new_err(format!(
            "{what} must be a (4, 4) float64 rigid transform with last row [0, 0, 0, 1]"
        )));
    }
    // numpy is row-major, Mat3F64 column-major
    let rotation =
        Mat3F64::from_cols_array(&[d[0], d[4], d[8], d[1], d[5], d[9], d[2], d[6], d[10]]);
    Ok(Pose3d::new(rotation, Vec3F64::new(d[3], d[7], d[11])))
}

pub(crate) fn pose_to_numpy<'py>(
    py: Python<'py>,
    p: &Pose3d,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r = p.rotation.to_cols_array();
    let t = p.translation;
    #[rustfmt::skip]
    let rows = vec![
        r[0], r[3], r[6], t.x,
        r[1], r[4], r[7], t.y,
        r[2], r[5], r[8], t.z,
        0.0, 0.0, 0.0, 1.0,
    ];
    rows_to_numpy(py, rows, 4)
}

/// An owned host depth image of either sample type.
enum OwnedDepth {
    U16(DepthImage<u16>),
    F32(DepthImage<f32>),
}

impl OwnedDepth {
    /// Copies a `(H, W)` uint16 or float32 array; `scale` is units per metre
    /// (default 1000 for uint16, 1 for float32).
    fn from_py(depth: &Bound<'_, PyAny>, scale: Option<f32>) -> PyResult<Self> {
        let depth_err = |e: kornia_3d::depth::DepthError| PyValueError::new_err(e.to_string());
        if let Ok(a) = depth.cast::<PyArray2<u16>>() {
            let img = Image::from_size_slice(shape_size(a.shape()), c_slice(a, "depth")?)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            return Ok(Self::U16(
                DepthImage::new(img, scale.unwrap_or(1000.0)).map_err(depth_err)?,
            ));
        }
        if let Ok(a) = depth.cast::<PyArray2<f32>>() {
            let img = Image::from_size_slice(shape_size(a.shape()), c_slice(a, "depth")?)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            return Ok(Self::F32(
                DepthImage::new(img, scale.unwrap_or(1.0)).map_err(depth_err)?,
            ));
        }
        Err(PyTypeError::new_err(
            "depth must be a (H, W) uint16 or float32 numpy array",
        ))
    }

    fn size(&self) -> ImageSize {
        self.as_ref().size()
    }

    fn as_ref(&self) -> DepthRef<'_> {
        match self {
            Self::U16(d) => d.into(),
            Self::F32(d) => d.into(),
        }
    }
}

fn shape_size(shape: &[usize]) -> ImageSize {
    ImageSize {
        width: shape[1],
        height: shape[0],
    }
}

/// Copies an optional `(H, W, 3)` uint8 array.
fn rgb_from_py(rgb: Option<&Bound<'_, PyArray3<u8>>>) -> PyResult<Option<Image<u8, 3>>> {
    rgb.map(|a| {
        if a.shape()[2] != 3 {
            return Err(PyValueError::new_err("rgb must be a (H, W, 3) uint8 array"));
        }
        Image::from_size_slice(shape_size(a.shape()), c_slice(a, "rgb")?)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })
    .transpose()
}

fn stats_dict<'py>(py: Python<'py>, s: &IntegrateStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("valid_pixels", s.valid_pixels)?;
    d.set_item("touched_blocks", s.touched_blocks)?;
    d.set_item("new_blocks", s.new_blocks)?;
    d.set_item("updated_voxels", s.updated_voxels)?;
    d.set_item("out_of_range", s.out_of_range)?;
    Ok(d)
}

/// Mesh as `(vertices, triangles, normals | None, colors | None)`.
type PyMesh<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<u32>>,
    Option<Bound<'py, PyArray2<f32>>>,
    Option<Bound<'py, PyArray2<u8>>>,
);

fn mesh_to_py<'py>(py: Python<'py>, m: TriangleMesh, params: &MeshParams) -> PyResult<PyMesh<'py>> {
    let normals = if params.normals {
        Some(rows_to_numpy(py, m.normals.into_flattened(), 3)?)
    } else {
        None
    };
    let colors = if params.colors {
        Some(rows_to_numpy(py, m.colors.into_flattened(), 3)?)
    } else {
        None
    };
    Ok((
        rows_to_numpy(py, m.vertices.into_flattened(), 3)?,
        rows_to_numpy(py, m.triangles.into_flattened(), 3)?,
        normals,
        colors,
    ))
}

/// Raycast as `(depth, normals)`.
type PyRaycast<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray3<f32>>);

fn mesh_params(weight_threshold: u16, normals: bool, colors: bool) -> MeshParams {
    MeshParams {
        weight_threshold,
        normals,
        colors,
    }
}

/// The launch stream of `stream`: for a foreign stream, kornia's stream on its device.
#[cfg(feature = "cuda")]
fn launch_stream(s: PyRef<'_, PyStream>) -> PyResult<std::sync::Arc<cudarc::driver::CudaStream>> {
    Ok(crate::image::resolve_stream(Some(s))?.launch)
}

#[allow(clippy::too_many_arguments)]
fn volume_params(
    voxel_size: f32,
    trunc_voxels: f32,
    max_weight: u16,
    max_color_weight: u8,
    color: bool,
    block_capacity: usize,
    growth: &str,
) -> PyResult<(TsdfLayout, TsdfParams)> {
    let layout = TsdfLayout::new(voxel_size, trunc_voxels).map_err(tsdf_err)?;
    let params = TsdfParams {
        max_weight,
        max_color_weight,
        color,
        block_capacity,
        growth: parse_growth(growth)?,
    };
    Ok((layout, params))
}

/// Boxed so the variants stay small.
enum VolumeBackend {
    Cpu {
        vol: Box<TsdfVolume>,
        ws: Box<TsdfWorkspace>,
    },
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaTsdfVolume>),
}

impl VolumeBackend {
    fn integrate(&mut self, obs: &[SensorObservation<'_>]) -> Result<IntegrateStats, TsdfError> {
        match self {
            Self::Cpu { vol, ws } => vol.integrate(ws, obs),
            #[cfg(feature = "cuda")]
            Self::Cuda(v) => v.integrate(obs),
        }
    }

    fn extract_mesh(&mut self, p: &MeshParams) -> Result<TriangleMesh, TsdfError> {
        let mut m = TriangleMesh::new();
        match self {
            Self::Cpu { vol, ws } => vol.extract_mesh_into(ws, p, &mut m)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(v) => v.extract_mesh_into(p, &mut m)?,
        }
        Ok(m)
    }

    fn raycast(
        &mut self,
        cam: &PinholeCamera,
        pose: &Pose3d,
        p: &RaycastParams,
        maps: &mut RaycastMaps,
    ) -> Result<(), TsdfError> {
        match self {
            Self::Cpu { vol, .. } => vol.raycast_into(cam, pose, p, maps),
            #[cfg(feature = "cuda")]
            Self::Cuda(v) => v.raycast_into(cam, pose, p, maps),
        }
    }

    fn layout(&self) -> &TsdfLayout {
        match self {
            Self::Cpu { vol, .. } => vol.layout(),
            #[cfg(feature = "cuda")]
            Self::Cuda(v) => v.layout(),
        }
    }
}

/// A sparse TSDF volume (8³ voxel blocks) fused from pinhole depth images.
///
/// Args:
///     voxel_size: Voxel side in metres.
///     trunc_voxels: Truncation distance in voxels.
///     max_weight: Weight cap (observation count), `>= 1`.
///     max_color_weight: Colour weight cap, `>= 1`.
///     color: Store per-voxel RGB.
///     block_capacity: Blocks reserved up front.
///     growth: "geometric" (double when full) or "fixed" (raise `MemoryError`).
///     kernel: CPU kernel, "simd" or "scalar" (identical results); unused on CUDA.
///     stream: A `kornia_rs.cuda.Stream` to run on the GPU; `None` runs on the CPU.
///         A foreign stream only picks the device; work runs on kornia's stream there.
#[pyclass(name = "TsdfVolume", module = "kornia_rs.k3d")]
pub struct PyTsdfVolume {
    inner: VolumeBackend,
    /// Raycast output, reused while the view size stays the same.
    maps: Option<RaycastMaps>,
}

#[pymethods]
impl PyTsdfVolume {
    #[new]
    #[pyo3(signature = (voxel_size, trunc_voxels = 4.0, *, max_weight = 65535, max_color_weight = 16, color = false, block_capacity = 4096, growth = "geometric", kernel = "simd", stream = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        voxel_size: f32,
        trunc_voxels: f32,
        max_weight: u16,
        max_color_weight: u8,
        color: bool,
        block_capacity: usize,
        growth: &str,
        kernel: &str,
        stream: Option<PyRef<'_, PyStream>>,
    ) -> PyResult<Self> {
        let (layout, params) = volume_params(
            voxel_size,
            trunc_voxels,
            max_weight,
            max_color_weight,
            color,
            block_capacity,
            growth,
        )?;
        let kernel = parse_kernel(kernel)?;
        let inner = match stream {
            #[cfg(feature = "cuda")]
            Some(s) => VolumeBackend::Cuda(Box::new(
                CudaTsdfVolume::new(layout, params, launch_stream(s)?).map_err(tsdf_err)?,
            )),
            #[cfg(not(feature = "cuda"))]
            Some(_) => return Err(crate::image::cuda_not_compiled()),
            None => VolumeBackend::Cpu {
                vol: Box::new(TsdfVolume::new(layout, params).map_err(tsdf_err)?),
                ws: Box::new(TsdfWorkspace::new(kernel)),
            },
        };
        Ok(Self { inner, maps: None })
    }

    /// Fuses one depth image (the GIL is released while integrating).
    ///
    /// Args:
    ///     depth: `(H, W)` uint16 (0 = missing) or float32 (non-finite or <= 0 = missing) camera z.
    ///     k: `(3, 3)` float64 pinhole intrinsics, no skew.
    ///     world_from_camera: `(4, 4)` float64 camera pose in the volume frame.
    ///     depth_scale: Depth units per metre (default 1000 for uint16, 1 for float32).
    ///     rgb: Optional `(H, W, 3)` uint8 colour registered to the depth.
    ///     depth_min: Nearest kept depth (metres).
    ///     depth_max: Farthest kept depth (metres).
    ///
    /// Returns:
    ///     dict with `valid_pixels`, `touched_blocks`, `new_blocks`, `updated_voxels`, `out_of_range`.
    #[pyo3(signature = (depth, k, world_from_camera, *, depth_scale = None, rgb = None, depth_min = 0.1, depth_max = 10.0))]
    #[allow(clippy::too_many_arguments)]
    fn integrate<'py>(
        &mut self,
        py: Python<'py>,
        depth: &Bound<'py, PyAny>,
        k: &Bound<'py, PyArray2<f64>>,
        world_from_camera: &Bound<'py, PyArray2<f64>>,
        depth_scale: Option<f32>,
        rgb: Option<&Bound<'py, PyArray3<u8>>>,
        depth_min: f32,
        depth_max: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let camera = camera_from_k(k)?;
        let pose = pose_from_matrix(world_from_camera, "world_from_camera")?;
        let depth = OwnedDepth::from_py(depth, depth_scale)?;
        let rgb = rgb_from_py(rgb)?;
        let range = DepthRange::new(depth_min, depth_max).map_err(tsdf_err)?;
        let sensor = PinholeSensor::new(&camera, depth.size(), range).map_err(tsdf_err)?;
        let inner = &mut self.inner;
        let stats = py
            .detach(|| {
                inner.integrate(&[SensorObservation {
                    sensor: &sensor,
                    volume_from_sensor: pose,
                    depth: depth.as_ref(),
                    color: rgb.as_ref(),
                }])
            })
            .map_err(tsdf_err)?;
        stats_dict(py, &stats)
    }

    /// Extracts the zero level set with marching cubes.
    ///
    /// Args:
    ///     weight_threshold: Smallest weight of a voxel used, `>= 1`.
    ///     normals: Also return per-vertex normals.
    ///     colors: Also return per-vertex colours (needs `color=True`).
    ///
    /// Returns:
    ///     `(vertices (N, 3) float32, triangles (M, 3) uint32, normals (N, 3) float32 | None, colors (N, 3) uint8 | None)`.
    #[pyo3(signature = (*, weight_threshold = 1, normals = true, colors = false))]
    fn extract_mesh<'py>(
        &mut self,
        py: Python<'py>,
        weight_threshold: u16,
        normals: bool,
        colors: bool,
    ) -> PyResult<PyMesh<'py>> {
        let p = mesh_params(weight_threshold, normals, colors);
        let inner = &mut self.inner;
        let mesh = py.detach(|| inner.extract_mesh(&p)).map_err(tsdf_err)?;
        mesh_to_py(py, mesh, &p)
    }

    /// Raycasts a pinhole view of the surface; pixels without a hit are 0.
    ///
    /// Args:
    ///     k: `(3, 3)` float64 pinhole intrinsics, no skew.
    ///     world_from_camera: `(4, 4)` float64 camera pose in the volume frame.
    ///     width: View width.
    ///     height: View height.
    ///     depth_min: Nearest camera z a ray marches (metres).
    ///     depth_max: Farthest camera z a ray marches, exclusive (metres).
    ///     weight_threshold: Smallest weight of a voxel the ray uses, `>= 1`.
    ///
    /// Returns:
    ///     `(depth (H, W) float32 metres, normals (H, W, 3) float32 in the camera frame)`.
    #[pyo3(signature = (k, world_from_camera, width, height, *, depth_min = 0.1, depth_max = 10.0, weight_threshold = 1))]
    #[allow(clippy::too_many_arguments)]
    fn raycast<'py>(
        &mut self,
        py: Python<'py>,
        k: &Bound<'py, PyArray2<f64>>,
        world_from_camera: &Bound<'py, PyArray2<f64>>,
        width: usize,
        height: usize,
        depth_min: f32,
        depth_max: f32,
        weight_threshold: u16,
    ) -> PyResult<PyRaycast<'py>> {
        let camera = camera_from_k(k)?;
        let pose = pose_from_matrix(world_from_camera, "world_from_camera")?;
        let mut params =
            RaycastParams::new(self.inner.layout(), depth_min, depth_max).map_err(tsdf_err)?;
        params.weight_threshold = weight_threshold;
        let size = ImageSize { width, height };
        let maps = match &mut self.maps {
            Some(m) if m.size() == size => m,
            slot => slot.insert(RaycastMaps::new(size, false).map_err(tsdf_err)?),
        };
        let inner = &mut self.inner;
        py.detach(|| inner.raycast(&camera, &pose, &params, maps))
            .map_err(tsdf_err)?;
        let depth = PyArray1::from_vec(py, maps.depth().to_vec())
            .reshape([height, width])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let normals = PyArray1::from_vec(py, maps.normals().to_vec())
            .reshape([height, width, 3])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((depth, normals))
    }

    /// Allocated voxel blocks.
    #[getter]
    fn num_blocks(&self) -> usize {
        match &self.inner {
            VolumeBackend::Cpu { vol, .. } => vol.num_blocks(),
            #[cfg(feature = "cuda")]
            VolumeBackend::Cuda(v) => v.num_blocks(),
        }
    }

    /// Bytes held (host for the CPU volume, device for CUDA).
    #[getter]
    fn memory_bytes(&self) -> usize {
        match &self.inner {
            VolumeBackend::Cpu { vol, .. } => vol.memory_bytes(),
            #[cfg(feature = "cuda")]
            VolumeBackend::Cuda(v) => v.memory_bytes(),
        }
    }
}

/// One depth camera of a `SubmapTsdf` agent's rig.
///
/// Args:
///     sensor_id: Id unique within the rig.
///     k: `(3, 3)` float64 pinhole intrinsics, no skew.
///     width: Depth image width.
///     height: Depth image height.
///     body_from_sensor: `(4, 4)` float64 sensor pose on the body (default identity).
///     depth_min: Nearest kept depth (metres).
///     depth_max: Farthest kept depth (metres).
#[pyclass(name = "TsdfSensor", module = "kornia_rs.k3d", frozen)]
pub struct PyTsdfSensor(RigSensor);

#[pymethods]
impl PyTsdfSensor {
    #[new]
    #[pyo3(signature = (sensor_id, k, width, height, body_from_sensor = None, *, depth_min = 0.1, depth_max = 10.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sensor_id: u32,
        k: &Bound<'_, PyArray2<f64>>,
        width: usize,
        height: usize,
        body_from_sensor: Option<&Bound<'_, PyArray2<f64>>>,
        depth_min: f32,
        depth_max: f32,
    ) -> PyResult<Self> {
        let camera = camera_from_k(k)?;
        let range = DepthRange::new(depth_min, depth_max).map_err(tsdf_err)?;
        let sensor =
            PinholeSensor::new(&camera, ImageSize { width, height }, range).map_err(tsdf_err)?;
        let body_from_sensor = body_from_sensor
            .map(|m| pose_from_matrix(m, "body_from_sensor"))
            .transpose()?
            .unwrap_or(Pose3d::IDENTITY);
        Ok(Self(RigSensor {
            id: SensorId(sensor_id),
            sensor,
            body_from_sensor,
        }))
    }
}

/// Boxed so the variants stay small.
enum SubmapBackend {
    Cpu {
        map: Box<SubmapTsdf>,
        ws: Box<TsdfWorkspace>,
    },
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaSubmapTsdf>),
}

impl SubmapBackend {
    fn add_agent(
        &mut self,
        agent: AgentId,
        rig: SensorRig,
        spawn: SpawnPolicy,
    ) -> Result<(), TsdfError> {
        match self {
            Self::Cpu { map, .. } => map.add_agent(agent, rig, spawn),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.add_agent(agent, rig, spawn),
        }
    }

    fn integrate(
        &mut self,
        step: &AgentStep<'_>,
    ) -> Result<kornia_3d::tsdf::StepReport, TsdfError> {
        match self {
            Self::Cpu { map, ws } => map.integrate(ws, step),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.integrate(step),
        }
    }

    fn set_submap_poses(&mut self, poses: &[SubmapPose]) -> Result<(), TsdfError> {
        match self {
            Self::Cpu { map, .. } => map.set_submap_poses(poses),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.set_submap_poses(poses),
        }
    }

    fn submap_ids(&self) -> Vec<SubmapId> {
        match self {
            Self::Cpu { map, .. } => map.submap_ids().collect(),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.submap_ids().collect(),
        }
    }

    fn submap_pose(&self, id: SubmapId) -> Option<Pose3d> {
        match self {
            Self::Cpu { map, .. } => map.submap_pose(id),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.submap_pose(id),
        }
    }

    fn extract_mesh(
        &mut self,
        filter: SubmapFilter<'_>,
        p: &MeshParams,
    ) -> Result<TriangleMesh, TsdfError> {
        let mut m = TriangleMesh::new();
        match self {
            Self::Cpu { map, ws } => map.extract_mesh_into(ws, filter, p, &mut m)?,
            #[cfg(feature = "cuda")]
            Self::Cuda(c) => c.extract_mesh_into(filter, p, &mut m)?,
        }
        Ok(m)
    }

    fn memory(&self, agent: Option<AgentId>) -> kornia_3d::tsdf::MemoryReport {
        match self {
            Self::Cpu { map, .. } => map.memory_bytes(agent),
            #[cfg(feature = "cuda")]
            Self::Cuda(m) => m.memory_bytes(agent),
        }
    }
}

fn submap_id((agent, seq): (u32, u32)) -> SubmapId {
    SubmapId {
        agent: AgentId(agent),
        seq,
    }
}

/// TSDF submaps of several agents; a loop closure moves submaps rigidly
/// (`set_submap_poses`) without re-integrating. Submap ids are
/// `(agent, seq)` tuples.
///
/// Args:
///     voxel_size: Voxel side in metres.
///     trunc_voxels: Truncation distance in voxels.
///     max_weight: Weight cap (observation count), `>= 1`.
///     max_color_weight: Colour weight cap, `>= 1`.
///     color: Store per-voxel RGB.
///     block_capacity: Blocks reserved per submap (its cap under "fixed" growth).
///     arena_blocks: Voxel pages of the shared arena.
///     max_submaps: Submap slots.
///     growth: "geometric" (double when full) or "fixed" (raise `MemoryError`).
///     kernel: CPU kernel, "simd" or "scalar" (identical results); unused on CUDA.
///     stream: A `kornia_rs.cuda.Stream` to run on the GPU; `None` runs on the CPU.
///         A foreign stream only picks the device; work runs on kornia's stream there.
#[pyclass(name = "SubmapTsdf", module = "kornia_rs.k3d")]
pub struct PySubmapTsdf {
    inner: SubmapBackend,
}

#[pymethods]
impl PySubmapTsdf {
    #[new]
    #[pyo3(signature = (voxel_size, trunc_voxels = 4.0, *, max_weight = 65535, max_color_weight = 16, color = false, block_capacity = 1024, arena_blocks = 16384, max_submaps = 64, growth = "geometric", kernel = "simd", stream = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        voxel_size: f32,
        trunc_voxels: f32,
        max_weight: u16,
        max_color_weight: u8,
        color: bool,
        block_capacity: usize,
        arena_blocks: usize,
        max_submaps: usize,
        growth: &str,
        kernel: &str,
        stream: Option<PyRef<'_, PyStream>>,
    ) -> PyResult<Self> {
        let (layout, volume) = volume_params(
            voxel_size,
            trunc_voxels,
            max_weight,
            max_color_weight,
            color,
            block_capacity,
            growth,
        )?;
        let params = SubmapParams {
            layout,
            volume,
            arena_blocks,
            max_submaps,
        };
        let kernel = parse_kernel(kernel)?;
        let inner = match stream {
            #[cfg(feature = "cuda")]
            Some(s) => SubmapBackend::Cuda(Box::new(
                CudaSubmapTsdf::new(params, launch_stream(s)?).map_err(tsdf_err)?,
            )),
            #[cfg(not(feature = "cuda"))]
            Some(_) => return Err(crate::image::cuda_not_compiled()),
            None => SubmapBackend::Cpu {
                map: Box::new(SubmapTsdf::new(params).map_err(tsdf_err)?),
                ws: Box::new(TsdfWorkspace::new(kernel)),
            },
        };
        Ok(Self { inner })
    }

    /// Registers an agent with its rig and submap spawn policy (`None`
    /// disables a criterion; with all `None` the agent keeps one submap).
    ///
    /// Args:
    ///     agent: New agent id.
    ///     sensors: The rig, a list of `TsdfSensor`.
    ///     max_steps: Steps per submap.
    ///     max_translation: Body travel per submap (metres).
    ///     max_rotation: Body rotation per submap (radians).
    ///     max_blocks: Blocks per submap.
    ///     frame: Frame of a new submap, "translation" (identity rotation at the
    ///         body position) or "body" (the body pose).
    #[pyo3(signature = (agent, sensors, *, max_steps = None, max_translation = None, max_rotation = None, max_blocks = None, frame = "translation"))]
    #[allow(clippy::too_many_arguments)]
    fn add_agent(
        &mut self,
        agent: u32,
        sensors: Vec<PyRef<'_, PyTsdfSensor>>,
        max_steps: Option<u32>,
        max_translation: Option<f64>,
        max_rotation: Option<f64>,
        max_blocks: Option<usize>,
        frame: &str,
    ) -> PyResult<()> {
        let frame = match frame {
            "translation" => SubmapFrame::TranslationAtSpawn,
            "body" => SubmapFrame::BodyAtSpawn,
            f => {
                return Err(PyValueError::new_err(format!(
                    "frame must be 'translation' or 'body', got '{f}'"
                )))
            }
        };
        let spawn = SpawnPolicy {
            max_steps: max_steps.unwrap_or(u32::MAX),
            max_translation: max_translation.unwrap_or(f64::INFINITY),
            max_rotation: max_rotation.unwrap_or(f64::INFINITY),
            max_blocks: max_blocks.unwrap_or(usize::MAX),
            frame,
        };
        let rig =
            SensorRig::new(sensors.iter().map(|s| s.0.clone()).collect()).map_err(tsdf_err)?;
        self.inner
            .add_agent(AgentId(agent), rig, spawn)
            .map_err(tsdf_err)
    }

    /// Integrates one agent step into its active submap (the GIL is released
    /// while integrating).
    ///
    /// Args:
    ///     agent: Agent id.
    ///     stamp: Step stamp, increasing per agent.
    ///     world_from_body: `(4, 4)` float64 body pose in the world frame.
    ///     depths: `{sensor_id: (H, W) uint16 or float32 depth}`.
    ///     rgbs: Optional `{sensor_id: (H, W, 3) uint8 colour}`.
    ///     depth_scale: Depth units per metre (default 1000 for uint16, 1 for float32).
    ///
    /// Returns:
    ///     dict with `submap` (`(agent, seq)`), `spawned` and the integration counters.
    #[pyo3(signature = (agent, stamp, world_from_body, depths, *, rgbs = None, depth_scale = None))]
    #[allow(clippy::too_many_arguments)]
    fn integrate<'py>(
        &mut self,
        py: Python<'py>,
        agent: u32,
        stamp: u64,
        world_from_body: &Bound<'py, PyArray2<f64>>,
        depths: HashMap<u32, Bound<'py, PyAny>>,
        rgbs: Option<HashMap<u32, Bound<'py, PyArray3<u8>>>>,
        depth_scale: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let world_from_body = pose_from_matrix(world_from_body, "world_from_body")?;
        let mut rgbs = rgbs.unwrap_or_default();
        let mut owned = Vec::with_capacity(depths.len());
        for (id, d) in &depths {
            let rgb = rgb_from_py(rgbs.remove(id).as_ref())?;
            owned.push((*id, OwnedDepth::from_py(d, depth_scale)?, rgb));
        }
        if let Some(id) = rgbs.keys().next() {
            return Err(PyValueError::new_err(format!(
                "rgbs has sensor {id} without a depth"
            )));
        }
        let frames: Vec<SensorFrame<'_>> = owned
            .iter()
            .map(|(id, d, rgb)| SensorFrame {
                sensor: SensorId(*id),
                depth: d.as_ref(),
                color: rgb.as_ref(),
            })
            .collect();
        let step = AgentStep {
            agent: AgentId(agent),
            stamp,
            world_from_body,
            frames: &frames,
        };
        let inner = &mut self.inner;
        let report = py.detach(|| inner.integrate(&step)).map_err(tsdf_err)?;
        let d = stats_dict(py, &report.stats)?;
        d.set_item("submap", (report.submap.agent.0, report.submap.seq))?;
        d.set_item("spawned", report.spawned)?;
        Ok(d)
    }

    /// Moves submaps (e.g. after a pose-graph optimisation), never
    /// re-integrating; all poses are validated before any is applied.
    ///
    /// Args:
    ///     poses: `{(agent, seq): (4, 4) float64 world_from_submap}`.
    fn set_submap_poses(
        &mut self,
        poses: HashMap<(u32, u32), Bound<'_, PyArray2<f64>>>,
    ) -> PyResult<()> {
        let poses = poses
            .iter()
            .map(|(id, m)| {
                Ok(SubmapPose {
                    id: submap_id(*id),
                    world_from_submap: pose_from_matrix(m, "world_from_submap")?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.set_submap_poses(&poses).map_err(tsdf_err)
    }

    /// Ids of every submap, as `(agent, seq)`, ascending.
    fn submap_ids(&self) -> Vec<(u32, u32)> {
        self.inner
            .submap_ids()
            .into_iter()
            .map(|id| (id.agent.0, id.seq))
            .collect()
    }

    /// A submap's `(4, 4)` float64 world pose, or `None` if it does not exist.
    fn submap_pose<'py>(
        &self,
        py: Python<'py>,
        submap: (u32, u32),
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.inner
            .submap_pose(submap_id(submap))
            .map(|p| pose_to_numpy(py, &p))
            .transpose()
    }

    /// Meshes submaps into one world-frame mesh.
    ///
    /// Args:
    ///     agents: Only these agents' submaps (default all).
    ///     weight_threshold: Smallest weight of a voxel used, `>= 1`.
    ///     normals: Also return per-vertex normals.
    ///     colors: Also return per-vertex colours (needs `color=True`).
    ///
    /// Returns:
    ///     `(vertices (N, 3) float32, triangles (M, 3) uint32, normals (N, 3) float32 | None, colors (N, 3) uint8 | None)`.
    #[pyo3(signature = (*, agents = None, weight_threshold = 1, normals = true, colors = false))]
    fn extract_mesh<'py>(
        &mut self,
        py: Python<'py>,
        agents: Option<Vec<u32>>,
        weight_threshold: u16,
        normals: bool,
        colors: bool,
    ) -> PyResult<PyMesh<'py>> {
        let p = mesh_params(weight_threshold, normals, colors);
        let agents: Option<Vec<AgentId>> = agents.map(|a| a.into_iter().map(AgentId).collect());
        let filter = match &agents {
            Some(a) => SubmapFilter::Agents(a),
            None => SubmapFilter::All,
        };
        let inner = &mut self.inner;
        let mesh = py
            .detach(|| inner.extract_mesh(filter, &p))
            .map_err(tsdf_err)?;
        mesh_to_py(py, mesh, &p)
    }

    /// Allocated voxel blocks of one agent, or of every submap.
    #[pyo3(signature = (agent = None))]
    fn num_blocks(&self, agent: Option<u32>) -> usize {
        self.inner.memory(agent.map(AgentId)).blocks
    }

    /// Bytes held by one agent, or in total (host for the CPU map, device for CUDA).
    #[pyo3(signature = (agent = None))]
    fn memory_bytes(&self, agent: Option<u32>) -> usize {
        self.inner.memory(agent.map(AgentId)).bytes
    }
}
