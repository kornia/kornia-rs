"""TSDF bindings: fusion, meshing, raycast and submaps on synthetic scenes."""

import numpy as np
import pytest

import kornia_rs as K

W, H = 64, 48
KMAT = np.array([[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]])
VOXEL = 0.02


def _pose(rx: float, ry: float, t) -> np.ndarray:
    """world_from_camera: rotate about x then y, then translate."""
    cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    m = np.eye(4)
    m[:3, :3] = rot_y @ rot_x
    m[:3, 3] = t
    return m


POSE = _pose(0.3, -0.5, [0.4, -0.2, 1.1])


def _camera_points(vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return (vertices.astype(np.float64) - pose[:3, 3]) @ pose[:3, :3]


def _plane_depth_mm(z_m: float = 1.0) -> np.ndarray:
    return np.full((H, W), int(z_m * 1000), np.uint16)


def _sphere_depth(centre, radius: float) -> np.ndarray:
    """Camera-z depth (metres, f32) of a sphere; 0 where the ray misses."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d = np.stack([(u - KMAT[0, 2]) / KMAT[0, 0], (v - KMAT[1, 2]) / KMAT[1, 1], np.ones_like(u, float)], -1)
    c = np.asarray(centre, float)
    a = (d * d).sum(-1)
    b = (d @ c)
    disc = b * b - a * (c @ c - radius * radius)
    t = np.where(disc > 0, (b - np.sqrt(np.maximum(disc, 0))) / a, 0.0)
    return t.astype(np.float32)


def test_plane_mesh_lies_on_the_plane():
    vol = K.k3d.TsdfVolume(VOXEL)
    stats = vol.integrate(_plane_depth_mm(), KMAT, POSE)
    assert stats["valid_pixels"] == W * H and stats["new_blocks"] > 0
    assert vol.num_blocks == stats["new_blocks"] and vol.memory_bytes > 0
    v, tri, n, c = vol.extract_mesh()
    assert v.dtype == np.float32 and v.shape[1] == 3 and len(v) > 100
    assert tri.dtype == np.uint32 and tri.shape[1] == 3 and tri.max() < len(v)
    assert c is None
    # camera-frame z of every vertex is the plane's depth
    assert np.abs(_camera_points(v, POSE)[:, 2] - 1.0).max() < 1e-3
    # normals face the camera: against its world z axis
    assert (n @ POSE[:3, 2] < -0.99).all()


def test_sphere_f32_depth_mesh_lies_on_the_sphere():
    centre, radius = np.array([0.0, 0.0, 1.0]), 0.3
    vol = K.k3d.TsdfVolume(VOXEL, kernel="scalar")
    vol.integrate(_sphere_depth(centre, radius), KMAT, np.eye(4))
    v, tri, n, _ = vol.extract_mesh(normals=False)
    assert n is None and len(tri) > 100
    err = np.abs(np.linalg.norm(v - centre, axis=1) - radius)
    assert np.median(err) < 0.1 * VOXEL and err.max() < VOXEL


def test_raycast_depth_equals_the_plane():
    vol = K.k3d.TsdfVolume(VOXEL)
    vol.integrate(_plane_depth_mm(), KMAT, POSE)
    depth, normals = vol.raycast(KMAT, POSE, W, H)
    assert depth.shape == (H, W) and depth.dtype == np.float32
    assert normals.shape == (H, W, 3)
    hit = depth > 0
    assert hit.mean() > 0.8
    # the march's interpolated crossing is within a voxel (as in the Rust tests)
    err = np.abs(depth[hit] - 1.0)
    assert err.max() < VOXEL and np.median(err) < VOXEL / 4
    # valid normals ([0, 0, 0] = invalid) face the camera
    n = normals[hit][np.abs(normals[hit]).sum(1) > 0]
    assert len(n) > 0.9 * hit.sum() and (n @ np.array([0.0, 0.0, -1.0]) > 0.99).all()
    # looking away, nothing is hit
    away = POSE @ _pose(0.0, np.pi, [0.0, 0.0, 0.0])
    assert (vol.raycast(KMAT, away, W, H)[0] == 0).all()


def test_color_is_fused():
    vol = K.k3d.TsdfVolume(VOXEL, color=True)
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = (200, 100, 50)
    vol.integrate(_plane_depth_mm(), KMAT, POSE, rgb=rgb)
    _, _, _, c = vol.extract_mesh(colors=True)
    assert c.dtype == np.uint8 and (np.abs(c.astype(int) - (200, 100, 50)) <= 1).all()


def _submaps(**kw):
    m = K.k3d.SubmapTsdf(VOXEL, **kw)
    m.add_agent(0, [K.k3d.TsdfSensor(0, KMAT, W, H)])
    m.add_agent(1, [K.k3d.TsdfSensor(3, KMAT, W, H, _pose(0.0, 0.2, [0.0, 0.1, 0.0]))])
    return m


def test_submap_pose_update_moves_the_mesh():
    m = _submaps()
    r0 = m.integrate(0, 1, POSE, {0: _plane_depth_mm()})
    r1 = m.integrate(1, 1, np.eye(4), {3: _plane_depth_mm(1.5)})
    assert r0["submap"] == (0, 0) and r0["spawned"] and r1["submap"] == (1, 0)
    assert m.submap_ids() == [(0, 0), (1, 0)]
    assert m.num_blocks(0) + m.num_blocks(1) == m.num_blocks() > 0
    assert 0 < m.memory_bytes(0) < m.memory_bytes()
    v0, t0, _, _ = m.extract_mesh(agents=[0])
    assert np.abs(_camera_points(v0, POSE)[:, 2] - 1.0).max() < 1e-3
    assert len(m.extract_mesh()[0]) > len(v0)

    shift = np.eye(4)
    shift[0, 3] = 1.0
    m.set_submap_poses({(0, 0): shift @ m.submap_pose((0, 0))})
    v1, t1, _, _ = m.extract_mesh(agents=[0])
    np.testing.assert_array_equal(t1, t0)
    np.testing.assert_allclose(v1, v0 + [1.0, 0.0, 0.0], atol=1e-5)
    assert m.submap_pose((5, 0)) is None


def test_submap_spawn_policy():
    m = K.k3d.SubmapTsdf(VOXEL)
    m.add_agent(0, [K.k3d.TsdfSensor(0, KMAT, W, H)], max_steps=1, frame="body")
    for stamp in (1, 2):
        r = m.integrate(0, stamp, POSE, {0: _plane_depth_mm()})
        assert r["spawned"] and r["submap"] == (0, stamp - 1)
    np.testing.assert_allclose(m.submap_pose((0, 1)), POSE, atol=1e-9)


def test_errors():
    vol = K.k3d.TsdfVolume(VOXEL)
    d = _plane_depth_mm()
    with pytest.raises(ValueError):
        K.k3d.TsdfVolume(-1.0)
    with pytest.raises(ValueError):
        K.k3d.TsdfVolume(VOXEL, kernel="avx")
    with pytest.raises(ValueError):
        vol.integrate(d, KMAT[:2], POSE)
    scaled = POSE.copy()
    scaled[:3, :3] *= 2.0
    with pytest.raises(ValueError):
        vol.integrate(d, KMAT, scaled)  # not rigid
    with pytest.raises(TypeError):
        vol.integrate(d.astype(np.float64), KMAT, POSE)
    with pytest.raises(ValueError):
        vol.integrate(d, KMAT, POSE, rgb=np.zeros((H, W + 1, 3), np.uint8))
    with pytest.raises(ValueError):
        vol.integrate(d, KMAT, POSE, depth_min=2.0, depth_max=1.0)
    with pytest.raises(ValueError):
        vol.extract_mesh(colors=True)  # no colour storage
    with pytest.raises(ValueError):
        vol.extract_mesh(weight_threshold=0)
    tiny = K.k3d.TsdfVolume(VOXEL, block_capacity=1, growth="fixed")
    with pytest.raises(MemoryError):
        tiny.integrate(d, KMAT, POSE)
    assert tiny.num_blocks == 0  # a failed step is not applied

    m = _submaps()
    with pytest.raises(ValueError):
        m.add_agent(0, [K.k3d.TsdfSensor(0, KMAT, W, H)])  # duplicate agent
    with pytest.raises(ValueError):
        m.integrate(7, 1, POSE, {0: d})  # unknown agent
    with pytest.raises(ValueError):
        m.integrate(0, 1, POSE, {9: d})  # unknown sensor
    with pytest.raises(ValueError):
        m.integrate(0, 1, POSE, {0: d}, rgbs={2: np.zeros((H, W, 3), np.uint8)})
    m.integrate(0, 5, POSE, {0: d})
    with pytest.raises(ValueError):
        m.integrate(0, 5, POSE, {0: d})  # stale stamp
    with pytest.raises(ValueError):
        m.set_submap_poses({(0, 9): np.eye(4)})  # unknown submap
    with pytest.raises(ValueError):
        m.add_agent(2, [K.k3d.TsdfSensor(0, KMAT, W, H)], frame="world")


cuda = getattr(K, "cuda", None)
needs_cuda = pytest.mark.skipif(
    cuda is None or not cuda.is_available(), reason="needs a CUDA build and device"
)


@needs_cuda
def test_cuda_volume_matches_cpu():
    stream = cuda.Stream.default()
    cpu = K.k3d.TsdfVolume(VOXEL, color=True)
    gpu = K.k3d.TsdfVolume(VOXEL, color=True, stream=stream)
    depth = _sphere_depth([0.0, 0.0, 1.0], 0.3)
    rgb = np.full((H, W, 3), 90, np.uint8)
    for vol in (cpu, gpu):
        vol.integrate(depth, KMAT, np.eye(4), rgb=rgb)
        vol.integrate(_plane_depth_mm(), KMAT, POSE)
    assert gpu.num_blocks == cpu.num_blocks and gpu.memory_bytes > 0
    for a, b in zip(cpu.extract_mesh(colors=True), gpu.extract_mesh(colors=True)):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(cpu.raycast(KMAT, POSE, W, H), gpu.raycast(KMAT, POSE, W, H)):
        np.testing.assert_array_equal(a, b)


@needs_cuda
def test_cuda_submaps_match_cpu():
    cpu = _submaps()
    gpu = _submaps(stream=cuda.Stream.default())
    for m in (cpu, gpu):
        m.integrate(0, 1, POSE, {0: _plane_depth_mm()})
        m.integrate(1, 1, np.eye(4), {3: _plane_depth_mm(1.5)})
        m.set_submap_poses({(1, 0): _pose(0.1, 0.0, [0.0, 0.0, 0.3])})
    assert gpu.submap_ids() == cpu.submap_ids()
    assert gpu.num_blocks() == cpu.num_blocks()
    for a, b in zip(cpu.extract_mesh(), gpu.extract_mesh()):
        np.testing.assert_array_equal(a, b)
