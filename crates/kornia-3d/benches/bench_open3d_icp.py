"""Reference for bench_cloud_icp. Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1."""

from statistics import median
from timeit import repeat

import numpy as np
import open3d as o3d

reg = o3d.pipelines.registration
print(o3d.__version__, np.__version__)
for n in (16, 64):
    grid = 0.25 + (np.indices((n, n)).reshape(2, -1).T + 0.5) / n
    wall = np.column_stack((np.zeros(n * n), grid))
    xyz = np.vstack([np.roll(wall, i, axis=1) for i in range(3)])
    dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz + [0.035, -0.021, 0.031]))
    knn = o3d.geometry.KDTreeSearchParamKNN(knn=12)
    stop = reg.ICPConvergenceCriteria(1e-9, 1e-9, 30)
    args = (src, dst, 1.0, np.eye(4), reg.TransformationEstimationPointToPlane(), stop)
    for name, call in (
        ("normals", lambda: dst.estimate_normals(knn, fast_normal_computation=False)),
        ("plane", lambda: reg.registration_icp(*args)),
    ):
        call()
        print(len(xyz), name, median(repeat(call, number=5, repeat=11)) * 200, "ms")
    np.testing.assert_allclose(reg.registration_icp(*args).transformation[:3, 3], [-0.035, 0.021, -0.031], atol=1e-8)
