"""Functional tests for the k3d pose-graph binding."""

import numpy as np

import kornia_rs as K


def test_pose_graph_optimize_moves_a_drifted_pose():
    # Pose 1 is a 90° yaw at camera centre (1, 0, 0); its start is 0.1 m off.
    # This pins the row-major (R, t) round-trip, not just a translation.
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r = np.stack([np.eye(3), rotation])
    t = np.array([[0.0, 0.0, 0.0], [0.0, -1.1, 0.0]])
    edge = np.concatenate(
        [[0.0, 1.0], rotation.ravel(), [0.0, -1.0, 0.0], [1.0]]
    )[None]
    r_out, t_out, iterations, converged = K.k3d.pose_graph_optimize(r, t, edge, [0], 30)
    assert converged
    assert iterations >= 1
    np.testing.assert_allclose(r_out[1], rotation, atol=1e-12)
    np.testing.assert_allclose(t_out[1], [0.0, -1.0, 0.0], atol=1e-9)
