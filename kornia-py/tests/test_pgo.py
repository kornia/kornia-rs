"""Functional tests for the k3d pose-graph binding."""

import numpy as np
import pytest

import kornia_rs as K


def test_pose_graph_optimize_rejects_invalid_edge_indices():
    r = np.stack([np.eye(3)] * 2)
    t = np.zeros((2, 3))
    base = np.concatenate([[0.0, 1.0], np.eye(3).ravel(), np.zeros(3), [1.0]])
    for a, b in [(-1.0, 1.0), (0.0, -1.0), (np.nan, 1.0), (0.5, 1.0), (0.0, 0.5)]:
        edge = base.copy()
        edge[0] = a
        edge[1] = b
        with pytest.raises(ValueError, match="invalid pose index"):
            K.k3d.pose_graph_optimize(r, t, edge[None], [0], 5)


def test_pose_graph_optimize_rejects_out_of_range_fixed_index():
    r = np.stack([np.eye(3)] * 2)
    t = np.zeros((2, 3))
    edge = np.concatenate([[0.0, 1.0], np.eye(3).ravel(), np.zeros(3), [1.0]])[None]
    with pytest.raises(ValueError, match="out of range"):
        K.k3d.pose_graph_optimize(r, t, edge, [2], 5)


def test_pose_graph_optimize_rejects_negative_weight():
    r = np.stack([np.eye(3)] * 2)
    t = np.zeros((2, 3))
    edge = np.concatenate([[0.0, 1.0], np.eye(3).ravel(), np.zeros(3), [-1.0]])[None]
    with pytest.raises(ValueError, match="negative weight"):
        K.k3d.pose_graph_optimize(r, t, edge, [0], 5)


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


def test_pose_graph_optimize_ignores_a_zero_weight_nan_edge():
    r = np.stack([np.eye(3)] * 2)
    t = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
    good = np.concatenate([[0.0, 1.0], np.eye(3).ravel(), [1.0, 0.0, 0.0], [1.0]])
    bad = good.copy()
    bad[2:14] = np.nan
    with pytest.raises(ValueError, match="edge 1 has a non-finite"):
        K.k3d.pose_graph_optimize(r, t, np.stack([good, bad]), [0])
    bad[14] = 0.0
    _, t_out, _, converged = K.k3d.pose_graph_optimize(r, t, np.stack([good, bad]), [0])
    assert converged
    np.testing.assert_allclose(t_out[1], [1.0, 0.0, 0.0], atol=1e-9)
