"""Synthetic RANSAC scenes shared by the k3d binding tests."""
import numpy as np


def _noisy_fundamental_scene(n=120, outliers=40, sigma_px=0.5, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-2, -1.5, 3], [2, 1.5, 8], (n, 3))
    angle = 0.1
    rotation = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ])
    moved = points @ rotation.T + [0.5, 0.1, 0.2]
    a = points[:, :2] / points[:, 2:] * 800 + [320, 240]
    b = moved[:, :2] / moved[:, 2:] * 800 + [320, 240]
    b += rng.normal(0.0, sigma_px, (n, 2))
    if outliers > 0:
        b[-outliers:] = rng.uniform([0, 0], [640, 480], (outliers, 2))
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def _noisy_planar_scene(n=120, outliers=40, sigma_px=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 640, (n, 2))
    h = np.array([[1.02, 0.03, 5.0], [-0.02, 0.98, -3.0], [1e-5, -2e-5, 1.0]])
    p = np.c_[x1, np.ones(n)] @ h.T
    x2 = p[:, :2] / p[:, 2:] + rng.normal(0.0, sigma_px, (n, 2))
    if outliers > 0:
        x2[-outliers:] = rng.uniform(0, 640, (outliers, 2))
    return np.ascontiguousarray(x1), np.ascontiguousarray(x2)
