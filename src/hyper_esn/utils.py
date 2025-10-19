from __future__ import annotations
import numpy as np
from typing import Tuple, Optional

def scale_spectral_radius(W: np.ndarray, target_radius: float = 0.95) -> np.ndarray:
    """Scale W to have spectral radius close to target_radius (numpy)."""
    if W.size == 0:
        return W
    eigvals = np.linalg.eigvals(W)
    radius = np.max(np.abs(eigvals))
    if radius == 0:
        return W
    return (W / radius) * target_radius

def hyperbolic_distance_poincare(u: np.ndarray, v: np.ndarray, eps: float = 1e-14) -> float:
    """
    Hyperbolic distance on the Poincaré disk (2D).
    d(u,v) = arcosh(1 + 2 * ||u-v||^2 / ((1-||u||^2)(1-||v||^2)))
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    nu = float(u @ u)
    nv = float(v @ v)
    denom = max(eps, (1.0 - nu) * (1.0 - nv))
    num = 2.0 * float(np.sum((u - v) ** 2))
    arg = 1.0 + num / denom
    return np.arccosh(max(1.0, arg))

def sample_poincare_points(n: int, disk_radius: float = 0.99, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Sample points approx. uniformly in hyperbolic area measure inside the Poincaré disk.
    """
    rng = rng or np.random.default_rng()
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n)

    # Transform: pick hyperbolic radius Rh ~ Uniform[0, R_max] in H^2,
    # then map to Euclidean radius r = tanh(Rh/2)
    R_max = 2 * np.arctanh(disk_radius)
    Rh = rng.random(n) * R_max
    r = np.tanh(Rh / 2.0)

    xy = np.zeros((n, 2), dtype=float)
    xy[:, 0] = r * np.cos(angles)
    xy[:, 1] = r * np.sin(angles)
    return xy

def topk_row_sparsify(W: np.ndarray, top_k: int) -> np.ndarray:
    """Keep only top_k entries per row by magnitude; zero the rest."""
    if top_k <= 0:
        return W
    W2 = np.zeros_like(W)
    N = W.shape[0]
    for i in range(N):
        row = W[i]
        if top_k >= N:
            W2[i] = row
        else:
            idx = np.argpartition(np.abs(row), -top_k)[-top_k:]
            W2[i, idx] = row[idx]
    return W2
