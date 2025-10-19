from __future__ import annotations
import numpy as np
from typing import Optional
from .base import BaselineESN3D
from .utils import hyperbolic_distance_poincare, sample_poincare_points, scale_spectral_radius, topk_row_sparsify

class HypER3D(BaselineESN3D):
    """
    Hyperbolic Embedding Reservoir (Poincaré disk):
      1) Sample node positions in the Poincaré disk
      2) Build adjacency via exp(-d_ij / sigma)
      3) Optional top-k row sparsification
      4) Spectral-radius scaling
    """

    def __init__(
        self,
        reservoir_size: int = 300,
        disk_radius: float = 0.99,
        sigma: float = 0.5,
        top_k: int = 0,
        spectral_radius: float = 0.99,
        input_scale: float = 0.2,
        leaking_rate: float = 0.8,
        ridge_alpha: float = 1e-6,
        seed: int = 42,
    ):
        super().__init__(
            reservoir_size=reservoir_size,
            spectral_radius=spectral_radius,
            connectivity=1.0,  # not used here
            input_scale=input_scale,
            leaking_rate=leaking_rate,
            ridge_alpha=ridge_alpha,
            seed=seed,
        )
        self.disk_radius = float(disk_radius)
        self.sigma = float(sigma)
        self.top_k = int(top_k)
        self.positions = None

    def _make_recurrent(self, rng: np.random.Generator) -> np.ndarray:
        N = self.reservoir_size
        self.positions = sample_poincare_points(N, self.disk_radius, rng)
        D = np.zeros((N, N), dtype=float)
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                D[i, j] = hyperbolic_distance_poincare(self.positions[i], self.positions[j])

        # kernel graph
        eps = 1e-8
        W = np.exp(-D / max(self.sigma, eps))
        np.fill_diagonal(W, 0.0)

        # optional sparsify
        W = topk_row_sparsify(W, self.top_k)

        # rescale spectral radius
        W = scale_spectral_radius(W, self.spectral_radius)
        return W
