from __future__ import annotations
import numpy as np
from typing import Optional
from .base import BaselineESN3D
from .utils import scale_spectral_radius, topk_row_sparsify

class CycleReservoir3D(BaselineESN3D):
    """Simple ring (cycle) connectivity."""
    def __init__(self, reservoir_size=400, spectral_radius=0.95, cycle_weight=0.8,
                 input_scale=1.0, leaking_rate=0.8, ridge_alpha=1e-6, seed=42):
        super().__init__(reservoir_size, spectral_radius, connectivity=1.0,
                         input_scale=input_scale, leaking_rate=leaking_rate,
                         ridge_alpha=ridge_alpha, seed=seed)
        self.cycle_weight = float(cycle_weight)

    def _make_recurrent(self, rng: np.random.Generator) -> np.ndarray:
        N = self.reservoir_size
        W = np.zeros((N, N), dtype=float)
        for i in range(N):
            W[i, (i + 1) % N] = self.cycle_weight
        return scale_spectral_radius(W, self.spectral_radius)

class CRJRes3D(BaselineESN3D):
    """Cycle + Random Jumps."""
    def __init__(self, reservoir_size=300, spectral_radius=0.95, cycle_weight=0.8,
                 jump_prob=0.05, input_scale=1.0, leaking_rate=0.8, ridge_alpha=1e-6, seed=42):
        super().__init__(reservoir_size, spectral_radius, connectivity=1.0,
                         input_scale=input_scale, leaking_rate=leaking_rate,
                         ridge_alpha=ridge_alpha, seed=seed)
        self.cycle_weight = float(cycle_weight)
        self.jump_prob = float(jump_prob)

    def _make_recurrent(self, rng: np.random.Generator) -> np.ndarray:
        N = self.reservoir_size
        W = np.zeros((N, N), dtype=float)
        for i in range(N):
            W[i, (i + 1) % N] = self.cycle_weight
        mask = rng.random((N, N)) < self.jump_prob
        randW = (rng.random((N, N)) - 0.5) * mask
        np.fill_diagonal(randW, 0.0)
        W += randW
        return scale_spectral_radius(W, self.spectral_radius)

class SWRes3D(BaselineESN3D):
    """Watts–Strogatz style small-world adjacency."""
    def __init__(self, reservoir_size=300, spectral_radius=0.95, k_neigh=6, rewiring_p=0.05,
                 input_scale=1.0, leaking_rate=0.8, ridge_alpha=1e-6, seed=42):
        super().__init__(reservoir_size, spectral_radius, connectivity=1.0,
                         input_scale=input_scale, leaking_rate=leaking_rate,
                         ridge_alpha=ridge_alpha, seed=seed)
        self.k_neigh = int(k_neigh)
        self.rewiring_p = float(rewiring_p)

    def _make_recurrent(self, rng: np.random.Generator) -> np.ndarray:
        N, k = self.reservoir_size, self.k_neigh
        W = np.zeros((N, N), dtype=float)
        # ring lattice
        for i in range(N):
            for d in range(1, k // 2 + 1):
                j = (i + d) % N
                W[i, j] = 1.0
        # rewire
        for i in range(N):
            for d in range(1, k // 2 + 1):
                if rng.random() < self.rewiring_p:
                    j_old = (i + d) % N
                    W[i, j_old] = 0.0
                    j_new = rng.integers(0, N)
                    while j_new == i:
                        j_new = rng.integers(0, N)
                    W[i, j_new] = 1.0
        W = scale_spectral_radius(W, self.spectral_radius)
        return W
