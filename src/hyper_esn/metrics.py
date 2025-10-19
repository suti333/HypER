from __future__ import annotations
import numpy as np
from typing import Dict, Sequence, Tuple

def evaluate_nrmse(all_preds: np.ndarray, test_target: np.ndarray, horizons: Sequence[int]) -> Dict[int, float]:
    """
    Teacher-forced / single-step aggregation across horizons.
    Returns {H: NRMSE(H)} with variance normalized per-dimension, combined.
    """
    horizon_nrmse = {}
    for H in horizons:
        preds = all_preds[:H]
        targets = test_target[:H]
        se = (preds - targets) ** 2
        var = np.var(targets, axis=0)
        nrmse = np.sqrt(np.sum(se) / (H * np.sum(var)))
        horizon_nrmse[H] = float(nrmse)
    return horizon_nrmse

def compute_valid_prediction_time(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_time: np.ndarray,
    lyapunov_time: float,
    threshold: float = 0.4,
) -> Tuple[float, float]:
    """
    VPT: first time test error exceeds threshold (normalized by variance).
    Returns (T_VPT, T_VPT / lyapunov_time).
    """
    y_mean = np.mean(y_true, axis=0)
    denom = np.mean(np.sum((y_true - y_mean) ** 2, axis=1))
    delta = np.sum((y_true - y_pred) ** 2, axis=1) / denom
    idx = np.where(delta > threshold)[0]
    T_VPT = test_time[idx[0]] if len(idx) else test_time[-1]
    return float(T_VPT), float(T_VPT / lyapunov_time)

def compute_attractor_deviation(predictions: np.ndarray, targets: np.ndarray, cube_size=(0.1, 0.1, 0.1)) -> float:
    """
    ADev: count mismatch of occupied cubes in a 3D grid induced by (preds, targets).
    """
    P = np.asarray(predictions)
    T = np.asarray(targets)
    mins = np.min(np.vstack((P, T)), axis=0)
    maxs = np.max(np.vstack((P, T)), axis=0)
    dx, dy, dz = cube_size
    nx = max(1, int(np.ceil((maxs[0] - mins[0]) / dx)))
    ny = max(1, int(np.ceil((maxs[1] - mins[1]) / dy)))
    nz = max(1, int(np.ceil((maxs[2] - mins[2]) / dz)))

    def occupy(traj: np.ndarray) -> np.ndarray:
        idx = ((traj - mins) / np.array([dx, dy, dz])).astype(int)
        idx = np.clip(idx, [0,0,0], [nx-1, ny-1, nz-1])
        occ = np.zeros((nx, ny, nz), dtype=int)
        for i, j, k in idx:
            occ[i, j, k] = 1
        return occ

    return float(np.sum(np.abs(occupy(P) - occupy(T))))
