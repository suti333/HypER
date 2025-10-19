#!/usr/bin/env python
from __future__ import annotations
import os
import numpy as np

from hyper_esn.datasets import generate_lorenz_data
from hyper_esn.hyper import HypER3D
from hyper_esn.metrics import evaluate_nrmse, compute_valid_prediction_time, compute_attractor_deviation
from hyper_esn.plotting import draw_hyperbolic_reservoir

def main():
    os.makedirs("Figures", exist_ok=True)

    # --- Data ---
    t, traj = generate_lorenz_data(initial_state=(1.0, 1.0, 1.0), tmax=40.0, dt=0.01)
    T = len(t)
    split = int(0.6 * T)
    train, test = traj[:split], traj[split:]
    test_time = t[split:] - t[split]

    # Teacher forcing for readout
    train_input = train[:-1]
    train_target = train[1:]
    test_target = test[1:]    # for metrics
    initial_input = train[-1]
    num_steps = len(test) - 1

    # Lyapunov time (typical for Lorenz rho=28; used for VPT ratio)
    lyapunov_time = 1.0  # adjust if you wish to report normalized VPT

    # --- Model ---
    model = HypER3D(
        reservoir_size=300,
        disk_radius=0.99,
        sigma=0.1,
        top_k=40,
        spectral_radius=0.99,
        input_scale=0.2,
        leaking_rate=0.8,
        ridge_alpha=1e-6,
        seed=42,
    )
    model.build()

    # visualize reservoir
    draw_hyperbolic_reservoir(model.positions, model.W, save_path="Figures/hyper_graph.png")

    # fit readout (quadratic features)
    model.fit_readout(train_input, train_target, discard=100)

    # autoregressive multi-step prediction
    preds = model.autoregressive_predict(initial_input, num_steps=num_steps)

    # metrics
    horizons = [50, 100, 200, 400]
    nrmse = evaluate_nrmse(preds, test_target, horizons)
    T_VPT, ratio = compute_valid_prediction_time(test_target, preds, test_time, lyapunov_time, threshold=0.4)
    adev = compute_attractor_deviation(preds, test_target, cube_size=(0.1, 0.1, 0.1))

    print("\n=== HypER (Lorenz 3D) ===")
    for H in horizons:
        print(f"NRMSE@{H:4d}: {nrmse[H]:.4f}")
    print(f"VPT: {T_VPT:.3f}  (ratio {ratio:.3f})")
    print(f"ADev: {adev:.1f}")

if __name__ == "__main__":
    main()
