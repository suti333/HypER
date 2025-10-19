from __future__ import annotations
import numpy as np
from scipy.integrate import odeint
from typing import Tuple, Sequence

def lorenz_derivatives(state, t, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

def generate_lorenz_data(
    initial_state: Sequence[float] = (1.0, 1.0, 1.0),
    tmax: float = 25.0,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0/3.0,
):
    """
    Returns (t_vals, trajectory) with shape [T, 3].
    """
    num_steps = int(tmax / dt)
    t_vals = np.linspace(0.0, tmax, num_steps)
    sol = odeint(lorenz_derivatives, initial_state, t_vals, args=(sigma, rho, beta))
    return t_vals, sol
