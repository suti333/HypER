# HypER: Hyperbolic Echo State Networks for Capturing Stretch-and-Fold Dynamics in Chaotic Flows

**Authors:** Pradeep Singh, Sutirtha Ghosh, Ashutosh Kumar, Hrishit B P, Balasubramanian Raman  
**Venue:** *ECAI 2025*  
**arXiv:** https://arxiv.org/abs/2508.18196

HypER is a reservoir-computing architecture that places recurrent units on the **Poincaré disk** and wires them by **hyperbolic distance**. The resulting graph induces small-world/hierarchical structure that aligns with the **stretch-and-fold** mechanisms of chaotic flows. Training remains simple: a fixed reservoir with a **quadratic ridge** readout—no backpropagation through time.

---

## ✨ Highlights

- **Hyperbolic reservoir construction**: Poincaré sampling → pairwise hyperbolic distance → `exp(-d/σ)` kernel → optional top-k sparsification → spectral-radius scaling.  
- **ESN core**: leaky integrator dynamics with fixed recurrent weights.  
- **Lightweight training**: convex ridge readout on `[x, x², 1]`.  
- **Metrics**: NRMSE (variance-normalized), Valid Prediction Time (VPT), Attractor Deviation (ADev).  
- **Baselines**: Ring/Cycle, Cycle+Random Jumps (CRJ), Small-World.  
- **Reproducible example**: Lorenz-63 (3D) trajectory generation, training, forecasting, plots.

---

## 🗂️ Repository Structure

```

HypER/
├─ pyproject.toml
├─ README.md
├─ .gitignore
├─ src/
│  └─ hyper_esn/
│     ├─ **init**.py
│     ├─ utils.py
│     ├─ metrics.py
│     ├─ datasets.py
│     ├─ base.py
│     ├─ hyper.py          # HypER3D: hyperbolic reservoir
│     ├─ topologies.py     # Cycle, CRJ, Small-World baselines
│     └─ plotting.py
├─ scripts/
│  └─ train_lorenz.py
└─ tests/
└─ test_geometry.py

````

---

## 🔧 Installation

**Requirements:** Python ≥ 3.9

```bash
# from repo root
pip install -e .
````

This installs the `hyper_esn` package in editable mode.

---

## 🚀 Quickstart (Lorenz-63)

Run the end-to-end demo (data → training → forecasting → metrics → plots):

```bash
python scripts/train_lorenz.py
```

This will:

* Generate Lorenz trajectories,
* Build a HypER reservoir and fit a quadratic ridge readout,
* Autoregressively forecast the test segment,
* Report NRMSE / VPT / ADev,
* Save a reservoir plot to `Figures/hyper_graph.png`.

---

## 🧩 Minimal Usage (API)

```python
import numpy as np
from hyper_esn.datasets import generate_lorenz_data
from hyper_esn.hyper import HypER3D

# Data
t, traj = generate_lorenz_data(tmax=40.0, dt=0.01)
split = int(0.6 * len(t))
train, test = traj[:split], traj[split:]

# Teacher forcing
train_input, train_target = train[:-1], train[1:]
initial_input = train[-1]
num_steps = len(test) - 1

# Model
model = HypER3D(
    reservoir_size=300, sigma=0.1, top_k=40,
    spectral_radius=0.99, input_scale=0.2, leaking_rate=0.8, seed=42
)
model.build()
model.fit_readout(train_input, train_target, discard=100)

# Forecast
preds = model.autoregressive_predict(initial_input, num_steps=num_steps)
print(preds.shape)  # -> (T_test-1, 3)
```

---

## ⚙️ Key Arguments (HypER3D)

* `reservoir_size` *(int, default 300)* — number of reservoir units
* `disk_radius` *(float, default 0.99)* — Poincaré disk radius for sampling nodes
* `sigma` *(float, default 0.5)* — distance kernel scale in `exp(-d/σ)`
* `top_k` *(int, default 0)* — keep top-k outgoing edges per row (0 = dense)
* `spectral_radius` *(float, default 0.99)* — scales eigenradius of `W`
* `input_scale` *(float, default 0.2)* — scale of input matrix `W_in`
* `leaking_rate` *(float, default 0.8)* — leaky integrator coefficient
* `ridge_alpha` *(float, default 1e-6)* — L2 regularization for readout

---

## 📊 Metrics

* **NRMSE(H)** — RMSE over first `H` steps, normalized by target variance.
* **VPT** — first time the normalized squared error exceeds a threshold (default 0.4); optionally reported relative to a Lyapunov time.
* **ADev** — attractor deviation via occupancy mismatch in a coarse 3D grid.

Implementations: `src/hyper_esn/metrics.py`.

---

## 🧪 Tests

```bash
pytest -q
```

Includes geometry sanity checks (symmetry, zero distance) for the Poincaré metric.

---

## 📎 Citation

If you find HypER useful, please cite:

```bibtex
@article{Singh2025HypER,
  title   = {HypER: Hyperbolic Echo State Networks for Capturing Stretch-and-Fold Dynamics in Chaotic Flows},
  author  = {Pradeep Singh and Sutirtha Ghosh and Ashutosh Kumar and Hrishit B P and Balasubramanian Raman},
  journal = {arXiv preprint arXiv:2508.18196},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.18196}
}
```


---




