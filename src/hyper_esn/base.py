from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from typing import Tuple, Optional

class BaselineESN3D:
    """
    Echo State Network for 3D input/output with leaky integrator and quadratic readout.
    """
    def __init__(
        self,
        reservoir_size: int = 400,
        spectral_radius: float = 0.95,
        connectivity: float = 0.1,
        input_scale: float = 1.0,
        leaking_rate: float = 0.8,
        ridge_alpha: float = 1e-6,
        seed: int = 42,
    ):
        self.reservoir_size = int(reservoir_size)
        self.spectral_radius = float(spectral_radius)
        self.connectivity = float(connectivity)
        self.input_scale = float(input_scale)
        self.leaking_rate = float(leaking_rate)
        self.ridge_alpha = float(ridge_alpha)
        self.seed = int(seed)

        self.W = None
        self.W_in = None
        self.W_out = None
        self.x = np.zeros(self.reservoir_size, dtype=float)

    # ---- overridable bits ----
    def _nonlinearity(self, v: np.ndarray) -> np.ndarray:
        return np.tanh(v)

    def _make_recurrent(self, rng: np.random.Generator) -> np.ndarray:
        N = self.reservoir_size
        W = (rng.random((N, N)) < self.connectivity).astype(float) * (rng.random((N, N)) - 0.5)
        return W

    # ---- API ----
    def build(self):
        rng = np.random.default_rng(self.seed)
        self.W = self._make_recurrent(rng)
        self.W_in = (rng.random((self.reservoir_size, 3)) - 0.5) * 2.0 * self.input_scale
        self.reset_state()

    def reset_state(self):
        self.x = np.zeros(self.reservoir_size, dtype=float)

    def _update(self, u: np.ndarray):
        """
        x(t+1) = (1-alpha) x(t) + alpha * f(W x(t) + W_in u(t))
        """
        pre = self.W @ self.x + self.W_in @ u
        x_new = self._nonlinearity(pre)
        a = self.leaking_rate
        self.x = (1.0 - a) * self.x + a * x_new

    def collect_states(self, inputs: np.ndarray, discard: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run reservoir on inputs [T,3]; return (states, inputs_used) after discarding warmup.
        """
        T = inputs.shape[0]
        states = np.zeros((T, self.reservoir_size), dtype=float)
        self.reset_state()
        for t in range(T):
            self._update(inputs[t])
            states[t] = self.x
        return states[discard:], inputs[discard:]

    def fit_readout(self, train_input: np.ndarray, train_target: np.ndarray, discard: int = 100):
        """
        Quadratic readout: y ~ W_out [x, x^2, 1].
        """
        states, _ = self.collect_states(train_input, discard=discard)
        X_aug = np.concatenate([states, states**2, np.ones((states.shape[0], 1))], axis=1)
        ridge = Ridge(alpha=self.ridge_alpha, fit_intercept=False)
        ridge.fit(X_aug, train_target[discard:])
        self.W_out = ridge.coef_

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        preds = []
        self.reset_state()
        for t in range(len(inputs)):
            self._update(inputs[t])
            x_aug = np.concatenate([self.x, self.x**2, [1.0]])
            preds.append(self.W_out @ x_aug)
        return np.asarray(preds)

    def autoregressive_predict(self, initial_input: np.ndarray, num_steps: int) -> np.ndarray:
        preds = []
        self.reset_state()
        u = initial_input.copy()
        for _ in range(num_steps):
            self._update(u)
            x_aug = np.concatenate([self.x, self.x**2, [1.0]])
            y = self.W_out @ x_aug
            preds.append(y)
            u = y
        return np.asarray(preds)
