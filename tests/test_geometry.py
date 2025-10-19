import numpy as np
from hyper_esn.utils import hyperbolic_distance_poincare, sample_poincare_points

def test_poincare_distance_symmetry():
    rng = np.random.default_rng(0)
    pts = sample_poincare_points(5, 0.95, rng)
    for i in range(5):
        for j in range(5):
            d1 = hyperbolic_distance_poincare(pts[i], pts[j])
            d2 = hyperbolic_distance_poincare(pts[j], pts[i])
            assert np.isclose(d1, d2)

def test_poincare_distance_zero():
    x = np.array([0.1, -0.2])
    assert np.isclose(hyperbolic_distance_poincare(x, x), 0.0)
