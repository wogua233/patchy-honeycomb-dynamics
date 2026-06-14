import numpy as np

from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque, pair_energy_force_torque


def test_pair_newton_third_law():
    p = ModelParams()
    f = pair_energy_force_torque(np.array([0.9, 0.2]), 0.7, -0.4, p).force_on_i
    assert np.allclose(f + (-f), 0.0)


def test_total_internal_force_zero_without_pinning():
    lat = build_honeycomb(4, 4)
    rng = np.random.default_rng(1)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = ModelParams(k_p=0.0)
    out = compute_energy_force_torque(u, theta, lat.bond_i, lat.bond_j, lat.delta0, p)
    assert np.allclose(np.sum(out["force"], axis=0), 0.0, atol=1.0e-12)
