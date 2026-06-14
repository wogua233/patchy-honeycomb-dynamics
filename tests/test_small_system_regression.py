import numpy as np
import pytest

from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque


def test_numpy_numba_backend_consistency_if_available():
    pytest.importorskip("numba")
    from honeycomb_dynamics.numba_backend import compute_energy_force_torque_numba_wrapper

    lat = build_honeycomb(2, 2)
    rng = np.random.default_rng(3)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = ModelParams(k_s=3.0, k_p=0.2, epsilon_11=0.7, epsilon_22=1.2, epsilon_12=0.3, sigma_1=0.33, sigma_2=0.31, r11=1.08, r22=0.91)
    a = compute_energy_force_torque(u, theta, lat.bond_i, lat.bond_j, lat.delta0, p)
    b = compute_energy_force_torque_numba_wrapper(u, theta, lat.bond_i, lat.bond_j, lat.delta0, p)
    for key in ("energy_total", "energy_elastic", "energy_patch", "energy_11", "energy_22", "energy_12", "energy_mix", "energy_pinning"):
        assert np.allclose(a[key], b[key], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["force"], b["force"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["torque"], b["torque"], rtol=1.0e-12, atol=1.0e-12)
    for key in ("W11", "W22", "W12", "Wmix", "r_eq", "bond_length", "bond_strain"):
        assert np.allclose(a[key], b[key], rtol=1.0e-12, atol=1.0e-12)
