import numpy as np
import pytest

from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque


def test_angle_numpy_numba_consistency_if_available():
    pytest.importorskip("numba")
    from honeycomb_dynamics.numba_backend import compute_energy_force_torque_numba_wrapper

    lat = build_honeycomb(3, 2)
    rng = np.random.default_rng(17)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p0 = ModelParams(k_s=2.0, k_p=0.4, angle_enabled=True, angle_k_angle=0.0)
    p1 = ModelParams(k_s=2.0, k_p=0.4, angle_enabled=True, angle_k_angle=0.8)

    a = compute_energy_force_torque(
        u,
        theta,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        p1,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
    )
    b = compute_energy_force_torque_numba_wrapper(
        u,
        theta,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        p1,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
    )
    for key in (
        "energy_total",
        "energy_pair_elastic",
        "energy_angle",
        "energy_11",
        "energy_22",
        "energy_12",
        "energy_mix",
        "energy_pinning",
    ):
        assert np.allclose(a[key], b[key], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["force"], b["force"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["torque"], b["torque"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["angle_cos"], b["angle_cos"], rtol=1.0e-12, atol=1.0e-12)

    no_angle = compute_energy_force_torque(
        u,
        theta,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        p0,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
    )
    assert np.allclose(a["torque"], no_angle["torque"])
