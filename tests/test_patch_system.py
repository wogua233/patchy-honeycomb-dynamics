import numpy as np
import pytest

from honeycomb_dynamics.config import config_from_dict
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque
from honeycomb_dynamics.simulation import initial_state


def test_old_model_config_fields_are_rejected():
    with pytest.raises(ValueError, match="old model field"):
        config_from_dict({"model": {"K": 1.0}})


def test_old_three_body_angle_config_defaults_to_uniform():
    cfg = config_from_dict(
        {
            "three_body_angle": {
                "enabled": True,
                "form": "cosine_harmonic",
                "theta0_deg": 120.0,
                "k_angle": 35.0,
            }
        }
    )
    assert cfg.three_body_angle.mode == "uniform"
    assert cfg.three_body_angle.angle_22_22.k_angle == 35.0
    assert cfg.three_body_angle.angle_11_22.k_angle == 35.0
    assert cfg.three_body_angle.fallback.k_angle == 35.0


def test_typed_angle_modes_require_v4_and_dynamic_derivatives():
    with pytest.raises(ValueError, match="typed angle modes require"):
        config_from_dict({"three_body_angle": {"mode": "bond_type_static"}})
    with pytest.raises(ValueError, match="include_weight_derivatives"):
        config_from_dict(
            {
                "model": {"model_version": "patchy_1_2_typed_angle_v4"},
                "three_body_angle": {
                    "mode": "bond_type_dynamic_soft",
                    "dynamic_soft": {"include_weight_derivatives": False},
                },
            }
        )


def test_two_sublattice_perfect_has_one_11_and_two_22_bonds_per_A():
    cfg = config_from_dict(
        {
            "lattice": {"nx": 3, "ny": 3, "a0": 1.0, "boundary": "periodic"},
            "initial_condition": {
                "displacement_mode": "zero",
                "orientation_mode": "two_sublattice_perfect",
                "long_bond_direction": 0,
                "orientation_noise": 0.0,
            },
        }
    )
    lat = build_honeycomb(3, 3)
    u, theta, _, _ = initial_state(cfg, lat)
    out = compute_energy_force_torque(u, theta, lat.bond_i, lat.bond_j, lat.delta0, ModelParams())
    for m in range(lat.nx):
        for n in range(lat.ny):
            mask = (lat.cell_m[lat.bond_i] == m) & (lat.cell_n[lat.bond_i] == n)
            assert np.count_nonzero(out["W11"][mask] > 0.99) == 1
            assert np.count_nonzero(out["W22"][mask] > 0.99) == 2


def test_full_periodic_system_finite_difference_sample():
    lat = build_honeycomb(2, 2)
    rng = np.random.default_rng(8)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = ModelParams(k_s=2.0, k_p=0.3)
    out = compute_energy_force_torque(u, theta, lat.bond_i, lat.bond_j, lat.delta0, p)
    h = 1.0e-6
    for idx in (0, 3, 5):
        for comp in (0, 1):
            du = np.zeros_like(u)
            du[idx, comp] = h
            ep = compute_energy_force_torque(u + du, theta, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
            em = compute_energy_force_torque(u - du, theta, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
            fd_force = -(ep - em) / (2.0 * h)
            assert np.allclose(out["force"][idx, comp], fd_force, rtol=1.0e-6, atol=1.0e-8)
        dt = np.zeros_like(theta)
        dt[idx] = h
        ep = compute_energy_force_torque(u, theta + dt, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
        em = compute_energy_force_torque(u, theta - dt, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
        fd_torque = -(ep - em) / (2.0 * h)
        assert np.allclose(out["torque"][idx], fd_torque, rtol=1.0e-6, atol=1.0e-8)
