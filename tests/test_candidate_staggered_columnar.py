import numpy as np
import pytest

from honeycomb_dynamics.candidates import (
    build_staggered_columnar_matching,
    validate_matching,
)
from honeycomb_dynamics.config import SimulationConfig
from honeycomb_dynamics.hex_order import target_weights_from_bond_type
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.loops import analyze_22_loops
from honeycomb_dynamics.matching_order import compute_matching_order_from_direction_weights, direction_weights_from_target
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque
from honeycomb_dynamics.relaxation import relax_state
from honeycomb_dynamics.simulation import initial_state, model_params_from_config


def _degrees(lat, target):
    c11 = np.zeros(lat.R0.shape[0], dtype=int)
    c22 = np.zeros_like(c11)
    for b, (i, j) in enumerate(zip(lat.bond_i, lat.bond_j)):
        if target[b] == 1:
            c11[int(i)] += 1
            c11[int(j)] += 1
        elif target[b] == 2:
            c22[int(i)] += 1
            c22[int(j)] += 1
    return c11, c22


def test_all_staggered_variants_and_phases_are_perfect_matchings():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for variant in range(3):
        for phase in range(2):
            cand = build_staggered_columnar_matching(lat, variant, phase)
            validate_matching(lat, cand.bond_type_target)
            c11, c22 = _degrees(lat, cand.bond_type_target)
            assert np.all(c11 == 1)
            assert np.all(c22 == 2)
            assert np.count_nonzero(cand.bond_type_target == 1) == lat.R0.shape[0] // 2
            assert np.count_nonzero(cand.bond_type_target == 2) == lat.R0.shape[0]


def test_staggered_direction_fractions_are_half_half_zero_rotations():
    lat = build_honeycomb(6, 6, boundary="periodic")
    expected = {
        0: np.array([0.0, 0.5, 0.5]),
        1: np.array([0.5, 0.5, 0.0]),
        2: np.array([0.5, 0.0, 0.5]),
    }
    for variant in range(3):
        cand = build_staggered_columnar_matching(lat, variant, 0)
        dirs = lat.bond_kind[cand.bond_type_target == 1]
        rho = np.bincount(dirs, minlength=3) / (lat.R0.shape[0] // 2)
        assert np.allclose(rho, expected[variant])


def test_staggered_theta_matches_target_channels():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for variant in range(3):
        for phase in range(2):
            cand = build_staggered_columnar_matching(lat, variant, phase)
            out = compute_energy_force_torque(
                np.zeros_like(lat.R0),
                cand.theta,
                lat.bond_i,
                lat.bond_j,
                lat.delta0,
                ModelParams(angle_k_angle=0.0),
            )
            assert np.all(out["W11"][cand.bond_type_target == 1] > 0.99)
            assert np.all(out["W22"][cand.bond_type_target == 2] > 0.99)


def test_staggered_parity_validation_rejects_incompatible_periodic_boxes():
    with pytest.raises(ValueError, match="incompatible"):
        build_staggered_columnar_matching(build_honeycomb(6, 5, boundary="periodic"), 0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        build_staggered_columnar_matching(build_honeycomb(5, 6, boundary="periodic"), 1, 0)
    with pytest.raises(ValueError, match="incompatible"):
        build_staggered_columnar_matching(build_honeycomb(15, 15, boundary="periodic"), 2, 0)


def test_staggered_open_boundary_rejected():
    with pytest.raises(ValueError, match="periodic"):
        build_staggered_columnar_matching(build_honeycomb(6, 6, boundary="open"), 0, 0)


def test_staggered_phase_energies_are_equal_and_order_signs_opposite():
    lat = build_honeycomb(6, 6, boundary="periodic")
    p = ModelParams(angle_k_angle=1.0)
    for variant in range(3):
        values = []
        signs = []
        for phase in range(2):
            cand = build_staggered_columnar_matching(lat, variant, phase)
            out = compute_energy_force_torque(
                np.zeros_like(lat.R0), cand.theta, lat.bond_i, lat.bond_j, lat.delta0, p
            )
            order = compute_matching_order_from_direction_weights(
                direction_weights_from_target(lat, cand.bond_type_target)
            )
            values.append(out["energy_total"])
            signs.append(order.m_staggered[variant])
        assert np.isclose(values[0], values[1])
        assert np.isclose(signs[0], -signs[1])


def test_staggered_variants_are_degenerate_in_compatible_isotropic_box():
    lat = build_honeycomb(6, 6, boundary="periodic")
    p = ModelParams(angle_k_angle=1.0)
    energies = []
    for variant in range(3):
        cand = build_staggered_columnar_matching(lat, variant, 0)
        out = compute_energy_force_torque(np.zeros_like(lat.R0), cand.theta, lat.bond_i, lat.bond_j, lat.delta0, p)
        energies.append(out["energy_total"])
    assert np.allclose(energies, energies[0])


def test_staggered_22_complement_is_winding_not_length6_plaquettes():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for variant in range(3):
        cand = build_staggered_columnar_matching(lat, variant, 0)
        W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
        loops = analyze_22_loops(lat, W11, W22, W12)
        assert loops.f6 == 0.0
        assert loops.n_winding_cycles > 0
        assert loops.n_length6_cycles == 0


def test_staggered_positions_only_relaxation_keeps_theta_and_decreases_energy():
    cfg = SimulationConfig()
    cfg.lattice.nx = 6
    cfg.lattice.ny = 6
    cfg.dynamics.kBT = 0.0
    cfg.initial_condition.displacement_mode = "zero"
    cfg.initial_condition.orientation_mode = "staggered_columnar_p2_matching"
    cfg.initial_condition.staggered_columnar_variant = 0
    cfg.initial_condition.staggered_columnar_phase = 0
    cfg.relaxation.stages = cfg.relaxation.stages[:1]
    cfg.relaxation.stages[0].freeze_theta = True
    cfg.relaxation.stages[0].max_steps = 5
    cfg.validate()
    lat = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    u0, theta0, _, _ = initial_state(cfg, lat)
    p = model_params_from_config(cfg)
    e0 = compute_energy_force_torque(u0, theta0, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
    _, _, theta, stages, result = relax_state(cfg)
    assert stages[0].name == "positions_only"
    assert np.allclose(theta, theta0)
    assert result["energy_total"] <= e0 + 1.0e-12
