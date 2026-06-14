import numpy as np
import pytest

from honeycomb_dynamics.candidates import (
    apply_candidate_initial_condition,
    build_kinked_columnar_p4_matching,
    build_staggered_columnar_matching,
    validate_matching,
)
from honeycomb_dynamics.chain_topology import analyze_22_chain_topology
from honeycomb_dynamics.config import SimulationConfig
from honeycomb_dynamics.hex_order import target_weights_from_bond_type
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.matching_order import compute_matching_order_from_direction_weights, direction_weights_from_target
from honeycomb_dynamics.matching_order import compute_matching_order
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
        else:
            c22[int(i)] += 1
            c22[int(j)] += 1
    return c11, c22


def test_all_12_kinked_p4_variants_are_perfect_matchings():
    lat = build_honeycomb(12, 12, boundary="periodic")
    for variant in range(3):
        for phase in range(4):
            cand = build_kinked_columnar_p4_matching(lat, variant, phase)
            validate_matching(lat, cand.bond_type_target)
            c11, c22 = _degrees(lat, cand.bond_type_target)
            assert np.all(c11 == 1)
            assert np.all(c22 == 2)
            assert np.count_nonzero(cand.bond_type_target == 1) == lat.R0.shape[0] // 2
            assert np.count_nonzero(cand.bond_type_target == 2) == lat.R0.shape[0]


def test_kinked_p4_matching_patterns_by_variant():
    lat = build_honeycomb(12, 12, boundary="periodic")
    expected = {
        0: [1, 2, 2, 1],
        1: [0, 1, 1, 0],
        2: [0, 2, 2, 0],
    }
    for variant in range(3):
        cand = build_kinked_columnar_p4_matching(lat, variant, 0)
        selected = np.full((lat.nx, lat.ny), -1, dtype=int)
        for b, i in enumerate(lat.bond_i):
            if cand.bond_type_target[b] == 1:
                selected[int(lat.cell_m[i]), int(lat.cell_n[i])] = int(lat.bond_kind[b])
        for m in range(lat.nx):
            for n in range(lat.ny):
                ell = n if variant == 0 else (m if variant == 1 else m + n)
                assert selected[m, n] == expected[variant][ell % 4]


def test_kinked_p4_chain_topology_is_NAAA_gap4():
    lat = build_honeycomb(12, 12, boundary="periodic")
    for variant in range(3):
        cand = build_kinked_columnar_p4_matching(lat, variant, 0)
        W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
        out = analyze_22_chain_topology(lat, W11, W22, W12)
        assert np.isclose(out.fraction_nonparallel_22, 0.25)
        assert np.isclose(out.fraction_antiparallel_22, 0.75)
        assert np.isclose(out.fraction_gap4, 1.0)
        assert np.isclose(out.fraction_gap2, 0.0)
        assert "NAAA" in (out.cycle_type_sequences[0] * 2)


def test_old_p2_chain_topology_is_NA_gap2_and_not_p4():
    lat = build_honeycomb(12, 12, boundary="periodic")
    cand = build_staggered_columnar_matching(lat, 0, 0)
    W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
    chain = analyze_22_chain_topology(lat, W11, W22, W12)
    order = compute_matching_order_from_direction_weights(direction_weights_from_target(lat, cand.bond_type_target))
    assert np.isclose(chain.fraction_nonparallel_22, 0.5)
    assert np.isclose(chain.fraction_gap2, 1.0)
    assert np.isclose(chain.fraction_gap4, 0.0)
    assert chain.cycle_type_sequences[0].startswith("NA")
    assert order.m_period4_max < 0.25


def test_kinked_p4_period4_order_and_fourier_peak():
    lat = build_honeycomb(12, 12, boundary="periodic")
    for variant in range(3):
        for phase in range(4):
            cand = build_kinked_columnar_p4_matching(lat, variant, phase)
            order = compute_matching_order_from_direction_weights(direction_weights_from_target(lat, cand.bond_type_target))
            assert np.isclose(order.m_period4_max, 1.0)
            assert order.m_period4_variant == variant
            assert np.isclose(abs(order.m_period4_templates[variant, phase]), 1.0)
            assert np.isclose(order.phi_period4_abs_normalized[variant], 1.0)
            assert order.m_staggered_max < 0.25


def test_kinked_p4_theta_matches_target_channels():
    lat = build_honeycomb(12, 12, boundary="periodic")
    for variant in range(3):
        for phase in range(4):
            cand = build_kinked_columnar_p4_matching(lat, variant, phase)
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


def test_kinked_p4_phase_and_variant_energy_degeneracy():
    lat = build_honeycomb(12, 12, boundary="periodic")
    p = ModelParams(angle_k_angle=1.0)
    energies = []
    for variant in range(3):
        for phase in range(4):
            cand = build_kinked_columnar_p4_matching(lat, variant, phase)
            out = compute_energy_force_torque(np.zeros_like(lat.R0), cand.theta, lat.bond_i, lat.bond_j, lat.delta0, p)
            energies.append(out["energy_total"])
    assert np.allclose(energies, energies[0])


def test_kinked_p4_parity_validation_and_legacy_name_error():
    with pytest.raises(ValueError, match="incompatible"):
        build_kinked_columnar_p4_matching(build_honeycomb(12, 10, boundary="periodic"), 0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        build_kinked_columnar_p4_matching(build_honeycomb(10, 12, boundary="periodic"), 1, 0)
    with pytest.raises(ValueError, match="incompatible"):
        build_kinked_columnar_p4_matching(build_honeycomb(12, 10, boundary="periodic"), 2, 0)
    with pytest.raises(ValueError, match="Ambiguous legacy mode"):
        apply_candidate_initial_condition(build_honeycomb(12, 12), "staggered_columnar_matching")


def test_kinked_p4_positions_only_relaxation_keeps_theta_energy_down_and_order_high():
    cfg = SimulationConfig()
    cfg.lattice.nx = 12
    cfg.lattice.ny = 12
    cfg.dynamics.kBT = 0.0
    cfg.initial_condition.displacement_mode = "zero"
    cfg.initial_condition.orientation_mode = "kinked_columnar_p4_matching"
    cfg.initial_condition.kinked_columnar_variant = 0
    cfg.initial_condition.kinked_columnar_phase = 0
    cfg.relaxation.stages = cfg.relaxation.stages[:1]
    cfg.relaxation.stages[0].freeze_theta = True
    cfg.relaxation.stages[0].max_steps = 5
    cfg.validate()
    lat = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    u0, theta0, _, _ = initial_state(cfg, lat)
    p = model_params_from_config(cfg)
    e0 = compute_energy_force_torque(u0, theta0, lat.bond_i, lat.bond_j, lat.delta0, p)["energy_total"]
    _, _, theta, stages, result = relax_state(cfg)
    order = compute_matching_order(lat, result["W11"])
    assert stages[0].name == "positions_only"
    assert np.allclose(theta, theta0)
    assert result["energy_total"] <= e0 + 1.0e-12
    assert np.isclose(order.m_period4_max, 1.0)
