import numpy as np

from honeycomb_dynamics.candidates import build_staggered_columnar_matching, columnar_matching
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.matching_order import (
    compute_matching_order_from_direction_weights,
    direction_weights_from_target,
)


def test_uniform_columnar_has_gamma_order_and_zero_staggered_order():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for direction in range(3):
        cand = columnar_matching(lat, direction)
        order = compute_matching_order_from_direction_weights(direction_weights_from_target(lat, cand.bond_type_target))
        expected = np.zeros(3)
        expected[direction] = 1.0
        assert np.allclose(order.rho_direction, expected)
        assert np.isclose(abs(order.psi_gamma), 1.0)
        assert np.isclose(order.m_staggered_max, 0.0)


def test_staggered_columnar_has_half_gamma_and_unit_matching_M_order():
    lat = build_honeycomb(6, 6, boundary="periodic")
    expected_rho = {
        0: np.array([0.0, 0.5, 0.5]),
        1: np.array([0.5, 0.5, 0.0]),
        2: np.array([0.5, 0.0, 0.5]),
    }
    for variant in range(3):
        for phase in range(2):
            cand = build_staggered_columnar_matching(lat, variant, phase)
            order = compute_matching_order_from_direction_weights(
                direction_weights_from_target(lat, cand.bond_type_target)
            )
            assert np.allclose(order.rho_direction, expected_rho[variant])
            assert np.isclose(abs(order.psi_gamma), 0.5)
            assert np.isclose(abs(order.m_staggered[variant]), 1.0)
            for other in set(range(3)) - {variant}:
                assert np.isclose(order.m_staggered[other], 0.0)
            assert np.isclose(order.m_staggered_max, 1.0)
            assert order.m_staggered_variant == variant


def test_staggered_phase_flips_corresponding_M_sign():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for variant in range(3):
        c0 = build_staggered_columnar_matching(lat, variant, 0)
        c1 = build_staggered_columnar_matching(lat, variant, 1)
        o0 = compute_matching_order_from_direction_weights(direction_weights_from_target(lat, c0.bond_type_target))
        o1 = compute_matching_order_from_direction_weights(direction_weights_from_target(lat, c1.bond_type_target))
        assert np.isclose(o0.m_staggered[variant], -o1.m_staggered[variant])
        assert np.isclose(abs(o0.m_staggered[variant]), abs(o1.m_staggered[variant]))
