import numpy as np

from honeycomb_dynamics.candidates import columnar_matching, plaquette_matching
from honeycomb_dynamics.faces import enumerate_faces
from honeycomb_dynamics.hex_order import target_weights_from_bond_type
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.loops import analyze_22_loops


def test_ideal_plaquette_loops_are_contractible_length6():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    cand = plaquette_matching(lat, 0, faces)
    W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
    out = analyze_22_loops(lat, W11, W22, W12, threshold_W22=0.8)
    assert out.n_cycles == lat.R0.shape[0] // 6
    assert out.n_length6_cycles == lat.R0.shape[0] // 6
    assert out.n_winding_cycles == 0
    assert out.f6 == 1.0
    assert np.all(out.cycle_lengths == 6)
    assert np.all(out.cycle_contractible)


def test_columnar_not_misidentified_as_contractible_length6():
    lat = build_honeycomb(6, 6, boundary="periodic")
    cand = columnar_matching(lat, 0)
    W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
    out = analyze_22_loops(lat, W11, W22, W12, threshold_W22=0.8)
    assert out.f6 < 1.0
    assert out.n_winding_cycles > 0 or out.mean_cycle_length != 6


def test_artificial_winding_loop_detected():
    lat = build_honeycomb(6, 6, boundary="periodic")
    cand = columnar_matching(lat, 0)
    W11, W22, W12 = target_weights_from_bond_type(cand.bond_type_target)
    out = analyze_22_loops(lat, W11, W22, W12, threshold_W22=0.8)
    assert out.n_winding_cycles > 0
    assert np.any(np.any(out.cycle_winding != 0, axis=1))
