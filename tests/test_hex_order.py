import numpy as np

from honeycomb_dynamics.candidates import plaquette_matching
from honeycomb_dynamics.faces import enumerate_faces
from honeycomb_dynamics.hex_order import compute_hex_order, target_weights_from_bond_type
from honeycomb_dynamics.lattice import build_honeycomb


def test_ideal_plaquette_hex_order_and_psi():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    cand = plaquette_matching(lat, 0, faces)
    W11, W22, _ = target_weights_from_bond_type(cand.bond_type_target)
    out = compute_hex_order(faces, W11, W22, lat.R0.shape[0])
    selected = faces.face_colors == 0
    assert np.allclose(out.P_hex[selected], 1.0)
    assert np.all(out.P_hex[~selected] < 1.0e-10)
    assert abs(out.psi_hex) > 1.0 - 1.0e-12
    assert out.n_hex_faces == lat.R0.shape[0] // 6
    assert out.fraction_particles_in_hex_faces == 1.0


def test_psi_hex_three_colors_cancel():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    W11 = np.ones(len(lat.bond_i))
    W22 = np.ones(len(lat.bond_i))
    out = compute_hex_order(faces, W11, W22, lat.R0.shape[0])
    assert abs(out.psi_hex) < 1.0e-12
