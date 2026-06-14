import numpy as np
import pytest

from honeycomb_dynamics.candidates import (
    columnar_matching,
    flip_face,
    flippable_face,
    plaquette_matching,
    random_loop_matching,
    validate_matching,
)
from honeycomb_dynamics.faces import enumerate_faces
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque


def _counts(lat, target):
    c11 = np.zeros(lat.R0.shape[0], dtype=int)
    c22 = np.zeros(lat.R0.shape[0], dtype=int)
    for b, (i, j) in enumerate(zip(lat.bond_i, lat.bond_j)):
        if target[b] == 1:
            c11[int(i)] += 1
            c11[int(j)] += 1
        elif target[b] == 2:
            c22[int(i)] += 1
            c22[int(j)] += 1
    return c11, c22


def test_plaquette_matching_three_colors():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    for color in (0, 1, 2):
        cand = plaquette_matching(lat, color, faces)
        validate_matching(lat, cand.bond_type_target)
        c11, c22 = _counts(lat, cand.bond_type_target)
        assert np.all(c11 == 1)
        assert np.all(c22 == 2)
        assert np.count_nonzero(cand.bond_type_target == 1) == lat.R0.shape[0] // 2
        assert np.count_nonzero(cand.bond_type_target == 2) == lat.R0.shape[0]
        assert np.count_nonzero(faces.face_colors == color) == lat.R0.shape[0] // 6


def test_plaquette_requires_compatible_periodic_size():
    lat = build_honeycomb(5, 6, boundary="periodic")
    with pytest.raises(ValueError, match="divisible by 3"):
        plaquette_matching(lat, 0)


def test_columnar_matching_three_directions_and_target_channels():
    lat = build_honeycomb(6, 6, boundary="periodic")
    for direction in (0, 1, 2):
        cand = columnar_matching(lat, direction)
        validate_matching(lat, cand.bond_type_target)
        assert np.all(cand.bond_type_target[lat.bond_kind == direction] == 1)
        assert np.all(cand.bond_type_target[lat.bond_kind != direction] == 2)


def test_candidate_orientation_matches_target_channels():
    lat = build_honeycomb(6, 6, boundary="periodic")
    cand = plaquette_matching(lat, 0)
    u = np.zeros_like(lat.R0)
    out = compute_energy_force_torque(u, cand.theta, lat.bond_i, lat.bond_j, lat.delta0, ModelParams(angle_k_angle=0.0))
    assert np.all(out["W11"][cand.bond_type_target == 1] > 0.99)
    assert np.all(out["W22"][cand.bond_type_target == 2] > 0.99)


def test_random_loop_matching_keeps_perfect_matching():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    cand = random_loop_matching(lat, faces, seed=7, target_flips=50, attempts=1000)
    validate_matching(lat, cand.bond_type_target)
    columnar_targets = [columnar_matching(lat, d).bond_type_target for d in range(3)]
    assert not any(np.array_equal(cand.bond_type_target, target) for target in columnar_targets)


def test_plaquette_flip_reversible_when_flippable():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    matched = np.zeros(len(lat.bond_i), dtype=bool)
    h = 0
    matched[faces.face_boundary_bonds[h][::2]] = True
    original = matched.copy()
    assert flippable_face(matched, faces.face_boundary_bonds[h])
    flip_face(matched, faces.face_boundary_bonds[h])
    flip_face(matched, faces.face_boundary_bonds[h])
    assert np.array_equal(matched, original)
