import numpy as np

from honeycomb_dynamics.lattice import build_honeycomb


def test_periodic_bond_lengths_equal_a0():
    lat = build_honeycomb(5, 4, a0=1.7, boundary="periodic")
    assert lat.R0.shape == (40, 2)
    assert len(lat.bond_i) == 3 * 5 * 4
    assert np.array_equal(np.tile(np.array([0, 1, 2], dtype=np.int8), 5 * 4), lat.bond_kind)
    lengths = np.linalg.norm(lat.delta0, axis=1)
    assert np.allclose(lengths, 1.7, rtol=0.0, atol=1.0e-12)


def test_open_boundary_has_fewer_bonds_and_coordination():
    lat = build_honeycomb(3, 3, a0=1.0, boundary="open")
    assert len(lat.bond_i) < 3 * 3 * 3
    assert set(lat.bond_kind.tolist()) == {0, 1, 2}
    assert np.allclose(np.linalg.norm(lat.delta0, axis=1), 1.0)
