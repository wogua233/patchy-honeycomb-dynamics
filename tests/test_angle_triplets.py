import numpy as np

from honeycomb_dynamics.lattice import build_honeycomb


def test_periodic_angle_triplet_count_and_no_duplicates():
    lat = build_honeycomb(4, 3, boundary="periodic")
    n = lat.R0.shape[0]
    assert len(lat.angle_center) == 3 * n
    for center in range(n):
        rows = np.flatnonzero(lat.angle_center == center)
        assert len(rows) == 3
        seen = set()
        for t in rows:
            pair = tuple(sorted((int(lat.angle_j[t]), int(lat.angle_k[t]))))
            assert pair not in seen
            seen.add(pair)
            assert pair[0] != pair[1]


def test_open_angle_triplet_count_matches_coordination():
    lat = build_honeycomb(4, 3, boundary="open")
    coord = np.zeros(lat.R0.shape[0], dtype=np.int64)
    for i, j in zip(lat.bond_i, lat.bond_j):
        coord[int(i)] += 1
        coord[int(j)] += 1
    expected = int(np.sum(coord * (coord - 1) // 2))
    assert len(lat.angle_center) == expected


def test_periodic_angle_triplets_are_120_degrees_at_zero_displacement():
    lat = build_honeycomb(3, 3, boundary="periodic")
    for t in range(len(lat.angle_center)):
        a = lat.angle_sign_a[t] * lat.delta0[lat.angle_bond_a[t]]
        b = lat.angle_sign_b[t] * lat.delta0[lat.angle_bond_b[t]]
        c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert np.allclose(c, -0.5, atol=1.0e-12)
