import numpy as np

from honeycomb_dynamics.faces import enumerate_faces, face_adjacency_by_shared_edge
from honeycomb_dynamics.lattice import build_honeycomb


def test_periodic_face_enumeration_and_euler_count():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    assert faces.face_vertices.shape == (lat.nx * lat.ny, 6)
    assert faces.face_boundary_bonds.shape == (lat.nx * lat.ny, 6)
    assert faces.face_spoke_bonds.shape == (lat.nx * lat.ny, 6)
    assert lat.R0.shape[0] - len(lat.bond_i) + len(faces.face_vertices) == 0
    for verts, bonds, spokes in zip(faces.face_vertices, faces.face_boundary_bonds, faces.face_spoke_bonds):
        assert len(set(verts.tolist())) == 6
        assert len(set(bonds.tolist())) == 6
        assert len(set(spokes.tolist())) == 6
        for b in bonds:
            endpoints = {int(lat.bond_i[b]), int(lat.bond_j[b])}
            assert endpoints.issubset(set(verts.tolist()))
        assert set(bonds.tolist()).isdisjoint(set(spokes.tolist()))


def test_face_coloring_shared_edges_and_vertex_colors():
    lat = build_honeycomb(6, 6, boundary="periodic")
    faces = enumerate_faces(lat)
    for a, b in face_adjacency_by_shared_edge(faces):
        assert faces.face_colors[a] != faces.face_colors[b]
    for v in range(lat.R0.shape[0]):
        owners = np.flatnonzero(np.any(faces.face_vertices == v, axis=1))
        assert set(faces.face_colors[owners].tolist()) == {0, 1, 2}


def test_face_center_formula():
    lat = build_honeycomb(4, 4, boundary="periodic")
    faces = enumerate_faces(lat)
    expected_offset = np.array([np.sqrt(3.0) / 2.0 * lat.a0, 0.5 * lat.a0])
    for h, (m, n) in enumerate(zip(faces.face_m, faces.face_n)):
        a = 2 * (int(m) * lat.ny + int(n))
        assert np.allclose(faces.face_centers[h], lat.R0[a] + expected_offset)
