from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import HoneycombLattice, site_index


@dataclass(frozen=True)
class FaceData:
    face_vertices: np.ndarray
    face_boundary_bonds: np.ndarray
    face_spoke_bonds: np.ndarray
    face_centers: np.ndarray
    face_colors: np.ndarray
    face_m: np.ndarray
    face_n: np.ndarray


def bond_lookup(lattice: HoneycombLattice) -> dict[tuple[int, int], int]:
    lookup: dict[tuple[int, int], int] = {}
    for b, (i, j) in enumerate(zip(lattice.bond_i, lattice.bond_j)):
        key = tuple(sorted((int(i), int(j))))
        if key in lookup:
            raise ValueError(f"duplicate undirected bond for vertices {key}")
        lookup[key] = b
    return lookup


def incident_bonds(lattice: HoneycombLattice) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(lattice.R0.shape[0])]
    for b, (i, j) in enumerate(zip(lattice.bond_i, lattice.bond_j)):
        out[int(i)].append(b)
        out[int(j)].append(b)
    return out


def enumerate_faces(lattice: HoneycombLattice) -> FaceData:
    if lattice.boundary != "periodic":
        raise ValueError("face enumeration currently requires periodic boundary")
    nx, ny = lattice.nx, lattice.ny
    lookup = bond_lookup(lattice)
    inc = incident_bonds(lattice)
    vertices = []
    boundary = []
    spokes = []
    centers = []
    colors = []
    face_m = []
    face_n = []
    for m in range(nx):
        for n in range(ny):
            verts = np.array(
                [
                    site_index(m, n, 0, ny),
                    site_index(m, n, 1, ny),
                    site_index(m, (n + 1) % ny, 0, ny),
                    site_index((m + 1) % nx, n, 1, ny),
                    site_index((m + 1) % nx, n, 0, ny),
                    site_index((m + 1) % nx, (n - 1) % ny, 1, ny),
                ],
                dtype=np.int64,
            )
            bonds = []
            for a in range(6):
                key = tuple(sorted((int(verts[a]), int(verts[(a + 1) % 6]))))
                bonds.append(lookup[key])
            spoke = []
            bset = set(bonds)
            for v in verts:
                candidates = [b for b in inc[int(v)] if b not in bset]
                if len(candidates) != 1:
                    raise ValueError("face spoke lookup failed")
                spoke.append(candidates[0])
            vertices.append(verts)
            boundary.append(bonds)
            spokes.append(spoke)
            centers.append(lattice.R0[site_index(m, n, 0, ny)] + np.array([np.sqrt(3.0) * lattice.a0 / 2.0, 0.5 * lattice.a0]))
            colors.append((m - n) % 3)
            face_m.append(m)
            face_n.append(n)
    return FaceData(
        face_vertices=np.asarray(vertices, dtype=np.int64),
        face_boundary_bonds=np.asarray(boundary, dtype=np.int64),
        face_spoke_bonds=np.asarray(spokes, dtype=np.int64),
        face_centers=np.asarray(centers, dtype=np.float64),
        face_colors=np.asarray(colors, dtype=np.int8),
        face_m=np.asarray(face_m, dtype=np.int64),
        face_n=np.asarray(face_n, dtype=np.int64),
    )


def face_adjacency_by_shared_edge(faces: FaceData) -> list[tuple[int, int]]:
    by_bond: dict[int, list[int]] = {}
    for h, bonds in enumerate(faces.face_boundary_bonds):
        for b in bonds:
            by_bond.setdefault(int(b), []).append(h)
    pairs = []
    for owners in by_bond.values():
        if len(owners) == 2:
            pairs.append((owners[0], owners[1]))
    return pairs
