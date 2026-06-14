from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HoneycombLattice:
    nx: int
    ny: int
    a0: float
    boundary: str
    R0: np.ndarray
    sublattice: np.ndarray
    cell_m: np.ndarray
    cell_n: np.ndarray
    bond_i: np.ndarray
    bond_j: np.ndarray
    delta0: np.ndarray
    bond_shift: np.ndarray
    bond_cell_shift: np.ndarray
    bond_kind: np.ndarray
    directed_center: np.ndarray
    directed_neighbor: np.ndarray
    directed_bond_id: np.ndarray
    directed_sign: np.ndarray
    directed_delta0: np.ndarray
    angle_center: np.ndarray
    angle_j: np.ndarray
    angle_k: np.ndarray
    angle_bond_a: np.ndarray
    angle_sign_a: np.ndarray
    angle_bond_b: np.ndarray
    angle_sign_b: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    b1: np.ndarray
    b2: np.ndarray


def site_index(m: int, n: int, sub: int, ny: int) -> int:
    return 2 * (m * ny + n) + sub


def reciprocal_vectors(a1: np.ndarray, a2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A = np.column_stack((a1, a2))
    B = 2.0 * np.pi * np.linalg.inv(A).T
    return B[:, 0].copy(), B[:, 1].copy()


def _build_angle_topology(
    n_sites: int,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    delta0: np.ndarray,
) -> tuple[np.ndarray, ...]:
    directed_center = []
    directed_neighbor = []
    directed_bond_id = []
    directed_sign = []
    directed_delta0 = []
    incident: list[list[int]] = [[] for _ in range(n_sites)]

    for b in range(len(bond_i)):
        i = int(bond_i[b])
        j = int(bond_j[b])
        e = len(directed_center)
        directed_center.append(i)
        directed_neighbor.append(j)
        directed_bond_id.append(b)
        directed_sign.append(1)
        directed_delta0.append(delta0[b])
        incident[i].append(e)

        e = len(directed_center)
        directed_center.append(j)
        directed_neighbor.append(i)
        directed_bond_id.append(b)
        directed_sign.append(-1)
        directed_delta0.append(-delta0[b])
        incident[j].append(e)

    angle_center = []
    angle_j = []
    angle_k = []
    angle_bond_a = []
    angle_sign_a = []
    angle_bond_b = []
    angle_sign_b = []
    for center, edges in enumerate(incident):
        edges = sorted(edges, key=lambda e: int(directed_neighbor[e]))
        for a_idx in range(len(edges)):
            for b_idx in range(a_idx + 1, len(edges)):
                ea = edges[a_idx]
                eb = edges[b_idx]
                j = int(directed_neighbor[ea])
                k = int(directed_neighbor[eb])
                if j == k:
                    continue
                angle_center.append(center)
                angle_j.append(j)
                angle_k.append(k)
                angle_bond_a.append(int(directed_bond_id[ea]))
                angle_sign_a.append(int(directed_sign[ea]))
                angle_bond_b.append(int(directed_bond_id[eb]))
                angle_sign_b.append(int(directed_sign[eb]))

    return (
        np.asarray(directed_center, dtype=np.int64),
        np.asarray(directed_neighbor, dtype=np.int64),
        np.asarray(directed_bond_id, dtype=np.int64),
        np.asarray(directed_sign, dtype=np.int8),
        np.asarray(directed_delta0, dtype=np.float64),
        np.asarray(angle_center, dtype=np.int64),
        np.asarray(angle_j, dtype=np.int64),
        np.asarray(angle_k, dtype=np.int64),
        np.asarray(angle_bond_a, dtype=np.int64),
        np.asarray(angle_sign_a, dtype=np.int8),
        np.asarray(angle_bond_b, dtype=np.int64),
        np.asarray(angle_sign_b, dtype=np.int8),
    )


def build_honeycomb(nx: int, ny: int, a0: float = 1.0, boundary: str = "periodic") -> HoneycombLattice:
    if nx <= 0 or ny <= 0:
        raise ValueError("nx and ny must be positive")
    if a0 <= 0:
        raise ValueError("a0 must be positive")
    if boundary not in {"periodic", "open"}:
        raise ValueError("boundary must be periodic or open")

    a1 = np.array([np.sqrt(3.0) * a0, 0.0], dtype=np.float64)
    a2 = np.array([0.5 * np.sqrt(3.0) * a0, 1.5 * a0], dtype=np.float64)
    rho = np.array([[0.0, 0.0], [0.0, a0]], dtype=np.float64)
    n_sites = 2 * nx * ny
    R0 = np.empty((n_sites, 2), dtype=np.float64)
    sublattice = np.empty(n_sites, dtype=np.int8)
    cell_m = np.empty(n_sites, dtype=np.int64)
    cell_n = np.empty(n_sites, dtype=np.int64)

    for m in range(nx):
        for n in range(ny):
            base = m * a1 + n * a2
            for sub in (0, 1):
                idx = site_index(m, n, sub, ny)
                R0[idx] = base + rho[sub]
                sublattice[idx] = sub
                cell_m[idx] = m
                cell_n[idx] = n

    bond_i: list[int] = []
    bond_j: list[int] = []
    delta0: list[np.ndarray] = []
    shifts: list[np.ndarray] = []
    cell_shifts: list[tuple[int, int]] = []
    bond_kind: list[int] = []
    neighbors = [(0, 0), (0, -1), (1, -1)]
    for m in range(nx):
        for n in range(ny):
            i = site_index(m, n, 0, ny)
            for kind, (dm, dn) in enumerate(neighbors):
                mt = m + dm
                nt = n + dn
                shift_m = 0
                shift_n = 0
                if boundary == "periodic":
                    mj = mt % nx
                    nj = nt % ny
                    shift_m = mt - mj
                    shift_n = nt - nj
                else:
                    if mt < 0 or mt >= nx or nt < 0 or nt >= ny:
                        continue
                    mj = mt
                    nj = nt
                j = site_index(mj, nj, 1, ny)
                shift = shift_m * a1 + shift_n * a2
                bond_i.append(i)
                bond_j.append(j)
                shifts.append(shift)
                cell_shifts.append((shift_m, shift_n))
                bond_kind.append(kind)
                delta0.append(R0[j] + shift - R0[i])

    bond_i_arr = np.asarray(bond_i, dtype=np.int64)
    bond_j_arr = np.asarray(bond_j, dtype=np.int64)
    delta0_arr = np.asarray(delta0, dtype=np.float64)
    (
        directed_center,
        directed_neighbor,
        directed_bond_id,
        directed_sign,
        directed_delta0,
        angle_center,
        angle_j,
        angle_k,
        angle_bond_a,
        angle_sign_a,
        angle_bond_b,
        angle_sign_b,
    ) = _build_angle_topology(n_sites, bond_i_arr, bond_j_arr, delta0_arr)

    b1, b2 = reciprocal_vectors(a1, a2)
    return HoneycombLattice(
        nx=nx,
        ny=ny,
        a0=a0,
        boundary=boundary,
        R0=R0,
        sublattice=sublattice,
        cell_m=cell_m,
        cell_n=cell_n,
        bond_i=bond_i_arr,
        bond_j=bond_j_arr,
        delta0=delta0_arr,
        bond_shift=np.asarray(shifts, dtype=np.float64),
        bond_cell_shift=np.asarray(cell_shifts, dtype=np.int64),
        bond_kind=np.asarray(bond_kind, dtype=np.int8),
        directed_center=directed_center,
        directed_neighbor=directed_neighbor,
        directed_bond_id=directed_bond_id,
        directed_sign=directed_sign,
        directed_delta0=directed_delta0,
        angle_center=angle_center,
        angle_j=angle_j,
        angle_k=angle_k,
        angle_bond_a=angle_bond_a,
        angle_sign_a=angle_sign_a,
        angle_bond_b=angle_bond_b,
        angle_sign_b=angle_sign_b,
        a1=a1,
        a2=a2,
        b1=b1,
        b2=b2,
    )
