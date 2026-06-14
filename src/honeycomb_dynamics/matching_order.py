from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import HoneycombLattice


STAGGERED_DIRECTION_PAIRS = ((1, 2), (0, 1), (0, 2))


@dataclass(frozen=True)
class MatchingOrderResult:
    n_direction: np.ndarray
    rho_direction: np.ndarray
    psi_gamma: complex
    m_staggered: np.ndarray
    m_staggered_max: float
    m_staggered_variant: int
    s_matching_m_points: np.ndarray
    m_period4_templates: np.ndarray
    m_period4_max: float
    m_period4_variant: int
    m_period4_phase: int
    phi_period4: np.ndarray
    phi_period4_abs_normalized: np.ndarray


def a_bond_table(lattice: HoneycombLattice) -> np.ndarray:
    table = np.full((lattice.nx, lattice.ny, 3), -1, dtype=np.int64)
    for b, (i_raw, kind_raw) in enumerate(zip(lattice.bond_i, lattice.bond_kind)):
        i = int(i_raw)
        if int(lattice.sublattice[i]) != 0:
            continue
        m = int(lattice.cell_m[i])
        n = int(lattice.cell_n[i])
        kind = int(kind_raw)
        table[m, n, kind] = b
    if np.any(table < 0):
        raise ValueError("failed to build A-cell bond direction table")
    return table


def direction_weights_from_W11(lattice: HoneycombLattice, W11: np.ndarray, epsilon: float = 1.0e-15) -> np.ndarray:
    table = a_bond_table(lattice)
    raw = W11[table]
    denom = np.sum(raw, axis=2, keepdims=True) + epsilon
    return raw / denom


def direction_weights_from_target(lattice: HoneycombLattice, bond_type_target: np.ndarray) -> np.ndarray:
    table = a_bond_table(lattice)
    raw = (bond_type_target[table] == 1).astype(np.float64)
    denom = np.sum(raw, axis=2, keepdims=True)
    if not np.all(denom == 1.0):
        raise ValueError("target matching must select exactly one A-cell direction")
    return raw


def compute_matching_order_from_direction_weights(n_direction: np.ndarray) -> MatchingOrderResult:
    if n_direction.ndim != 3 or n_direction.shape[2] != 3:
        raise ValueError("n_direction must have shape (nx, ny, 3)")
    nx, ny, _ = n_direction.shape
    rho = np.mean(n_direction, axis=(0, 1))
    omega = np.exp(2j * np.pi / 3.0)
    psi_field = n_direction[:, :, 0] + omega * n_direction[:, :, 1] + omega**2 * n_direction[:, :, 2]
    psi_gamma = complex(np.mean(psi_field))

    mm, nn = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    parities = (
        (-1.0) ** nn,
        (-1.0) ** mm,
        (-1.0) ** (mm + nn),
    )
    m_vals = np.zeros(3, dtype=np.float64)
    m4 = np.zeros((3, 4), dtype=np.float64)
    phi4 = np.zeros(3, dtype=np.complex128)
    template = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    for p, (da, db) in enumerate(STAGGERED_DIRECTION_PAIRS):
        s = n_direction[:, :, da] - n_direction[:, :, db]
        m_vals[p] = float(np.mean(parities[p] * s))
        if p == 0:
            ell = nn
        elif p == 1:
            ell = mm
        else:
            ell = mm + nn
        for phase in range(4):
            m4[p, phase] = float(np.mean(s * template[(ell + phase) % 4]))
        phi4[p] = np.mean(s * np.exp(-0.5j * np.pi * ell))
    abs_m = np.abs(m_vals)
    variant = int(np.argmax(abs_m))
    abs_m4 = np.abs(m4)
    flat4 = int(np.argmax(abs_m4))
    p4_variant, p4_phase = np.unravel_index(flat4, m4.shape)
    phi4_norm = np.sqrt(2.0) * np.abs(phi4)
    return MatchingOrderResult(
        n_direction=n_direction,
        rho_direction=rho,
        psi_gamma=psi_gamma,
        m_staggered=m_vals,
        m_staggered_max=float(abs_m[variant]),
        m_staggered_variant=variant,
        s_matching_m_points=abs_m * abs_m,
        m_period4_templates=m4,
        m_period4_max=float(abs_m4[p4_variant, p4_phase]),
        m_period4_variant=int(p4_variant),
        m_period4_phase=int(p4_phase),
        phi_period4=phi4,
        phi_period4_abs_normalized=phi4_norm,
    )


def compute_matching_order(lattice: HoneycombLattice, W11: np.ndarray) -> MatchingOrderResult:
    return compute_matching_order_from_direction_weights(direction_weights_from_W11(lattice, W11))
