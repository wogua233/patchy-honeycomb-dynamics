from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .faces import FaceData


@dataclass(frozen=True)
class HexOrderResult:
    P22_face: np.ndarray
    P11_spoke: np.ndarray
    P_hex: np.ndarray
    is_hex_face: np.ndarray
    psi_hex: complex
    rho_color: np.ndarray
    mean_Phex: float
    max_Phex: float
    var_Phex: float
    n_hex_faces: int
    fraction_hex_faces: float
    fraction_particles_in_hex_faces: float


def compute_hex_order(
    faces: FaceData,
    W11: np.ndarray,
    W22: np.ndarray,
    n_particles: int,
    threshold_W22: float = 0.8,
    threshold_W11: float = 0.8,
    threshold_Phex: float = 0.7,
    epsilon_log: float = 1.0e-15,
) -> HexOrderResult:
    boundary = faces.face_boundary_bonds
    spokes = faces.face_spoke_bonds
    P22 = np.exp(np.mean(np.log(W22[boundary] + epsilon_log), axis=1))
    P11 = np.exp(np.mean(np.log(W11[spokes] + epsilon_log), axis=1))
    Phex = P22 * P11
    is_hex = (
        np.all(W22[boundary] >= threshold_W22, axis=1)
        & np.all(W11[spokes] >= threshold_W11, axis=1)
        & (Phex >= threshold_Phex)
    )
    omega = np.exp(2j * np.pi / 3.0)
    denom = float(np.sum(Phex) + epsilon_log)
    psi = np.sum(Phex * (omega ** faces.face_colors)) / denom
    rho = np.zeros(3, dtype=np.float64)
    for c in range(3):
        mask = faces.face_colors == c
        rho[c] = float(np.mean(Phex[mask])) if np.any(mask) else np.nan
    covered = set()
    for h in np.flatnonzero(is_hex):
        covered.update(int(v) for v in faces.face_vertices[h])
    return HexOrderResult(
        P22_face=P22,
        P11_spoke=P11,
        P_hex=Phex,
        is_hex_face=is_hex,
        psi_hex=complex(psi),
        rho_color=rho,
        mean_Phex=float(np.mean(Phex)),
        max_Phex=float(np.max(Phex)),
        var_Phex=float(np.var(Phex)),
        n_hex_faces=int(np.count_nonzero(is_hex)),
        fraction_hex_faces=float(np.mean(is_hex)),
        fraction_particles_in_hex_faces=len(covered) / n_particles,
    )


def target_weights_from_bond_type(bond_type_target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    W11 = (bond_type_target == 1).astype(np.float64)
    W22 = (bond_type_target == 2).astype(np.float64)
    W12 = np.zeros_like(W11)
    return W11, W22, W12
