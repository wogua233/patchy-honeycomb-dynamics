from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PATCH_ANGLES = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float64)
PATCH_TYPES = np.array([1, 2, 2], dtype=np.int8)
SQRT3_OVER_2 = np.sqrt(3.0) / 2.0


@dataclass(frozen=True)
class ModelParams:
    model_version: str = "patchy_1_2_angle_v3"
    k_s: float = 10.0
    k_p: float = 1.0
    epsilon_11: float = 1.0
    epsilon_22: float = 1.5
    epsilon_12: float = 0.25
    kappa_mix: float = 0.0
    sigma_1: float = 0.25
    sigma_2: float = 0.25
    r0: float = 1.0
    r11: float = 1.10
    r22: float = 0.90
    enforce_physical_ordering: bool = True
    min_bond_length: float = 1.0e-8
    angle_enabled: bool = True
    angle_form: str = "cosine_harmonic"
    angle_theta0_deg: float = 120.0
    angle_k_angle: float = 0.0
    collect_angle_histogram: bool = True

    @property
    def delta_r11(self) -> float:
        return self.r11 - self.r0

    @property
    def delta_r22(self) -> float:
        return self.r22 - self.r0


@dataclass(frozen=True)
class PairResult:
    energy_total: float
    energy_elastic: float
    energy_11: float
    energy_22: float
    energy_12: float
    energy_mix: float
    force_on_i: np.ndarray
    torque_i: float
    torque_j: float
    W11: float
    W22: float
    W12: float
    Wmix: float
    r_eq: float
    bond_length: float
    bond_strain: float
    substrate_strain: float


@dataclass(frozen=True)
class AngleTripletResult:
    energy: float
    force_center: np.ndarray
    force_j: np.ndarray
    force_k: np.ndarray
    cos_angle: float


def patch_vectors(theta: float) -> tuple[np.ndarray, np.ndarray]:
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    m = np.array(
        [
            [c, s],
            [-0.5 * c - SQRT3_OVER_2 * s, SQRT3_OVER_2 * c - 0.5 * s],
            [-0.5 * c + SQRT3_OVER_2 * s, -SQRT3_OVER_2 * c - 0.5 * s],
        ],
        dtype=np.float64,
    )
    m_perp = np.column_stack((-m[:, 1], m[:, 0]))
    return m, m_perp


def angle_triplet_energy_force(
    a: np.ndarray,
    b: np.ndarray,
    k_angle: float,
    cos_theta0: float = -0.5,
    sin2_theta0: float = 0.75,
    min_bond_length: float = 1.0e-8,
) -> AngleTripletResult:
    ra = float(np.linalg.norm(a))
    rb = float(np.linalg.norm(b))
    if ra <= min_bond_length or rb <= min_bond_length:
        raise ValueError("angle bond length below min_bond_length")
    ahat = a / ra
    bhat = b / rb
    c = float(ahat @ bhat)
    if k_angle == 0.0:
        z = np.zeros(2, dtype=np.float64)
        return AngleTripletResult(0.0, z.copy(), z.copy(), z.copy(), c)
    Kc = k_angle / sin2_theta0
    dc = c - cos_theta0
    dVdc = Kc * dc
    fj = -(dVdc / ra) * (bhat - c * ahat)
    fk = -(dVdc / rb) * (ahat - c * bhat)
    fi = -fj - fk
    energy = 0.5 * Kc * dc * dc
    return AngleTripletResult(float(energy), fi, fj, fk, c)


def _endpoint_values(theta: float, e: np.ndarray, endpoint_sign: float, p: ModelParams):
    m, m_perp = patch_vectors(theta)
    x = endpoint_sign * (m @ e)
    sig2 = np.array([p.sigma_1 * p.sigma_1, p.sigma_2 * p.sigma_2, p.sigma_2 * p.sigma_2])
    g = np.exp((x - 1.0) / sig2)
    S1 = float(g[0])
    S2 = float(g[1] + g[2] - g[1] * g[2])
    return m, m_perp, g, sig2, S1, S2


def pair_energy_force_torque(delta: np.ndarray, theta_i: float, theta_j: float, p: ModelParams) -> PairResult:
    dx = float(delta[0])
    dy = float(delta[1])
    r = float(np.hypot(dx, dy))
    if r <= p.min_bond_length:
        raise ValueError("bond length below min_bond_length")
    e = np.array([dx / r, dy / r], dtype=np.float64)

    mi, mi_perp, gi, sig2_i, Si1, Si2 = _endpoint_values(theta_i, e, +1.0, p)
    mj, mj_perp, gj, sig2_j, Sj1, Sj2 = _endpoint_values(theta_j, e, -1.0, p)

    W11 = Si1 * Sj1
    W22 = Si2 * Sj2
    W12 = Si1 * Sj2 + Si2 * Sj1
    Wmix = W11 * W22
    r_eq = p.r0 + p.delta_r11 * W11 + p.delta_r22 * W22
    h = r - r_eq

    energy_elastic = 0.5 * p.k_s * h * h
    energy_11 = -p.epsilon_11 * W11
    energy_22 = -p.epsilon_22 * W22
    energy_12 = p.epsilon_12 * W12
    energy_mix = p.kappa_mix * Wmix
    energy_total = energy_elastic + energy_11 + energy_22 + energy_12 + energy_mix

    lambda_11 = -p.epsilon_11 - p.k_s * h * p.delta_r11 + p.kappa_mix * W22
    lambda_22 = -p.epsilon_22 - p.k_s * h * p.delta_r22 + p.kappa_mix * W11
    Di1 = lambda_11 * Sj1 + p.epsilon_12 * Sj2
    Dj1 = lambda_11 * Si1 + p.epsilon_12 * Si2
    Di2 = lambda_22 * Sj2 + p.epsilon_12 * Sj1
    Dj2 = lambda_22 * Si2 + p.epsilon_12 * Si1

    Ci = np.array([Di1, Di2 * (1.0 - gi[2]), Di2 * (1.0 - gi[1])], dtype=np.float64)
    Cj = np.array([Dj1, Dj2 * (1.0 - gj[2]), Dj2 * (1.0 - gj[1])], dtype=np.float64)
    ai = Ci * gi / sig2_i
    aj = Cj * gj / sig2_j

    Ge = ai @ mi - aj @ mj
    Ge_perp = Ge - float(Ge @ e) * e
    force_on_i = p.k_s * h * e + Ge_perp / r

    torque_i = -float(np.sum(ai * (mi_perp @ e)))
    torque_j = float(np.sum(aj * (mj_perp @ e)))

    return PairResult(
        energy_total=float(energy_total),
        energy_elastic=float(energy_elastic),
        energy_11=float(energy_11),
        energy_22=float(energy_22),
        energy_12=float(energy_12),
        energy_mix=float(energy_mix),
        force_on_i=force_on_i,
        torque_i=torque_i,
        torque_j=torque_j,
        W11=float(W11),
        W22=float(W22),
        W12=float(W12),
        Wmix=float(Wmix),
        r_eq=float(r_eq),
        bond_length=r,
        bond_strain=float(h),
        substrate_strain=float(r - p.r0),
    )


def compute_energy_force_torque(
    u: np.ndarray,
    theta: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    delta0: np.ndarray,
    p: ModelParams,
    angle_center: np.ndarray | None = None,
    angle_bond_a: np.ndarray | None = None,
    angle_sign_a: np.ndarray | None = None,
    angle_bond_b: np.ndarray | None = None,
    angle_sign_b: np.ndarray | None = None,
):
    force = -p.k_p * u.copy()
    torque = np.zeros_like(theta, dtype=np.float64)
    e_elastic = 0.0
    e_11 = 0.0
    e_22 = 0.0
    e_12 = 0.0
    e_mix = 0.0
    nb = len(bond_i)
    W11 = np.empty(nb, dtype=np.float64)
    W22 = np.empty(nb, dtype=np.float64)
    W12 = np.empty(nb, dtype=np.float64)
    Wmix = np.empty(nb, dtype=np.float64)
    r_eq = np.empty(nb, dtype=np.float64)
    bond_length = np.empty(nb, dtype=np.float64)
    bond_strain = np.empty(nb, dtype=np.float64)
    substrate_strain = np.empty(nb, dtype=np.float64)
    bond_ex = np.empty(nb, dtype=np.float64)
    bond_ey = np.empty(nb, dtype=np.float64)
    for b in range(nb):
        i = int(bond_i[b])
        j = int(bond_j[b])
        dx = delta0[b, 0] + u[j, 0] - u[i, 0]
        dy = delta0[b, 1] + u[j, 1] - u[i, 1]
        r = float(np.hypot(dx, dy))
        if r <= p.min_bond_length:
            raise ValueError("bond length below min_bond_length")
        bond_length[b] = r
        bond_ex[b] = dx / r
        bond_ey[b] = dy / r
    for b in range(nb):
        i = int(bond_i[b])
        j = int(bond_j[b])
        delta = np.array([bond_length[b] * bond_ex[b], bond_length[b] * bond_ey[b]], dtype=np.float64)
        out = pair_energy_force_torque(delta, theta[i], theta[j], p)
        e_elastic += out.energy_elastic
        e_11 += out.energy_11
        e_22 += out.energy_22
        e_12 += out.energy_12
        e_mix += out.energy_mix
        W11[b] = out.W11
        W22[b] = out.W22
        W12[b] = out.W12
        Wmix[b] = out.Wmix
        r_eq[b] = out.r_eq
        bond_strain[b] = out.bond_strain
        substrate_strain[b] = out.substrate_strain
        force[i] += out.force_on_i
        force[j] -= out.force_on_i
        torque[i] += out.torque_i
        torque[j] += out.torque_j
    energy_angle = 0.0
    angle_cos = np.empty(0, dtype=np.float64)
    angle_distortion = np.zeros(u.shape[0], dtype=np.float64)
    angle_count = np.zeros(u.shape[0], dtype=np.int64)
    if (
        p.angle_enabled
        and angle_center is not None
        and angle_bond_a is not None
        and angle_sign_a is not None
        and angle_bond_b is not None
        and angle_sign_b is not None
    ):
        nt = len(angle_center)
        angle_cos = np.empty(nt, dtype=np.float64)
        theta0 = np.deg2rad(p.angle_theta0_deg)
        c0 = float(np.cos(theta0))
        sin2 = float(np.sin(theta0) ** 2)
        for t in range(nt):
            cidx = int(angle_center[t])
            ba = int(angle_bond_a[t])
            bb = int(angle_bond_b[t])
            sa = float(angle_sign_a[t])
            sb = float(angle_sign_b[t])
            a = sa * bond_length[ba] * np.array([bond_ex[ba], bond_ey[ba]], dtype=np.float64)
            bvec = sb * bond_length[bb] * np.array([bond_ex[bb], bond_ey[bb]], dtype=np.float64)
            out_a = angle_triplet_energy_force(a, bvec, p.angle_k_angle, c0, sin2, p.min_bond_length)
            energy_angle += out_a.energy
            angle_cos[t] = out_a.cos_angle
            ja = int(bond_j[ba] if sa > 0 else bond_i[ba])
            kb = int(bond_j[bb] if sb > 0 else bond_i[bb])
            force[cidx] += out_a.force_center
            force[ja] += out_a.force_j
            force[kb] += out_a.force_k
            dc = out_a.cos_angle - c0
            angle_distortion[cidx] += dc * dc
            angle_count[cidx] += 1
    angle_distortion_mean = np.zeros_like(angle_distortion)
    mask = angle_count > 0
    angle_distortion_mean[mask] = angle_distortion[mask] / angle_count[mask]
    e_pin = 0.5 * p.k_p * float(np.sum(u * u))
    e_patch = e_11 + e_22 + e_12 + e_mix
    total = e_elastic + e_patch + energy_angle + e_pin
    return {
        "energy_total": total,
        "energy_pair_elastic": e_elastic,
        "energy_pair_11": e_11,
        "energy_pair_22": e_22,
        "energy_pair_12": e_12,
        "energy_pair_mix": e_mix,
        "energy_angle": energy_angle,
        "energy_elastic": e_elastic,
        "energy_patch": e_patch,
        "energy_11": e_11,
        "energy_22": e_22,
        "energy_12": e_12,
        "energy_mix": e_mix,
        "energy_pinning": e_pin,
        "force": force,
        "torque": torque,
        "W11": W11,
        "W22": W22,
        "W12": W12,
        "Wmix": Wmix,
        "r_eq": r_eq,
        "bond_length": bond_length,
        "bond_ex": bond_ex,
        "bond_ey": bond_ey,
        "bond_strain": bond_strain,
        "substrate_strain": substrate_strain,
        "angle_cos": angle_cos,
        "angle_distortion": angle_distortion_mean,
        "angle_count": angle_count,
        "angle_theta0_deg": p.angle_theta0_deg,
    }


def compute_angle_energy_force(
    u: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    delta0: np.ndarray,
    angle_center: np.ndarray,
    angle_bond_a: np.ndarray,
    angle_sign_a: np.ndarray,
    angle_bond_b: np.ndarray,
    angle_sign_b: np.ndarray,
    k_angle: float,
    theta0_deg: float = 120.0,
    min_bond_length: float = 1.0e-8,
):
    nb = len(bond_i)
    bond_length = np.empty(nb, dtype=np.float64)
    bond_ex = np.empty(nb, dtype=np.float64)
    bond_ey = np.empty(nb, dtype=np.float64)
    for b in range(nb):
        i = int(bond_i[b])
        j = int(bond_j[b])
        dx = delta0[b, 0] + u[j, 0] - u[i, 0]
        dy = delta0[b, 1] + u[j, 1] - u[i, 1]
        r = float(np.hypot(dx, dy))
        if r <= min_bond_length:
            raise ValueError("bond length below min_bond_length")
        bond_length[b] = r
        bond_ex[b] = dx / r
        bond_ey[b] = dy / r
    force = np.zeros_like(u, dtype=np.float64)
    energy = 0.0
    cos_values = np.empty(len(angle_center), dtype=np.float64)
    theta0 = np.deg2rad(theta0_deg)
    c0 = float(np.cos(theta0))
    sin2 = float(np.sin(theta0) ** 2)
    for t in range(len(angle_center)):
        cidx = int(angle_center[t])
        ba = int(angle_bond_a[t])
        bb = int(angle_bond_b[t])
        sa = float(angle_sign_a[t])
        sb = float(angle_sign_b[t])
        a = sa * bond_length[ba] * np.array([bond_ex[ba], bond_ey[ba]], dtype=np.float64)
        bvec = sb * bond_length[bb] * np.array([bond_ex[bb], bond_ey[bb]], dtype=np.float64)
        out = angle_triplet_energy_force(a, bvec, k_angle, c0, sin2, min_bond_length)
        energy += out.energy
        cos_values[t] = out.cos_angle
        ja = int(bond_j[ba] if sa > 0 else bond_i[ba])
        kb = int(bond_j[bb] if sb > 0 else bond_i[bb])
        force[cidx] += out.force_center
        force[ja] += out.force_j
        force[kb] += out.force_k
    return {"energy_angle": energy, "force": force, "angle_cos": cos_values}
