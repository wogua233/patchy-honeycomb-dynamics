from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PATCH_ANGLES = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float64)
PATCH_TYPES = np.array([1, 2, 2], dtype=np.int8)
SQRT3_OVER_2 = np.sqrt(3.0) / 2.0
ANGLE_22_22 = 0
ANGLE_11_22 = 1
ANGLE_FALLBACK = 2
ANGLE_MODE_UNIFORM = "uniform"
ANGLE_MODE_STATIC = "bond_type_static"
ANGLE_MODE_DYNAMIC_SOFT = "bond_type_dynamic_soft"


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
    angle_mode: str = ANGLE_MODE_UNIFORM
    angle_theta0_deg: float = 120.0
    angle_k_angle: float = 0.0
    angle_22_22_theta0_deg: float = 120.0
    angle_22_22_k_angle: float = 0.0
    angle_11_22_theta0_deg: float = 120.0
    angle_11_22_k_angle: float = 0.0
    angle_fallback_theta0_deg: float = 120.0
    angle_fallback_k_angle: float = 0.0
    angle_fallback_policy: str = "uniform"
    angle_soft_beta: float = 12.0
    angle_soft_w_reference: float = 0.5
    angle_soft_include_weight_derivatives: bool = True
    collect_angle_histogram: bool = True
    collect_typed_angle_diagnostics: bool = False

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


@dataclass(frozen=True)
class BondTypeDerivativeResult:
    W11: float
    W22: float
    dW11_ddelta: np.ndarray
    dW22_ddelta: np.ndarray
    dW11_dtheta_i: float
    dW11_dtheta_j: float
    dW22_dtheta_i: float
    dW22_dtheta_j: float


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


def _angle_kc_c0(k_angle: float, theta0_deg: float) -> tuple[float, float, float]:
    theta0 = np.deg2rad(theta0_deg)
    c0 = float(np.cos(theta0))
    sin2 = float(np.sin(theta0) ** 2)
    if sin2 <= 1.0e-14:
        raise ValueError("angle theta0 too close to 0 or 180 degrees")
    return (k_angle / sin2 if k_angle != 0.0 else 0.0), c0, sin2


def typed_angle_parameters(p: ModelParams) -> tuple[np.ndarray, np.ndarray]:
    values = (
        (p.angle_22_22_k_angle, p.angle_22_22_theta0_deg),
        (p.angle_11_22_k_angle, p.angle_11_22_theta0_deg),
        (p.angle_fallback_k_angle, p.angle_fallback_theta0_deg),
    )
    Kc = np.empty(3, dtype=np.float64)
    c0 = np.empty(3, dtype=np.float64)
    for idx, (k, theta0) in enumerate(values):
        Kc[idx], c0[idx], _ = _angle_kc_c0(k, theta0)
    return Kc, c0


def angle_class_from_target(
    target_bond_type: np.ndarray,
    angle_bond_a: np.ndarray,
    angle_bond_b: np.ndarray,
    *,
    fallback_policy: str = "uniform",
) -> np.ndarray:
    out = np.empty(len(angle_bond_a), dtype=np.int8)
    for t in range(len(angle_bond_a)):
        ta = int(target_bond_type[int(angle_bond_a[t])])
        tb = int(target_bond_type[int(angle_bond_b[t])])
        if ta == 2 and tb == 2:
            out[t] = ANGLE_22_22
        elif (ta == 1 and tb == 2) or (ta == 2 and tb == 1):
            out[t] = ANGLE_11_22
        else:
            if fallback_policy == "error":
                raise ValueError("static typed angle encountered fallback/unknown target bond type")
            out[t] = ANGLE_FALLBACK
    return out


def angle_class_counts(angle_class: np.ndarray) -> dict[str, int]:
    return {
        "count_angle_22_22": int(np.count_nonzero(angle_class == ANGLE_22_22)),
        "count_angle_11_22": int(np.count_nonzero(angle_class == ANGLE_11_22)),
        "count_angle_fallback": int(np.count_nonzero(angle_class == ANGLE_FALLBACK)),
    }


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


def bond_type_weight_derivatives(delta: np.ndarray, theta_i: float, theta_j: float, p: ModelParams) -> BondTypeDerivativeResult:
    dx = float(delta[0])
    dy = float(delta[1])
    r = float(np.hypot(dx, dy))
    if r <= p.min_bond_length:
        raise ValueError("bond length below min_bond_length")
    e = np.array([dx / r, dy / r], dtype=np.float64)
    proj = (np.eye(2) - np.outer(e, e)) / r

    mi, mi_perp = patch_vectors(theta_i)
    mj, mj_perp = patch_vectors(theta_j)
    sig2 = np.array([p.sigma_1 * p.sigma_1, p.sigma_2 * p.sigma_2, p.sigma_2 * p.sigma_2])

    xi = mi @ e
    xj = -(mj @ e)
    gi = np.exp((xi - 1.0) / sig2)
    gj = np.exp((xj - 1.0) / sig2)

    Si1 = float(gi[0])
    Sj1 = float(gj[0])
    Si2 = float(gi[1] + gi[2] - gi[1] * gi[2])
    Sj2 = float(gj[1] + gj[2] - gj[1] * gj[2])
    W11 = Si1 * Sj1
    W22 = Si2 * Sj2

    dgi_de = (gi / sig2)[:, None] * mi
    dgj_de = -(gj / sig2)[:, None] * mj
    dSi1_de = dgi_de[0]
    dSj1_de = dgj_de[0]
    dSi2_de = (1.0 - gi[2]) * dgi_de[1] + (1.0 - gi[1]) * dgi_de[2]
    dSj2_de = (1.0 - gj[2]) * dgj_de[1] + (1.0 - gj[1]) * dgj_de[2]

    dW11_de = dSi1_de * Sj1 + Si1 * dSj1_de
    dW22_de = dSi2_de * Sj2 + Si2 * dSj2_de
    dW11_ddelta = dW11_de @ proj
    dW22_ddelta = dW22_de @ proj

    dgi_dti = gi / sig2 * (mi_perp @ e)
    dgj_dtj = gj / sig2 * (-(mj_perp @ e))
    dSi1_dti = float(dgi_dti[0])
    dSj1_dtj = float(dgj_dtj[0])
    dSi2_dti = float((1.0 - gi[2]) * dgi_dti[1] + (1.0 - gi[1]) * dgi_dti[2])
    dSj2_dtj = float((1.0 - gj[2]) * dgj_dtj[1] + (1.0 - gj[1]) * dgj_dtj[2])

    return BondTypeDerivativeResult(
        W11=float(W11),
        W22=float(W22),
        dW11_ddelta=np.asarray(dW11_ddelta, dtype=np.float64),
        dW22_ddelta=np.asarray(dW22_ddelta, dtype=np.float64),
        dW11_dtheta_i=float(dSi1_dti * Sj1),
        dW11_dtheta_j=float(Si1 * dSj1_dtj),
        dW22_dtheta_i=float(dSi2_dti * Sj2),
        dW22_dtheta_j=float(Si2 * dSj2_dtj),
    )


def _soft_probs(W11: float, W22: float, beta: float, w_reference: float) -> tuple[float, float, float]:
    l11 = beta * (W11 - w_reference)
    l22 = beta * (W22 - w_reference)
    m = max(l11, l22, 0.0)
    e11 = float(np.exp(l11 - m))
    e22 = float(np.exp(l22 - m))
    e0 = float(np.exp(-m))
    den = e11 + e22 + e0
    return e11 / den, e22 / den, e0 / den


def _soft_prob_derivs(
    p11: float,
    p22: float,
    beta: float,
) -> tuple[float, float, float, float]:
    dp11_dW11 = beta * p11 * (1.0 - p11)
    dp11_dW22 = -beta * p11 * p22
    dp22_dW11 = -beta * p22 * p11
    dp22_dW22 = beta * p22 * (1.0 - p22)
    return dp11_dW11, dp11_dW22, dp22_dW11, dp22_dW22


def _angle_forces_from_dvdc(a: np.ndarray, bvec: np.ndarray, dVdc: float, min_bond_length: float):
    ra = float(np.linalg.norm(a))
    rb = float(np.linalg.norm(bvec))
    if ra <= min_bond_length or rb <= min_bond_length:
        raise ValueError("angle bond length below min_bond_length")
    ahat = a / ra
    bhat = bvec / rb
    c = float(ahat @ bhat)
    fj = -(dVdc / ra) * (bhat - c * ahat)
    fk = -(dVdc / rb) * (ahat - c * bhat)
    fi = -fj - fk
    return c, fi, fj, fk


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
    angle_class: np.ndarray | None = None,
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
    energy_angle_22_22 = 0.0
    energy_angle_11_22 = 0.0
    energy_angle_fallback = 0.0
    count_angle_22_22 = 0
    count_angle_11_22 = 0
    count_angle_fallback = 0
    mean_angle_weight_22_22 = np.nan
    mean_angle_weight_11_22 = np.nan
    mean_angle_weight_fallback = np.nan
    max_direct_angle_torque = 0.0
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
        if p.angle_mode == ANGLE_MODE_STATIC:
            if angle_class is None:
                raise ValueError("bond_type_static angle mode requires precomputed angle_class")
            Kc_by_class, c0_by_class = typed_angle_parameters(p)
            for t in range(nt):
                cidx = int(angle_center[t])
                ba = int(angle_bond_a[t])
                bb = int(angle_bond_b[t])
                sa = float(angle_sign_a[t])
                sb = float(angle_sign_b[t])
                cls = int(angle_class[t])
                Kc = float(Kc_by_class[cls])
                c0 = float(c0_by_class[cls])
                a = sa * bond_length[ba] * np.array([bond_ex[ba], bond_ey[ba]], dtype=np.float64)
                bvec = sb * bond_length[bb] * np.array([bond_ex[bb], bond_ey[bb]], dtype=np.float64)
                c, fi, fj, fk = _angle_forces_from_dvdc(a, bvec, Kc * (float((a / np.linalg.norm(a)) @ (bvec / np.linalg.norm(bvec))) - c0), p.min_bond_length)
                dc = c - c0
                e = 0.5 * Kc * dc * dc
                energy_angle += e
                if cls == ANGLE_22_22:
                    energy_angle_22_22 += e
                    count_angle_22_22 += 1
                elif cls == ANGLE_11_22:
                    energy_angle_11_22 += e
                    count_angle_11_22 += 1
                else:
                    energy_angle_fallback += e
                    count_angle_fallback += 1
                angle_cos[t] = c
                ja = int(bond_j[ba] if sa > 0 else bond_i[ba])
                kb = int(bond_j[bb] if sb > 0 else bond_i[bb])
                force[cidx] += fi
                force[ja] += fj
                force[kb] += fk
                angle_distortion[cidx] += dc * dc
                angle_count[cidx] += 1
        elif p.angle_mode == ANGLE_MODE_DYNAMIC_SOFT:
            Kc_by_class, c0_by_class = typed_angle_parameters(p)
            bond_d = [
                bond_type_weight_derivatives(
                    bond_length[b] * np.array([bond_ex[b], bond_ey[b]], dtype=np.float64),
                    theta[int(bond_i[b])],
                    theta[int(bond_j[b])],
                    p,
                )
                for b in range(nb)
            ]
            weight22_sum = 0.0
            weight12_sum = 0.0
            weight0_sum = 0.0
            for t in range(nt):
                cidx = int(angle_center[t])
                ba = int(angle_bond_a[t])
                bb = int(angle_bond_b[t])
                sa = float(angle_sign_a[t])
                sb = float(angle_sign_b[t])
                a = sa * bond_length[ba] * np.array([bond_ex[ba], bond_ey[ba]], dtype=np.float64)
                bvec = sb * bond_length[bb] * np.array([bond_ex[bb], bond_ey[bb]], dtype=np.float64)
                c, _, _, _ = _angle_forces_from_dvdc(a, bvec, 0.0, p.min_bond_length)
                V = np.empty(3, dtype=np.float64)
                dVdc = np.empty(3, dtype=np.float64)
                for cls in range(3):
                    dc_cls = c - c0_by_class[cls]
                    V[cls] = 0.5 * Kc_by_class[cls] * dc_cls * dc_cls
                    dVdc[cls] = Kc_by_class[cls] * dc_cls
                p11a, p22a, _ = _soft_probs(bond_d[ba].W11, bond_d[ba].W22, p.angle_soft_beta, p.angle_soft_w_reference)
                p11b, p22b, _ = _soft_probs(bond_d[bb].W11, bond_d[bb].W22, p.angle_soft_beta, p.angle_soft_w_reference)
                A22 = p22a * p22b
                A12 = p11a * p22b + p22a * p11b
                A0 = 1.0 - A22 - A12
                weight22_sum += A22
                weight12_sum += A12
                weight0_sum += A0
                e = V[ANGLE_FALLBACK] + A22 * (V[ANGLE_22_22] - V[ANGLE_FALLBACK]) + A12 * (V[ANGLE_11_22] - V[ANGLE_FALLBACK])
                dVdc_total = (
                    dVdc[ANGLE_FALLBACK]
                    + A22 * (dVdc[ANGLE_22_22] - dVdc[ANGLE_FALLBACK])
                    + A12 * (dVdc[ANGLE_11_22] - dVdc[ANGLE_FALLBACK])
                )
                c_check, fi, fj, fk = _angle_forces_from_dvdc(a, bvec, dVdc_total, p.min_bond_length)
                angle_cos[t] = c_check
                energy_angle += e
                energy_angle_22_22 += A22 * V[ANGLE_22_22]
                energy_angle_11_22 += A12 * V[ANGLE_11_22]
                energy_angle_fallback += A0 * V[ANGLE_FALLBACK]
                ja = int(bond_j[ba] if sa > 0 else bond_i[ba])
                kb = int(bond_j[bb] if sb > 0 else bond_i[bb])
                force[cidx] += fi
                force[ja] += fj
                force[kb] += fk

                def add_weight_derivative(bond: int, other_p11: float, other_p22: float, is_a: bool) -> None:
                    nonlocal max_direct_angle_torque
                    bd = bond_d[bond]
                    p11e, p22e, _ = _soft_probs(bd.W11, bd.W22, p.angle_soft_beta, p.angle_soft_w_reference)
                    dp11_w11, dp11_w22, dp22_w11, dp22_w22 = _soft_prob_derivs(p11e, p22e, p.angle_soft_beta)
                    if is_a:
                        dA22_dp11 = 0.0
                        dA22_dp22 = other_p22
                        dA12_dp11 = other_p22
                        dA12_dp22 = other_p11
                    else:
                        dA22_dp11 = 0.0
                        dA22_dp22 = other_p22
                        dA12_dp11 = other_p22
                        dA12_dp22 = other_p11
                    dA22_dW11 = dA22_dp11 * dp11_w11 + dA22_dp22 * dp22_w11
                    dA22_dW22 = dA22_dp11 * dp11_w22 + dA22_dp22 * dp22_w22
                    dA12_dW11 = dA12_dp11 * dp11_w11 + dA12_dp22 * dp22_w11
                    dA12_dW22 = dA12_dp11 * dp11_w22 + dA12_dp22 * dp22_w22
                    dE_dW11 = (V[ANGLE_22_22] - V[ANGLE_FALLBACK]) * dA22_dW11 + (V[ANGLE_11_22] - V[ANGLE_FALLBACK]) * dA12_dW11
                    dE_dW22 = (V[ANGLE_22_22] - V[ANGLE_FALLBACK]) * dA22_dW22 + (V[ANGLE_11_22] - V[ANGLE_FALLBACK]) * dA12_dW22
                    dE_ddelta = dE_dW11 * bd.dW11_ddelta + dE_dW22 * bd.dW22_ddelta
                    ii = int(bond_i[bond])
                    jj = int(bond_j[bond])
                    force[ii] += dE_ddelta
                    force[jj] -= dE_ddelta
                    tau_i = -(dE_dW11 * bd.dW11_dtheta_i + dE_dW22 * bd.dW22_dtheta_i)
                    tau_j = -(dE_dW11 * bd.dW11_dtheta_j + dE_dW22 * bd.dW22_dtheta_j)
                    torque[ii] += tau_i
                    torque[jj] += tau_j
                    max_direct_angle_torque = max(max_direct_angle_torque, abs(tau_i), abs(tau_j))

                add_weight_derivative(ba, p11b, p22b, True)
                add_weight_derivative(bb, p11a, p22a, False)
                dc = c - c0_by_class[ANGLE_FALLBACK]
                angle_distortion[cidx] += dc * dc
                angle_count[cidx] += 1
            mean_angle_weight_22_22 = weight22_sum / max(nt, 1)
            mean_angle_weight_11_22 = weight12_sum / max(nt, 1)
            mean_angle_weight_fallback = weight0_sum / max(nt, 1)
        else:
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
        "energy_angle_22_22": energy_angle_22_22,
        "energy_angle_11_22": energy_angle_11_22,
        "energy_angle_fallback": energy_angle_fallback,
        "count_angle_22_22": count_angle_22_22,
        "count_angle_11_22": count_angle_11_22,
        "count_angle_fallback": count_angle_fallback,
        "mean_angle_weight_22_22": mean_angle_weight_22_22,
        "mean_angle_weight_11_22": mean_angle_weight_11_22,
        "mean_angle_weight_fallback": mean_angle_weight_fallback,
        "energy_angle_22_22_weighted": energy_angle_22_22,
        "energy_angle_11_22_weighted": energy_angle_11_22,
        "energy_angle_fallback_weighted": energy_angle_fallback,
        "max_direct_angle_torque": max_direct_angle_torque,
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
