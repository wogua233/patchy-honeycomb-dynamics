from __future__ import annotations

import numpy as np

from .model import ModelParams

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


if njit is not None:

    @njit(cache=True)
    def compute_energy_force_torque_numba(
        u,
        theta,
        bond_i,
        bond_j,
        delta0,
        k_s,
        k_p,
        epsilon_11,
        epsilon_22,
        epsilon_12,
        kappa_mix,
        sigma_1,
        sigma_2,
        r0,
        r11,
        r22,
        min_bond_length,
        angle_center,
        angle_bond_a,
        angle_sign_a,
        angle_bond_b,
        angle_sign_b,
        angle_enabled,
        angle_k_angle,
        angle_theta0_deg,
    ):
        n = u.shape[0]
        nb = bond_i.shape[0]
        force = np.empty_like(u)
        torque = np.zeros(theta.shape[0], dtype=np.float64)
        for i in range(n):
            force[i, 0] = -k_p * u[i, 0]
            force[i, 1] = -k_p * u[i, 1]

        W11 = np.empty(nb, dtype=np.float64)
        W22 = np.empty(nb, dtype=np.float64)
        W12 = np.empty(nb, dtype=np.float64)
        Wmix = np.empty(nb, dtype=np.float64)
        r_eq_arr = np.empty(nb, dtype=np.float64)
        bond_length = np.empty(nb, dtype=np.float64)
        bond_ex = np.empty(nb, dtype=np.float64)
        bond_ey = np.empty(nb, dtype=np.float64)
        bond_strain = np.empty(nb, dtype=np.float64)
        substrate_strain = np.empty(nb, dtype=np.float64)

        e_elastic = 0.0
        e_11 = 0.0
        e_22 = 0.0
        e_12 = 0.0
        e_mix = 0.0
        dr11 = r11 - r0
        dr22 = r22 - r0
        sig1_2 = sigma_1 * sigma_1
        sig2_2 = sigma_2 * sigma_2
        sqrt3_over_2 = 0.8660254037844386

        for b in range(nb):
            i = bond_i[b]
            j = bond_j[b]
            dx = delta0[b, 0] + u[j, 0] - u[i, 0]
            dy = delta0[b, 1] + u[j, 1] - u[i, 1]
            r = (dx * dx + dy * dy) ** 0.5
            if r <= min_bond_length:
                raise ValueError("bond length below min_bond_length")
            ex = dx / r
            ey = dy / r
            bond_length[b] = r
            bond_ex[b] = ex
            bond_ey[b] = ey

            c = np.cos(theta[i])
            s = np.sin(theta[i])
            mi0x = c
            mi0y = s
            mi1x = -0.5 * c - sqrt3_over_2 * s
            mi1y = sqrt3_over_2 * c - 0.5 * s
            mi2x = -0.5 * c + sqrt3_over_2 * s
            mi2y = -sqrt3_over_2 * c - 0.5 * s

            c = np.cos(theta[j])
            s = np.sin(theta[j])
            mj0x = c
            mj0y = s
            mj1x = -0.5 * c - sqrt3_over_2 * s
            mj1y = sqrt3_over_2 * c - 0.5 * s
            mj2x = -0.5 * c + sqrt3_over_2 * s
            mj2y = -sqrt3_over_2 * c - 0.5 * s

            gi0 = np.exp((mi0x * ex + mi0y * ey - 1.0) / sig1_2)
            gi1 = np.exp((mi1x * ex + mi1y * ey - 1.0) / sig2_2)
            gi2 = np.exp((mi2x * ex + mi2y * ey - 1.0) / sig2_2)
            gj0 = np.exp((-(mj0x * ex + mj0y * ey) - 1.0) / sig1_2)
            gj1 = np.exp((-(mj1x * ex + mj1y * ey) - 1.0) / sig2_2)
            gj2 = np.exp((-(mj2x * ex + mj2y * ey) - 1.0) / sig2_2)

            Si1 = gi0
            Si2 = gi1 + gi2 - gi1 * gi2
            Sj1 = gj0
            Sj2 = gj1 + gj2 - gj1 * gj2
            w11 = Si1 * Sj1
            w22 = Si2 * Sj2
            w12 = Si1 * Sj2 + Si2 * Sj1
            wmix = w11 * w22
            req = r0 + dr11 * w11 + dr22 * w22
            h = r - req

            e_elastic += 0.5 * k_s * h * h
            e_11 += -epsilon_11 * w11
            e_22 += -epsilon_22 * w22
            e_12 += epsilon_12 * w12
            e_mix += kappa_mix * wmix

            lam11 = -epsilon_11 - k_s * h * dr11 + kappa_mix * w22
            lam22 = -epsilon_22 - k_s * h * dr22 + kappa_mix * w11
            Di1 = lam11 * Sj1 + epsilon_12 * Sj2
            Dj1 = lam11 * Si1 + epsilon_12 * Si2
            Di2 = lam22 * Sj2 + epsilon_12 * Sj1
            Dj2 = lam22 * Si2 + epsilon_12 * Si1

            Ci0 = Di1
            Ci1 = Di2 * (1.0 - gi2)
            Ci2 = Di2 * (1.0 - gi1)
            Cj0 = Dj1
            Cj1 = Dj2 * (1.0 - gj2)
            Cj2 = Dj2 * (1.0 - gj1)
            ai0 = Ci0 * gi0 / sig1_2
            ai1 = Ci1 * gi1 / sig2_2
            ai2 = Ci2 * gi2 / sig2_2
            aj0 = Cj0 * gj0 / sig1_2
            aj1 = Cj1 * gj1 / sig2_2
            aj2 = Cj2 * gj2 / sig2_2

            Gx = ai0 * mi0x + ai1 * mi1x + ai2 * mi2x - aj0 * mj0x - aj1 * mj1x - aj2 * mj2x
            Gy = ai0 * mi0y + ai1 * mi1y + ai2 * mi2y - aj0 * mj0y - aj1 * mj1y - aj2 * mj2y
            Gdot = Gx * ex + Gy * ey
            fx = k_s * h * ex + (Gx - Gdot * ex) / r
            fy = k_s * h * ey + (Gy - Gdot * ey) / r

            ti = -(
                ai0 * (-mi0y * ex + mi0x * ey)
                + ai1 * (-mi1y * ex + mi1x * ey)
                + ai2 * (-mi2y * ex + mi2x * ey)
            )
            tj = (
                aj0 * (-mj0y * ex + mj0x * ey)
                + aj1 * (-mj1y * ex + mj1x * ey)
                + aj2 * (-mj2y * ex + mj2x * ey)
            )

            force[i, 0] += fx
            force[i, 1] += fy
            force[j, 0] -= fx
            force[j, 1] -= fy
            torque[i] += ti
            torque[j] += tj

            W11[b] = w11
            W22[b] = w22
            W12[b] = w12
            Wmix[b] = wmix
            r_eq_arr[b] = req
            bond_strain[b] = h
            substrate_strain[b] = r - r0

        nt = angle_center.shape[0]
        angle_cos = np.empty(nt, dtype=np.float64)
        angle_distortion = np.zeros(n, dtype=np.float64)
        angle_count = np.zeros(n, dtype=np.int64)
        e_angle = 0.0
        theta0 = angle_theta0_deg * np.pi / 180.0
        c0 = np.cos(theta0)
        sin2 = np.sin(theta0) * np.sin(theta0)
        Kc = 0.0
        if angle_enabled and angle_k_angle != 0.0:
            Kc = angle_k_angle / sin2

        for t in range(nt):
            center = angle_center[t]
            ba = angle_bond_a[t]
            bb = angle_bond_b[t]
            sa = angle_sign_a[t]
            sb = angle_sign_b[t]
            ax = sa * bond_length[ba] * bond_ex[ba]
            ay = sa * bond_length[ba] * bond_ey[ba]
            bx = sb * bond_length[bb] * bond_ex[bb]
            by = sb * bond_length[bb] * bond_ey[bb]
            ra = (ax * ax + ay * ay) ** 0.5
            rb = (bx * bx + by * by) ** 0.5
            ahx = ax / ra
            ahy = ay / ra
            bhx = bx / rb
            bhy = by / rb
            c = ahx * bhx + ahy * bhy
            angle_cos[t] = c
            dc = c - c0
            angle_distortion[center] += dc * dc
            angle_count[center] += 1
            if Kc != 0.0:
                e_angle += 0.5 * Kc * dc * dc
                dVdc = Kc * dc
                fjx = -(dVdc / ra) * (bhx - c * ahx)
                fjy = -(dVdc / ra) * (bhy - c * ahy)
                fkx = -(dVdc / rb) * (ahx - c * bhx)
                fky = -(dVdc / rb) * (ahy - c * bhy)
                fix = -fjx - fkx
                fiy = -fjy - fky
                ja = bond_j[ba] if sa > 0 else bond_i[ba]
                kb = bond_j[bb] if sb > 0 else bond_i[bb]
                force[center, 0] += fix
                force[center, 1] += fiy
                force[ja, 0] += fjx
                force[ja, 1] += fjy
                force[kb, 0] += fkx
                force[kb, 1] += fky

        for i in range(n):
            if angle_count[i] > 0:
                angle_distortion[i] /= angle_count[i]

        e_pin = 0.0
        for i in range(n):
            e_pin += 0.5 * k_p * (u[i, 0] * u[i, 0] + u[i, 1] * u[i, 1])
        e_patch = e_11 + e_22 + e_12 + e_mix
        total = e_elastic + e_patch + e_angle + e_pin
        return (
            total,
            e_elastic,
            e_patch,
            e_11,
            e_22,
            e_12,
            e_mix,
            e_angle,
            e_pin,
            force,
            torque,
            W11,
            W22,
            W12,
            Wmix,
            r_eq_arr,
            bond_length,
            bond_ex,
            bond_ey,
            bond_strain,
            substrate_strain,
            angle_cos,
            angle_distortion,
            angle_count,
        )


def compute_energy_force_torque_numba_wrapper(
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
    if njit is None:
        raise ImportError("numba is not installed")
    if angle_center is None:
        angle_center = np.empty(0, dtype=np.int64)
        angle_bond_a = np.empty(0, dtype=np.int64)
        angle_sign_a = np.empty(0, dtype=np.int8)
        angle_bond_b = np.empty(0, dtype=np.int64)
        angle_sign_b = np.empty(0, dtype=np.int8)
    out = compute_energy_force_torque_numba(
        u,
        theta,
        bond_i,
        bond_j,
        delta0,
        p.k_s,
        p.k_p,
        p.epsilon_11,
        p.epsilon_22,
        p.epsilon_12,
        p.kappa_mix,
        p.sigma_1,
        p.sigma_2,
        p.r0,
        p.r11,
        p.r22,
        p.min_bond_length,
        angle_center,
        angle_bond_a,
        angle_sign_a,
        angle_bond_b,
        angle_sign_b,
        p.angle_enabled,
        p.angle_k_angle,
        p.angle_theta0_deg,
    )
    return {
        "energy_total": out[0],
        "energy_pair_elastic": out[1],
        "energy_pair_11": out[3],
        "energy_pair_22": out[4],
        "energy_pair_12": out[5],
        "energy_pair_mix": out[6],
        "energy_angle": out[7],
        "energy_elastic": out[1],
        "energy_patch": out[2],
        "energy_11": out[3],
        "energy_22": out[4],
        "energy_12": out[5],
        "energy_mix": out[6],
        "energy_pinning": out[8],
        "force": out[9],
        "torque": out[10],
        "W11": out[11],
        "W22": out[12],
        "W12": out[13],
        "Wmix": out[14],
        "r_eq": out[15],
        "bond_length": out[16],
        "bond_ex": out[17],
        "bond_ey": out[18],
        "bond_strain": out[19],
        "substrate_strain": out[20],
        "angle_cos": out[21],
        "angle_distortion": out[22],
        "angle_count": out[23],
        "angle_theta0_deg": p.angle_theta0_deg,
    }
