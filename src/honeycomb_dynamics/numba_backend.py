from __future__ import annotations

import numpy as np

from .model import ModelParams
from .model import (
    ANGLE_MODE_DYNAMIC_SOFT,
    ANGLE_MODE_STATIC,
    ANGLE_MODE_UNIFORM,
    compute_energy_force_torque,
    typed_angle_parameters,
)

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


    @njit(cache=True)
    def compute_energy_force_torque_numba_static_typed(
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
        angle_class,
        Kc22,
        c022,
        Kc12,
        c012,
        Kcfallback,
        c0fallback,
        angle_theta0_deg,
    ):
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i8 = np.empty(0, dtype=np.int8)
        out = compute_energy_force_torque_numba(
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
            empty_i64,
            empty_i64,
            empty_i8,
            empty_i64,
            empty_i8,
            True,
            0.0,
            angle_theta0_deg,
        )
        n = u.shape[0]
        total = out[0]
        force = out[9]
        bond_length = out[16]
        bond_ex = out[17]
        bond_ey = out[18]

        e_angle = 0.0
        e22 = 0.0
        e12 = 0.0
        efallback = 0.0
        n22 = 0
        n12 = 0
        nfallback = 0
        nt = angle_center.shape[0]
        angle_cos = np.empty(nt, dtype=np.float64)
        angle_distortion = np.zeros(n, dtype=np.float64)
        angle_count = np.zeros(n, dtype=np.int64)
        for t in range(nt):
            center = angle_center[t]
            ba = angle_bond_a[t]
            bb = angle_bond_b[t]
            sa = angle_sign_a[t]
            sb = angle_sign_b[t]
            cls = angle_class[t]
            if cls == 0:
                Kc = Kc22
                c0 = c022
            elif cls == 1:
                Kc = Kc12
                c0 = c012
            else:
                Kc = Kcfallback
                c0 = c0fallback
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
            e = 0.5 * Kc * dc * dc
            dVdc = Kc * dc
            e_angle += e
            if cls == 0:
                e22 += e
                n22 += 1
            elif cls == 1:
                e12 += e
                n12 += 1
            else:
                efallback += e
                nfallback += 1
            if Kc != 0.0:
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

        total += e_angle
        return (
            total,
            out[1],
            out[2],
            out[3],
            out[4],
            out[5],
            out[6],
            e_angle,
            out[8],
            force,
            out[10],
            out[11],
            out[12],
            out[13],
            out[14],
            out[15],
            out[16],
            out[17],
            out[18],
            out[19],
            out[20],
            angle_cos,
            angle_distortion,
            angle_count,
            e22,
            e12,
            efallback,
            n22,
            n12,
            nfallback,
        )


    @njit(cache=True)
    def compute_energy_force_torque_numba_dynamic_soft(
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
        Kc22,
        c022,
        Kc12,
        c012,
        Kcfallback,
        c0fallback,
        beta,
        w_reference,
        angle_theta0_deg,
    ):
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i8 = np.empty(0, dtype=np.int8)
        out = compute_energy_force_torque_numba(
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
            empty_i64,
            empty_i64,
            empty_i8,
            empty_i64,
            empty_i8,
            True,
            0.0,
            angle_theta0_deg,
        )
        n = u.shape[0]
        nb = bond_i.shape[0]
        force = out[9]
        torque = out[10]
        W11 = out[11]
        W22 = out[12]
        bond_length = out[16]
        bond_ex = out[17]
        bond_ey = out[18]

        dW11_dx = np.empty(nb, dtype=np.float64)
        dW11_dy = np.empty(nb, dtype=np.float64)
        dW22_dx = np.empty(nb, dtype=np.float64)
        dW22_dy = np.empty(nb, dtype=np.float64)
        dW11_dti = np.empty(nb, dtype=np.float64)
        dW11_dtj = np.empty(nb, dtype=np.float64)
        dW22_dti = np.empty(nb, dtype=np.float64)
        dW22_dtj = np.empty(nb, dtype=np.float64)

        sig1_2 = sigma_1 * sigma_1
        sig2_2 = sigma_2 * sigma_2
        sqrt3_over_2 = 0.8660254037844386

        for b in range(nb):
            i = bond_i[b]
            j = bond_j[b]
            r = bond_length[b]
            ex = bond_ex[b]
            ey = bond_ey[b]

            c = np.cos(theta[i])
            s = np.sin(theta[i])
            mi0x = c
            mi0y = s
            mi1x = -0.5 * c - sqrt3_over_2 * s
            mi1y = sqrt3_over_2 * c - 0.5 * s
            mi2x = -0.5 * c + sqrt3_over_2 * s
            mi2y = -sqrt3_over_2 * c - 0.5 * s
            mip0x = -mi0y
            mip0y = mi0x
            mip1x = -mi1y
            mip1y = mi1x
            mip2x = -mi2y
            mip2y = mi2x

            c = np.cos(theta[j])
            s = np.sin(theta[j])
            mj0x = c
            mj0y = s
            mj1x = -0.5 * c - sqrt3_over_2 * s
            mj1y = sqrt3_over_2 * c - 0.5 * s
            mj2x = -0.5 * c + sqrt3_over_2 * s
            mj2y = -sqrt3_over_2 * c - 0.5 * s
            mjp0x = -mj0y
            mjp0y = mj0x
            mjp1x = -mj1y
            mjp1y = mj1x
            mjp2x = -mj2y
            mjp2y = mj2x

            gi0 = np.exp((mi0x * ex + mi0y * ey - 1.0) / sig1_2)
            gi1 = np.exp((mi1x * ex + mi1y * ey - 1.0) / sig2_2)
            gi2 = np.exp((mi2x * ex + mi2y * ey - 1.0) / sig2_2)
            gj0 = np.exp((-(mj0x * ex + mj0y * ey) - 1.0) / sig1_2)
            gj1 = np.exp((-(mj1x * ex + mj1y * ey) - 1.0) / sig2_2)
            gj2 = np.exp((-(mj2x * ex + mj2y * ey) - 1.0) / sig2_2)

            Si1 = gi0
            Sj1 = gj0
            Si2 = gi1 + gi2 - gi1 * gi2
            Sj2 = gj1 + gj2 - gj1 * gj2

            dgi0_ex = gi0 * mi0x / sig1_2
            dgi0_ey = gi0 * mi0y / sig1_2
            dgi1_ex = gi1 * mi1x / sig2_2
            dgi1_ey = gi1 * mi1y / sig2_2
            dgi2_ex = gi2 * mi2x / sig2_2
            dgi2_ey = gi2 * mi2y / sig2_2
            dgj0_ex = -gj0 * mj0x / sig1_2
            dgj0_ey = -gj0 * mj0y / sig1_2
            dgj1_ex = -gj1 * mj1x / sig2_2
            dgj1_ey = -gj1 * mj1y / sig2_2
            dgj2_ex = -gj2 * mj2x / sig2_2
            dgj2_ey = -gj2 * mj2y / sig2_2

            dSi2_ex = (1.0 - gi2) * dgi1_ex + (1.0 - gi1) * dgi2_ex
            dSi2_ey = (1.0 - gi2) * dgi1_ey + (1.0 - gi1) * dgi2_ey
            dSj2_ex = (1.0 - gj2) * dgj1_ex + (1.0 - gj1) * dgj2_ex
            dSj2_ey = (1.0 - gj2) * dgj1_ey + (1.0 - gj1) * dgj2_ey

            dW11_ex = dgi0_ex * Sj1 + Si1 * dgj0_ex
            dW11_ey = dgi0_ey * Sj1 + Si1 * dgj0_ey
            dW22_ex = dSi2_ex * Sj2 + Si2 * dSj2_ex
            dW22_ey = dSi2_ey * Sj2 + Si2 * dSj2_ey

            pxx = (1.0 - ex * ex) / r
            pxy = -ex * ey / r
            pyy = (1.0 - ey * ey) / r
            dW11_dx[b] = dW11_ex * pxx + dW11_ey * pxy
            dW11_dy[b] = dW11_ex * pxy + dW11_ey * pyy
            dW22_dx[b] = dW22_ex * pxx + dW22_ey * pxy
            dW22_dy[b] = dW22_ex * pxy + dW22_ey * pyy

            dgi0_dti = gi0 * (mip0x * ex + mip0y * ey) / sig1_2
            dgi1_dti = gi1 * (mip1x * ex + mip1y * ey) / sig2_2
            dgi2_dti = gi2 * (mip2x * ex + mip2y * ey) / sig2_2
            dgj0_dtj = gj0 * (-(mjp0x * ex + mjp0y * ey)) / sig1_2
            dgj1_dtj = gj1 * (-(mjp1x * ex + mjp1y * ey)) / sig2_2
            dgj2_dtj = gj2 * (-(mjp2x * ex + mjp2y * ey)) / sig2_2

            dSi2_dti = (1.0 - gi2) * dgi1_dti + (1.0 - gi1) * dgi2_dti
            dSj2_dtj = (1.0 - gj2) * dgj1_dtj + (1.0 - gj1) * dgj2_dtj
            dW11_dti[b] = dgi0_dti * Sj1
            dW11_dtj[b] = Si1 * dgj0_dtj
            dW22_dti[b] = dSi2_dti * Sj2
            dW22_dtj[b] = Si2 * dSj2_dtj

        nt = angle_center.shape[0]
        angle_cos = np.empty(nt, dtype=np.float64)
        angle_distortion = np.zeros(n, dtype=np.float64)
        angle_count = np.zeros(n, dtype=np.int64)
        e_angle = 0.0
        e22_weighted = 0.0
        e12_weighted = 0.0
        e0_weighted = 0.0
        weight22_sum = 0.0
        weight12_sum = 0.0
        weight0_sum = 0.0
        max_direct_angle_torque = 0.0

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
            cang = ahx * bhx + ahy * bhy
            angle_cos[t] = cang

            dc22 = cang - c022
            dc12 = cang - c012
            dc0 = cang - c0fallback
            V22 = 0.5 * Kc22 * dc22 * dc22
            V12 = 0.5 * Kc12 * dc12 * dc12
            V0 = 0.5 * Kcfallback * dc0 * dc0
            dV22 = Kc22 * dc22
            dV12 = Kc12 * dc12
            dV0 = Kcfallback * dc0

            l11a = beta * (W11[ba] - w_reference)
            l22a = beta * (W22[ba] - w_reference)
            ma = l11a
            if l22a > ma:
                ma = l22a
            if 0.0 > ma:
                ma = 0.0
            e11a = np.exp(l11a - ma)
            e22a = np.exp(l22a - ma)
            e0a = np.exp(-ma)
            dena = e11a + e22a + e0a
            p11a = e11a / dena
            p22a = e22a / dena

            l11b = beta * (W11[bb] - w_reference)
            l22b = beta * (W22[bb] - w_reference)
            mb = l11b
            if l22b > mb:
                mb = l22b
            if 0.0 > mb:
                mb = 0.0
            e11b = np.exp(l11b - mb)
            e22b = np.exp(l22b - mb)
            e0b = np.exp(-mb)
            denb = e11b + e22b + e0b
            p11b = e11b / denb
            p22b = e22b / denb

            A22 = p22a * p22b
            A12 = p11a * p22b + p22a * p11b
            A0 = 1.0 - A22 - A12
            weight22_sum += A22
            weight12_sum += A12
            weight0_sum += A0

            e = V0 + A22 * (V22 - V0) + A12 * (V12 - V0)
            dVdc = dV0 + A22 * (dV22 - dV0) + A12 * (dV12 - dV0)
            e_angle += e
            e22_weighted += A22 * V22
            e12_weighted += A12 * V12
            e0_weighted += A0 * V0

            fjx = -(dVdc / ra) * (bhx - cang * ahx)
            fjy = -(dVdc / ra) * (bhy - cang * ahy)
            fkx = -(dVdc / rb) * (ahx - cang * bhx)
            fky = -(dVdc / rb) * (ahy - cang * bhy)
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

            dE22 = V22 - V0
            dE12 = V12 - V0

            # Weight derivative for bond a.
            dp11_w11 = beta * p11a * (1.0 - p11a)
            dp11_w22 = -beta * p11a * p22a
            dp22_w11 = -beta * p22a * p11a
            dp22_w22 = beta * p22a * (1.0 - p22a)
            dA22_dW11 = p22b * dp22_w11
            dA22_dW22 = p22b * dp22_w22
            dA12_dW11 = p22b * dp11_w11 + p11b * dp22_w11
            dA12_dW22 = p22b * dp11_w22 + p11b * dp22_w22
            dE_dW11 = dE22 * dA22_dW11 + dE12 * dA12_dW11
            dE_dW22 = dE22 * dA22_dW22 + dE12 * dA12_dW22
            dEx = dE_dW11 * dW11_dx[ba] + dE_dW22 * dW22_dx[ba]
            dEy = dE_dW11 * dW11_dy[ba] + dE_dW22 * dW22_dy[ba]
            ii = bond_i[ba]
            jj = bond_j[ba]
            force[ii, 0] += dEx
            force[ii, 1] += dEy
            force[jj, 0] -= dEx
            force[jj, 1] -= dEy
            tau_i = -(dE_dW11 * dW11_dti[ba] + dE_dW22 * dW22_dti[ba])
            tau_j = -(dE_dW11 * dW11_dtj[ba] + dE_dW22 * dW22_dtj[ba])
            torque[ii] += tau_i
            torque[jj] += tau_j
            if abs(tau_i) > max_direct_angle_torque:
                max_direct_angle_torque = abs(tau_i)
            if abs(tau_j) > max_direct_angle_torque:
                max_direct_angle_torque = abs(tau_j)

            # Weight derivative for bond b.
            dp11_w11 = beta * p11b * (1.0 - p11b)
            dp11_w22 = -beta * p11b * p22b
            dp22_w11 = -beta * p22b * p11b
            dp22_w22 = beta * p22b * (1.0 - p22b)
            dA22_dW11 = p22a * dp22_w11
            dA22_dW22 = p22a * dp22_w22
            dA12_dW11 = p22a * dp11_w11 + p11a * dp22_w11
            dA12_dW22 = p22a * dp11_w22 + p11a * dp22_w22
            dE_dW11 = dE22 * dA22_dW11 + dE12 * dA12_dW11
            dE_dW22 = dE22 * dA22_dW22 + dE12 * dA12_dW22
            dEx = dE_dW11 * dW11_dx[bb] + dE_dW22 * dW22_dx[bb]
            dEy = dE_dW11 * dW11_dy[bb] + dE_dW22 * dW22_dy[bb]
            ii = bond_i[bb]
            jj = bond_j[bb]
            force[ii, 0] += dEx
            force[ii, 1] += dEy
            force[jj, 0] -= dEx
            force[jj, 1] -= dEy
            tau_i = -(dE_dW11 * dW11_dti[bb] + dE_dW22 * dW22_dti[bb])
            tau_j = -(dE_dW11 * dW11_dtj[bb] + dE_dW22 * dW22_dtj[bb])
            torque[ii] += tau_i
            torque[jj] += tau_j
            if abs(tau_i) > max_direct_angle_torque:
                max_direct_angle_torque = abs(tau_i)
            if abs(tau_j) > max_direct_angle_torque:
                max_direct_angle_torque = abs(tau_j)

            angle_distortion[center] += dc0 * dc0
            angle_count[center] += 1

        for i in range(n):
            if angle_count[i] > 0:
                angle_distortion[i] /= angle_count[i]

        total = out[0] + e_angle
        mean22 = weight22_sum / nt if nt > 0 else np.nan
        mean12 = weight12_sum / nt if nt > 0 else np.nan
        mean0 = weight0_sum / nt if nt > 0 else np.nan
        return (
            total,
            out[1],
            out[2],
            out[3],
            out[4],
            out[5],
            out[6],
            e_angle,
            out[8],
            force,
            torque,
            out[11],
            out[12],
            out[13],
            out[14],
            out[15],
            out[16],
            out[17],
            out[18],
            out[19],
            out[20],
            angle_cos,
            angle_distortion,
            angle_count,
            e22_weighted,
            e12_weighted,
            e0_weighted,
            mean22,
            mean12,
            mean0,
            max_direct_angle_torque,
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
    angle_class: np.ndarray | None = None,
):
    if njit is None:
        raise ImportError("numba is not installed")
    if p.angle_mode == ANGLE_MODE_STATIC:
        if angle_center is None or angle_class is None:
            raise ValueError("bond_type_static angle mode requires angle topology and angle_class")
        Kc_by_class, c0_by_class = typed_angle_parameters(p)
        out = compute_energy_force_torque_numba_static_typed(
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
            angle_class,
            float(Kc_by_class[0]),
            float(c0_by_class[0]),
            float(Kc_by_class[1]),
            float(c0_by_class[1]),
            float(Kc_by_class[2]),
            float(c0_by_class[2]),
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
            "energy_angle_22_22": out[24],
            "energy_angle_11_22": out[25],
            "energy_angle_fallback": out[26],
            "count_angle_22_22": out[27],
            "count_angle_11_22": out[28],
            "count_angle_fallback": out[29],
        }
    if p.angle_mode == ANGLE_MODE_DYNAMIC_SOFT:
        if angle_center is None:
            raise ValueError("bond_type_dynamic_soft angle mode requires angle topology")
        Kc_by_class, c0_by_class = typed_angle_parameters(p)
        out = compute_energy_force_torque_numba_dynamic_soft(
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
            float(Kc_by_class[0]),
            float(c0_by_class[0]),
            float(Kc_by_class[1]),
            float(c0_by_class[1]),
            float(Kc_by_class[2]),
            float(c0_by_class[2]),
            p.angle_soft_beta,
            p.angle_soft_w_reference,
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
            "energy_angle_22_22": out[24],
            "energy_angle_11_22": out[25],
            "energy_angle_fallback": out[26],
            "count_angle_22_22": 0,
            "count_angle_11_22": 0,
            "count_angle_fallback": 0,
            "mean_angle_weight_22_22": out[27],
            "mean_angle_weight_11_22": out[28],
            "mean_angle_weight_fallback": out[29],
            "energy_angle_22_22_weighted": out[24],
            "energy_angle_11_22_weighted": out[25],
            "energy_angle_fallback_weighted": out[26],
            "max_direct_angle_torque": out[30],
        }
    if p.angle_mode != ANGLE_MODE_UNIFORM:
        return compute_energy_force_torque(
            u,
            theta,
            bond_i,
            bond_j,
            delta0,
            p,
            angle_center,
            angle_bond_a,
            angle_sign_a,
            angle_bond_b,
            angle_sign_b,
            angle_class,
        )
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
