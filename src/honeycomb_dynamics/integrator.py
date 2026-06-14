from __future__ import annotations

import numpy as np


def wrap_angles(theta: np.ndarray) -> None:
    theta[:] = (theta + np.pi) % (2.0 * np.pi) - np.pi


def euler_maruyama_step(
    u: np.ndarray,
    theta: np.ndarray,
    force: np.ndarray,
    torque: np.ndarray,
    dt: float,
    gamma_T: float,
    gamma_R: float,
    kBT: float,
    rng: np.random.Generator,
    wrap: bool = True,
) -> None:
    u += (dt / gamma_T) * force
    theta += (dt / gamma_R) * torque
    if kBT > 0.0:
        u += np.sqrt(2.0 * kBT * dt / gamma_T) * rng.standard_normal(u.shape)
        theta += np.sqrt(2.0 * kBT * dt / gamma_R) * rng.standard_normal(theta.shape)
    if wrap:
        wrap_angles(theta)


def suggested_dt(
    gamma_T: float,
    gamma_R: float,
    k_p: float,
    k_s: float,
    epsilon_max: float,
    sigma_min: float,
) -> float:
    z = 3.0
    trans = gamma_T / max(k_p + z * k_s, 1.0e-15)
    orient_stiff = max(epsilon_max / max(sigma_min * sigma_min, 1.0e-15), epsilon_max, 1.0e-15)
    rot = gamma_R / orient_stiff
    return 0.02 * min(trans, rot)
