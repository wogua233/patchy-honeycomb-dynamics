from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .integrator import wrap_angles
from .lattice import HoneycombLattice, build_honeycomb
from .model import compute_energy_force_torque
from .simulation import initial_state, model_params_from_config, static_angle_class_from_config


@dataclass
class RelaxStageResult:
    name: str
    accepted_steps: int
    rejected_steps: int
    dt_min_seen: float
    dt_max_seen: float
    converged: bool
    reason: str
    energy_final: float
    max_force: float
    max_torque: float


def compute_with_lattice(lattice: HoneycombLattice, u, theta, p, angle_class=None):
    return compute_energy_force_torque(
        u,
        theta,
        lattice.bond_i,
        lattice.bond_j,
        lattice.delta0,
        p,
        lattice.angle_center,
        lattice.angle_bond_a,
        lattice.angle_sign_a,
        lattice.angle_bond_b,
        lattice.angle_sign_b,
        angle_class,
    )


def relax_state(cfg: SimulationConfig):
    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    u, theta, _, _ = initial_state(cfg, lattice)
    p = model_params_from_config(cfg)
    angle_class = static_angle_class_from_config(cfg, lattice)
    results: list[RelaxStageResult] = []
    for stage in cfg.relaxation.stages:
        dt = stage.dt_initial
        dt_min_seen = dt
        dt_max_seen = dt
        accepted = 0
        rejected = 0
        reason = "max_steps"
        converged = False
        for _ in range(stage.max_steps):
            out = compute_with_lattice(lattice, u, theta, p, angle_class)
            fn = np.linalg.norm(out["force"], axis=1)
            max_force = float(np.max(fn))
            max_torque = float(np.max(np.abs(out["torque"])))
            if max_force < cfg.relaxation.force_tolerance and (
                stage.freeze_theta or max_torque < cfg.relaxation.torque_tolerance
            ):
                converged = True
                reason = "force_torque_tolerance"
                break
            old_e = float(out["energy_total"])
            old_u = u.copy()
            old_theta = theta.copy()
            while True:
                u_trial = old_u + (dt / cfg.dynamics.gamma_T) * out["force"]
                if stage.freeze_theta:
                    theta_trial = old_theta
                else:
                    theta_trial = old_theta + (dt / cfg.dynamics.gamma_R) * out["torque"]
                    theta_trial = theta_trial.copy()
                    wrap_angles(theta_trial)
                new_e = float(compute_with_lattice(lattice, u_trial, theta_trial, p, angle_class)["energy_total"])
                if (not stage.adaptive_backtracking) or new_e <= old_e + 1.0e-12 or dt <= stage.dt_min:
                    u[:] = u_trial
                    theta[:] = theta_trial
                    accepted += 1
                    if new_e <= old_e + 1.0e-12:
                        dt = min(dt * 1.05, stage.dt_max)
                    dt_min_seen = min(dt_min_seen, dt)
                    dt_max_seen = max(dt_max_seen, dt)
                    break
                dt *= 0.5
                rejected += 1
                dt_min_seen = min(dt_min_seen, dt)
                if dt < stage.dt_min:
                    reason = "dt_min"
                    break
            if reason == "dt_min":
                break
        out = compute_with_lattice(lattice, u, theta, p, angle_class)
        results.append(
            RelaxStageResult(
                name=stage.name,
                accepted_steps=accepted,
                rejected_steps=rejected,
                dt_min_seen=dt_min_seen,
                dt_max_seen=dt_max_seen,
                converged=converged,
                reason=reason,
                energy_final=float(out["energy_total"]),
                max_force=float(np.max(np.linalg.norm(out["force"], axis=1))),
                max_torque=float(np.max(np.abs(out["torque"]))),
            )
        )
    return lattice, u, theta, results, compute_with_lattice(lattice, u, theta, p, angle_class)
