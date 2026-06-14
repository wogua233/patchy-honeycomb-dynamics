from __future__ import annotations

import copy
import csv
from itertools import product
from pathlib import Path

import yaml

from .cli import analyze_h5
from .config import config_from_dict
from .simulation import run_simulation


def _set_path(data: dict, dotted: str, value):
    cur = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def run_scan(path: str):
    with open(path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    base = spec["base_config"]
    sweep = spec.get("sweep", {})
    seeds = spec.get("seeds", [base.get("dynamics", {}).get("seed", 12345)])
    output_csv = Path(spec.get("output_csv", "results/scan_summary.csv"))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = list(sweep.keys())
    rows = []
    run_id = 0
    for values in product(*[sweep[k] for k in keys]):
        for seed in seeds:
            data = copy.deepcopy(base)
            for key, value in zip(keys, values):
                _set_path(data, key, value)
            _set_path(data, "dynamics.seed", seed)
            _set_path(data, "output.path", f"results/scan/run_{run_id:05d}.h5")
            cfg = config_from_dict(data)
            h5 = run_simulation(cfg)
            diag = analyze_h5(h5)
            m = cfg.model
            a = cfg.three_body_angle
            d = cfg.dynamics
            misfit_energy = m.k_s * (m.r11 - m.r22) * (m.r11 - m.r22)
            row = {
                "run_id": run_id,
                "seed": seed,
                "nx": cfg.lattice.nx,
                "ny": cfg.lattice.ny,
                "epsilon_11": m.epsilon_11,
                "epsilon_22": m.epsilon_22,
                "epsilon_22_over_epsilon_11": m.epsilon_22 / m.epsilon_11,
                "epsilon_12": m.epsilon_12,
                "epsilon_12_over_epsilon_11": m.epsilon_12 / m.epsilon_11,
                "kappa_mix": m.kappa_mix,
                "kappa_mix_over_epsilon_11": m.kappa_mix / m.epsilon_11,
                "k_s": m.k_s,
                "k_p": m.k_p,
                "sigma_1": m.sigma_1,
                "sigma_2": m.sigma_2,
                "r0": m.r0,
                "r11": m.r11,
                "r22": m.r22,
                "r11_misfit": (m.r11 - cfg.lattice.a0) / cfg.lattice.a0,
                "r22_misfit": (cfg.lattice.a0 - m.r22) / cfg.lattice.a0,
                "delta_misfit": (m.r11 - m.r22) / cfg.lattice.a0,
                "eta_misfit": (m.r11 + m.r22 - 2.0 * cfg.lattice.a0) / (m.r11 - m.r22),
                "gamma_T": d.gamma_T,
                "gamma_R": d.gamma_R,
                "gamma_R_over_gamma_T_a02": d.gamma_R / (d.gamma_T * cfg.lattice.a0 * cfg.lattice.a0),
                "kBT": d.kBT,
                "kBT_over_epsilon_11": d.kBT / m.epsilon_11,
                "angle_enabled": a.enabled,
                "theta0_deg": a.theta0_deg,
                "k_angle": a.k_angle,
                "k_angle_over_epsilon11": a.k_angle / m.epsilon_11,
                "k_angle_over_ks_a02": a.k_angle / (m.k_s * cfg.lattice.a0 * cfg.lattice.a0),
                "k_angle_over_misfit_energy": a.k_angle / misfit_energy if misfit_energy > 0 else None,
                "q_peak_x": diag.get("q_peak_x"),
                "q_peak_y": diag.get("q_peak_y"),
                "q_peak": diag.get("q_peak"),
                "wavelength": diag.get("wavelength"),
                "peak_ratio": diag.get("peak_ratio"),
                "P1": diag.get("order_p1"),
                "P2": diag.get("order_p2"),
                "P3": diag.get("order_p3"),
                "P6": diag.get("order_p6"),
                "Wmix_max": diag.get("Wmix_max"),
                "valence_defect_fraction": diag.get("valence_defect_fraction"),
                "energy_angle_final": diag.get("energy_angle"),
                "mean_angle_deg": diag.get("mean_angle_deg"),
                "rms_angle_deviation_deg": diag.get("rms_angle_deviation_deg"),
                "max_angle_deviation_deg": diag.get("max_angle_deviation_deg"),
                "energy_final": diag.get("energy_total"),
                "converged": False,
            }
            rows.append(row)
            run_id += 1
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return str(output_csv)
