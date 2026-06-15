from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from .candidates import apply_candidate_initial_condition
from .chain_topology import ChainTopologyResult, analyze_22_chain_topology
from .config import config_from_dict, load_config
from .faces import enumerate_faces
from .hex_order import HexOrderResult, compute_hex_order
from .lattice import build_honeycomb
from .loops import LoopAnalysisResult, analyze_22_loops
from .matching_order import compute_matching_order
from .model import compute_energy_force_torque
from .model import angle_class_from_target
from .relaxation import relax_state
from .simulation import model_params_from_config


def _angle_class_for_candidate(cfg, lattice, candidate):
    if cfg.three_body_angle.mode != "bond_type_static":
        return None
    return angle_class_from_target(
        candidate.bond_type_target,
        lattice.angle_bond_a,
        lattice.angle_bond_b,
        fallback_policy=cfg.three_body_angle.fallback.policy,
    )


def _compute_result(cfg, lattice, u, theta, angle_class=None):
    return compute_energy_force_torque(
        u,
        theta,
        lattice.bond_i,
        lattice.bond_j,
        lattice.delta0,
        model_params_from_config(cfg),
        lattice.angle_center,
        lattice.angle_bond_a,
        lattice.angle_sign_a,
        lattice.angle_bond_b,
        lattice.angle_sign_b,
        angle_class,
    )


def _decode_config(raw):
    if isinstance(raw, bytes):
        return yaml.safe_load(raw.decode("utf-8"))
    return yaml.safe_load(raw)


def _hex_summary(hex_result: HexOrderResult) -> dict[str, float | int]:
    return {
        "mean_Phex": hex_result.mean_Phex,
        "max_Phex": hex_result.max_Phex,
        "var_Phex": hex_result.var_Phex,
        "Psi_hex_abs": abs(hex_result.psi_hex),
        "Psi_hex_phase": float(np.angle(hex_result.psi_hex)),
        "rho_hex_color_0": hex_result.rho_color[0],
        "rho_hex_color_1": hex_result.rho_color[1],
        "rho_hex_color_2": hex_result.rho_color[2],
        "n_hex_faces": hex_result.n_hex_faces,
        "fraction_hex_faces": hex_result.fraction_hex_faces,
        "fraction_particles_in_hex_faces": hex_result.fraction_particles_in_hex_faces,
    }


def _loop_summary(loop_result: LoopAnalysisResult) -> dict[str, float | int]:
    return {
        "f6": loop_result.f6,
        "n_cycles": loop_result.n_cycles,
        "n_contractible_cycles": loop_result.n_contractible_cycles,
        "n_winding_cycles": loop_result.n_winding_cycles,
        "n_length6_cycles": loop_result.n_length6_cycles,
        "fraction_length6_cycles": loop_result.fraction_length6_cycles,
        "mean_cycle_length": loop_result.mean_cycle_length,
        "max_cycle_length": loop_result.max_cycle_length,
        "fraction_vertices_in_cycles": loop_result.fraction_vertices_in_cycles,
    }


def _chain_summary(chain_result: ChainTopologyResult) -> dict[str, float | int]:
    return {
        "n_nonparallel_22": chain_result.n_nonparallel_22,
        "n_antiparallel_22": chain_result.n_antiparallel_22,
        "fraction_nonparallel_22": chain_result.fraction_nonparallel_22,
        "fraction_antiparallel_22": chain_result.fraction_antiparallel_22,
        "mean_nonparallel_gap": chain_result.mean_nonparallel_gap,
        "var_nonparallel_gap": chain_result.var_nonparallel_gap,
        "fraction_gap2": chain_result.fraction_gap2,
        "fraction_gap4": chain_result.fraction_gap4,
    }


def _write_scalar_group(group, values: dict[str, float | int]) -> None:
    for key, value in values.items():
        group.create_dataset(key, data=value)


def write_candidate_h5(path, cfg, lattice, faces, u, theta, candidate, result, stage_results=None, angle_class=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        meta = f.create_group("meta")
        meta.create_dataset("config_yaml", data=np.bytes_(cfg.to_yaml()))
        meta.create_dataset("model_version", data=np.bytes_(cfg.model.model_version))
        meta.create_dataset("angle_mode", data=np.bytes_(cfg.three_body_angle.mode))
        if cfg.three_body_angle.mode != "uniform":
            meta.create_dataset("angle_22_22_k_angle", data=cfg.three_body_angle.angle_22_22.k_angle)
            meta.create_dataset("angle_22_22_theta0_deg", data=cfg.three_body_angle.angle_22_22.theta0_deg)
            meta.create_dataset("angle_11_22_k_angle", data=cfg.three_body_angle.angle_11_22.k_angle)
            meta.create_dataset("angle_11_22_theta0_deg", data=cfg.three_body_angle.angle_11_22.theta0_deg)
            meta.create_dataset("angle_fallback_k_angle", data=cfg.three_body_angle.fallback.k_angle)
            meta.create_dataset("angle_fallback_theta0_deg", data=cfg.three_body_angle.fallback.theta0_deg)
        lat = f.create_group("lattice")
        for name in ("R0", "sublattice", "bond_i", "bond_j", "delta0", "bond_shift", "bond_cell_shift", "bond_kind"):
            lat.create_dataset(name, data=getattr(lattice, name))
        for name in ("face_vertices", "face_boundary_bonds", "face_spoke_bonds", "face_centers", "face_colors"):
            lat.create_dataset(name, data=getattr(faces, name))
        cand = f.create_group("candidate")
        cand.create_dataset("initial_target_bond_type", data=candidate.bond_type_target)
        cand.create_dataset("candidate_type", data=np.bytes_(candidate.candidate_type))
        cand.create_dataset("candidate_variant", data=np.bytes_(candidate.candidate_variant))
        cand.create_dataset("matching_seed", data=-1 if candidate.matching_seed is None else candidate.matching_seed)
        if candidate.staggered_columnar_variant is not None:
            cand.create_dataset("staggered_columnar_variant", data=candidate.staggered_columnar_variant)
            cand.create_dataset("staggered_columnar_phase", data=candidate.staggered_columnar_phase)
        if candidate.kinked_columnar_variant is not None:
            cand.create_dataset("kinked_columnar_variant", data=candidate.kinked_columnar_variant)
            cand.create_dataset("kinked_columnar_phase", data=candidate.kinked_columnar_phase)
        if angle_class is not None:
            lat.create_dataset("angle_class", data=angle_class)
        traj = f.create_group("trajectory")
        traj.create_dataset("step", data=np.array([0], dtype=np.int64))
        traj.create_dataset("time", data=np.array([0.0]))
        traj.create_dataset("u", data=u[None, ...])
        traj.create_dataset("theta", data=theta[None, ...])
        diag = f.create_group("diagnostics")
        for key in ("energy_total", "energy_pair_elastic", "energy_angle", "energy_pinning"):
            diag.create_dataset(key, data=np.array([float(result.get(key, np.nan))]))
        matching_order = compute_matching_order(lattice, result["W11"])
        diag.create_dataset("rho_matching_direction", data=matching_order.rho_direction)
        diag.create_dataset("Psi_gamma_real", data=np.real(matching_order.psi_gamma))
        diag.create_dataset("Psi_gamma_imag", data=np.imag(matching_order.psi_gamma))
        diag.create_dataset("Psi_gamma_abs", data=abs(matching_order.psi_gamma))
        diag.create_dataset("M_staggered_variants", data=matching_order.m_staggered)
        diag.create_dataset("M_staggered_max", data=matching_order.m_staggered_max)
        diag.create_dataset("M_staggered_variant", data=matching_order.m_staggered_variant)
        diag.create_dataset("M_period4_templates", data=matching_order.m_period4_templates)
        diag.create_dataset("M_period4_max", data=matching_order.m_period4_max)
        diag.create_dataset("M_period4_variant", data=matching_order.m_period4_variant)
        diag.create_dataset("M_period4_phase", data=matching_order.m_period4_phase)
        diag.create_dataset("Phi_period4_real", data=np.real(matching_order.phi_period4))
        diag.create_dataset("Phi_period4_imag", data=np.imag(matching_order.phi_period4))
        diag.create_dataset("Phi_period4_abs_normalized", data=matching_order.phi_period4_abs_normalized)
        chain_result = analyze_22_chain_topology(
            lattice,
            result["W11"],
            result["W22"],
            result["W12"],
            cfg.loop_analysis.threshold_W22,
            cfg.loop_analysis.require_channel_dominance,
        )
        for key, value in _chain_summary(chain_result).items():
            diag.create_dataset(key, data=value)
        diag.create_dataset("nonparallel_gap_histogram", data=chain_result.nonparallel_gap_histogram)
        analysis = f.create_group("analysis")
        analysis.create_dataset("S_matching_M_points", data=matching_order.s_matching_m_points)
        analysis.create_dataset("S_matching_P4_points", data=matching_order.phi_period4_abs_normalized**2)
        hex_result = compute_hex_order(
            faces,
            result["W11"],
            result["W22"],
            lattice.R0.shape[0],
            cfg.hex_order.threshold_W22,
            cfg.hex_order.threshold_W11,
            cfg.hex_order.threshold_Phex,
        )
        hex_group = f.create_group("hex_order")
        hex_group.create_dataset("P22_face", data=hex_result.P22_face)
        hex_group.create_dataset("P11_spoke", data=hex_result.P11_spoke)
        hex_group.create_dataset("P_hex", data=hex_result.P_hex)
        hex_group.create_dataset("is_hex_face", data=hex_result.is_hex_face.astype(np.uint8))
        hex_group.create_dataset("rho_color", data=hex_result.rho_color)
        hex_group.create_dataset("Psi_hex_real", data=np.real(hex_result.psi_hex))
        hex_group.create_dataset("Psi_hex_imag", data=np.imag(hex_result.psi_hex))
        _write_scalar_group(hex_group.create_group("summary"), _hex_summary(hex_result))
        loop_result = analyze_22_loops(
            lattice,
            result["W11"],
            result["W22"],
            result["W12"],
            cfg.loop_analysis.threshold_W22,
            cfg.loop_analysis.require_channel_dominance,
        )
        loop_group = f.create_group("loop_analysis")
        loop_group.create_dataset("degree", data=loop_result.degree)
        loop_group.create_dataset("degree_histogram", data=loop_result.degree_histogram)
        loop_group.create_dataset("cycle_lengths", data=loop_result.cycle_lengths)
        loop_group.create_dataset("cycle_winding", data=loop_result.cycle_winding)
        loop_group.create_dataset("cycle_contractible", data=loop_result.cycle_contractible.astype(np.uint8))
        _write_scalar_group(loop_group.create_group("summary"), _loop_summary(loop_result))
        if stage_results is not None:
            rel = f.create_group("relaxation")
            rel.create_dataset("stage_name", data=[np.bytes_(s.name) for s in stage_results])
            rel.create_dataset("accepted_steps", data=np.array([s.accepted_steps for s in stage_results], dtype=np.int64))
            rel.create_dataset("rejected_steps", data=np.array([s.rejected_steps for s in stage_results], dtype=np.int64))
            rel.create_dataset("converged", data=np.array([s.converged for s in stage_results], dtype=np.uint8))
            rel.create_dataset("reason", data=[np.bytes_(s.reason) for s in stage_results])
            rel.create_dataset("energy_final", data=np.array([s.energy_final for s in stage_results], dtype=np.float64))
            rel.create_dataset("max_force", data=np.array([s.max_force for s in stage_results], dtype=np.float64))
            rel.create_dataset("max_torque", data=np.array([s.max_torque for s in stage_results], dtype=np.float64))


def build_candidate(config_path: str):
    cfg = load_config(config_path)
    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    faces = enumerate_faces(lattice)
    ic = cfg.initial_condition
    cand = apply_candidate_initial_condition(
        lattice,
        ic.orientation_mode,
        plaquette_color=ic.plaquette_color,
        long_bond_direction=ic.long_bond_direction,
        staggered_columnar_variant=ic.staggered_columnar_variant,
        staggered_columnar_phase=ic.staggered_columnar_phase,
        kinked_columnar_variant=ic.kinked_columnar_variant,
        kinked_columnar_phase=ic.kinked_columnar_phase,
        matching_seed=ic.matching_seed,
        matching_start_direction=ic.matching_start_direction,
        matching_attempts=ic.matching_attempts,
        matching_target_flips=ic.matching_target_flips,
        orientation_noise=ic.orientation_noise,
        seed=cfg.dynamics.seed,
    )
    u = np.zeros_like(lattice.R0)
    angle_class = _angle_class_for_candidate(cfg, lattice, cand)
    result = _compute_result(cfg, lattice, u, cand.theta, angle_class)
    write_candidate_h5(cfg.output.path, cfg, lattice, faces, u, cand.theta, cand, result, angle_class=angle_class)
    return cfg.output.path


def relax_candidate(config_path: str):
    cfg = load_config(config_path)
    lattice, u, theta, stages, result = relax_state(cfg)
    faces = enumerate_faces(lattice)
    ic = cfg.initial_condition
    candidate = apply_candidate_initial_condition(
        lattice,
        ic.orientation_mode,
        plaquette_color=ic.plaquette_color,
        long_bond_direction=ic.long_bond_direction,
        staggered_columnar_variant=ic.staggered_columnar_variant,
        staggered_columnar_phase=ic.staggered_columnar_phase,
        kinked_columnar_variant=ic.kinked_columnar_variant,
        kinked_columnar_phase=ic.kinked_columnar_phase,
        matching_seed=ic.matching_seed,
        matching_start_direction=ic.matching_start_direction,
        matching_attempts=ic.matching_attempts,
        matching_target_flips=ic.matching_target_flips,
        orientation_noise=ic.orientation_noise,
        seed=cfg.dynamics.seed,
    )
    angle_class = _angle_class_for_candidate(cfg, lattice, candidate)
    if angle_class is not None:
        result = _compute_result(cfg, lattice, u, theta, angle_class)
    write_candidate_h5(cfg.output.path, cfg, lattice, faces, u, theta, candidate, result, stage_results=stages, angle_class=angle_class)
    return cfg.output.path


def analyze_hex_h5(path: str, output_json: str | None = None):
    with h5py.File(path, "r") as f:
        cfg = config_from_dict(_decode_config(f["meta/config_yaml"][()]))
        lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
        faces = enumerate_faces(lattice)
        u = f["trajectory/u"][-1]
        theta = f["trajectory/theta"][-1]
        angle_class = f["lattice/angle_class"][...] if "lattice/angle_class" in f else None
    result = _compute_result(cfg, lattice, u, theta, angle_class)
    hcfg = cfg.hex_order
    lcfg = cfg.loop_analysis
    hex_result = compute_hex_order(
        faces,
        result["W11"],
        result["W22"],
        lattice.R0.shape[0],
        hcfg.threshold_W22,
        hcfg.threshold_W11,
        hcfg.threshold_Phex,
    )
    loop_result = analyze_22_loops(
        lattice,
        result["W11"],
        result["W22"],
        result["W12"],
        lcfg.threshold_W22,
        lcfg.require_channel_dominance,
    )
    matching_order = compute_matching_order(lattice, result["W11"])
    chain_result = analyze_22_chain_topology(
        lattice,
        result["W11"],
        result["W22"],
        result["W12"],
        lcfg.threshold_W22,
        lcfg.require_channel_dominance,
    )
    out = {
        **_hex_summary(hex_result),
        **_loop_summary(loop_result),
        **_chain_summary(chain_result),
        "rho_matching_direction_0": float(matching_order.rho_direction[0]),
        "rho_matching_direction_1": float(matching_order.rho_direction[1]),
        "rho_matching_direction_2": float(matching_order.rho_direction[2]),
        "Psi_gamma_abs": float(abs(matching_order.psi_gamma)),
        "Psi_gamma_phase": float(np.angle(matching_order.psi_gamma)),
        "M_staggered_0": float(matching_order.m_staggered[0]),
        "M_staggered_1": float(matching_order.m_staggered[1]),
        "M_staggered_2": float(matching_order.m_staggered[2]),
        "M_staggered_max": float(matching_order.m_staggered_max),
        "M_staggered_variant": int(matching_order.m_staggered_variant),
        "M_period4_max": float(matching_order.m_period4_max),
        "M_period4_variant": int(matching_order.m_period4_variant),
        "M_period4_phase": int(matching_order.m_period4_phase),
        "Phi_period4_abs_normalized_0": float(matching_order.phi_period4_abs_normalized[0]),
        "Phi_period4_abs_normalized_1": float(matching_order.phi_period4_abs_normalized[1]),
        "Phi_period4_abs_normalized_2": float(matching_order.phi_period4_abs_normalized[2]),
        "energy_total": float(result["energy_total"]),
        "energy_elastic_angle_pinning": float(result["energy_pair_elastic"] + result["energy_angle"] + result["energy_pinning"]),
    }
    if output_json:
        Path(output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compare_candidates(scan_config_path: str):
    spec = yaml.safe_load(Path(scan_config_path).read_text(encoding="utf-8"))
    base = spec["base_config"]
    output_csv = Path(spec.get("output_csv", "results/candidate_comparison.csv"))
    n_random = int(spec.get("n_random_loop", 3))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    variants = [("plaquette_crystal", i, None) for i in range(3)]
    variants += [("columnar_matching", i, None) for i in range(3)]
    variants += [("staggered_columnar_p2_matching", (variant, phase), None) for variant in range(3) for phase in range(2)]
    variants += [("kinked_columnar_p4_matching", (variant, phase), None) for variant in range(3) for phase in range(4)]
    variants += [("random_loop_matching", 0, 1000 + i) for i in range(n_random)]
    for run_id, (mode, variant, seed) in enumerate(variants):
        data = yaml.safe_load(yaml.safe_dump(base))
        data.setdefault("initial_condition", {})["orientation_mode"] = mode
        if mode == "plaquette_crystal":
            data["initial_condition"]["plaquette_color"] = variant
        elif mode == "columnar_matching":
            data["initial_condition"]["long_bond_direction"] = variant
        elif mode == "staggered_columnar_p2_matching":
            data["initial_condition"]["staggered_columnar_variant"] = variant[0]
            data["initial_condition"]["staggered_columnar_phase"] = variant[1]
        elif mode == "kinked_columnar_p4_matching":
            data["initial_condition"]["kinked_columnar_variant"] = variant[0]
            data["initial_condition"]["kinked_columnar_phase"] = variant[1]
        else:
            data["initial_condition"]["matching_seed"] = seed
        data.setdefault("output", {})["path"] = f"results/candidates/candidate_{run_id:03d}.h5"
        cfg = config_from_dict(data)
        lattice, u, theta, stages, result = relax_state(cfg)
        faces = enumerate_faces(lattice)
        candidate = apply_candidate_initial_condition(
            lattice,
            cfg.initial_condition.orientation_mode,
            plaquette_color=cfg.initial_condition.plaquette_color,
            long_bond_direction=cfg.initial_condition.long_bond_direction,
            staggered_columnar_variant=cfg.initial_condition.staggered_columnar_variant,
            staggered_columnar_phase=cfg.initial_condition.staggered_columnar_phase,
            kinked_columnar_variant=cfg.initial_condition.kinked_columnar_variant,
            kinked_columnar_phase=cfg.initial_condition.kinked_columnar_phase,
            matching_seed=cfg.initial_condition.matching_seed,
            matching_start_direction=cfg.initial_condition.matching_start_direction,
            matching_attempts=cfg.initial_condition.matching_attempts,
            matching_target_flips=cfg.initial_condition.matching_target_flips,
            orientation_noise=cfg.initial_condition.orientation_noise,
            seed=cfg.dynamics.seed,
        )
        angle_class = _angle_class_for_candidate(cfg, lattice, candidate)
        if angle_class is not None:
            result = _compute_result(cfg, lattice, u, theta, angle_class)
        write_candidate_h5(data["output"]["path"], cfg, lattice, faces, u, theta, candidate, result, stage_results=stages, angle_class=angle_class)
        h = compute_hex_order(
            faces,
            result["W11"],
            result["W22"],
            lattice.R0.shape[0],
            cfg.hex_order.threshold_W22,
            cfg.hex_order.threshold_W11,
            cfg.hex_order.threshold_Phex,
        )
        loops = analyze_22_loops(
            lattice,
            result["W11"],
            result["W22"],
            result["W12"],
            cfg.loop_analysis.threshold_W22,
            cfg.loop_analysis.require_channel_dominance,
        )
        mo = compute_matching_order(lattice, result["W11"])
        chain = analyze_22_chain_topology(
            lattice,
            result["W11"],
            result["W22"],
            result["W12"],
            cfg.loop_analysis.threshold_W22,
            cfg.loop_analysis.require_channel_dominance,
        )
        rows.append(
            {
                "run_id": run_id,
                "candidate_type": mode,
                "candidate_variant": candidate.candidate_variant,
                "matching_seed": "" if seed is None else seed,
                "energy_full_total": result["energy_total"] / lattice.R0.shape[0],
                "energy_full_elastic": result["energy_pair_elastic"] / lattice.R0.shape[0],
                "energy_full_angle": result["energy_angle"] / lattice.R0.shape[0],
                "energy_full_pinning": result["energy_pinning"] / lattice.R0.shape[0],
                "Psi_hex_abs": abs(h.psi_hex),
                "Psi_hex_phase": float(np.angle(h.psi_hex)),
                "rho_hex_color_0": h.rho_color[0],
                "rho_hex_color_1": h.rho_color[1],
                "rho_hex_color_2": h.rho_color[2],
                "rho_matching_direction_0": mo.rho_direction[0],
                "rho_matching_direction_1": mo.rho_direction[1],
                "rho_matching_direction_2": mo.rho_direction[2],
                "Psi_gamma_abs": abs(mo.psi_gamma),
                "M_staggered_0": mo.m_staggered[0],
                "M_staggered_1": mo.m_staggered[1],
                "M_staggered_2": mo.m_staggered[2],
                "M_staggered_max": mo.m_staggered_max,
                "M_staggered_variant": mo.m_staggered_variant,
                "M_period4_max": mo.m_period4_max,
                "M_period4_variant": mo.m_period4_variant,
                "M_period4_phase": mo.m_period4_phase,
                "Phi_period4_abs_normalized_0": mo.phi_period4_abs_normalized[0],
                "Phi_period4_abs_normalized_1": mo.phi_period4_abs_normalized[1],
                "Phi_period4_abs_normalized_2": mo.phi_period4_abs_normalized[2],
                "S_matching_M0": mo.s_matching_m_points[0],
                "S_matching_M1": mo.s_matching_m_points[1],
                "S_matching_M2": mo.s_matching_m_points[2],
                "fraction_nonparallel_22": chain.fraction_nonparallel_22,
                "fraction_antiparallel_22": chain.fraction_antiparallel_22,
                "fraction_gap2": chain.fraction_gap2,
                "fraction_gap4": chain.fraction_gap4,
                "mean_Phex": h.mean_Phex,
                "max_Phex": h.max_Phex,
                "n_hex_faces": h.n_hex_faces,
                "f6": loops.f6,
                "n_cycles": loops.n_cycles,
                "mean_cycle_length": loops.mean_cycle_length,
                "n_winding_cycles": loops.n_winding_cycles,
                "converged_positions_only": stages[0].converged if stages else False,
                "converged_full": stages[-1].converged if stages else False,
            }
        )
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return str(output_csv)
