from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import traceback
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from .candidate_workflow import (
    _chain_summary,
    _compute_result,
    _hex_summary,
    _loop_summary,
    analyze_hex_h5,
    relax_candidate,
)
from .config import SimulationConfig, config_from_dict, load_config
from .faces import enumerate_faces
from .hex_order import compute_hex_order
from .lattice import build_honeycomb
from .loops import analyze_22_loops
from .matching_order import compute_matching_order
from .simulation import diagnostic_values, run_simulation
from .chain_topology import analyze_22_chain_topology


MANIFEST_FIELDS = [
    "run_id",
    "stage",
    "param_id",
    "candidate_type",
    "variant",
    "phase",
    "seed",
    "initial_condition",
    "yaml_path",
    "output_h5",
    "summary_path",
    "done_path",
    "failed_path",
    "config_hash",
    "status",
]


@dataclass(frozen=True)
class CandidateSpec:
    mode: str
    variant: str
    seed: int | None = None


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _set_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    cur = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def _get_path(data: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    out = yaml.safe_load(yaml.safe_dump(base)) or {}
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def _config_hash(data: dict[str, Any]) -> str:
    blob = yaml.safe_dump(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _load_base_config(spec: dict[str, Any], spec_dir: Path) -> dict[str, Any]:
    base = spec.get("base_config", {})
    if isinstance(base, str):
        p = Path(base)
        if not p.is_absolute():
            p = spec_dir / p
        data = _read_yaml(p)
    elif isinstance(base, dict):
        data = yaml.safe_load(yaml.safe_dump(base)) or {}
    else:
        raise ValueError("base_config must be a path or mapping")
    return _deep_update(data, spec.get("base_overrides", {}))


def _parameter_grid(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    params = spec.get("parameters")
    if params is None:
        sweep = spec.get("sweep", {})
        params = [{"name": k.replace(".", "_"), "path": k, "values": v} for k, v in sweep.items()]
    if not params:
        return [("p0000", {}, {})]
    names = [p["name"] for p in params]
    values = [p["values"] for p in params]
    rows = []
    for idx, combo in enumerate(product(*values)):
        columns = {name: value for name, value in zip(names, combo)}
        setters: dict[str, Any] = {}
        for p, value in zip(params, combo):
            if "path" not in p:
                continue
            if "scale_by_path" in p:
                setters[p["path"]] = ("scale", p["scale_by_path"], value)
            else:
                setters[p["path"]] = value
        rows.append((f"p{idx:04d}", columns, setters))
    return rows


def _apply_setters(data: dict[str, Any], setters: dict[str, Any]) -> None:
    for path, value in setters.items():
        if isinstance(value, tuple) and value[0] == "scale":
            ref = _get_path(data, value[1])
            if ref is None:
                raise ValueError(f"scale_by_path {value[1]} not found for {path}")
            _set_path(data, path, float(ref) * float(value[2]))
        else:
            _set_path(data, path, value)


def _candidate_specs(spec: dict[str, Any]) -> list[CandidateSpec]:
    items = spec.get("candidates")
    if items is None:
        n_random = int(spec.get("n_random_loop", 3))
        out: list[CandidateSpec] = []
        out += [CandidateSpec("plaquette_crystal", str(i)) for i in range(3)]
        out += [CandidateSpec("columnar_matching", str(i)) for i in range(3)]
        out += [CandidateSpec("staggered_columnar_p2_matching", f"{v}:{p}") for v in range(3) for p in range(2)]
        out += [CandidateSpec("kinked_columnar_p4_matching", f"{v}:{p}") for v in range(3) for p in range(4)]
        out += [CandidateSpec("random_loop_matching", str(i), 1000 + i) for i in range(n_random)]
        return out
    out = []
    for item in items:
        mode = item["type"]
        if mode == "plaquette_crystal":
            variants = item.get("colors", item.get("variants", [0, 1, 2]))
            out.extend(CandidateSpec(mode, str(v), item.get("seed")) for v in variants)
        elif mode == "columnar_matching":
            variants = item.get("directions", item.get("variants", [0, 1, 2]))
            out.extend(CandidateSpec(mode, str(v), item.get("seed")) for v in variants)
        elif mode == "staggered_columnar_p2_matching":
            variants = item.get("variants", [0, 1, 2])
            phases = item.get("phases", [0, 1])
            out.extend(CandidateSpec(mode, f"{v}:{p}", item.get("seed")) for v in variants for p in phases)
        elif mode == "kinked_columnar_p4_matching":
            variants = item.get("variants", [0, 1, 2])
            phases = item.get("phases", [0, 1, 2, 3])
            out.extend(CandidateSpec(mode, f"{v}:{p}", item.get("seed")) for v in variants for p in phases)
        elif mode == "random_loop_matching":
            seeds = item.get("seeds", [1000 + i for i in range(int(item.get("n", 3)))])
            out.extend(CandidateSpec(mode, str(i), int(seed)) for i, seed in enumerate(seeds))
        else:
            raise ValueError(f"unsupported candidate type {mode}")
    return out


def _apply_candidate(data: dict[str, Any], cand: CandidateSpec, default_seed: int) -> None:
    ic = data.setdefault("initial_condition", {})
    ic["orientation_mode"] = cand.mode
    if cand.mode == "plaquette_crystal":
        ic["plaquette_color"] = int(cand.variant)
    elif cand.mode == "columnar_matching":
        ic["long_bond_direction"] = int(cand.variant)
    elif cand.mode == "staggered_columnar_p2_matching":
        variant, phase = cand.variant.split(":")
        ic["staggered_columnar_variant"] = int(variant)
        ic["staggered_columnar_phase"] = int(phase)
    elif cand.mode == "kinked_columnar_p4_matching":
        variant, phase = cand.variant.split(":")
        ic["kinked_columnar_variant"] = int(variant)
        ic["kinked_columnar_phase"] = int(phase)
    elif cand.mode == "random_loop_matching":
        ic["matching_seed"] = int(cand.seed if cand.seed is not None else default_seed)
    data.setdefault("dynamics", {})["seed"] = int(cand.seed if cand.seed is not None else default_seed)


def make_scan(spec_path: str | Path) -> str:
    spec_path = Path(spec_path)
    spec = _read_yaml(spec_path)
    spec_dir = spec_path.parent
    name = spec.get("name", spec_path.stem)
    stage = spec.get("stage", spec.get("mode", "candidate"))
    root = Path(spec.get("root", f"runs/{name}"))
    if not root.is_absolute():
        root = spec_dir / root
    base = _load_base_config(spec, spec_dir)
    rows: list[dict[str, Any]] = []
    run_id = 0
    for param_id, columns, setters in _parameter_grid(spec):
        param_data = yaml.safe_load(yaml.safe_dump(base)) or {}
        _apply_setters(param_data, setters)
        if stage == "candidate":
            for cand in _candidate_specs(spec):
                row_data = yaml.safe_load(yaml.safe_dump(param_data)) or {}
                default_seed = int(_get_path(row_data, "dynamics.seed", 12345))
                _apply_candidate(row_data, cand, default_seed)
                rid = f"{name}_{run_id:06d}"
                h5_path = root / "h5" / f"{rid}.h5"
                yaml_path = root / "configs" / f"{rid}.yaml"
                summary_path = root / "summaries" / f"{rid}.json"
                _set_path(row_data, "output.path", str(h5_path))
                _write_yaml(yaml_path, row_data)
                rows.append(
                    _manifest_row(
                        rid,
                        stage,
                        param_id,
                        cand.mode,
                        cand.variant,
                        int(cand.seed if cand.seed is not None else default_seed),
                        cand.mode,
                        yaml_path,
                        h5_path,
                        summary_path,
                        root,
                        _config_hash(row_data),
                        columns,
                    )
                )
                run_id += 1
        elif stage == "dynamics":
            seeds = [int(s) for s in spec.get("seeds", [_get_path(param_data, "dynamics.seed", 12345)])]
            initial_conditions = spec.get("initial_conditions", ["random_uniform"])
            for init in initial_conditions:
                for seed in seeds:
                    row_data = yaml.safe_load(yaml.safe_dump(param_data)) or {}
                    row_data.setdefault("initial_condition", {})["orientation_mode"] = init
                    row_data.setdefault("dynamics", {})["seed"] = seed
                    rid = f"{name}_{run_id:06d}"
                    h5_path = root / "h5" / f"{rid}.h5"
                    yaml_path = root / "configs" / f"{rid}.yaml"
                    summary_path = root / "summaries" / f"{rid}.json"
                    _set_path(row_data, "output.path", str(h5_path))
                    _write_yaml(yaml_path, row_data)
                    rows.append(
                        _manifest_row(
                            rid,
                            stage,
                            param_id,
                            "",
                            "",
                            seed,
                            init,
                            yaml_path,
                            h5_path,
                            summary_path,
                            root,
                            _config_hash(row_data),
                            columns,
                        )
                    )
                    run_id += 1
        elif stage == "analysis":
            h5_paths = spec.get("h5_paths", [])
            for h5 in h5_paths:
                rid = f"{name}_{run_id:06d}"
                summary_path = root / "summaries" / f"{rid}.json"
                rows.append(
                    _manifest_row(
                        rid,
                        stage,
                        param_id,
                        "",
                        "",
                        int(_get_path(param_data, "dynamics.seed", 12345)),
                        "",
                        "",
                        h5,
                        summary_path,
                        root,
                        "",
                        columns,
                    )
                )
                run_id += 1
        else:
            raise ValueError("stage must be candidate, dynamics, or analysis")
    manifest = root / "manifests" / f"{name}.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(MANIFEST_FIELDS)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(manifest)


def _manifest_row(
    run_id: str,
    stage: str,
    param_id: str,
    candidate_type: str,
    variant: str,
    phase_or_seed: int,
    initial_condition: str,
    yaml_path: str | Path,
    output_h5: str | Path,
    summary_path: str | Path,
    root: Path,
    config_hash: str,
    columns: dict[str, Any],
) -> dict[str, Any]:
    phase = ""
    variant_out = variant
    if ":" in str(variant):
        variant_out, phase = str(variant).split(":")
    row = {
        "run_id": run_id,
        "stage": stage,
        "param_id": param_id,
        "candidate_type": candidate_type,
        "variant": variant_out,
        "phase": phase,
        "seed": phase_or_seed,
        "initial_condition": initial_condition,
        "yaml_path": str(yaml_path),
        "output_h5": str(output_h5),
        "summary_path": str(summary_path),
        "done_path": str(root / "done" / f"{run_id}.done"),
        "failed_path": str(root / "failed" / f"{run_id}.failed"),
        "config_hash": config_hash,
        "status": "pending",
    }
    row.update(columns)
    return row


def _read_manifest_row(manifest_path: str | Path, row_index: int) -> dict[str, str]:
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if row_index < 0 or row_index >= len(rows):
        raise IndexError(f"manifest row {row_index} out of range 0..{len(rows)-1}")
    return rows[row_index]


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def run_manifest_row(
    manifest_path: str | Path,
    row_index: int,
    *,
    retry_failed: bool = False,
    local_output: str | None = None,
    force: bool = False,
    analysis_stride: int = 1,
    analysis_tail_fraction: float = 0.2,
) -> str:
    row = _read_manifest_row(manifest_path, row_index)
    done = Path(row["done_path"])
    failed = Path(row["failed_path"])
    if done.exists():
        return f"skip done {row['run_id']}"
    if failed.exists() and not retry_failed:
        return f"skip failed {row['run_id']}"
    final_h5 = Path(row["output_h5"])
    if final_h5.exists() and not force and row["stage"] != "analysis":
        cfg = load_config(row["yaml_path"])
        if not cfg.output.resume:
            raise FileExistsError(f"{final_h5} exists; refusing to overwrite")
    failed.parent.mkdir(parents=True, exist_ok=True)
    done.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_for_run = local_output or row["output_h5"]
        if row["stage"] == "candidate":
            cfg_data = _read_yaml(row["yaml_path"])
            _set_path(cfg_data, "output.path", output_for_run)
            tmp_cfg = _temporary_config(row, cfg_data)
            produced = relax_candidate(str(tmp_cfg))
            if local_output:
                final_h5.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(produced, final_h5)
            summary = candidate_summary(final_h5)
        elif row["stage"] == "dynamics":
            cfg_data = _read_yaml(row["yaml_path"])
            _set_path(cfg_data, "output.path", output_for_run)
            tmp_cfg = _temporary_config(row, cfg_data)
            produced = run_simulation(config_from_dict(cfg_data))
            if local_output:
                final_h5.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(produced, final_h5)
            summary = analyze_trajectory_phase(
                str(final_h5),
                output_json=row.get("summary_path") or None,
                frame_stride=analysis_stride,
                tail_fraction=analysis_tail_fraction,
                write_h5=True,
            )
        elif row["stage"] == "analysis":
            summary = analyze_trajectory_phase(
                row["output_h5"],
                output_json=row.get("summary_path") or None,
                frame_stride=analysis_stride,
                tail_fraction=analysis_tail_fraction,
                write_h5=True,
            )
        else:
            raise ValueError(f"unsupported manifest stage {row['stage']}")
        summary.update({k: v for k, v in row.items() if k not in summary})
        _write_json(row["summary_path"], summary)
        done.write_text(json.dumps({"run_id": row["run_id"], "summary_path": row["summary_path"]}), encoding="utf-8")
        if failed.exists():
            failed.unlink()
        return str(row["summary_path"])
    except Exception as exc:  # noqa: BLE001 - failure marker must capture any task failure
        failed.write_text(
            json.dumps(
                {
                    "run_id": row.get("run_id"),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        raise


def run_manifest_all(
    manifest_path: str | Path,
    *,
    max_rows: int | None = None,
    retry_failed: bool = False,
    analysis_stride: int = 1,
) -> list[str]:
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows) if max_rows is None else min(len(rows), max_rows)
    outputs = []
    for idx in range(n):
        outputs.append(
            run_manifest_row(
                manifest_path,
                idx,
                retry_failed=retry_failed,
                analysis_stride=analysis_stride,
            )
        )
    return outputs


def _temporary_config(row: dict[str, str], data: dict[str, Any]) -> Path:
    original = Path(row["yaml_path"])
    if str(_get_path(data, "output.path")) == row["output_h5"]:
        return original
    tmp = original.with_suffix(".local.yaml")
    _write_yaml(tmp, data)
    return tmp


def _scalar(group: h5py.Group, name: str, default: float = math.nan) -> float:
    if name not in group:
        return default
    data = group[name][()]
    arr = np.asarray(data)
    return float(arr[-1] if arr.ndim and arr.size else arr)


def candidate_summary(h5_path: str | Path) -> dict[str, Any]:
    final = analyze_hex_h5(str(h5_path))
    with h5py.File(h5_path, "r") as f:
        n_particles = int(f["lattice/R0"].shape[0])
        cand = f["candidate"]
        diag = f["diagnostics"]
        candidate_type = cand["candidate_type"][()].decode("utf-8")
        candidate_variant = cand["candidate_variant"][()].decode("utf-8")
        out = {
            "h5_path": str(h5_path),
            "n_particles": n_particles,
            "candidate_type": candidate_type,
            "candidate_variant": candidate_variant,
            "energy_per_particle": _scalar(diag, "energy_total") / n_particles,
            "energy_pair_elastic_per_particle": _scalar(diag, "energy_pair_elastic") / n_particles,
            "energy_angle_per_particle": _scalar(diag, "energy_angle") / n_particles,
            "energy_pinning_per_particle": _scalar(diag, "energy_pinning") / n_particles,
        }
        if "relaxation" in f:
            rel = f["relaxation"]
            conv = rel["converged"][...].astype(bool)
            out["relaxation_all_converged"] = bool(np.all(conv))
            out["relaxation_final_max_force"] = _scalar(rel, "max_force")
            out["relaxation_final_max_torque"] = _scalar(rel, "max_torque")
    out.update(final)
    out["phase_label"] = classify_phase(out)["phase_label"]
    return out


def _decode_config(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return yaml.safe_load(raw)


def _trajectory_frame_indices(n_frames: int, frame_stride: int, max_frames: int | None) -> np.ndarray:
    stride = max(1, int(frame_stride))
    idx = np.arange(0, n_frames, stride, dtype=np.int64)
    if idx.size == 0 or idx[-1] != n_frames - 1:
        idx = np.append(idx, n_frames - 1)
    if max_frames is not None and idx.size > max_frames:
        pick = np.linspace(0, idx.size - 1, max_frames, dtype=np.int64)
        idx = np.unique(idx[pick])
        if idx[-1] != n_frames - 1:
            idx = np.append(idx, n_frames - 1)
    return idx


def analyze_trajectory_phase(
    h5_path: str | Path,
    *,
    output_csv: str | None = None,
    output_json: str | None = None,
    frame_stride: int = 1,
    max_frames: int | None = None,
    tail_fraction: float = 0.2,
    write_h5: bool = False,
) -> dict[str, Any]:
    h5_path = Path(h5_path)
    rows: list[dict[str, Any]] = []
    with h5py.File(h5_path, "r") as f:
        cfg = config_from_dict(_decode_config(f["meta/config_yaml"][()]))
        lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
        faces = enumerate_faces(lattice) if lattice.boundary == "periodic" else None
        steps = f["trajectory/step"]
        times = f["trajectory/time"]
        u_ds = f["trajectory/u"]
        theta_ds = f["trajectory/theta"]
        frame_indices = _trajectory_frame_indices(len(steps), frame_stride, max_frames)
        for frame_index in frame_indices:
            u = u_ds[frame_index]
            theta = theta_ds[frame_index]
            result = _compute_result(cfg, lattice, u, theta)
            if faces is not None:
                hex_result = compute_hex_order(
                    faces,
                    result["W11"],
                    result["W22"],
                    lattice.R0.shape[0],
                    cfg.hex_order.threshold_W22,
                    cfg.hex_order.threshold_W11,
                    cfg.hex_order.threshold_Phex,
                )
                psi_hex_abs = float(abs(hex_result.psi_hex))
                mean_phex = float(hex_result.mean_Phex)
            else:
                psi_hex_abs = math.nan
                mean_phex = math.nan
            loop_result = analyze_22_loops(
                lattice,
                result["W11"],
                result["W22"],
                result["W12"],
                cfg.loop_analysis.threshold_W22,
                cfg.loop_analysis.require_channel_dominance,
            )
            chain_result = analyze_22_chain_topology(
                lattice,
                result["W11"],
                result["W22"],
                result["W12"],
                cfg.loop_analysis.threshold_W22,
                cfg.loop_analysis.require_channel_dominance,
            )
            matching = compute_matching_order(lattice, result["W11"]) if lattice.boundary == "periodic" else None
            diag = diagnostic_values(lattice, u, theta, result)
            psi_gamma_abs = float(abs(matching.psi_gamma)) if matching is not None else math.nan
            rho_max = float(np.max(matching.rho_direction)) if matching is not None else math.nan
            m_staggered_max = float(matching.m_staggered_max) if matching is not None else math.nan
            m_period4_max = float(matching.m_period4_max) if matching is not None else math.nan
            rows.append(
                {
                    "frame_index": int(frame_index),
                    "step": int(steps[frame_index]),
                    "time": float(times[frame_index]),
                    "energy_total": float(result["energy_total"]),
                    "energy_per_particle": float(result["energy_total"] / lattice.R0.shape[0]),
                    "Psi_hex_abs": psi_hex_abs,
                    "mean_Phex": mean_phex,
                    "f6": float(loop_result.f6),
                    "n_winding_cycles": int(loop_result.n_winding_cycles),
                    "mean_cycle_length": float(loop_result.mean_cycle_length),
                    "Psi_gamma_abs": psi_gamma_abs,
                    "rho_matching_direction_max": rho_max,
                    "M_staggered_max": m_staggered_max,
                    "M_period4_max": m_period4_max,
                    "fraction_nonparallel_22": float(chain_result.fraction_nonparallel_22),
                    "fraction_gap2": float(chain_result.fraction_gap2),
                    "fraction_gap4": float(chain_result.fraction_gap4),
                    "valence_1_defect_fraction": float(diag.get("valence_1_defect_fraction", np.nan)),
                    "valence_2_defect_fraction": float(diag.get("valence_2_defect_fraction", np.nan)),
                    "valence_defect_both_fraction": float(diag.get("valence_defect_both_fraction", np.nan)),
                    "valence_defect_fraction": float(diag.get("valence_defect_fraction", np.nan)),
                    "valence_1_hard_degree_mean": float(diag.get("valence_1_hard_degree_mean", np.nan)),
                    "valence_2_hard_degree_mean": float(diag.get("valence_2_hard_degree_mean", np.nan)),
                    "valence_1_hard_defect_fraction": float(diag.get("valence_1_hard_defect_fraction", np.nan)),
                    "valence_2_hard_defect_fraction": float(diag.get("valence_2_hard_defect_fraction", np.nan)),
                    "valence_hard_defect_both_fraction": float(diag.get("valence_hard_defect_both_fraction", np.nan)),
                    "valence_hard_defect_fraction": float(diag.get("valence_hard_defect_fraction", np.nan)),
                    "W12_mean": float(diag.get("W12_mean", np.nan)),
                    "Wmix_mean": float(diag.get("Wmix_mean", np.nan)),
                }
            )
    if output_csv:
        _write_rows(output_csv, rows)
    summary = _summarize_phase_time(rows, tail_fraction)
    summary.update(candidate_order_scores(summary))
    summary.update(classify_phase4(summary))
    summary["h5_path"] = str(h5_path)
    summary["phase_label"] = classify_phase(summary)["phase_label"]
    if output_json:
        _write_json(output_json, summary)
    if write_h5:
        _write_phase_time_h5(h5_path, rows, summary)
    return summary


def _write_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_phase_time(rows: list[dict[str, Any]], tail_fraction: float) -> dict[str, Any]:
    if not rows:
        return {"n_phase_frames": 0}
    n_tail = max(1, int(math.ceil(len(rows) * max(0.0, min(1.0, tail_fraction)))))
    tail = rows[-n_tail:]
    summary: dict[str, Any] = {"n_phase_frames": len(rows), "n_tail_frames": n_tail}
    for key, value in tail[0].items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            arr = np.array([float(r[key]) for r in tail], dtype=np.float64)
            summary[f"{key}_final"] = float(rows[-1][key])
            if np.all(np.isnan(arr)):
                summary[f"{key}_tail_mean"] = math.nan
                summary[f"{key}_tail_std"] = math.nan
            else:
                summary[f"{key}_tail_mean"] = float(np.nanmean(arr))
                summary[f"{key}_tail_std"] = float(np.nanstd(arr))
    return summary


def _metric_value(metrics: dict[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        if name in metrics and metrics[name] not in ("", None):
            try:
                value = float(metrics[name])
            except (TypeError, ValueError):
                continue
            if math.isnan(value):
                continue
            return value
    return default


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def candidate_order_scores(metrics: dict[str, Any]) -> dict[str, Any]:
    f6 = _metric_value(metrics, "f6_tail_mean", "f6")
    psi_hex = _metric_value(metrics, "Psi_hex_abs_tail_mean", "Psi_hex_abs")
    mean_phex = _metric_value(metrics, "mean_Phex_tail_mean", "mean_Phex")
    psi_gamma = _metric_value(metrics, "Psi_gamma_abs_tail_mean", "Psi_gamma_abs")
    rho = _metric_value(metrics, "rho_matching_direction_max_tail_mean", "rho_matching_direction_max")
    m_p2 = _metric_value(metrics, "M_staggered_max_tail_mean", "M_staggered_max")
    m_p4 = _metric_value(metrics, "M_period4_max_tail_mean", "M_period4_max")
    gap2 = _metric_value(metrics, "fraction_gap2_tail_mean", "fraction_gap2")
    gap4 = _metric_value(metrics, "fraction_gap4_tail_mean", "fraction_gap4")
    nonparallel = _metric_value(metrics, "fraction_nonparallel_22_tail_mean", "fraction_nonparallel_22")
    winding = _metric_value(metrics, "n_winding_cycles_tail_mean", "n_winding_cycles")
    p2_nonparallel = _clip01(1.0 - abs(nonparallel - 0.5) / 0.5)
    p4_nonparallel = _clip01(1.0 - abs(nonparallel - 0.25) / 0.25)

    # Psi_hex is normalized by sum(P_hex), so it is amplitude-blind: when P_hex is
    # almost zero, a tiny color imbalance can still produce |Psi_hex| ~= 1. Gate
    # the color-order contribution by the soft plaquette amplitude.
    phex_amplitude_gate = _clip01(mean_phex / 0.05)
    plaquette_color_order = _clip01(psi_hex * phex_amplitude_gate)
    local_hex_score = _clip01(max(f6, mean_phex / 0.1))
    scores = {
        "candidate_score_plaquette": _clip01(0.7 * f6 + 0.3 * plaquette_color_order),
        "candidate_score_uniform_columnar": _clip01(max(psi_gamma, rho)),
        "candidate_score_staggered_columnar_p2": _clip01((m_p2 + gap2 + p2_nonparallel) / 3.0),
        "candidate_score_kinked_columnar_p4": _clip01((m_p4 + gap4 + p4_nonparallel) / 3.0),
        "candidate_score_winding_or_random_loop": _clip01(min(1.0, winding) * (1.0 - min(f6, 1.0))),
    }
    nearest = max(scores, key=lambda key: scores[key])
    label = nearest.removeprefix("candidate_score_")
    if scores[nearest] < 0.25:
        label = "disordered_or_uncertain"
    return {
        **scores,
        "diagnostic_score_plaquette_color_order": plaquette_color_order,
        "diagnostic_score_local_hex": local_hex_score,
        "nearest_candidate_by_order": label,
        "nearest_candidate_score": scores[nearest],
    }


def classify_phase4(metrics: dict[str, Any], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Coarse four-class phase label for discovery scans.

    The classes are intentionally coarse:
    defect, plaquette, columnar, and coulombic.  Coulombic means low valence
    defect with no appreciable plaquette or columnar order in the measured
    order parameters; it does not require a specific winding sector.
    """

    t = {
        "defect": 0.2,
        "mix": 0.2,
        "order": 0.2,
        "strong": 0.45,
        "margin": 0.1,
    }
    if thresholds:
        t.update(thresholds)

    def val(*names: str, default: float = 0.0) -> float:
        return _metric_value(metrics, *names, default=default)

    scores = candidate_order_scores(metrics)
    defect = val(
        "valence_hard_defect_fraction",
        "valence_hard_defect_fraction_tail_mean",
        "valence_defect_fraction",
        "valence_defect_fraction_tail_mean",
    )
    w12 = val("W12_mean", "W12_mean_tail_mean")
    wmix = val("Wmix_mean", "Wmix_mean_tail_mean")
    psi_gamma = val("Psi_gamma_abs_tail_mean", "Psi_gamma_abs")
    rho = val("rho_matching_direction_max_tail_mean", "rho_matching_direction_max", default=1.0 / 3.0)
    m_p2 = val("M_staggered_max_tail_mean", "M_staggered_max")
    m_p4 = val("M_period4_max_tail_mean", "M_period4_max")

    # rho has an isotropic baseline of 1/3.  Only the excess anisotropy counts
    # as uniform-columnar evidence in the coarse phase label.
    rho_excess = _clip01((rho - 1.0 / 3.0) / (2.0 / 3.0))
    uniform_columnar_order = max(psi_gamma, rho_excess)
    columnar_order = max(uniform_columnar_order, m_p2, m_p4)
    plaquette_order = float(scores["candidate_score_plaquette"])

    subtype_scores = {
        "uniform_columnar": uniform_columnar_order,
        "staggered_columnar_p2": m_p2,
        "kinked_columnar_p4": m_p4,
    }
    columnar_subtype = max(subtype_scores, key=lambda k: subtype_scores[k])

    if defect > t["defect"] or w12 > t["mix"] or wmix > t["mix"]:
        label = "defect"
        dominant = "valence_defect"
        confidence = "high" if defect > 2.0 * t["defect"] else "medium"
    elif plaquette_order >= t["order"] or columnar_order >= t["order"]:
        if plaquette_order >= columnar_order:
            label = "plaquette"
            dominant = "plaquette_order"
            winner = plaquette_order
            runner_up = columnar_order
        else:
            label = "columnar"
            dominant = columnar_subtype
            winner = columnar_order
            runner_up = plaquette_order
        confidence = "high" if winner >= t["strong"] and winner - runner_up >= t["margin"] else "medium"
    else:
        label = "coulombic"
        dominant = "full_packed_low_order"
        confidence = "medium"

    return {
        "phase4_label": label,
        "phase4_confidence": confidence,
        "phase4_dominant": dominant,
        "phase4_defect_score": defect,
        "phase4_plaquette_order": plaquette_order,
        "phase4_columnar_order": columnar_order,
        "phase4_uniform_columnar_order": uniform_columnar_order,
        "phase4_staggered_columnar_p2_order": m_p2,
        "phase4_kinked_columnar_p4_order": m_p4,
    }


def _write_phase_time_h5(h5_path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    with h5py.File(h5_path, "r+") as f:
        if "phase_time" in f:
            del f["phase_time"]
        g = f.create_group("phase_time")
        if rows:
            for key in rows[0]:
                values = [r[key] for r in rows]
                if isinstance(values[0], (int, np.integer)):
                    g.create_dataset(key, data=np.array(values, dtype=np.int64))
                else:
                    g.create_dataset(key, data=np.array(values, dtype=np.float64))
        sg = g.create_group("summary")
        for key, value in summary.items():
            if isinstance(value, str):
                sg.create_dataset(key, data=np.bytes_(value))
            elif isinstance(value, (int, float, np.integer, np.floating, bool)):
                sg.create_dataset(key, data=value)


def classify_phase(metrics: dict[str, Any], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    t = {
        "defect": 0.2,
        "mix": 0.2,
        "plaquette_f6": 0.5,
        "plaquette_psi": 0.5,
        "strong": 0.8,
        "columnar_gamma": 0.75,
        "columnar_rho": 0.75,
        "p2": 0.7,
        "p4": 0.7,
        "low_order": 0.35,
    }
    if thresholds:
        t.update(thresholds)

    def val(*names: str, default: float = 0.0) -> float:
        return _metric_value(metrics, *names, default=default)

    defect = val(
        "valence_hard_defect_fraction",
        "valence_hard_defect_fraction_tail_mean",
        "valence_defect_fraction",
        "valence_defect_fraction_tail_mean",
    )
    w12 = val("W12_mean", "W12_mean_tail_mean")
    wmix = val("Wmix_mean", "Wmix_mean_tail_mean")
    if defect > t["defect"] or w12 > t["mix"] or wmix > t["mix"]:
        return {"phase_label": "mixed_or_defective", "confidence": "medium", "dominant_order": "defect"}
    f6 = val("f6", "f6_tail_mean")
    psi_hex = val("Psi_hex_abs", "Psi_hex_abs_tail_mean")
    psi_gamma = val("Psi_gamma_abs", "Psi_gamma_abs_tail_mean")
    m_p2 = val("M_staggered_max", "M_staggered_max_tail_mean")
    m_p4 = val("M_period4_max", "M_period4_max_tail_mean")
    gap2 = val("fraction_gap2", "fraction_gap2_tail_mean")
    gap4 = val("fraction_gap4", "fraction_gap4_tail_mean")
    nonparallel = val("fraction_nonparallel_22", "fraction_nonparallel_22_tail_mean")
    winding = val("n_winding_cycles", "n_winding_cycles_tail_mean")
    rho = max(val("rho_matching_direction_0"), val("rho_matching_direction_1"), val("rho_matching_direction_2"))
    if f6 > t["plaquette_f6"] and psi_hex > t["plaquette_psi"]:
        confidence = "high" if f6 > t["strong"] and psi_hex > t["strong"] else "medium"
        return {"phase_label": "plaquette", "confidence": confidence, "dominant_order": "Psi_hex"}
    if m_p4 > t["p4"] and gap4 > t["p4"] and abs(nonparallel - 0.25) < 0.2:
        return {"phase_label": "kinked_columnar_p4", "confidence": "high", "dominant_order": "M_period4"}
    if m_p2 > t["p2"] and gap2 > t["p2"] and abs(nonparallel - 0.5) < 0.2:
        return {"phase_label": "staggered_columnar_p2", "confidence": "high", "dominant_order": "M_staggered"}
    if (psi_gamma > t["columnar_gamma"] or rho > t["columnar_rho"]) and m_p2 < 0.25 and m_p4 < 0.25 and f6 < 0.2:
        return {"phase_label": "uniform_columnar", "confidence": "medium", "dominant_order": "Psi_gamma"}
    if winding > 0 and f6 < 0.3:
        return {"phase_label": "winding_or_large_loop", "confidence": "low", "dominant_order": "loop_winding"}
    if max(f6, psi_hex, psi_gamma, m_p2, m_p4) < t["low_order"]:
        return {"phase_label": "loop_liquid_or_disordered", "confidence": "low", "dominant_order": "none"}
    return {"phase_label": "mixed_or_uncertain", "confidence": "low", "dominant_order": "competing"}


def classify_scan(manifest_path: str | Path, output_csv: str | None = None) -> str:
    manifest_path = Path(manifest_path)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        summary_path = Path(row.get("summary_path", ""))
        metrics: dict[str, Any] = {}
        if summary_path.exists():
            metrics = json.loads(summary_path.read_text(encoding="utf-8"))
        status = "done" if Path(row["done_path"]).exists() else "failed" if Path(row["failed_path"]).exists() else "missing"
        label = classify_phase(metrics) if metrics else {"phase_label": "incomplete", "confidence": "none", "dominant_order": ""}
        label4 = classify_phase4(metrics) if metrics else {"phase4_label": "incomplete", "phase4_confidence": "none", "phase4_dominant": ""}
        out = {**row, **metrics, **label, **label4, "task_status": status}
        out_rows.append(out)
    out_path = Path(output_csv) if output_csv else manifest_path.with_name(manifest_path.stem + "_classified.csv")
    _write_rows(out_path, out_rows)
    return str(out_path)


def aggregate_scan(manifest_path: str | Path, output_csv: str | None = None) -> str:
    manifest_path = Path(manifest_path)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["param_id"], []).append(row)
    out_rows: list[dict[str, Any]] = []
    for param_id, items in sorted(groups.items()):
        summaries = []
        done_count = 0
        failed_count = 0
        for row in items:
            if Path(row["done_path"]).exists():
                done_count += 1
            if Path(row["failed_path"]).exists():
                failed_count += 1
            sp = Path(row.get("summary_path", ""))
            if sp.exists():
                summaries.append({**row, **json.loads(sp.read_text(encoding="utf-8"))})
        winner = None
        if summaries:
            with_energy = [s for s in summaries if "energy_per_particle" in s]
            if with_energy:
                winner = min(with_energy, key=lambda s: float(s["energy_per_particle"]))
        base = {k: v for k, v in items[0].items() if k not in MANIFEST_FIELDS}
        out = {
            "param_id": param_id,
            **base,
            "n_expected": len(items),
            "n_done": done_count,
            "n_failed": failed_count,
            "n_missing": len(items) - done_count - failed_count,
            "can_classify": done_count == len(items) and len(items) > 0,
            "missing_runs": ";".join(row["run_id"] for row in items if not Path(row["done_path"]).exists()),
        }
        if winner:
            out.update(
                {
                    "candidate_energy_winner": winner.get("candidate_type", winner.get("initial_condition", "")),
                    "winner_variant": winner.get("candidate_variant", winner.get("variant", "")),
                    "winner_energy_per_particle": winner.get("energy_per_particle"),
                    "winner_phase_label": winner.get("phase_label", ""),
                    "winner_summary_path": winner.get("summary_path", ""),
                }
            )
        out_rows.append(out)
    out_path = Path(output_csv) if output_csv else manifest_path.with_name(manifest_path.stem + "_aggregate.csv")
    _write_rows(out_path, out_rows)
    return str(out_path)


def write_slurm_templates(
    output_dir: str | Path,
    *,
    partition: str = "CPU-cluster",
    conda_env: str = "TuringModel",
    conda_sh: str = "~/miniconda3/etc/profile.d/conda.sh",
    project_path: str = ".",
    mem: str = "4G",
    time: str = "12:00:00",
    concurrency: int | None = None,
) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = f"""#!/bin/bash
#SBATCH -p {partition}
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output=runs/logs/%A_%a.out
#SBATCH --error=runs/logs/%A_%a.err

# Submit with: sbatch --array=0-N{('%' + str(concurrency)) if concurrency else ''} this_script.sbatch manifest.csv

set -euo pipefail
source {conda_sh}
conda activate {conda_env}

cd {project_path}
export PYTHONPATH={project_path}/src:${{PYTHONPATH:-}}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

MANIFEST=${{1:?manifest csv required}}
ROW_OFFSET=${{ROW_OFFSET:-0}}
ROW_ID=$((SLURM_ARRAY_TASK_ID + ROW_OFFSET))
LOCAL_OUT=""
if [[ -n "${{SLURM_TMPDIR:-}}" ]]; then
  LOCAL_OUT="${{SLURM_TMPDIR}}/honeycomb_${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}.h5"
fi
"""
    runner = common + """
if [[ -n "$LOCAL_OUT" ]]; then
  python -m honeycomb_dynamics.cli run-manifest-row "$MANIFEST" "$ROW_ID" --local-output "$LOCAL_OUT"
else
  python -m honeycomb_dynamics.cli run-manifest-row "$MANIFEST" "$ROW_ID"
fi
"""
    for name in ("run_candidate_array.sbatch", "run_dynamics_array.sbatch", "analyze_array.sbatch"):
        (out / name).write_text(runner, encoding="utf-8")
    (out / "aggregate.sbatch").write_text(
        f"""#!/bin/bash
#SBATCH -p {partition}
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem={mem}
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/%j.aggregate.out
#SBATCH --error=runs/logs/%j.aggregate.err

set -euo pipefail
source {conda_sh}
conda activate {conda_env}
cd {project_path}
export PYTHONPATH={project_path}/src:${{PYTHONPATH:-}}

MANIFEST=${{1:?manifest csv required}}
python -m honeycomb_dynamics.cli aggregate-scan "$MANIFEST"
python -m honeycomb_dynamics.cli classify-scan "$MANIFEST"
""",
        encoding="utf-8",
    )
    return str(out)


def plot_phase(summary_csv: str | Path, x: str, y: str, value: str, output: str | Path) -> str:
    import matplotlib.pyplot as plt

    rows = []
    with open(summary_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    xs = sorted({float(r[x]) for r in rows if r.get(x, "") != ""})
    ys = sorted({float(r[y]) for r in rows if r.get(y, "") != ""})
    grid = np.full((len(ys), len(xs)), np.nan)
    for row in rows:
        if row.get(x, "") == "" or row.get(y, "") == "" or row.get(value, "") == "":
            continue
        ix = xs.index(float(row[x]))
        iy = ys.index(float(row[y]))
        try:
            grid[iy, ix] = float(row[value])
        except ValueError:
            continue
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(grid, origin="lower", aspect="auto", extent=[min(xs), max(xs), min(ys), max(ys)])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(value)
    fig.colorbar(im, ax=ax)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(output)
