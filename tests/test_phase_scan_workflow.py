from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import yaml

from honeycomb_dynamics.phase_scan import (
    aggregate_scan,
    analyze_trajectory_phase,
    candidate_order_scores,
    classify_phase4,
    classify_scan,
    make_scan,
    run_manifest_row,
    write_slurm_templates,
)


def _base_config(tmp_path: Path) -> dict:
    return {
        "lattice": {"nx": 4, "ny": 4, "a0": 1.0, "boundary": "periodic"},
        "model": {
            "model_version": "patchy_1_2_angle_v3",
            "k_s": 10.0,
            "k_p": 1.0,
            "epsilon_11": 1.0,
            "epsilon_22": 1.5,
            "epsilon_12": 0.25,
            "kappa_mix": 0.0,
            "sigma_1": 0.25,
            "sigma_2": 0.25,
            "r0": 1.0,
            "r11": 1.1,
            "r22": 0.9,
        },
        "three_body_angle": {"enabled": True, "k_angle": 0.0},
        "initial_condition": {"displacement_mode": "zero", "orientation_noise": 0.0},
        "relaxation": {
            "force_tolerance": 1.0e-5,
            "torque_tolerance": 1.0e-5,
            "stages": [
                {
                    "name": "positions_only",
                    "freeze_theta": True,
                    "max_steps": 1,
                    "dt_initial": 1.0e-4,
                    "dt_min": 1.0e-10,
                    "dt_max": 1.0e-2,
                    "adaptive_backtracking": True,
                }
            ],
        },
        "dynamics": {"dt": 1.0e-5, "n_steps": 2, "seed": 123, "kBT": 0.0},
        "output": {
            "path": str(tmp_path / "unused.h5"),
            "save_every": 1,
            "diagnostics_every": 1,
            "checkpoint_every": 10,
            "progress_every": 1000,
            "compression": None,
            "open_visualization_after_run": False,
        },
        "performance": {"backend": "numpy"},
        "analysis": {"structure_factor_every": 1},
    }


def test_manifest_candidate_row_and_aggregation(tmp_path):
    spec = {
        "name": "candidate_smoke",
        "stage": "candidate",
        "root": str(tmp_path / "runs"),
        "base_config": _base_config(tmp_path),
        "parameters": [{"name": "k_angle", "path": "three_body_angle.k_angle", "values": [0.0]}],
        "candidates": [{"type": "columnar_matching", "directions": [0]}],
    }
    spec_path = tmp_path / "scan.yaml"
    spec_path.write_text(yaml.safe_dump(spec), encoding="utf-8")

    manifest = Path(make_scan(spec_path))
    rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["candidate_type"] == "columnar_matching"

    summary_path = Path(run_manifest_row(manifest, 0))
    assert summary_path.exists()
    assert Path(rows[0]["done_path"]).exists()
    assert Path(rows[0]["output_h5"]).exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "energy_per_particle" in summary
    assert "phase_label" in summary

    aggregate = Path(aggregate_scan(manifest))
    classified = Path(classify_scan(manifest))
    assert aggregate.exists()
    assert classified.exists()
    aggregate_rows = list(csv.DictReader(aggregate.open(newline="", encoding="utf-8")))
    assert aggregate_rows[0]["n_done"] == "1"
    assert aggregate_rows[0]["can_classify"] == "True"


def test_manifest_dynamics_row_and_trajectory_phase(tmp_path):
    spec = {
        "name": "dynamics_smoke",
        "stage": "dynamics",
        "root": str(tmp_path / "runs_dyn"),
        "base_config": _base_config(tmp_path),
        "initial_conditions": ["columnar_matching"],
        "seeds": [5],
    }
    spec_path = tmp_path / "dyn_scan.yaml"
    spec_path.write_text(yaml.safe_dump(spec), encoding="utf-8")

    manifest = Path(make_scan(spec_path))
    summary_path = Path(run_manifest_row(manifest, 0, analysis_stride=1))
    rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
    h5_path = Path(rows[0]["output_h5"])
    assert h5_path.exists()
    assert summary_path.exists()

    summary = analyze_trajectory_phase(h5_path, frame_stride=1, write_h5=True)
    assert summary["n_phase_frames"] >= 1
    with h5py.File(h5_path, "r") as f:
        assert "phase_time" in f
        assert "Psi_hex_abs" in f["phase_time"]
        assert "valence_1_defect_fraction" in f["phase_time"]
        assert "valence_2_defect_fraction" in f["phase_time"]
        assert "valence_defect_both_fraction" in f["phase_time"]
        assert "valence_1_hard_defect_fraction" in f["phase_time"]
        assert "valence_2_hard_defect_fraction" in f["phase_time"]
        assert "valence_hard_defect_fraction" in f["phase_time"]


def test_open_boundary_dynamics_phase_analysis(tmp_path):
    data = _base_config(tmp_path)
    data["lattice"]["boundary"] = "open"
    data["lattice"]["nx"] = 4
    data["lattice"]["ny"] = 4
    data["output"]["path"] = str(tmp_path / "open.h5")
    data["initial_condition"]["orientation_mode"] = "random_uniform"
    cfg_path = tmp_path / "open.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    from honeycomb_dynamics.config import load_config
    from honeycomb_dynamics.simulation import run_simulation

    h5_path = run_simulation(load_config(cfg_path))
    summary = analyze_trajectory_phase(h5_path, frame_stride=1, write_h5=True)
    assert summary["n_phase_frames"] >= 1
    assert "nearest_candidate_by_order" in summary
    assert "candidate_score_plaquette" in summary
    with h5py.File(h5_path, "r") as f:
        assert "phase_time/summary/nearest_candidate_by_order" in f


def test_plaquette_nearest_score_requires_hex_amplitude():
    weak_amplitude_color_noise = {
        "f6_tail_mean": 2.6e-5,
        "Psi_hex_abs_tail_mean": 0.8677,
        "mean_Phex_tail_mean": 2.8e-4,
    }
    scores = candidate_order_scores(weak_amplitude_color_noise)
    assert scores["candidate_score_plaquette"] < 0.01
    assert scores["nearest_candidate_by_order"] == "disordered_or_uncertain"


def test_local_hex_diagnostic_does_not_imply_ordered_plaquette():
    local_hex_without_color_order = {
        "f6_tail_mean": 0.0305,
        "Psi_hex_abs_tail_mean": 0.215,
        "mean_Phex_tail_mean": 0.0605,
    }
    scores = candidate_order_scores(local_hex_without_color_order)
    assert scores["diagnostic_score_local_hex"] > scores["candidate_score_plaquette"]
    assert scores["nearest_candidate_by_order"] != "plaquette"


def test_plaquette_nearest_score_keeps_ordered_hex_state():
    ordered_plaquette = {
        "f6_tail_mean": 0.8,
        "Psi_hex_abs_tail_mean": 0.9,
        "mean_Phex_tail_mean": 0.3,
    }
    scores = candidate_order_scores(ordered_plaquette)
    assert scores["candidate_score_plaquette"] > 0.8
    assert scores["nearest_candidate_by_order"] == "plaquette"


def test_phase4_defect_takes_priority_over_local_hex():
    metrics = {
        "valence_defect_fraction_tail_mean": 0.48,
        "mean_Phex_tail_mean": 0.06,
        "Psi_hex_abs_tail_mean": 0.2,
        "f6_tail_mean": 0.03,
    }
    assert classify_phase4(metrics)["phase4_label"] == "defect"


def test_phase4_uses_hard_valence_defect_when_available():
    metrics = {
        "valence_defect_fraction_tail_mean": 0.8,
        "valence_hard_defect_fraction_tail_mean": 0.05,
        "mean_Phex_tail_mean": 0.01,
        "Psi_hex_abs_tail_mean": 0.05,
        "f6_tail_mean": 0.0,
    }
    assert classify_phase4(metrics)["phase4_label"] == "coulombic"


def test_phase4_coulombic_requires_low_defect_and_low_order():
    metrics = {
        "valence_defect_fraction_tail_mean": 0.05,
        "W12_mean_tail_mean": 0.01,
        "Wmix_mean_tail_mean": 0.0,
        "mean_Phex_tail_mean": 0.01,
        "Psi_hex_abs_tail_mean": 0.1,
        "f6_tail_mean": 0.02,
        "Psi_gamma_abs_tail_mean": 0.03,
        "rho_matching_direction_max_tail_mean": 1.0 / 3.0,
        "M_staggered_max_tail_mean": 0.04,
        "M_period4_max_tail_mean": 0.05,
    }
    assert classify_phase4(metrics)["phase4_label"] == "coulombic"


def test_phase4_columnar_uses_order_not_isotropic_rho_baseline():
    isotropic_metrics = {
        "valence_defect_fraction_tail_mean": 0.05,
        "rho_matching_direction_max_tail_mean": 0.34,
    }
    assert classify_phase4(isotropic_metrics)["phase4_label"] == "coulombic"

    columnar_metrics = {
        "valence_defect_fraction_tail_mean": 0.05,
        "Psi_gamma_abs_tail_mean": 0.25,
        "rho_matching_direction_max_tail_mean": 0.34,
    }
    label = classify_phase4(columnar_metrics)
    assert label["phase4_label"] == "columnar"
    assert label["phase4_dominant"] == "uniform_columnar"


def test_phase4_plaquette_order():
    metrics = {
        "valence_defect_fraction_tail_mean": 0.05,
        "mean_Phex_tail_mean": 0.3,
        "Psi_hex_abs_tail_mean": 0.9,
        "f6_tail_mean": 0.5,
    }
    label = classify_phase4(metrics)
    assert label["phase4_label"] == "plaquette"
    assert label["phase4_plaquette_order"] > 0.5


def test_write_slurm_templates(tmp_path):
    out = Path(
        write_slurm_templates(
            tmp_path / "slurm",
            conda_env="TuringModel",
            conda_sh="/home/dongw/opt/Miniconda/etc/profile.d/conda.sh",
            project_path="/work/dynamic_simul",
            concurrency=96,
        )
    )
    script = (out / "run_candidate_array.sbatch").read_text(encoding="utf-8")
    assert "conda activate TuringModel" in script
    assert "OMP_NUM_THREADS=1" in script
    assert "run-manifest-row" in script
