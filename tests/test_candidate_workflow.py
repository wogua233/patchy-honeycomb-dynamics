import h5py
import numpy as np

from honeycomb_dynamics.candidate_workflow import analyze_hex_h5, relax_candidate
from honeycomb_dynamics.config import SimulationConfig
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.relaxation import relax_state
from honeycomb_dynamics.simulation import initial_state


def _plaquette_cfg(path):
    cfg = SimulationConfig()
    cfg.lattice.nx = 6
    cfg.lattice.ny = 6
    cfg.dynamics.kBT = 0.0
    cfg.dynamics.n_steps = 0
    cfg.initial_condition.displacement_mode = "zero"
    cfg.initial_condition.orientation_mode = "plaquette_crystal"
    cfg.initial_condition.plaquette_color = 0
    cfg.initial_condition.orientation_noise = 0.0
    cfg.relaxation.stages[0].max_steps = 2
    cfg.relaxation.stages[1].max_steps = 2
    cfg.output.path = str(path)
    cfg.output.compression = None
    cfg.validate()
    return cfg


def test_candidate_relax_writes_hex_and_loop_groups(tmp_path):
    cfg = _plaquette_cfg(tmp_path / "candidate.h5")
    config_path = tmp_path / "candidate.yaml"
    config_path.write_text(cfg.to_yaml(), encoding="utf-8")
    out = relax_candidate(str(config_path))
    with h5py.File(out, "r") as f:
        assert "lattice/face_vertices" in f
        assert "candidate/initial_target_bond_type" in f
        assert "hex_order/P_hex" in f
        assert "hex_order/summary/Psi_hex_abs" in f
        assert "loop_analysis/cycle_lengths" in f
        assert "relaxation/stage_name" in f
    summary = analyze_hex_h5(out)
    assert summary["n_hex_faces"] >= 1
    assert summary["f6"] >= 0.0


def test_staggered_candidate_relax_writes_matching_metadata_and_order(tmp_path):
    cfg = _plaquette_cfg(tmp_path / "staggered.h5")
    cfg.initial_condition.orientation_mode = "staggered_columnar_p2_matching"
    cfg.initial_condition.staggered_columnar_variant = 0
    cfg.initial_condition.staggered_columnar_phase = 1
    config_path = tmp_path / "staggered.yaml"
    config_path.write_text(cfg.to_yaml(), encoding="utf-8")
    out = relax_candidate(str(config_path))
    with h5py.File(out, "r") as f:
        assert f["candidate/candidate_type"][()].decode("utf-8") == "staggered_columnar_p2_matching"
        assert int(f["candidate/staggered_columnar_variant"][()]) == 0
        assert int(f["candidate/staggered_columnar_phase"][()]) == 1
        assert "diagnostics/rho_matching_direction" in f
        assert "diagnostics/M_staggered_variants" in f
        assert "analysis/S_matching_M_points" in f


def test_kinked_p4_candidate_relax_writes_metadata_chain_and_period4_order(tmp_path):
    cfg = _plaquette_cfg(tmp_path / "kinked.h5")
    cfg.lattice.nx = 12
    cfg.lattice.ny = 12
    cfg.initial_condition.orientation_mode = "kinked_columnar_p4_matching"
    cfg.initial_condition.kinked_columnar_variant = 0
    cfg.initial_condition.kinked_columnar_phase = 2
    config_path = tmp_path / "kinked.yaml"
    config_path.write_text(cfg.to_yaml(), encoding="utf-8")
    out = relax_candidate(str(config_path))
    with h5py.File(out, "r") as f:
        assert f["candidate/candidate_type"][()].decode("utf-8") == "kinked_columnar_p4_matching"
        assert int(f["candidate/kinked_columnar_variant"][()]) == 0
        assert int(f["candidate/kinked_columnar_phase"][()]) == 2
        assert "diagnostics/M_period4_templates" in f
        assert "diagnostics/fraction_gap4" in f
        assert "diagnostics/nonparallel_gap_histogram" in f
        assert "analysis/S_matching_P4_points" in f


def test_positions_only_relaxation_keeps_theta_fixed(tmp_path):
    cfg = _plaquette_cfg(tmp_path / "candidate.h5")
    cfg.relaxation.stages = cfg.relaxation.stages[:1]
    cfg.relaxation.stages[0].freeze_theta = True
    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    _, theta0, _, _ = initial_state(cfg, lattice)
    _, _, theta, stages, _ = relax_state(cfg)
    assert stages[0].name == "positions_only"
    assert np.allclose(theta, theta0)
