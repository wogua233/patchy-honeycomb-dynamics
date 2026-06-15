import h5py
import pytest
import yaml

from honeycomb_dynamics.config import SimulationConfig
from honeycomb_dynamics.simulation import run_simulation


def _small_config(path, n_steps):
    cfg = SimulationConfig()
    cfg.lattice.nx = 2
    cfg.lattice.ny = 2
    cfg.dynamics.n_steps = n_steps
    cfg.dynamics.kBT = 0.0
    cfg.dynamics.dt = 1.0e-5
    cfg.output.path = str(path)
    cfg.output.save_every = 1
    cfg.output.diagnostics_every = 1
    cfg.output.checkpoint_every = 1
    cfg.output.compression = None
    cfg.analysis.structure_factor_every = 1
    cfg.validate()
    return cfg


def test_hdf5_contains_lattice_checkpoint_and_structure_factor(tmp_path):
    out = tmp_path / "run.h5"
    run_simulation(_small_config(out, 2))
    with h5py.File(out, "r") as f:
        assert "lattice/bond_kind" in f
        assert "lattice/bond_cell_shift" in f
        assert f["meta/model_version"][()].decode("utf-8") == "patchy_1_2_angle_v3"
        assert "meta/angle_k_angle" in f
        assert "meta/n_angle_triplets" in f
        assert "lattice/angle_center" in f
        assert "checkpoint/rng_state" in f
        assert f["analysis/S_psi_bond"].shape[0] == 3
        assert f["analysis/S_psi_bond"].shape[1:] == (2, 2)


def test_checkpoint_resume_appends_trajectory(tmp_path):
    out = tmp_path / "resume.h5"
    run_simulation(_small_config(out, 2))

    cfg = _small_config(out, 4)
    cfg.initial_condition.displacement_mode = "from_checkpoint"
    cfg.initial_condition.orientation_mode = "from_checkpoint"
    cfg.initial_condition.checkpoint_path = str(out)
    cfg.output.resume = True
    cfg.validate()
    run_simulation(cfg)

    with h5py.File(out, "r") as f:
        steps = f["trajectory/step"][...].tolist()
        assert steps == [0, 1, 2, 3, 4]
        assert int(f["checkpoint/step"][()]) == 4


def test_old_uniform_checkpoint_without_angle_mode_resumes(tmp_path):
    out = tmp_path / "old_uniform_resume.h5"
    cfg0 = _small_config(out, 2)
    run_simulation(cfg0)

    with h5py.File(out, "r+") as f:
        del f["meta/angle_mode"]
        raw = f["meta/config_yaml"][()].decode("utf-8")
        data = yaml.safe_load(raw)
        data["three_body_angle"].pop("mode", None)
        del f["meta/config_yaml"]
        f["meta"].create_dataset("config_yaml", data=yaml.safe_dump(data).encode("utf-8"))

    cfg = _small_config(out, 3)
    cfg.initial_condition.displacement_mode = "from_checkpoint"
    cfg.initial_condition.orientation_mode = "from_checkpoint"
    cfg.initial_condition.checkpoint_path = str(out)
    cfg.output.resume = True
    cfg.validate()
    run_simulation(cfg)

    with h5py.File(out, "r") as f:
        assert int(f["checkpoint/step"][()]) == 3
        assert "meta/angle_mode" not in f


def test_static_typed_hdf5_metadata_and_diagnostics(tmp_path):
    out = tmp_path / "static_typed.h5"
    cfg = _small_config(out, 1)
    cfg.lattice.nx = 3
    cfg.lattice.ny = 3
    cfg.model.model_version = "patchy_1_2_typed_angle_v4"
    cfg.three_body_angle.mode = "bond_type_static"
    cfg.three_body_angle.angle_22_22.k_angle = 3.0
    cfg.three_body_angle.angle_11_22.k_angle = 7.0
    cfg.three_body_angle.fallback.k_angle = cfg.three_body_angle.k_angle
    cfg.three_body_angle.collect_typed_angle_diagnostics = True
    cfg.initial_condition.displacement_mode = "zero"
    cfg.initial_condition.orientation_mode = "columnar_matching"
    cfg.initial_condition.orientation_noise = 0.0
    cfg.validate()
    run_simulation(cfg)

    with h5py.File(out, "r") as f:
        assert f["meta/model_version"][()].decode("utf-8") == "patchy_1_2_typed_angle_v4"
        assert f["meta/angle_mode"][()].decode("utf-8") == "bond_type_static"
        assert "lattice/angle_class" in f
        assert "diagnostics/energy_angle_22_22" in f
        assert "diagnostics/energy_angle_11_22" in f
        assert "diagnostics/count_angle_22_22" in f
        assert "diagnostics/mean_angle_weight_22_22" not in f
        assert f["diagnostics/count_angle_22_22"][0] == cfg.lattice.nx * cfg.lattice.ny * 2
        assert f["diagnostics/count_angle_11_22"][0] == 2 * cfg.lattice.nx * cfg.lattice.ny * 2


def test_dynamic_soft_hdf5_metadata_and_diagnostics(tmp_path):
    out = tmp_path / "dynamic_typed.h5"
    cfg = _small_config(out, 1)
    cfg.model.model_version = "patchy_1_2_typed_angle_v4"
    cfg.three_body_angle.mode = "bond_type_dynamic_soft"
    cfg.three_body_angle.angle_22_22.k_angle = 1.0
    cfg.three_body_angle.angle_11_22.k_angle = 2.0
    cfg.three_body_angle.fallback.k_angle = 0.5
    cfg.three_body_angle.dynamic_soft.beta = 8.0
    cfg.three_body_angle.collect_typed_angle_diagnostics = True
    cfg.validate()
    run_simulation(cfg)

    with h5py.File(out, "r") as f:
        assert f["meta/angle_mode"][()].decode("utf-8") == "bond_type_dynamic_soft"
        assert "lattice/angle_class" not in f
        assert "diagnostics/mean_angle_weight_22_22" in f
        assert "diagnostics/max_direct_angle_torque" in f
        assert f["diagnostics/mean_angle_weight_22_22"].shape[0] == 2


def test_old_hdf5_without_model_version_cannot_resume(tmp_path):
    out = tmp_path / "old.h5"
    with h5py.File(out, "w") as f:
        f.create_group("meta").create_dataset("config_yaml", data=b"{}")
    cfg = _small_config(out, 1)
    cfg.initial_condition.displacement_mode = "from_checkpoint"
    cfg.initial_condition.orientation_mode = "from_checkpoint"
    cfg.initial_condition.checkpoint_path = str(out)
    cfg.output.resume = True
    with pytest.raises(KeyError):
        run_simulation(cfg)
