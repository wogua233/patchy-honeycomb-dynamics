import h5py
import pytest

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
