from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import yaml

from .config import SimulationConfig
from .lattice import HoneycombLattice
from .model import PATCH_ANGLES, PATCH_TYPES


def _create_extendable(group, name: str, shape_tail: tuple[int, ...], dtype, compression, compression_level):
    kwargs = {}
    if compression:
        kwargs = {"compression": compression, "compression_opts": compression_level}
    return group.create_dataset(name, shape=(0, *shape_tail), maxshape=(None, *shape_tail), dtype=dtype, **kwargs)


class H5Writer:
    def __init__(self, path: str | Path, cfg: SimulationConfig, lattice: HoneycombLattice, angle_class=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        append = bool(cfg.output.resume and self.path.exists())
        self.f = h5py.File(self.path, "r+" if append else "w")
        comp = cfg.output.compression
        level = cfg.output.compression_level
        if append:
            self._check_resume_compatible(cfg, lattice)
            traj = self.f["trajectory"]
            self.step_ds = traj["step"]
            self.time_ds = traj["time"]
            self.u_ds = traj["u"]
            self.theta_ds = traj["theta"]
            diag = self.f["diagnostics"]
            analysis = self.f.require_group("analysis")
            self.sf_step_ds = analysis.get("step")
            self.sf_w_total_ds = analysis.get("S_psi_bond")
            self.ckpt = self.f["checkpoint"]
        else:
            meta = self.f.create_group("meta")
            meta.create_dataset("config_yaml", data=np.bytes_(cfg.to_yaml()))
            meta.create_dataset("seed", data=cfg.dynamics.seed)
            meta.create_dataset("git_commit", data=np.bytes_("unknown"))
            meta.create_dataset("model_version", data=np.bytes_(cfg.model.model_version))
            meta.create_dataset("patch_angles", data=PATCH_ANGLES)
            meta.create_dataset("patch_types", data=PATCH_TYPES)
            meta.create_dataset("angle_enabled", data=cfg.three_body_angle.enabled)
            meta.create_dataset("angle_mode", data=np.bytes_(cfg.three_body_angle.mode))
            meta.create_dataset("angle_form", data=np.bytes_(cfg.three_body_angle.form))
            meta.create_dataset("angle_theta0_deg", data=cfg.three_body_angle.theta0_deg)
            meta.create_dataset("angle_k_angle", data=cfg.three_body_angle.k_angle)
            if cfg.three_body_angle.mode != "uniform":
                meta.create_dataset("angle_22_22_k_angle", data=cfg.three_body_angle.angle_22_22.k_angle)
                meta.create_dataset("angle_22_22_theta0_deg", data=cfg.three_body_angle.angle_22_22.theta0_deg)
                meta.create_dataset("angle_11_22_k_angle", data=cfg.three_body_angle.angle_11_22.k_angle)
                meta.create_dataset("angle_11_22_theta0_deg", data=cfg.three_body_angle.angle_11_22.theta0_deg)
                meta.create_dataset("angle_fallback_k_angle", data=cfg.three_body_angle.fallback.k_angle)
                meta.create_dataset("angle_fallback_theta0_deg", data=cfg.three_body_angle.fallback.theta0_deg)
                if cfg.three_body_angle.mode == "bond_type_dynamic_soft":
                    meta.create_dataset("angle_soft_beta", data=cfg.three_body_angle.dynamic_soft.beta)
                    meta.create_dataset("angle_soft_w_reference", data=cfg.three_body_angle.dynamic_soft.w_reference)
            meta.create_dataset("n_angle_triplets", data=len(lattice.angle_center))
            lg = self.f.create_group("lattice")
            lattice_fields = ("R0", "sublattice", "bond_i", "bond_j", "delta0", "bond_shift", "bond_kind")
            if hasattr(lattice, "bond_cell_shift"):
                lattice_fields = (*lattice_fields, "bond_cell_shift")
            for name in lattice_fields:
                lg.create_dataset(name, data=getattr(lattice, name))
            if angle_class is not None:
                lg.create_dataset("angle_class", data=angle_class)
            for name in (
                "directed_center",
                "directed_neighbor",
                "directed_bond_id",
                "directed_sign",
                "directed_delta0",
                "angle_center",
                "angle_j",
                "angle_k",
                "angle_bond_a",
                "angle_sign_a",
                "angle_bond_b",
                "angle_sign_b",
            ):
                lg.create_dataset(name, data=getattr(lattice, name))
            traj = self.f.create_group("trajectory")
            self.step_ds = _create_extendable(traj, "step", (), np.int64, None, None)
            self.time_ds = _create_extendable(traj, "time", (), np.float64, None, None)
            self.u_ds = _create_extendable(traj, "u", lattice.R0.shape, np.float64, comp, level)
            self.theta_ds = _create_extendable(traj, "theta", (lattice.R0.shape[0],), np.float64, comp, level)
            diag = self.f.create_group("diagnostics")
            analysis = self.f.create_group("analysis")
            self.sf_step_ds = _create_extendable(analysis, "step", (), np.int64, None, None)
            self.sf_w_total_ds = _create_extendable(
                analysis, "S_psi_bond", (lattice.nx, lattice.ny), np.float64, comp, level
            )
            self.ckpt = self.f.create_group("checkpoint")
        names = [
            "energy_total",
            "energy_pair_elastic",
            "energy_pair_11",
            "energy_pair_22",
            "energy_pair_12",
            "energy_pair_mix",
            "energy_angle",
            "energy_elastic",
            "energy_patch",
            "energy_11",
            "energy_22",
            "energy_12",
            "energy_mix",
            "energy_pinning",
            "max_force",
            "rms_force",
            "max_torque",
            "rms_torque",
            "order_p1",
            "order_p2",
            "order_p3",
            "order_p6",
            "q_peak_x",
            "q_peak_y",
            "q_peak",
            "wavelength",
            "peak_ratio",
            "rho_matching_direction_0",
            "rho_matching_direction_1",
            "rho_matching_direction_2",
            "Psi_gamma_real",
            "Psi_gamma_imag",
            "Psi_gamma_abs",
            "M_staggered_0",
            "M_staggered_1",
            "M_staggered_2",
            "M_staggered_max",
            "M_staggered_variant",
            "M_period4_max",
            "M_period4_variant",
            "M_period4_phase",
            "Phi_period4_abs_normalized_0",
            "Phi_period4_abs_normalized_1",
            "Phi_period4_abs_normalized_2",
            "S_matching_M0",
            "S_matching_M1",
            "S_matching_M2",
            "fraction_nonparallel_22",
            "fraction_antiparallel_22",
            "mean_nonparallel_gap",
            "var_nonparallel_gap",
            "fraction_gap2",
            "fraction_gap4",
            "W11_mean",
            "W11_var",
            "W11_max",
            "W22_mean",
            "W22_var",
            "W22_max",
            "W12_mean",
            "W12_var",
            "W12_max",
            "Wmix_mean",
            "Wmix_var",
            "Wmix_max",
            "r_eq_mean",
            "r_eq_var",
            "r_eq_max",
            "bond_length_mean",
            "bond_length_var",
            "bond_length_max",
            "bond_strain_mean",
            "bond_strain_var",
            "bond_strain_max",
            "substrate_strain_mean",
            "substrate_strain_var",
            "substrate_strain_max",
            "valence_1_mean",
            "valence_1_var",
            "valence_2_mean",
            "valence_2_var",
            "valence_1_defect_fraction",
            "valence_2_defect_fraction",
            "valence_defect_both_fraction",
            "valence_defect_fraction",
            "valence_1_hard_degree_mean",
            "valence_2_hard_degree_mean",
            "valence_1_hard_defect_fraction",
            "valence_2_hard_defect_fraction",
            "valence_hard_defect_both_fraction",
            "valence_hard_defect_fraction",
            "mean_angle_deg",
            "rms_angle_deviation_deg",
            "max_angle_deviation_deg",
            "angle_distortion_mean",
            "angle_distortion_var",
            "angle_distortion_max",
        ]
        if cfg.three_body_angle.mode != "uniform":
            names.extend(
                [
                    "energy_angle_22_22",
                    "energy_angle_11_22",
                    "energy_angle_fallback",
                    "count_angle_22_22",
                    "count_angle_11_22",
                    "count_angle_fallback",
                ]
            )
        if cfg.three_body_angle.mode == "bond_type_dynamic_soft":
            names.extend(
                [
                    "mean_angle_weight_22_22",
                    "mean_angle_weight_11_22",
                    "mean_angle_weight_fallback",
                    "energy_angle_22_22_weighted",
                    "energy_angle_11_22_weighted",
                    "energy_angle_fallback_weighted",
                    "max_direct_angle_torque",
                ]
            )
        self.diag_ds = {}
        for name in names:
            if name in diag:
                self.diag_ds[name] = diag[name]
            else:
                self.diag_ds[name] = _create_extendable(diag, name, (), np.float64, None, None)

    def append_state(self, step: int, time: float, u: np.ndarray, theta: np.ndarray) -> None:
        n = self.step_ds.shape[0]
        for ds in (self.step_ds, self.time_ds, self.u_ds, self.theta_ds):
            ds.resize(n + 1, axis=0)
        self.step_ds[n] = step
        self.time_ds[n] = time
        self.u_ds[n] = u
        self.theta_ds[n] = theta

    def append_diagnostics(self, values: dict[str, float]) -> None:
        for name, ds in self.diag_ds.items():
            n = ds.shape[0]
            ds.resize(n + 1, axis=0)
            ds[n] = values.get(name, np.nan)

    def write_checkpoint(self, step: int, u: np.ndarray, theta: np.ndarray, rng: np.random.Generator) -> None:
        for name in list(self.ckpt.keys()):
            del self.ckpt[name]
        self.ckpt.create_dataset("u", data=u)
        self.ckpt.create_dataset("theta", data=theta)
        self.ckpt.create_dataset("step", data=step)
        self.ckpt.create_dataset("rng_state", data=np.bytes_(repr(rng.bit_generator.state)))
        self.f.flush()

    def append_structure_factor(self, step: int, spectrum: np.ndarray) -> None:
        if self.sf_step_ds is None or self.sf_w_total_ds is None:
            analysis = self.f.require_group("analysis")
            self.sf_step_ds = _create_extendable(analysis, "step", (), np.int64, None, None)
            self.sf_w_total_ds = _create_extendable(
                analysis, "S_psi_bond", spectrum.shape, np.float64, None, None
            )
        n = self.sf_step_ds.shape[0]
        self.sf_step_ds.resize(n + 1, axis=0)
        self.sf_w_total_ds.resize(n + 1, axis=0)
        self.sf_step_ds[n] = step
        self.sf_w_total_ds[n] = spectrum

    def _check_resume_compatible(self, cfg: SimulationConfig, lattice: HoneycombLattice) -> None:
        if "meta/model_version" not in self.f:
            raise ValueError("cannot resume: HDF5 file has no patchy model_version metadata")
        stored_version = self.f["meta/model_version"][()].decode("utf-8")
        if stored_version != cfg.model.model_version:
            raise ValueError(f"cannot resume: model_version mismatch {stored_version} != {cfg.model.model_version}")
        old_mode = "uniform"
        if "meta/angle_mode" in self.f:
            raw_mode = self.f["meta/angle_mode"][()]
            old_mode = raw_mode.decode("utf-8") if isinstance(raw_mode, bytes) else str(raw_mode)
        if old_mode != cfg.three_body_angle.mode:
            raise ValueError(f"cannot resume: angle_mode mismatch {old_mode} != {cfg.three_body_angle.mode}")
        old_cfg_raw = self.f["meta/config_yaml"][()]
        old_cfg = yaml.safe_load(old_cfg_raw.decode("utf-8") if isinstance(old_cfg_raw, bytes) else old_cfg_raw)
        checks = [
            ("lattice", "nx"),
            ("lattice", "ny"),
            ("lattice", "a0"),
            ("lattice", "boundary"),
            ("model", "k_s"),
            ("model", "k_p"),
            ("model", "epsilon_11"),
            ("model", "epsilon_22"),
            ("model", "epsilon_12"),
            ("model", "kappa_mix"),
            ("model", "sigma_1"),
            ("model", "sigma_2"),
            ("model", "r0"),
            ("model", "r11"),
            ("model", "r22"),
            ("three_body_angle", "enabled"),
            ("three_body_angle", "form"),
            ("three_body_angle", "theta0_deg"),
            ("three_body_angle", "k_angle"),
            ("three_body_angle", "mode"),
            ("dynamics", "dt"),
            ("dynamics", "gamma_T"),
            ("dynamics", "gamma_R"),
            ("performance", "dtype"),
        ]
        new_cfg = cfg.to_dict()
        for section, key in checks:
            old_value = old_cfg.get(section, {}).get(key)
            new_value = new_cfg.get(section, {}).get(key)
            if section == "three_body_angle" and key == "mode" and old_value is None:
                old_value = "uniform"
            if old_value != new_value:
                raise ValueError(f"cannot resume: config mismatch at {section}.{key}")
        if cfg.three_body_angle.mode != "uniform":
            typed_checks = [
                ("three_body_angle", "angle_22_22"),
                ("three_body_angle", "angle_11_22"),
                ("three_body_angle", "fallback"),
                ("three_body_angle", "dynamic_soft"),
            ]
            for section, key in typed_checks:
                if old_cfg.get(section, {}).get(key) != new_cfg.get(section, {}).get(key):
                    raise ValueError(f"cannot resume: config mismatch at {section}.{key}")
        if self.f["lattice/R0"].shape != lattice.R0.shape:
            raise ValueError("cannot resume: lattice shape mismatch")

    def close(self) -> None:
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def load_checkpoint(path: str | Path):
    with h5py.File(path, "r") as f:
        return {
            "u": f["checkpoint/u"][...],
            "theta": f["checkpoint/theta"][...],
            "step": int(f["checkpoint/step"][()]),
            "rng_state": f["checkpoint/rng_state"][()].decode("utf-8"),
        }
