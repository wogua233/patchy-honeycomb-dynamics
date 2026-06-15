from __future__ import annotations

import ast
from dataclasses import asdict

import numpy as np

from .config import SimulationConfig
from .chain_topology import analyze_22_chain_topology
from .diagnostics import analyze_state, force_torque_stats, local_valence, order_parameters
from .integrator import euler_maruyama_step, suggested_dt
from .lattice import HoneycombLattice, build_honeycomb
from .matching_order import compute_matching_order
from .model import ModelParams, compute_energy_force_torque


def model_params_from_config(cfg: SimulationConfig) -> ModelParams:
    model_data = asdict(cfg.model)
    angle = cfg.three_body_angle
    model_data.update(
        {
            "angle_enabled": angle.enabled,
            "angle_form": angle.form,
            "angle_mode": angle.mode,
            "angle_theta0_deg": angle.theta0_deg,
            "angle_k_angle": angle.k_angle if angle.enabled else 0.0,
            "angle_22_22_theta0_deg": angle.angle_22_22.theta0_deg,
            "angle_22_22_k_angle": angle.angle_22_22.k_angle if angle.enabled else 0.0,
            "angle_11_22_theta0_deg": angle.angle_11_22.theta0_deg,
            "angle_11_22_k_angle": angle.angle_11_22.k_angle if angle.enabled else 0.0,
            "angle_fallback_theta0_deg": angle.fallback.theta0_deg,
            "angle_fallback_k_angle": angle.fallback.k_angle if angle.enabled else 0.0,
            "angle_fallback_policy": angle.fallback.policy,
            "angle_soft_beta": angle.dynamic_soft.beta,
            "angle_soft_w_reference": angle.dynamic_soft.w_reference,
            "angle_soft_include_weight_derivatives": angle.dynamic_soft.include_weight_derivatives,
            "collect_angle_histogram": angle.collect_angle_histogram,
            "collect_typed_angle_diagnostics": angle.collect_typed_angle_diagnostics,
        }
    )
    return ModelParams(**model_data)


def static_angle_class_from_config(cfg: SimulationConfig, lattice: HoneycombLattice):
    if cfg.three_body_angle.mode != "bond_type_static":
        return None
    from .candidates import apply_candidate_initial_condition
    from .model import angle_class_from_target

    ic = cfg.initial_condition
    if ic.orientation_mode not in {
        "plaquette_crystal",
        "columnar_matching",
        "staggered_columnar_p2_matching",
        "kinked_columnar_p4_matching",
        "random_loop_matching",
    }:
        raise ValueError("bond_type_static angle mode requires a candidate initial_condition with target_bond_type")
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
        orientation_noise=0.0,
        seed=cfg.dynamics.seed,
    )
    return angle_class_from_target(
        cand.bond_type_target,
        lattice.angle_bond_a,
        lattice.angle_bond_b,
        fallback_policy=cfg.three_body_angle.fallback.policy,
    )


def initial_state(cfg: SimulationConfig, lattice: HoneycombLattice):
    rng = np.random.default_rng(cfg.dynamics.seed)
    n = lattice.R0.shape[0]
    ic = cfg.initial_condition
    if ic.displacement_mode == "from_checkpoint" or ic.orientation_mode == "from_checkpoint":
        from .io import load_checkpoint

        if ic.checkpoint_path is None:
            raise ValueError("initial_condition.checkpoint_path is required for checkpoint initial state")
        ckpt = load_checkpoint(ic.checkpoint_path)
        u = ckpt["u"]
        theta = ckpt["theta"]
        rng.bit_generator.state = ast.literal_eval(ckpt["rng_state"])
        return np.ascontiguousarray(u), np.ascontiguousarray(theta), rng, ckpt["step"]
    if ic.displacement_mode == "zero":
        u = np.zeros((n, 2), dtype=np.float64)
    elif ic.displacement_mode == "gaussian":
        u = rng.normal(0.0, ic.displacement_std, size=(n, 2))
    elif ic.displacement_mode == "uniform":
        u = rng.uniform(-ic.displacement_amplitude, ic.displacement_amplitude, size=(n, 2))
    elif ic.displacement_mode == "sinusoidal":
        phase = 2.0 * np.pi * lattice.cell_m / max(lattice.nx, 1)
        u = np.column_stack((ic.displacement_amplitude * np.sin(phase), np.zeros(n)))
    else:
        raise ValueError(f"unsupported displacement_mode {ic.displacement_mode}")

    if ic.orientation_mode == "random_uniform":
        theta = rng.uniform(-np.pi, np.pi, size=n)
    elif ic.orientation_mode == "gaussian_about_angle":
        theta = rng.normal(ic.theta_mean, ic.theta_std, size=n)
    elif ic.orientation_mode == "three_state_random":
        states = ic.theta0 + np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
        theta = states[rng.integers(0, 3, size=n)] + rng.normal(0.0, ic.theta_noise, size=n)
    elif ic.orientation_mode == "single_domain":
        theta = np.full(n, ic.theta0, dtype=np.float64)
    elif ic.orientation_mode == "sinusoidal_modulation":
        phase = 2.0 * np.pi * lattice.cell_m / max(lattice.nx, 1)
        theta = ic.theta_mean + ic.theta_std * np.sin(phase)
    elif ic.orientation_mode == "two_sublattice_perfect":
        if ic.long_bond_direction not in {0, 1, 2}:
            raise ValueError("initial_condition.long_bond_direction must be 0, 1, or 2")
        b0 = int(np.flatnonzero(lattice.bond_kind == ic.long_bond_direction)[0])
        phi = float(np.arctan2(lattice.delta0[b0, 1], lattice.delta0[b0, 0]))
        theta = np.empty(n, dtype=np.float64)
        theta[lattice.sublattice == 0] = phi
        theta[lattice.sublattice == 1] = phi + np.pi
        if ic.orientation_noise > 0.0:
            theta += rng.normal(0.0, ic.orientation_noise, size=n)
    elif ic.orientation_mode in {
        "plaquette_crystal",
        "columnar_matching",
        "staggered_columnar_matching",
        "zigzag_columnar_matching",
        "staggered_columnar_p2_matching",
        "kinked_columnar_p4_matching",
        "random_loop_matching",
    }:
        from .candidates import apply_candidate_initial_condition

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
        theta = cand.theta
    else:
        raise ValueError(f"unsupported orientation_mode {ic.orientation_mode}")
    theta = (theta + np.pi) % (2.0 * np.pi) - np.pi
    return np.ascontiguousarray(u), np.ascontiguousarray(theta), rng, 0


def compute_backend(cfg: SimulationConfig):
    if cfg.performance.backend == "numba":
        from .numba_backend import compute_energy_force_torque_numba_wrapper

        return compute_energy_force_torque_numba_wrapper
    return compute_energy_force_torque


def diagnostic_values(lattice, u, theta, result):
    values = {
        key: float(result[key])
        for key in (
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
        )
    }
    values.update(force_torque_stats(result["force"], result["torque"]))
    for name in (
        "energy_angle_22_22",
        "energy_angle_11_22",
        "energy_angle_fallback",
        "count_angle_22_22",
        "count_angle_11_22",
        "count_angle_fallback",
        "mean_angle_weight_22_22",
        "mean_angle_weight_11_22",
        "mean_angle_weight_fallback",
        "energy_angle_22_22_weighted",
        "energy_angle_11_22_weighted",
        "energy_angle_fallback_weighted",
        "max_direct_angle_torque",
    ):
        if name in result:
            values[name] = float(result[name])
    values.update(order_parameters(theta))
    for name in ("W11", "W22", "W12", "Wmix", "r_eq", "bond_length", "bond_strain", "substrate_strain"):
        arr = result[name]
        values[f"{name}_mean"] = float(np.mean(arr))
        values[f"{name}_var"] = float(np.var(arr))
        values[f"{name}_max"] = float(np.max(arr))
    v1, v2, _ = local_valence(lattice.R0.shape[0], lattice.bond_i, lattice.bond_j, result["W11"], result["W22"])
    values["valence_1_mean"] = float(np.mean(v1))
    values["valence_1_var"] = float(np.var(v1))
    values["valence_2_mean"] = float(np.mean(v2))
    values["valence_2_var"] = float(np.var(v2))
    defect_1 = np.abs(v1 - 1.0) > 0.25
    defect_2 = np.abs(v2 - 2.0) > 0.5
    values["valence_1_defect_fraction"] = float(np.mean(defect_1))
    values["valence_2_defect_fraction"] = float(np.mean(defect_2))
    values["valence_defect_both_fraction"] = float(np.mean(defect_1 & defect_2))
    values["valence_defect_fraction"] = float(np.mean(defect_1 | defect_2))
    hard_v1, hard_v2, _ = local_valence(
        lattice.R0.shape[0],
        lattice.bond_i,
        lattice.bond_j,
        (result["W11"] >= 0.5).astype(np.float64),
        (result["W22"] >= 0.5).astype(np.float64),
    )
    hard_defect_1 = hard_v1 != 1.0
    hard_defect_2 = hard_v2 != 2.0
    values["valence_1_hard_degree_mean"] = float(np.mean(hard_v1))
    values["valence_2_hard_degree_mean"] = float(np.mean(hard_v2))
    values["valence_1_hard_defect_fraction"] = float(np.mean(hard_defect_1))
    values["valence_2_hard_defect_fraction"] = float(np.mean(hard_defect_2))
    values["valence_hard_defect_both_fraction"] = float(np.mean(hard_defect_1 & hard_defect_2))
    values["valence_hard_defect_fraction"] = float(np.mean(hard_defect_1 | hard_defect_2))
    if result["angle_cos"].size:
        angles = np.arccos(np.clip(result["angle_cos"], -1.0, 1.0))
        target = np.deg2rad(float(result["angle_theta0_deg"]))
        dev = angles - target
        values["mean_angle_deg"] = float(np.rad2deg(np.mean(angles)))
        values["rms_angle_deviation_deg"] = float(np.rad2deg(np.sqrt(np.mean(dev * dev))))
        values["max_angle_deviation_deg"] = float(np.rad2deg(np.max(np.abs(dev))))
        q = result["angle_distortion"]
        values["angle_distortion_mean"] = float(np.mean(q))
        values["angle_distortion_var"] = float(np.var(q))
        values["angle_distortion_max"] = float(np.max(q))
    else:
        values["mean_angle_deg"] = np.nan
        values["rms_angle_deviation_deg"] = np.nan
        values["max_angle_deviation_deg"] = np.nan
        values["angle_distortion_mean"] = np.nan
        values["angle_distortion_var"] = np.nan
        values["angle_distortion_max"] = np.nan
    if lattice.boundary == "periodic":
        _, _, peak = analyze_state(lattice, u, theta, result)
        values.update(peak)
        mo = compute_matching_order(lattice, result["W11"])
        for a in range(3):
            values[f"rho_matching_direction_{a}"] = float(mo.rho_direction[a])
            values[f"M_staggered_{a}"] = float(mo.m_staggered[a])
            values[f"S_matching_M{a}"] = float(mo.s_matching_m_points[a])
            values[f"Phi_period4_abs_normalized_{a}"] = float(mo.phi_period4_abs_normalized[a])
        values["Psi_gamma_real"] = float(np.real(mo.psi_gamma))
        values["Psi_gamma_imag"] = float(np.imag(mo.psi_gamma))
        values["Psi_gamma_abs"] = float(abs(mo.psi_gamma))
        values["M_staggered_max"] = float(mo.m_staggered_max)
        values["M_staggered_variant"] = float(mo.m_staggered_variant)
        values["M_period4_max"] = float(mo.m_period4_max)
        values["M_period4_variant"] = float(mo.m_period4_variant)
        values["M_period4_phase"] = float(mo.m_period4_phase)
        chain = analyze_22_chain_topology(lattice, result["W11"], result["W22"], result["W12"])
        values["fraction_nonparallel_22"] = float(chain.fraction_nonparallel_22)
        values["fraction_antiparallel_22"] = float(chain.fraction_antiparallel_22)
        values["mean_nonparallel_gap"] = float(chain.mean_nonparallel_gap)
        values["var_nonparallel_gap"] = float(chain.var_nonparallel_gap)
        values["fraction_gap2"] = float(chain.fraction_gap2)
        values["fraction_gap4"] = float(chain.fraction_gap4)
    return values


def structure_factor_values(lattice, u, theta, result):
    if lattice.boundary != "periodic":
        return None
    _, spectra, _ = analyze_state(lattice, u, theta, result)
    return spectra["psi_bond"]


def dry_run(cfg: SimulationConfig) -> dict[str, float]:
    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    u, theta, _, _ = initial_state(cfg, lattice)
    p = model_params_from_config(cfg)
    compute = compute_backend(cfg)
    angle_class = static_angle_class_from_config(cfg, lattice)
    result = compute(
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
    vals = diagnostic_values(lattice, u, theta, result)
    vals["suggested_dt"] = suggested_dt(
        cfg.dynamics.gamma_T,
        cfg.dynamics.gamma_R,
        p.k_p,
        p.k_s,
        max(p.epsilon_11, p.epsilon_22, p.epsilon_12, p.kappa_mix),
        min(p.sigma_1, p.sigma_2),
    )
    vals["k_angle_over_epsilon11"] = p.angle_k_angle / p.epsilon_11
    vals["k_angle_over_ks_a02"] = p.angle_k_angle / (p.k_s * cfg.lattice.a0 * cfg.lattice.a0)
    misfit_energy = p.k_s * (p.r11 - p.r22) * (p.r11 - p.r22)
    vals["k_angle_over_misfit_energy"] = p.angle_k_angle / misfit_energy if misfit_energy > 0 else np.inf
    return vals


def run_simulation(cfg: SimulationConfig):
    from .io import H5Writer

    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    u, theta, rng, start_step = initial_state(cfg, lattice)
    p = model_params_from_config(cfg)
    compute = compute_backend(cfg)
    angle_class = static_angle_class_from_config(cfg, lattice)
    if cfg.output.progress_every < 0:
        progress_every = 0
    elif cfg.output.progress_every == 0:
        progress_every = max(1, cfg.dynamics.n_steps // 10) if cfg.dynamics.n_steps > 0 else 1
    else:
        progress_every = cfg.output.progress_every
    with H5Writer(cfg.output.path, cfg, lattice, angle_class=angle_class) as writer:
        skip_initial_write = bool(cfg.output.resume and start_step > 0)
        for step in range(start_step, cfg.dynamics.n_steps + 1):
            result = compute(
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
            if progress_every and (
                step == start_step or step == cfg.dynamics.n_steps or (step - start_step) % progress_every == 0
            ):
                denom = max(cfg.dynamics.n_steps - start_step, 1)
                pct = 100.0 * (step - start_step) / denom
                print(
                    f"step {step}/{cfg.dynamics.n_steps} "
                    f"({pct:6.2f}%) energy={result['energy_total']:.12g}",
                    flush=True,
                )
            if step % cfg.output.diagnostics_every == 0 and not (skip_initial_write and step == start_step):
                writer.append_diagnostics(diagnostic_values(lattice, u, theta, result))
            if step % cfg.output.save_every == 0 and not (skip_initial_write and step == start_step):
                writer.append_state(step, step * cfg.dynamics.dt, u, theta)
            if (
                step % cfg.analysis.structure_factor_every == 0
                and not (skip_initial_write and step == start_step)
            ):
                spectrum = structure_factor_values(lattice, u, theta, result)
                if spectrum is not None:
                    writer.append_structure_factor(step, spectrum)
            if step % cfg.output.checkpoint_every == 0 and not (skip_initial_write and step == start_step):
                writer.write_checkpoint(step, u, theta, rng)
            if step == cfg.dynamics.n_steps:
                break
            old_e = result["energy_total"]
            euler_maruyama_step(
                u,
                theta,
                result["force"],
                result["torque"],
                cfg.dynamics.dt,
                cfg.dynamics.gamma_T,
                cfg.dynamics.gamma_R,
                cfg.dynamics.kBT,
                rng,
                cfg.dynamics.wrap_angles,
            )
            if cfg.dynamics.kBT == 0.0 and step == start_step:
                new_e = compute(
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
                )["energy_total"]
                if new_e > old_e + 1.0e-9:
                    print("warning: T=0 energy increased after one explicit Euler step; dt may be too large")
    return cfg.output.path
