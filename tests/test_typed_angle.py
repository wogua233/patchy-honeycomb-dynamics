from __future__ import annotations

import numpy as np

from honeycomb_dynamics.candidates import (
    build_kinked_columnar_p4_matching,
    build_staggered_columnar_p2_matching,
    columnar_matching,
    plaquette_matching,
    random_loop_matching,
)
from honeycomb_dynamics.integrator import euler_maruyama_step
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import (
    ANGLE_MODE_DYNAMIC_SOFT,
    ANGLE_MODE_STATIC,
    ModelParams,
    angle_class_counts,
    angle_class_from_target,
    compute_energy_force_torque,
)
from honeycomb_dynamics.numba_backend import compute_energy_force_torque_numba_wrapper


def _angle_only_params(**kwargs):
    data = dict(
        k_s=0.0,
        k_p=0.0,
        epsilon_11=0.0,
        epsilon_22=0.0,
        epsilon_12=0.0,
        kappa_mix=0.0,
        angle_enabled=True,
        angle_k_angle=1.7,
        angle_theta0_deg=120.0,
    )
    data.update(kwargs)
    return ModelParams(**data)


def _compute(lat, u, theta, p, angle_class=None):
    return compute_energy_force_torque(
        u,
        theta,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        p,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
        angle_class,
    )


def test_static_angle_class_counts_for_perfect_matching():
    lat = build_honeycomb(6, 6)
    cand = columnar_matching(lat, 0)
    cls = angle_class_from_target(cand.bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
    counts = angle_class_counts(cls)
    n = lat.R0.shape[0]
    assert counts["count_angle_22_22"] == n
    assert counts["count_angle_11_22"] == 2 * n
    assert counts["count_angle_fallback"] == 0
    assert len(cls) == 3 * n


def test_static_angle_class_counts_for_candidate_families():
    cases = [
        (build_honeycomb(6, 6), lambda lat: plaquette_matching(lat, 0)),
        (build_honeycomb(6, 6), lambda lat: columnar_matching(lat, 1)),
        (build_honeycomb(6, 6), lambda lat: build_staggered_columnar_p2_matching(lat, 2, 1)),
        (build_honeycomb(12, 12), lambda lat: build_kinked_columnar_p4_matching(lat, 0, 3)),
        (build_honeycomb(6, 6), lambda lat: random_loop_matching(lat, seed=10, attempts=20, target_flips=5)),
    ]
    for lat, build in cases:
        cand = build(lat)
        cls = angle_class_from_target(cand.bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
        counts = angle_class_counts(cls)
        n = lat.R0.shape[0]
        assert counts["count_angle_22_22"] == n
        assert counts["count_angle_11_22"] == 2 * n
        assert counts["count_angle_fallback"] == 0
        assert len(cls) == 3 * n


def test_static_equal_parameters_recover_uniform():
    lat = build_honeycomb(4, 4)
    rng = np.random.default_rng(1)
    u = rng.normal(0.0, 0.01, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    cand = columnar_matching(lat, 0)
    cls = angle_class_from_target(cand.bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
    uniform = _angle_only_params(angle_mode="uniform", angle_k_angle=2.3, angle_theta0_deg=117.0)
    static = _angle_only_params(
        angle_mode=ANGLE_MODE_STATIC,
        angle_k_angle=2.3,
        angle_theta0_deg=117.0,
        angle_22_22_k_angle=2.3,
        angle_22_22_theta0_deg=117.0,
        angle_11_22_k_angle=2.3,
        angle_11_22_theta0_deg=117.0,
        angle_fallback_k_angle=2.3,
        angle_fallback_theta0_deg=117.0,
    )
    a = _compute(lat, u, theta, uniform)
    b = _compute(lat, u, theta, static, cls)
    assert np.isclose(a["energy_angle"], b["energy_angle"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["force"], b["force"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["torque"], b["torque"], rtol=1.0e-12, atol=1.0e-12)


def test_static_force_matches_finite_difference_and_no_torque():
    lat = build_honeycomb(3, 3)
    rng = np.random.default_rng(2)
    u = rng.normal(0.0, 0.02, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    cand = plaquette_matching(lat, 0)
    cls = angle_class_from_target(cand.bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
    p = _angle_only_params(
        angle_mode=ANGLE_MODE_STATIC,
        angle_22_22_k_angle=0.7,
        angle_22_22_theta0_deg=118.0,
        angle_11_22_k_angle=2.1,
        angle_11_22_theta0_deg=123.0,
        angle_fallback_k_angle=1.3,
        angle_fallback_theta0_deg=120.0,
    )
    out = _compute(lat, u, theta, p, cls)
    eps = 1.0e-6
    for i in range(lat.R0.shape[0]):
        for d in range(2):
            up = u.copy()
            um = u.copy()
            up[i, d] += eps
            um[i, d] -= eps
            ep = _compute(lat, up, theta, p, cls)["energy_angle"]
            em = _compute(lat, um, theta, p, cls)["energy_angle"]
            fd_force = -(ep - em) / (2.0 * eps)
            assert np.isclose(out["force"][i, d], fd_force, rtol=2.0e-5, atol=2.0e-6)
    assert np.allclose(out["torque"], 0.0, atol=1.0e-14)
    assert np.allclose(np.sum(out["force"], axis=0), 0.0, atol=1.0e-12)


def test_dynamic_equal_potential_recovers_uniform_and_zero_torque():
    lat = build_honeycomb(3, 3)
    rng = np.random.default_rng(3)
    u = rng.normal(0.0, 0.015, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    uniform = _angle_only_params(angle_mode="uniform", angle_k_angle=1.4, angle_theta0_deg=121.0)
    dynamic = _angle_only_params(
        angle_mode=ANGLE_MODE_DYNAMIC_SOFT,
        angle_k_angle=1.4,
        angle_theta0_deg=121.0,
        angle_22_22_k_angle=1.4,
        angle_22_22_theta0_deg=121.0,
        angle_11_22_k_angle=1.4,
        angle_11_22_theta0_deg=121.0,
        angle_fallback_k_angle=1.4,
        angle_fallback_theta0_deg=121.0,
        angle_soft_beta=8.0,
        angle_soft_w_reference=0.4,
    )
    a = _compute(lat, u, theta, uniform)
    b = _compute(lat, u, theta, dynamic)
    assert np.isclose(a["energy_angle"], b["energy_angle"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(a["force"], b["force"], rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(b["torque"], 0.0, atol=1.0e-12)
    assert b["max_direct_angle_torque"] == 0.0


def test_dynamic_force_and_torque_match_finite_difference():
    lat = build_honeycomb(2, 2)
    rng = np.random.default_rng(4)
    u = rng.normal(0.0, 0.02, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = _angle_only_params(
        angle_mode=ANGLE_MODE_DYNAMIC_SOFT,
        angle_22_22_k_angle=0.4,
        angle_22_22_theta0_deg=116.0,
        angle_11_22_k_angle=2.2,
        angle_11_22_theta0_deg=124.0,
        angle_fallback_k_angle=1.1,
        angle_fallback_theta0_deg=120.0,
        angle_soft_beta=5.0,
        angle_soft_w_reference=0.35,
    )
    out = _compute(lat, u, theta, p)
    eps = 1.0e-6
    for i in range(lat.R0.shape[0]):
        for d in range(2):
            up = u.copy()
            um = u.copy()
            up[i, d] += eps
            um[i, d] -= eps
            ep = _compute(lat, up, theta, p)["energy_angle"]
            em = _compute(lat, um, theta, p)["energy_angle"]
            fd_force = -(ep - em) / (2.0 * eps)
            assert np.isclose(out["force"][i, d], fd_force, rtol=5.0e-5, atol=5.0e-6)
    for i in range(lat.R0.shape[0]):
        tp = theta.copy()
        tm = theta.copy()
        tp[i] += eps
        tm[i] -= eps
        ep = _compute(lat, u, tp, p)["energy_angle"]
        em = _compute(lat, u, tm, p)["energy_angle"]
        fd_torque = -(ep - em) / (2.0 * eps)
        assert np.isclose(out["torque"][i], fd_torque, rtol=5.0e-5, atol=5.0e-6)
    assert np.allclose(np.sum(out["force"], axis=0), 0.0, atol=1.0e-12)


def test_typed_modes_numpy_numba_wrapper_consistency():
    lat = build_honeycomb(3, 3)
    rng = np.random.default_rng(5)
    u = rng.normal(0.0, 0.01, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    cand = plaquette_matching(lat, 0)
    cls = angle_class_from_target(cand.bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
    static = _angle_only_params(
        angle_mode=ANGLE_MODE_STATIC,
        angle_22_22_k_angle=0.9,
        angle_11_22_k_angle=1.8,
        angle_fallback_k_angle=1.1,
    )
    dynamic = _angle_only_params(
        angle_mode=ANGLE_MODE_DYNAMIC_SOFT,
        angle_22_22_k_angle=0.9,
        angle_11_22_k_angle=1.8,
        angle_fallback_k_angle=1.1,
    )
    for p, angle_class in ((static, cls), (dynamic, None)):
        a = _compute(lat, u, theta, p, angle_class)
        b = compute_energy_force_torque_numba_wrapper(
            u,
            theta,
            lat.bond_i,
            lat.bond_j,
            lat.delta0,
            p,
            lat.angle_center,
            lat.angle_bond_a,
            lat.angle_sign_a,
            lat.angle_bond_b,
            lat.angle_sign_b,
            angle_class,
        )
        assert np.isclose(a["energy_total"], b["energy_total"], rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(a["force"], b["force"], rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(a["torque"], b["torque"], rtol=1.0e-12, atol=1.0e-12)
        for key in (
            "energy_angle",
            "energy_angle_22_22",
            "energy_angle_11_22",
            "energy_angle_fallback",
            "energy_angle_22_22_weighted",
            "energy_angle_11_22_weighted",
            "energy_angle_fallback_weighted",
            "mean_angle_weight_22_22",
            "mean_angle_weight_11_22",
            "mean_angle_weight_fallback",
            "max_direct_angle_torque",
        ):
            if key in a and key in b:
                assert np.isclose(a[key], b[key], rtol=1.0e-12, atol=1.0e-12, equal_nan=True)


def _deterministic_typed_trajectory(lat, p, dt, total_time, angle_class=None):
    rng = np.random.default_rng(44)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    thermal_rng = np.random.default_rng(1)
    n_steps = int(round(total_time / dt))
    for _ in range(n_steps):
        out = _compute(lat, u, theta, p, angle_class)
        euler_maruyama_step(u, theta, out["force"], out["torque"], dt, 1.0, 5.0, 0.0, thermal_rng)
    return u, theta


def _state_distance(a, b):
    du = np.linalg.norm(a[0] - b[0])
    dtheta = (a[1] - b[1] + np.pi) % (2.0 * np.pi) - np.pi
    return float(du + np.linalg.norm(dtheta))


def test_typed_modes_dt_convergence_smoke():
    lat = build_honeycomb(3, 3)
    cls = angle_class_from_target(columnar_matching(lat, 0).bond_type_target, lat.angle_bond_a, lat.angle_bond_b)
    base = dict(
        k_s=2.0,
        k_p=0.5,
        epsilon_11=0.2,
        epsilon_22=0.3,
        epsilon_12=0.1,
        kappa_mix=0.0,
        angle_enabled=True,
        angle_k_angle=0.5,
    )
    static = ModelParams(
        **base,
        angle_mode=ANGLE_MODE_STATIC,
        angle_22_22_k_angle=0.2,
        angle_11_22_k_angle=0.5,
        angle_fallback_k_angle=0.5,
    )
    dynamic = ModelParams(
        **base,
        angle_mode=ANGLE_MODE_DYNAMIC_SOFT,
        angle_22_22_k_angle=0.2,
        angle_11_22_k_angle=0.5,
        angle_fallback_k_angle=0.5,
        angle_soft_beta=4.0,
    )
    for p, angle_class in ((static, cls), (dynamic, None)):
        states = [
            _deterministic_typed_trajectory(lat, p, dt, 2.0e-4, angle_class)
            for dt in (1.0e-5, 5.0e-6, 2.5e-6)
        ]
        coarse = _state_distance(states[0], states[1])
        fine = _state_distance(states[1], states[2])
        assert fine < 0.7 * coarse
