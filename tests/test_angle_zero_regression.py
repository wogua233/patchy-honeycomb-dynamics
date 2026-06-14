import numpy as np

from honeycomb_dynamics.integrator import euler_maruyama_step
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque


def test_k_angle_zero_matches_patch_model_energy_force_torque_and_step():
    lat = build_honeycomb(3, 3)
    rng = np.random.default_rng(15)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = ModelParams(angle_enabled=True, angle_k_angle=0.0)
    no_angle = compute_energy_force_torque(u, theta, lat.bond_i, lat.bond_j, lat.delta0, p)
    with_angle_arrays = compute_energy_force_torque(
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
    )
    for key in ("energy_total", "energy_elastic", "energy_patch", "energy_pinning"):
        assert np.array_equal(np.asarray(no_angle[key]), np.asarray(with_angle_arrays[key]))
    assert with_angle_arrays["energy_angle"] == 0.0
    assert np.array_equal(no_angle["force"], with_angle_arrays["force"])
    assert np.array_equal(no_angle["torque"], with_angle_arrays["torque"])

    u0 = u.copy()
    t0 = theta.copy()
    u1 = u.copy()
    t1 = theta.copy()
    rng0 = np.random.default_rng(20)
    rng1 = np.random.default_rng(20)
    euler_maruyama_step(u0, t0, no_angle["force"], no_angle["torque"], 1.0e-5, 1.0, 10.0, 0.0, rng0)
    euler_maruyama_step(
        u1, t1, with_angle_arrays["force"], with_angle_arrays["torque"], 1.0e-5, 1.0, 10.0, 0.0, rng1
    )
    assert np.array_equal(u0, u1)
    assert np.array_equal(t0, t1)
