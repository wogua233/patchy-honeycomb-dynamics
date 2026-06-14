import numpy as np

from honeycomb_dynamics.integrator import euler_maruyama_step
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import ModelParams, compute_energy_force_torque


def test_zero_temperature_energy_descent_with_angle_potential():
    lat = build_honeycomb(3, 3)
    rng = np.random.default_rng(19)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    theta = rng.uniform(-np.pi, np.pi, size=lat.R0.shape[0])
    p = ModelParams(k_s=2.0, k_p=0.5, angle_enabled=True, angle_k_angle=0.5)
    energies = []
    for _ in range(20):
        out = compute_energy_force_torque(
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
        energies.append(out["energy_total"])
        euler_maruyama_step(u, theta, out["force"], out["torque"], 1.0e-6, 1.0, 10.0, 0.0, rng)
    assert np.all(np.diff(energies) <= 1.0e-10)
