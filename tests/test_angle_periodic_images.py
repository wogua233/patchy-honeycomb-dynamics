import numpy as np

from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.model import compute_angle_energy_force


def test_angle_only_periodic_honeycomb_zero_energy_and_force():
    lat = build_honeycomb(4, 4, boundary="periodic")
    u = np.zeros_like(lat.R0)
    out = compute_angle_energy_force(
        u,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
        k_angle=2.0,
    )
    assert np.allclose(out["energy_angle"], 0.0, atol=1.0e-12)
    assert np.allclose(out["force"], 0.0, atol=1.0e-12)
    assert np.allclose(out["angle_cos"], -0.5, atol=1.0e-12)


def test_angle_periodic_finite_difference_across_images():
    lat = build_honeycomb(2, 2, boundary="periodic")
    rng = np.random.default_rng(11)
    u = rng.normal(0.0, 1.0e-3, size=lat.R0.shape)
    out = compute_angle_energy_force(
        u,
        lat.bond_i,
        lat.bond_j,
        lat.delta0,
        lat.angle_center,
        lat.angle_bond_a,
        lat.angle_sign_a,
        lat.angle_bond_b,
        lat.angle_sign_b,
        k_angle=1.3,
    )
    h = 1.0e-6
    idx = int(lat.angle_center[0])
    for comp in (0, 1):
        du = np.zeros_like(u)
        du[idx, comp] = h
        ep = compute_angle_energy_force(
            u + du,
            lat.bond_i,
            lat.bond_j,
            lat.delta0,
            lat.angle_center,
            lat.angle_bond_a,
            lat.angle_sign_a,
            lat.angle_bond_b,
            lat.angle_sign_b,
            k_angle=1.3,
        )["energy_angle"]
        em = compute_angle_energy_force(
            u - du,
            lat.bond_i,
            lat.bond_j,
            lat.delta0,
            lat.angle_center,
            lat.angle_bond_a,
            lat.angle_sign_a,
            lat.angle_bond_b,
            lat.angle_sign_b,
            k_angle=1.3,
        )["energy_angle"]
        fd = -(ep - em) / (2.0 * h)
        assert np.allclose(out["force"][idx, comp], fd, rtol=1.0e-6, atol=1.0e-8)
