import numpy as np

from honeycomb_dynamics.model import angle_triplet_energy_force


def _energy_from_positions(ri, rj, rk, k_angle):
    return angle_triplet_energy_force(rj - ri, rk - ri, k_angle).energy


def test_ideal_120_angle_energy_and_force_zero():
    a = np.array([1.0, 0.0])
    b = np.array([-0.5, np.sqrt(3.0) / 2.0])
    out = angle_triplet_energy_force(a, b, k_angle=2.0)
    assert np.allclose(out.energy, 0.0, atol=1.0e-14)
    assert np.allclose(out.force_center, 0.0, atol=1.0e-14)
    assert np.allclose(out.force_j, 0.0, atol=1.0e-14)
    assert np.allclose(out.force_k, 0.0, atol=1.0e-14)


def test_angle_triplet_force_matches_finite_difference():
    k_angle = 1.7
    ri = np.array([0.2, -0.1])
    rj = np.array([1.1, 0.25])
    rk = np.array([-0.35, 0.87])
    out = angle_triplet_energy_force(rj - ri, rk - ri, k_angle)
    forces = [out.force_center, out.force_j, out.force_k]
    positions = [ri, rj, rk]
    for h in (1.0e-4, 1.0e-5, 1.0e-6):
        for pidx in range(3):
            for comp in range(2):
                plus = [x.copy() for x in positions]
                minus = [x.copy() for x in positions]
                plus[pidx][comp] += h
                minus[pidx][comp] -= h
                ep = _energy_from_positions(*plus, k_angle)
                em = _energy_from_positions(*minus, k_angle)
                fd = -(ep - em) / (2.0 * h)
                assert np.allclose(forces[pidx][comp], fd, rtol=1.0e-6, atol=1.0e-8)


def test_angle_triplet_total_force_zero():
    out = angle_triplet_energy_force(np.array([0.8, 0.2]), np.array([-0.3, 1.1]), 3.0)
    assert np.allclose(out.force_center + out.force_j + out.force_k, 0.0, atol=1.0e-14)


def test_k_angle_zero_returns_zero_energy_and_forces():
    out = angle_triplet_energy_force(np.array([0.8, 0.2]), np.array([-0.3, 1.1]), 0.0)
    assert out.energy == 0.0
    assert np.allclose(out.force_center, 0.0)
    assert np.allclose(out.force_j, 0.0)
    assert np.allclose(out.force_k, 0.0)
