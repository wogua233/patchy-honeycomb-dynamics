import numpy as np

from honeycomb_dynamics.model import ModelParams, pair_energy_force_torque, patch_vectors


def energy(delta, ti, tj, p):
    return pair_energy_force_torque(delta, ti, tj, p).energy_total


def test_patch_geometry_unit_angles_and_rotation_covariance():
    theta = 0.37
    m, _ = patch_vectors(theta)
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    dots = [float(m[i] @ m[(i + 1) % 3]) for i in range(3)]
    assert np.allclose(dots, -0.5)

    angle = -0.83
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    m_rot, _ = patch_vectors(theta + angle)
    assert np.allclose(m_rot, m @ R.T)


def test_ideal_11_and_22_energy_length_order():
    p = ModelParams(k_s=4.0, k_p=0.0, epsilon_11=1.0, epsilon_22=1.7, epsilon_12=0.5)
    out11 = pair_energy_force_torque(np.array([p.r11, 0.0]), 0.0, np.pi, p)
    assert out11.W11 > 0.999
    assert out11.W22 < 1.0e-5
    assert np.allclose(out11.force_on_i[0], 0.0, atol=1.0e-8)
    assert np.allclose(out11.energy_total, -p.epsilon_11, atol=1.0e-5)

    out22 = pair_energy_force_torque(np.array([p.r22, 0.0]), -2.0 * np.pi / 3.0, np.pi / 3.0, p)
    assert out22.W22 > 0.999
    assert out22.W11 < 1.0e-5
    assert np.allclose(out22.force_on_i[0], 0.0, atol=1.0e-8)
    assert np.allclose(out22.energy_total, -p.epsilon_22, atol=1.0e-5)

    assert out22.energy_total < out11.energy_total < 0.0
    assert p.r11 > p.r0 > p.r22 > 0.0


def test_heterotypic_12_facing_is_not_local_minimum():
    p = ModelParams(k_s=4.0, k_p=0.0, epsilon_11=1.0, epsilon_22=1.6, epsilon_12=0.8)
    center = energy(np.array([p.r0, 0.0]), 0.0, np.pi / 3.0, p)
    out = pair_energy_force_torque(np.array([p.r0, 0.0]), 0.0, np.pi / 3.0, p)
    assert out.W12 > 0.99
    assert out.W11 < 1.0e-5
    assert out.W22 < 1.0e-5
    assert center > -p.epsilon_11

    vals = []
    for dti in (-0.04, 0.0, 0.04):
        for dtj in (-0.04, 0.0, 0.04):
            if dti == 0.0 and dtj == 0.0:
                continue
            vals.append(energy(np.array([p.r0, 0.0]), dti, np.pi / 3.0 + dtj, p))
    assert min(vals) < center


def test_pair_force_matches_finite_difference():
    p = ModelParams(k_s=4.0, k_p=0.0, epsilon_11=0.8, epsilon_22=1.4, epsilon_12=0.45)
    delta = np.array([0.91, -0.27])
    ti = 0.4
    tj = -1.1
    analytic = pair_energy_force_torque(delta, ti, tj, p).force_on_i
    for h in (1.0e-4, 1.0e-5, 1.0e-6):
        fd = np.zeros(2)
        for k in range(2):
            d = np.zeros(2)
            d[k] = h
            fd[k] = (energy(delta + d, ti, tj, p) - energy(delta - d, ti, tj, p)) / (2.0 * h)
        assert np.allclose(analytic, fd, rtol=1.0e-6, atol=1.0e-8)


def test_pair_reversal_invariance():
    p = ModelParams()
    delta = np.array([0.94, 0.33])
    ti = 0.8
    tj = -1.4
    a = pair_energy_force_torque(delta, ti, tj, p)
    b = pair_energy_force_torque(-delta, tj, ti, p)
    assert np.allclose(a.energy_total, b.energy_total)
    assert np.allclose([a.W11, a.W22, a.W12], [b.W11, b.W22, b.W12])
    assert np.allclose(a.force_on_i, -b.force_on_i)
    assert np.allclose(a.torque_i, b.torque_j)
    assert np.allclose(a.torque_j, b.torque_i)
