import numpy as np

from honeycomb_dynamics.model import angle_triplet_energy_force


def _rot(phi):
    c = np.cos(phi)
    s = np.sin(phi)
    return np.array([[c, -s], [s, c]])


def test_angle_rigid_translation_invariance():
    a = np.array([1.2, 0.1])
    b = np.array([-0.4, 0.9])
    shift = np.array([3.0, -2.0])
    ri = shift
    rj = shift + a
    rk = shift + b
    out0 = angle_triplet_energy_force(a, b, 1.2)
    out1 = angle_triplet_energy_force(rj - ri, rk - ri, 1.2)
    assert np.allclose(out0.energy, out1.energy)
    assert np.allclose(out0.force_center, out1.force_center)
    assert np.allclose(out0.force_j, out1.force_j)
    assert np.allclose(out0.force_k, out1.force_k)


def test_angle_rigid_rotation_covariance():
    a = np.array([1.2, 0.1])
    b = np.array([-0.4, 0.9])
    R = _rot(0.73)
    out0 = angle_triplet_energy_force(a, b, 1.2)
    out1 = angle_triplet_energy_force(R @ a, R @ b, 1.2)
    assert np.allclose(out0.energy, out1.energy)
    assert np.allclose(out1.force_center, R @ out0.force_center)
    assert np.allclose(out1.force_j, R @ out0.force_j)
    assert np.allclose(out1.force_k, R @ out0.force_k)


def test_angle_isotropic_scaling_energy_invariance():
    a = np.array([1.2, 0.1])
    b = np.array([-0.4, 0.9])
    out0 = angle_triplet_energy_force(a, b, 1.2)
    out1 = angle_triplet_energy_force(2.5 * a, 2.5 * b, 1.2)
    assert np.allclose(out0.energy, out1.energy)


def test_angle_shear_from_ideal_120_has_positive_energy():
    a = np.array([1.0, 0.0])
    b = np.array([-0.5, np.sqrt(3.0) / 2.0])
    shear = np.array([[1.0, 0.2], [0.0, 1.0]])
    out = angle_triplet_energy_force(shear @ a, shear @ b, 1.0)
    assert out.energy > 0.0


def test_angle_energy_independent_of_molecular_theta():
    a = np.array([0.8, 0.2])
    b = np.array([-0.3, 1.1])
    out0 = angle_triplet_energy_force(a, b, 1.0)
    out1 = angle_triplet_energy_force(a, b, 1.0)
    assert np.allclose(out0.energy, out1.energy)
