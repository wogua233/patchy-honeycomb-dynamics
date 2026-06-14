import numpy as np

from honeycomb_dynamics.model import ModelParams, pair_energy_force_torque


def test_pair_torque_matches_finite_difference():
    p = ModelParams(k_s=5.0, k_p=0.0, epsilon_11=0.9, epsilon_22=1.5, epsilon_12=0.35)
    delta = np.array([0.77, 0.52])
    ti = 0.23
    tj = -2.0
    out = pair_energy_force_torque(delta, ti, tj, p)
    for h in (1.0e-4, 1.0e-5, 1.0e-6):
        fd_i = -(
            pair_energy_force_torque(delta, ti + h, tj, p).energy_total
            - pair_energy_force_torque(delta, ti - h, tj, p).energy_total
        ) / (2.0 * h)
        fd_j = -(
            pair_energy_force_torque(delta, ti, tj + h, p).energy_total
            - pair_energy_force_torque(delta, ti, tj - h, p).energy_total
        ) / (2.0 * h)
        assert np.allclose(out.torque_i, fd_i, rtol=1.0e-6, atol=1.0e-8)
        assert np.allclose(out.torque_j, fd_j, rtol=1.0e-6, atol=1.0e-8)
