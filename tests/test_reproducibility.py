import numpy as np

from honeycomb_dynamics.config import SimulationConfig
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.simulation import initial_state


def test_initial_state_reproducible_by_seed():
    cfg = SimulationConfig()
    cfg.lattice.nx = 3
    cfg.lattice.ny = 3
    lat = build_honeycomb(3, 3)
    u1, t1, _, _ = initial_state(cfg, lat)
    u2, t2, _, _ = initial_state(cfg, lat)
    assert np.array_equal(u1, u2)
    assert np.array_equal(t1, t2)
