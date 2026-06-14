import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from honeycomb_dynamics.diagnostics import analyze_state
from honeycomb_dynamics.config import config_from_dict
from honeycomb_dynamics.lattice import build_honeycomb
from honeycomb_dynamics.simulation import model_params_from_config
from honeycomb_dynamics.model import compute_energy_force_torque


def main(path):
    with h5py.File(path, "r") as f:
        raw = f["meta/config_yaml"][()]
        cfg = config_from_dict(yaml.safe_load(raw.decode("utf-8") if isinstance(raw, bytes) else raw))
        bond_i = f["lattice/bond_i"][...]
        bond_j = f["lattice/bond_j"][...]
        delta0 = f["lattice/delta0"][...]
        u = f["trajectory/u"][-1]
        theta = f["trajectory/theta"][-1]
    lattice = build_honeycomb(cfg.lattice.nx, cfg.lattice.ny, cfg.lattice.a0, cfg.lattice.boundary)
    result = compute_energy_force_torque(u, theta, bond_i, bond_j, delta0, model_params_from_config(cfg))
    _, spectra, peak = analyze_state(lattice, u, theta, result)
    plt.figure(figsize=(6, 5))
    plt.imshow(np.fft.fftshift(spectra["psi_bond"]).T, origin="lower", aspect="auto")
    plt.colorbar(label="S(q)")
    plt.title(f"psi_bond, q={peak['q_peak']:.4g}, lambda={peak['wavelength']:.4g}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1])
