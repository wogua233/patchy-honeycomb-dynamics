import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml

from honeycomb_dynamics.config import load_config
from honeycomb_dynamics.model import pair_energy_force_torque
from honeycomb_dynamics.simulation import model_params_from_config


def _local_minima(Z):
    minima = []
    nx, ny = Z.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            patch = Z[i - 1 : i + 2, j - 1 : j + 2]
            if Z[i, j] == np.min(patch) and np.count_nonzero(patch == Z[i, j]) == 1:
                minima.append((i, j, Z[i, j]))
    return minima


def _hessian(Z, i, j, h):
    dxx = (Z[i + 1, j] - 2.0 * Z[i, j] + Z[i - 1, j]) / (h * h)
    dyy = (Z[i, j + 1] - 2.0 * Z[i, j] + Z[i, j - 1]) / (h * h)
    dxy = (Z[i + 1, j + 1] - Z[i + 1, j - 1] - Z[i - 1, j + 1] + Z[i - 1, j - 1]) / (4.0 * h * h)
    return np.linalg.eigvalsh(np.array([[dxx, dxy], [dxy, dyy]]))


def landscape(params, radius, n=181):
    theta = np.linspace(-np.pi, np.pi, n, endpoint=False)
    Z = np.empty((n, n), dtype=np.float64)
    W11 = np.empty_like(Z)
    W22 = np.empty_like(Z)
    W12 = np.empty_like(Z)
    delta = np.array([radius, 0.0])
    for i, ti in enumerate(theta):
        for j, tj in enumerate(theta):
            out = pair_energy_force_torque(delta, ti, tj, params)
            Z[i, j] = out.energy_total
            W11[i, j] = out.W11
            W22[i, j] = out.W22
            W12[i, j] = out.W12
    return theta, Z, W11, W22, W12


def classify(w11, w22, w12):
    if w11 > 0.5 and w11 >= w22 and w11 >= w12:
        return "1-1"
    if w22 > 0.5 and w22 >= w11 and w22 >= w12:
        return "2-2"
    if w12 > 0.5:
        return "1-2"
    return "unmatched"


def main(config_path):
    cfg = load_config(config_path)
    p = model_params_from_config(cfg)
    radii = [p.r11, cfg.lattice.a0, p.r22]
    fig, axes = plt.subplots(len(radii), 4, figsize=(14, 10), constrained_layout=True)
    for row, radius in enumerate(radii):
        theta, Z, W11, W22, W12 = landscape(p, radius)
        h = theta[1] - theta[0]
        mins = _local_minima(Z)
        print(f"r={radius:.6g}: {len(mins)} local minima")
        for i, j, val in sorted(mins, key=lambda item: item[2])[:12]:
            eig = _hessian(Z, i, j, h)
            kind = classify(W11[i, j], W22[i, j], W12[i, j])
            print(
                f"  theta_i={theta[i]: .4f}, theta_j={theta[j]: .4f}, "
                f"E={val: .6g}, kind={kind}, eig={eig}"
            )
        for ax, data, title in zip(
            axes[row],
            (Z, W11, W22, W12),
            (f"energy r={radius:.3g}", "W11", "W22", "W12"),
        ):
            im = ax.imshow(data.T, origin="lower", extent=(-np.pi, np.pi, -np.pi, np.pi), aspect="auto")
            ax.set_title(title)
            ax.set_xlabel("theta_i")
            ax.set_ylabel("theta_j")
            fig.colorbar(im, ax=ax)
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/plot_pair_orientation_landscape.py configs/default.yaml")
    main(sys.argv[1])
