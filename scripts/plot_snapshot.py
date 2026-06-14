import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from honeycomb_dynamics.config import config_from_dict
from honeycomb_dynamics.model import compute_energy_force_torque
from honeycomb_dynamics.simulation import model_params_from_config


def main(path, color_by=None):
    with h5py.File(path, "r") as f:
        R0 = f["lattice/R0"][...]
        bond_i = f["lattice/bond_i"][...]
        bond_j = f["lattice/bond_j"][...]
        delta0 = f["lattice/delta0"][...]
        angle_arrays = None
        if "lattice/angle_center" in f:
            angle_arrays = (
                f["lattice/angle_center"][...],
                f["lattice/angle_bond_a"][...],
                f["lattice/angle_sign_a"][...],
                f["lattice/angle_bond_b"][...],
                f["lattice/angle_sign_b"][...],
            )
        raw_cfg = f["meta/config_yaml"][()]
        cfg = config_from_dict(yaml.safe_load(raw_cfg.decode("utf-8") if isinstance(raw_cfg, bytes) else raw_cfg))
        u = f["trajectory/u"][-1]
        theta = f["trajectory/theta"][-1]
    r = R0 + u
    if angle_arrays is None:
        result = compute_energy_force_torque(u, theta, bond_i, bond_j, delta0, model_params_from_config(cfg))
    else:
        result = compute_energy_force_torque(
            u, theta, bond_i, bond_j, delta0, model_params_from_config(cfg), *angle_arrays
        )
    plt.figure(figsize=(6, 6))
    ax = plt.gca()
    for b in range(len(bond_i)):
        i = int(bond_i[b])
        end = r[i] + delta0[b] + u[int(bond_j[b])] - u[i]
        w11 = result["W11"][b]
        w22 = result["W22"][b]
        w12 = result["W12"][b]
        wmix = result["Wmix"][b]
        if wmix > 0.2:
            color = "magenta"
            style = "--"
            weight = wmix
        elif w11 > 0.5 and w11 >= w22 and w11 >= w12:
            color = "crimson"
            style = "-"
            weight = w11
        elif w22 > 0.5 and w22 >= w11 and w22 >= w12:
            color = "tab:blue"
            style = "-"
            weight = w22
        elif w12 > 0.5:
            color = "orange"
            style = ":"
            weight = w12
        else:
            color = "0.75"
            style = "-"
            weight = max(w11, w22, w12)
        ax.plot(
            [r[i, 0], end[0]],
            [r[i, 1], end[1]],
            color=color,
            linestyle=style,
            linewidth=0.4 + 2.0 * weight,
            alpha=0.8,
            zorder=1,
        )
    black_arrow_length = 0.45
    blue_arrow_length = 0.85
    if color_by == "angle_rms_per_center" and result["angle_distortion"].size:
        colors = np.sqrt(result["angle_distortion"])
        scatter = plt.scatter(r[:, 0], r[:, 1], s=12, c=colors, cmap="viridis", zorder=2)
        plt.colorbar(scatter, ax=ax, label="sqrt(<(cos theta - cos theta0)^2>)")
    else:
        plt.scatter(r[:, 0], r[:, 1], s=8, c="0.25", zorder=2)
    plt.quiver(
        r[:, 0],
        r[:, 1],
        black_arrow_length * np.cos(theta),
        black_arrow_length * np.sin(theta),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="black",
        width=0.003,
        zorder=3,
    )
    for offset in (2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        shifted = theta + offset
        plt.quiver(
            r[:, 0],
            r[:, 1],
            blue_arrow_length * np.cos(shifted),
            blue_arrow_length * np.sin(shifted),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="tab:blue",
            width=0.004,
            headwidth=0.0,
            headlength=0.0,
            headaxislength=3.2,
            alpha=0.9,
            zorder=3,
        )
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
