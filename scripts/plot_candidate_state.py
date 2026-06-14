from __future__ import annotations

import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot a plaquette/columnar/random matching candidate state.")
    parser.add_argument("h5")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    with h5py.File(args.h5, "r") as f:
        r0 = f["lattice/R0"][...]
        u = f["trajectory/u"][-1]
        theta = f["trajectory/theta"][-1]
        bi = f["lattice/bond_i"][...]
        bj = f["lattice/bond_j"][...]
        target = f["candidate/initial_target_bond_type"][...]
    xy = r0 + u
    fig, ax = plt.subplots(figsize=(7, 6))
    for b, (i, j) in enumerate(zip(bi, bj)):
        color = "tab:red" if target[b] == 1 else "tab:blue"
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=color, lw=1.2, alpha=0.75)
    ax.scatter(xy[:, 0], xy[:, 1], s=16, c="k", zorder=3)
    scale = 0.18
    ax.quiver(xy[:, 0], xy[:, 1], scale * np.cos(theta), scale * np.sin(theta), angles="xy", scale_units="xy", scale=1)
    ax.set_aspect("equal")
    ax.set_title("candidate target: red=1-1, blue=2-2")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    main()
