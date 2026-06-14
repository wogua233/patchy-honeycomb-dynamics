from __future__ import annotations

import argparse

import h5py
import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot active 2-2 graph used for loop analysis.")
    parser.add_argument("h5")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    with h5py.File(args.h5, "r") as f:
        r0 = f["lattice/R0"][...]
        u = f["trajectory/u"][-1]
        bi = f["lattice/bond_i"][...]
        bj = f["lattice/bond_j"][...]
        target = f["candidate/initial_target_bond_type"][...] if "candidate/initial_target_bond_type" in f else None
        degree = f["loop_analysis/degree"][...]
    xy = r0 + u
    fig, ax = plt.subplots(figsize=(7, 6))
    for b, (i, j) in enumerate(zip(bi, bj)):
        if target is not None and target[b] != 2:
            continue
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="tab:blue", lw=1.5, alpha=0.85)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=degree, s=28, cmap="magma", edgecolors="k", linewidths=0.25, zorder=3)
    ax.set_aspect("equal")
    ax.set_title("2-2 loop graph: point color is active degree")
    fig.colorbar(sc, ax=ax, label="degree")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    main()
