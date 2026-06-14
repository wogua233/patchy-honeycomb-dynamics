from __future__ import annotations

import argparse

import h5py
import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot face-resolved hex plaquette order P_hex.")
    parser.add_argument("h5")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    with h5py.File(args.h5, "r") as f:
        centers = f["lattice/face_centers"][...]
        phex = f["hex_order/P_hex"][...]
        colors = f["lattice/face_colors"][...]
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(centers[:, 0], centers[:, 1], c=phex, s=70, cmap="viridis", edgecolors="k", linewidths=0.25)
    for c in range(3):
        pts = centers[colors == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=10, label=f"color {c}")
    ax.set_aspect("equal")
    ax.set_title("hex plaquette order P_hex")
    ax.legend(loc="best")
    fig.colorbar(sc, ax=ax, label="P_hex")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    main()
