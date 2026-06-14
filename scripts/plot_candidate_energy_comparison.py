from __future__ import annotations

import argparse
import csv

import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot per-particle candidate energies from compare-candidates CSV.")
    parser.add_argument("csv")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    labels = [f"{r['candidate_type']}:{r['candidate_variant']}" for r in rows]
    energies = [float(r["energy_full_total"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: energies[i])
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(rows)), 4))
    ax.bar(range(len(rows)), [energies[i] for i in order], color="tab:gray")
    ax.set_xticks(range(len(rows)), [labels[i] for i in order], rotation=45, ha="right")
    ax.set_ylabel("energy per particle")
    ax.set_title("candidate energy comparison")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=200)
    else:
        plt.show()


if __name__ == "__main__":
    main()
