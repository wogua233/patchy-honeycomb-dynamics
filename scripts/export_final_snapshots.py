from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _run_index_name(run_id: str) -> str:
    match = re.search(r"(\d{6})(?!.*\d)", str(run_id))
    if match:
        return f"{match.group(1)}.png"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id)).strip("_")
    return f"{safe}.png"


def _resolve_h5_path(raw_path: str, project_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _draw_frame(
    ax,
    R0: np.ndarray,
    u_frame: np.ndarray,
    theta_frame: np.ndarray,
    step: int,
    time: float,
    title_extra: str,
    black_arrow_length: float,
    blue_arrow_length: float,
):
    r = R0 + u_frame
    ax.scatter(r[:, 0], r[:, 1], s=8, c="0.25", zorder=2)
    ax.quiver(
        r[:, 0],
        r[:, 1],
        black_arrow_length * np.cos(theta_frame),
        black_arrow_length * np.sin(theta_frame),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="black",
        width=0.003,
        zorder=3,
    )
    for offset in (2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        shifted = theta_frame + offset
        ax.quiver(
            r[:, 0],
            r[:, 1],
            blue_arrow_length * np.cos(shifted),
            blue_arrow_length * np.sin(shifted),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="tab:blue",
            width=0.004,
            headwidth=2.0,
            headlength=2.5,
            headaxislength=2.2,
            alpha=0.9,
            zorder=3,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title_extra}\nfinal step={step}, time={time:.6g}", fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def export_snapshot(
    h5_path: Path,
    output_path: Path,
    title_extra: str,
    *,
    dpi: int,
    figsize: float,
    black_arrow_length: float,
    blue_arrow_length: float,
) -> None:
    with h5py.File(h5_path, "r") as f:
        n_frames = int(f["trajectory/u"].shape[0])
        if n_frames <= 0:
            raise ValueError("HDF5 file contains no saved trajectory frames")
        R0 = f["lattice/R0"][...]
        u_frame = f["trajectory/u"][-1]
        theta_frame = f["trajectory/theta"][-1]
        step = int(f["trajectory/step"][-1])
        time = float(f["trajectory/time"][-1])

    fig, ax = plt.subplots(figsize=(figsize, figsize))
    _draw_frame(
        ax,
        R0,
        u_frame,
        theta_frame,
        step,
        time,
        title_extra,
        black_arrow_length,
        blue_arrow_length,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export final-frame PNG snapshots for all HDF5 files listed in a scan manifest."
    )
    parser.add_argument("manifest", help="Scan manifest CSV, e.g. runs/.../manifests/*.csv")
    parser.add_argument(
        "--output-dir",
        default="results/final_snapshots_uniform_dynamics_r11_r22_kangle_kBT",
        help="Directory for PNG snapshots.",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root used to resolve relative output_h5 paths in the manifest.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG files.")
    parser.add_argument("--limit", type=int, help="Only process the first N rows, useful for smoke tests.")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--figsize", type=float, default=6.5)
    parser.add_argument("--black-arrow-length", type=float, default=0.35)
    parser.add_argument("--blue-arrow-length", type=float, default=0.65)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit is not None:
        rows = rows[: max(0, args.limit)]

    report_path = output_dir / "export_report.csv"
    report_rows: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        run_id = row.get("run_id", f"row_{idx:06d}")
        h5_raw = row.get("output_h5") or row.get("h5_path")
        if not h5_raw:
            report_rows.append({"run_id": run_id, "status": "failed", "message": "missing output_h5 column"})
            continue
        h5_path = _resolve_h5_path(h5_raw, project_root)
        png_path = output_dir / _run_index_name(run_id)
        if png_path.exists() and not args.overwrite:
            report_rows.append({"run_id": run_id, "status": "skipped", "message": "png exists", "png_path": str(png_path)})
            continue
        if not h5_path.exists():
            report_rows.append(
                {"run_id": run_id, "status": "failed", "message": f"missing h5: {h5_path}", "png_path": str(png_path)}
            )
            continue
        title_parts = [run_id]
        for name in ("r11", "r22", "k_angle", "kBT"):
            if row.get(name) not in ("", None):
                title_parts.append(f"{name}={row[name]}")
        try:
            export_snapshot(
                h5_path,
                png_path,
                ", ".join(title_parts),
                dpi=args.dpi,
                figsize=args.figsize,
                black_arrow_length=args.black_arrow_length,
                blue_arrow_length=args.blue_arrow_length,
            )
            report_rows.append({"run_id": run_id, "status": "done", "message": "", "png_path": str(png_path)})
            print(f"[{idx + 1}/{len(rows)}] wrote {png_path}")
        except Exception as exc:  # noqa: BLE001 - keep batch export running.
            report_rows.append({"run_id": run_id, "status": "failed", "message": repr(exc), "png_path": str(png_path)})
            print(f"[{idx + 1}/{len(rows)}] failed {run_id}: {exc}")

    fieldnames = ["run_id", "status", "message", "png_path"]
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)
    done = sum(1 for r in report_rows if r["status"] == "done")
    skipped = sum(1 for r in report_rows if r["status"] == "skipped")
    failed = sum(1 for r in report_rows if r["status"] == "failed")
    print(f"done={done} skipped={skipped} failed={failed}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
