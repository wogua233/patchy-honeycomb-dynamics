from __future__ import annotations

import argparse
import csv
import json
import runpy
import sys
from pathlib import Path

import h5py

from .config import load_config
from .simulation import dry_run, run_simulation


def analyze_h5(path: str):
    with h5py.File(path, "r") as f:
        diag = f["diagnostics"]
        out = {}
        for key in diag.keys():
            data = diag[key][...]
            if data.size:
                out[key] = float(data[-1])
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="honeycomb_dynamics")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "dry-run", "scan"):
        p = sub.add_parser(name)
        p.add_argument("config")
    p = sub.add_parser("analyze")
    p.add_argument("h5")
    p = sub.add_parser("build-candidate")
    p.add_argument("config")
    p = sub.add_parser("relax")
    p.add_argument("config")
    p = sub.add_parser("analyze-hex")
    p.add_argument("h5")
    p.add_argument("--json", dest="json_path")
    p = sub.add_parser("compare-candidates")
    p.add_argument("config")
    p = sub.add_parser("scan-hex")
    p.add_argument("config")
    p = sub.add_parser("make-scan")
    p.add_argument("design")
    for name in ("scan-candidates", "scan-dynamics"):
        p = sub.add_parser(name)
        p.add_argument("design")
        p.add_argument("--execute", action="store_true")
        p.add_argument("--max-rows", type=int)
        p.add_argument("--retry-failed", action="store_true")
        p.add_argument("--analysis-stride", type=int, default=1)
    p = sub.add_parser("run-manifest-row")
    p.add_argument("manifest")
    p.add_argument("row", type=int)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--local-output")
    p.add_argument("--force", action="store_true")
    p.add_argument("--analysis-stride", type=int, default=1)
    p.add_argument("--analysis-tail-fraction", type=float, default=0.2)
    p = sub.add_parser("analyze-trajectory-phase")
    p.add_argument("h5")
    p.add_argument("--csv")
    p.add_argument("--json", dest="json_path")
    p.add_argument("--frame-stride", type=int, default=1)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--tail-fraction", type=float, default=0.2)
    p.add_argument("--write-h5", action="store_true")
    p = sub.add_parser("aggregate-scan")
    p.add_argument("manifest")
    p.add_argument("--output-csv")
    p = sub.add_parser("classify-scan")
    p.add_argument("manifest")
    p.add_argument("--output-csv")
    p = sub.add_parser("write-slurm-templates")
    p.add_argument("output_dir")
    p.add_argument("--partition", default="CPU-cluster")
    p.add_argument("--conda-env", default="TuringModel")
    p.add_argument("--conda-sh", default="~/miniconda3/etc/profile.d/conda.sh")
    p.add_argument("--project-path", default=".")
    p.add_argument("--mem", default="4G")
    p.add_argument("--time", default="12:00:00")
    p.add_argument("--concurrency", type=int)
    p = sub.add_parser("plot-phase")
    p.add_argument("summary_csv")
    p.add_argument("--x", required=True)
    p.add_argument("--y", required=True)
    p.add_argument("--value", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        cfg = load_config(args.config)
        path = run_simulation(cfg)
        print(path)
        if cfg.output.open_visualization_after_run:
            script = Path(__file__).resolve().parents[2] / "scripts" / "view_trajectory.py"
            old_argv = sys.argv[:]
            try:
                sys.argv = [str(script), path]
                runpy.run_path(str(script), run_name="__main__")
            finally:
                sys.argv = old_argv
    elif args.cmd == "dry-run":
        cfg = load_config(args.config)
        for key, value in dry_run(cfg).items():
            print(f"{key}: {value}")
    elif args.cmd == "analyze":
        for key, value in analyze_h5(args.h5).items():
            print(f"{key}: {value}")
    elif args.cmd == "scan":
        from .scan import run_scan

        print(run_scan(args.config))
    elif args.cmd == "build-candidate":
        from .candidate_workflow import build_candidate

        print(build_candidate(args.config))
    elif args.cmd == "relax":
        from .candidate_workflow import relax_candidate

        print(relax_candidate(args.config))
    elif args.cmd == "analyze-hex":
        from .candidate_workflow import analyze_hex_h5

        out = analyze_hex_h5(args.h5, args.json_path)
        print(json.dumps(out, indent=2))
    elif args.cmd in {"compare-candidates", "scan-hex"}:
        from .candidate_workflow import compare_candidates

        print(compare_candidates(args.config))
    elif args.cmd == "make-scan":
        from .phase_scan import make_scan

        print(make_scan(args.design))
    elif args.cmd in {"scan-candidates", "scan-dynamics"}:
        from .phase_scan import make_scan, run_manifest_all

        manifest = make_scan(args.design)
        print(manifest)
        if args.execute:
            for output in run_manifest_all(
                manifest,
                max_rows=args.max_rows,
                retry_failed=args.retry_failed,
                analysis_stride=args.analysis_stride,
            ):
                print(output)
    elif args.cmd == "run-manifest-row":
        from .phase_scan import run_manifest_row

        print(
            run_manifest_row(
                args.manifest,
                args.row,
                retry_failed=args.retry_failed,
                local_output=args.local_output,
                force=args.force,
                analysis_stride=args.analysis_stride,
                analysis_tail_fraction=args.analysis_tail_fraction,
            )
        )
    elif args.cmd == "analyze-trajectory-phase":
        from .phase_scan import analyze_trajectory_phase

        print(
            json.dumps(
                analyze_trajectory_phase(
                    args.h5,
                    output_csv=args.csv,
                    output_json=args.json_path,
                    frame_stride=args.frame_stride,
                    max_frames=args.max_frames,
                    tail_fraction=args.tail_fraction,
                    write_h5=args.write_h5,
                ),
                indent=2,
            )
        )
    elif args.cmd == "aggregate-scan":
        from .phase_scan import aggregate_scan

        print(aggregate_scan(args.manifest, args.output_csv))
    elif args.cmd == "classify-scan":
        from .phase_scan import classify_scan

        print(classify_scan(args.manifest, args.output_csv))
    elif args.cmd == "write-slurm-templates":
        from .phase_scan import write_slurm_templates

        print(
            write_slurm_templates(
                args.output_dir,
                partition=args.partition,
                conda_env=args.conda_env,
                conda_sh=args.conda_sh,
                project_path=args.project_path,
                mem=args.mem,
                time=args.time,
                concurrency=args.concurrency,
            )
        )
    elif args.cmd == "plot-phase":
        from .phase_scan import plot_phase

        print(plot_phase(args.summary_csv, args.x, args.y, args.value, args.output))


if __name__ == "__main__":
    main()
