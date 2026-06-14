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


if __name__ == "__main__":
    main()
