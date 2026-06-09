from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import ExperimentConfig
from .metrics import summarize_runs
from .runner import HarnessRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="execute dry-run harness episodes")
    run_parser.add_argument("--config", required=True, help="path to dry-run config json")
    run_parser.add_argument("--overwrite", action="store_true", help="replace existing run directories")

    summarize_parser = subparsers.add_parser("summarize", help="aggregate run metrics")
    summarize_parser.add_argument("--runs-dir", required=True, help="path to runs directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        config = ExperimentConfig.load(args.config)
        if args.overwrite:
            config = replace(config, overwrite_runs=True)
        metrics = HarnessRunner(config).run_all()
        print(json.dumps({"run_count": len(metrics), "runs_dir": str(config.runs_dir)}, sort_keys=True))
        return 0

    if args.command == "summarize":
        summary = summarize_runs(Path(args.runs_dir))
        print(json.dumps({"run_count": summary["run_count"], "executed_total": summary["executed_total"]}, sort_keys=True))
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
