from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .schemas import TrainingResult


SUMMARY_FIELDS = [
    "method",
    "seed",
    "executed_count",
    "proposal_count",
    "dedup_rejected_count",
    "duplicate_proposal_rate",
    "patch_failed_count",
    "syntax_error_count",
    "invalid_diff_rate",
    "keep_ratio",
    "crash_rate",
    "token_cost_per_keep",
    "gpu_minutes_per_keep",
    "time_to_first_improvement",
    "best_val_bpb",
]


def compute_run_metrics(
    method: str,
    seed: int,
    events: list[dict[str, Any]],
    results: list[TrainingResult],
) -> dict[str, Any]:
    proposal_count = sum(1 for event in events if event["event_type"] == "proposal")
    dedup_rejected_count = sum(1 for event in events if event["event_type"] == "dedup_rejected")
    patch_failed_count = sum(1 for event in events if event["event_type"] == "patch_failed")
    syntax_error_count = sum(1 for event in events if event["event_type"] == "syntax_error")
    patch_applied_count = sum(1 for event in events if event["event_type"] == "patch_applied")
    patch_event_count = patch_failed_count + syntax_error_count + patch_applied_count
    keep_count = sum(1 for result in results if result.status == "keep")
    discard_count = sum(1 for result in results if result.status == "discard")
    crash_count = sum(1 for result in results if result.status == "crash")
    executed_count = len(results)
    non_crash_vals = [result.val_bpb for result in results if result.status != "crash"]
    token_cost = sum(
        float(event.get("data", {}).get("cost_estimate_usd", 0.0))
        for event in events
        if event["event_type"] == "llm_usage"
    )
    gpu_minutes = sum(result.gpu_minutes for result in results)
    time_to_first_improvement = next(
        (index for index, result in enumerate(results, start=1) if result.status == "keep"),
        None,
    )

    return {
        "method": method,
        "seed": seed,
        "proposal_count": proposal_count,
        "executed_count": executed_count,
        "dedup_rejected_count": dedup_rejected_count,
        "duplicate_proposal_rate": round(dedup_rejected_count / proposal_count, 6) if proposal_count else 0.0,
        "patch_failed_count": patch_failed_count,
        "syntax_error_count": syntax_error_count,
        "invalid_diff_rate": round((patch_failed_count + syntax_error_count) / patch_event_count, 6)
        if patch_event_count
        else 0.0,
        "keep_count": keep_count,
        "discard_count": discard_count,
        "crash_count": crash_count,
        "keep_ratio": round(keep_count / executed_count, 6) if executed_count else 0.0,
        "crash_rate": round(crash_count / executed_count, 6) if executed_count else 0.0,
        "token_cost_per_keep": round(token_cost / keep_count, 6) if keep_count else None,
        "gpu_minutes_per_keep": round(gpu_minutes / keep_count, 6) if keep_count else None,
        "time_to_first_improvement": time_to_first_improvement,
        "best_val_bpb": min(non_crash_vals) if non_crash_vals else None,
    }


def summarize_runs(runs_dir: str | Path) -> dict[str, Any]:
    root = Path(runs_dir)
    runs = []
    for metrics_path in sorted(root.glob("*_seed*/metrics.json")):
        runs.append(json.loads(metrics_path.read_text(encoding="utf-8")))

    executed_total = sum(run["executed_count"] for run in runs)
    rejected_total = sum(run["dedup_rejected_count"] for run in runs)
    best_values = [run["best_val_bpb"] for run in runs if run["best_val_bpb"] is not None]
    summary = {
        "run_count": len(runs),
        "executed_total": executed_total,
        "dedup_rejected_total": rejected_total,
        "best_val_bpb": min(best_values) if best_values else None,
        "runs": runs,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown_summary(root / "summary.md", runs)
    _write_csv_summary(root / "summary.csv", runs)
    return summary


def _write_markdown_summary(path: Path, runs: list[dict[str, Any]]) -> None:
    header = "| " + " | ".join(SUMMARY_FIELDS) + " |"
    separator = "| " + " | ".join("---" for _ in SUMMARY_FIELDS) + " |"
    rows = [header, separator]
    for run in runs:
        rows.append("| " + " | ".join(_format_value(run.get(field)) for field in SUMMARY_FIELDS) + " |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_csv_summary(path: Path, runs: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            writer.writerow({field: run.get(field) for field in SUMMARY_FIELDS})


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)
