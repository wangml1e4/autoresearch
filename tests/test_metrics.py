import json
import tempfile
import unittest
from pathlib import Path

from harness.metrics import compute_run_metrics, summarize_runs
from harness.schemas import TrainingResult


class MetricsExportTests(unittest.TestCase):
    def test_compute_run_metrics_includes_patch_cost_and_efficiency_fields(self):
        events = [
            {"event_type": "proposal", "data": {}},
            {"event_type": "llm_usage", "data": {"cost_estimate_usd": 0.004}},
            {"event_type": "patch_failed", "data": {"patch_attempts": 1}},
            {"event_type": "syntax_error", "data": {"patch_attempts": 1}},
            {"event_type": "patch_applied", "data": {"patch_attempts": 2}},
            {"event_type": "llm_usage", "data": {"cost_estimate_usd": 0.002}},
        ]
        results = [
            TrainingResult(
                experiment_id="dry001",
                val_bpb=1.001,
                peak_vram_mb=12288.0,
                num_steps=900,
                total_tokens_m=450.0,
                status="discard",
                gpu_minutes=2.0,
            ),
            TrainingResult(
                experiment_id="dry002",
                val_bpb=0.995,
                peak_vram_mb=12288.0,
                num_steps=940,
                total_tokens_m=480.0,
                status="keep",
                gpu_minutes=3.0,
            ),
        ]

        metrics = compute_run_metrics("baseline", 1, events, results)

        self.assertEqual(metrics["patch_failed_count"], 1)
        self.assertEqual(metrics["syntax_error_count"], 1)
        self.assertEqual(metrics["invalid_diff_rate"], 0.666667)
        self.assertEqual(metrics["token_cost_per_keep"], 0.006)
        self.assertEqual(metrics["gpu_minutes_per_keep"], 5.0)
        self.assertEqual(metrics["time_to_first_improvement"], 2)

    def test_summarize_runs_writes_json_markdown_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            run_dir = runs_dir / "baseline_seed1"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "method": "baseline",
                        "seed": 1,
                        "proposal_count": 8,
                        "executed_count": 8,
                        "dedup_rejected_count": 0,
                        "duplicate_proposal_rate": 0.0,
                        "keep_count": 2,
                        "discard_count": 5,
                        "crash_count": 1,
                        "patch_failed_count": 0,
                        "syntax_error_count": 0,
                        "invalid_diff_rate": 0.0,
                        "token_cost_per_keep": 0.0,
                        "gpu_minutes_per_keep": 0.0,
                        "time_to_first_improvement": 1,
                        "keep_ratio": 0.25,
                        "crash_rate": 0.125,
                        "best_val_bpb": 0.991,
                    }
                ),
                encoding="utf-8",
            )

            summary = summarize_runs(runs_dir)

            self.assertEqual(summary["run_count"], 1)
            self.assertTrue((runs_dir / "summary.json").exists())
            self.assertIn("| method | seed |", (runs_dir / "summary.md").read_text(encoding="utf-8"))
            csv_text = (runs_dir / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("method,seed,executed_count", csv_text)
            self.assertIn("invalid_diff_rate", csv_text)
            self.assertIn("baseline,1,8", csv_text)


if __name__ == "__main__":
    unittest.main()
