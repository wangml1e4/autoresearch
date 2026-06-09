import json
import tempfile
import unittest
from pathlib import Path

from harness.metrics import summarize_runs


class MetricsExportTests(unittest.TestCase):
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
            self.assertIn("baseline,1,8", csv_text)


if __name__ == "__main__":
    unittest.main()
