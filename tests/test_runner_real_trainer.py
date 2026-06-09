import json
import sys
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig
from harness.runner import HarnessRunner


class HarnessRunnerRealTrainerTests(unittest.TestCase):
    def test_runner_uses_real_trainer_when_dry_run_is_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text(
                "\n".join(
                    [
                        "print('real trainer run')",
                        "print('---')",
                        "print('val_bpb:          0.997900')",
                        "print('peak_vram_mb:     45060.2')",
                        "print('total_tokens_M:   499.6')",
                        "print('num_steps:        953')",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["baseline"],
                seeds=[1],
                rounds_per_episode=1,
                dry_run=False,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
                trainer_timeout_seconds=5.0,
                trainer_command=[sys.executable, "train.py"],
            )

            metrics = HarnessRunner(config).run_all()

            run_dir = root / "runs" / "baseline_seed1"
            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            training_event = [event for event in events if event["event_type"] == "training_result"][0]
            self.assertEqual(metrics[0]["best_val_bpb"], 0.9979)
            self.assertEqual(training_event["data"]["num_steps"], 953)
            self.assertEqual(training_event["data"]["total_tokens_m"], 499.6)
            self.assertGreater(training_event["data"]["gpu_minutes"], 0.0)
            self.assertIn(
                "real trainer run",
                (run_dir / "trainer_logs" / "dry001.stdout.log").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
