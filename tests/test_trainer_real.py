import sys
import tempfile
import unittest
from pathlib import Path

from harness.schemas import ExperimentSignature, Proposal
from harness.trainer_real import RealTrainer


def _proposal() -> Proposal:
    return Proposal(
        proposal_id="p001",
        title="Real trainer smoke",
        rationale="Exercise the real trainer wrapper.",
        signature=ExperimentSignature(
            target="optimizer",
            mechanism="real_trainer",
            operation="parse_summary",
            params={},
            tags=["trainer"],
        ),
        diff_summary="No patch.",
    )


class RealTrainerTests(unittest.TestCase):
    def test_runs_command_captures_logs_and_parses_training_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            run_dir = root / "run"
            workspace.mkdir()
            run_dir.mkdir()
            (workspace / "train.py").write_text(
                "\n".join(
                    [
                        "import sys",
                        "print('training started')",
                        "print('warning line', file=sys.stderr)",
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
            trainer = RealTrainer(
                workspace=workspace,
                run_dir=run_dir,
                timeout_seconds=5.0,
                command=[sys.executable, "train.py"],
            )

            result = trainer.run(_proposal(), experiment_id="real001", best_val_bpb=1.0)

            self.assertEqual(result.status, "keep")
            self.assertEqual(result.val_bpb, 0.9979)
            self.assertEqual(result.peak_vram_mb, 45060.2)
            self.assertEqual(result.total_tokens_m, 499.6)
            self.assertEqual(result.num_steps, 953)
            self.assertGreater(result.gpu_minutes, 0.0)
            self.assertIn("training started", (run_dir / "trainer_logs" / "real001.stdout.log").read_text(encoding="utf-8"))
            self.assertIn("warning line", (run_dir / "trainer_logs" / "real001.stderr.log").read_text(encoding="utf-8"))

    def test_timeout_returns_crash_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            run_dir = root / "run"
            workspace.mkdir()
            run_dir.mkdir()
            (workspace / "train.py").write_text(
                "import time\nprint('before sleep')\ntime.sleep(2)\n",
                encoding="utf-8",
            )
            trainer = RealTrainer(
                workspace=workspace,
                run_dir=run_dir,
                timeout_seconds=0.2,
                command=[sys.executable, "train.py"],
            )

            result = trainer.run(_proposal(), experiment_id="real002", best_val_bpb=1.0)

            self.assertEqual(result.status, "crash")
            self.assertEqual(result.failure_reason, "trainer_timeout")
            self.assertEqual(result.val_bpb, 1.0)
            self.assertGreater(result.gpu_minutes, 0.0)


if __name__ == "__main__":
    unittest.main()
