import json
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig
from harness.llm_client import LLMClientError
from harness.runner import HarnessRunner
from harness.schemas import ExperimentSignature, Proposal


class FakeDeepSeekAgent:
    def __init__(self):
        self.last_metadata = {}
        self.last_patch_metadata = {}

    def propose(self, index, method, related_memory):
        self.last_metadata = {
            "model": "deepseek-v4-flash",
            "attempts": 1,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            "latency_ms": 12.5,
            "cost_estimate_usd": 0.001,
        }
        signature = ExperimentSignature(
            target="optimizer",
            mechanism="adam_beta2",
            operation="tune_beta2",
            params={"beta2": 0.95},
            tags=["optimizer", "adamw"],
        )
        return Proposal(
            proposal_id=f"p{index + 1:03d}",
            title="Tune Adam beta2",
            rationale="DeepSeek fake proposal.",
            signature=signature,
            diff_summary="Set AdamW beta2 to 0.95.",
        )

    def generate_patch(self, proposal, workspace):
        self.last_patch_metadata = {
            "model": "deepseek-v4-flash",
            "attempts": 1,
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            },
            "latency_ms": 20.0,
            "cost_estimate_usd": 0.002,
        }
        return """--- train.py
+++ train.py
@@ -1 +1 @@
-print('source train file')
+print('patched train file')
"""


class FailingPatchAgent(FakeDeepSeekAgent):
    def generate_patch(self, proposal, workspace):
        return """--- prepare.py
+++ prepare.py
@@ -1 +1 @@
-print('prepare')
+print('changed')
"""


class TimeoutPatchAgent(FakeDeepSeekAgent):
    def generate_patch(self, proposal, workspace):
        raise LLMClientError("DeepSeek request timed out")


class TrainerThatMustNotRun:
    def run(self, proposal, experiment_id, best_val_bpb):
        raise AssertionError("trainer should not run after patch failure")


class RunnerDeepSeekModeTests(unittest.TestCase):
    def test_runner_applies_generated_patch_and_records_llm_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["baseline"],
                seeds=[1],
                rounds_per_episode=1,
                dry_run=True,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
                agent_mode="deepseek",
                model="deepseek-v4-flash",
            )

            HarnessRunner(config, agent=FakeDeepSeekAgent()).run_all()

            run_dir = root / "runs" / "baseline_seed1"
            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            llm_events = [event for event in events if event["event_type"] == "llm_usage"]
            self.assertEqual(len(llm_events), 2)
            self.assertEqual(llm_events[0]["data"]["usage"]["total_tokens"], 15)
            self.assertEqual(llm_events[0]["data"]["cost_estimate_usd"], 0.001)
            self.assertEqual(llm_events[1]["data"]["phase"], "patch_generation")
            patch_events = [event for event in events if event["event_type"] == "patch_applied"]
            self.assertEqual(len(patch_events), 1)
            self.assertEqual(patch_events[0]["data"]["changed_files"], ["train.py"])
            self.assertEqual((run_dir / "workspace" / "train.py").read_text(encoding="utf-8"), "print('patched train file')\n")
            self.assertTrue((run_dir / "patches" / "round_001.diff").exists())

    def test_runner_records_patch_failure_and_skips_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            (source / "prepare.py").write_text("print('prepare')\n", encoding="utf-8")
            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["baseline"],
                seeds=[1],
                rounds_per_episode=1,
                dry_run=True,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
                agent_mode="deepseek",
                model="deepseek-v4-flash",
            )

            HarnessRunner(config, agent=FailingPatchAgent(), trainer=TrainerThatMustNotRun()).run_all()

            run_dir = root / "runs" / "baseline_seed1"
            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            patch_events = [event for event in events if event["event_type"] == "patch_failed"]
            self.assertEqual(len(patch_events), 1)
            self.assertIn("only train.py", patch_events[0]["message"])
            training_events = [event for event in events if event["event_type"] == "training_result"]
            self.assertEqual(training_events[0]["data"]["status"], "crash")
            self.assertEqual(training_events[0]["data"]["failure_reason"], "patch_failed")
            self.assertEqual((run_dir / "workspace" / "prepare.py").read_text(encoding="utf-8"), "print('prepare')\n")

    def test_runner_records_patch_generation_timeout_and_skips_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["baseline"],
                seeds=[1],
                rounds_per_episode=1,
                dry_run=True,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
                agent_mode="deepseek",
                model="deepseek-v4-flash",
            )

            HarnessRunner(config, agent=TimeoutPatchAgent(), trainer=TrainerThatMustNotRun()).run_all()

            run_dir = root / "runs" / "baseline_seed1"
            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            patch_events = [event for event in events if event["event_type"] == "patch_failed"]
            self.assertEqual(len(patch_events), 1)
            self.assertIn("patch generation failed", patch_events[0]["message"])
            self.assertIn("timed out", patch_events[0]["message"])
            training_events = [event for event in events if event["event_type"] == "training_result"]
            self.assertEqual(training_events[0]["data"]["status"], "crash")
            self.assertEqual(training_events[0]["data"]["failure_reason"], "patch_failed")
            self.assertEqual((run_dir / "workspace" / "train.py").read_text(encoding="utf-8"), "print('source train file')\n")


if __name__ == "__main__":
    unittest.main()
