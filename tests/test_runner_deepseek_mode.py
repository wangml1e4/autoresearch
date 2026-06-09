import json
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig
from harness.runner import HarnessRunner
from harness.schemas import ExperimentSignature, Proposal


class FakeDeepSeekAgent:
    def __init__(self):
        self.last_metadata = {}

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


class RunnerDeepSeekModeTests(unittest.TestCase):
    def test_runner_records_llm_usage_event_for_deepseek_agent(self):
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

            events = [
                json.loads(line)
                for line in (root / "runs" / "baseline_seed1" / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            llm_events = [event for event in events if event["event_type"] == "llm_usage"]
            self.assertEqual(len(llm_events), 1)
            self.assertEqual(llm_events[0]["data"]["usage"]["total_tokens"], 15)
            self.assertEqual(llm_events[0]["data"]["cost_estimate_usd"], 0.001)


if __name__ == "__main__":
    unittest.main()
