import json
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig
from harness.runner import HarnessRunner
from harness.schemas import ExperimentSignature, Proposal


class HeartbeatCaptureAgent:
    def __init__(self):
        self.contexts = []

    def propose(self, index, method, related_memory):
        self.contexts.append(list(related_memory))
        signature = ExperimentSignature(
            target="optimizer",
            mechanism="heartbeat_probe",
            operation=f"try_{index}",
            params={"index": index},
            tags=["heartbeat"],
        )
        return Proposal(
            proposal_id=f"p{index + 1:03d}",
            title=f"Heartbeat probe {index}",
            rationale="Capture proposal context.",
            signature=signature,
            diff_summary="No patch in dry-run heartbeat context test.",
        )


class HarnessRunnerDryRunTests(unittest.TestCase):
    def test_runner_creates_five_method_artifacts_without_modifying_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            original_train = "print('source train file')\n"
            (source / "train.py").write_text(original_train, encoding="utf-8")
            (source / "README.md").write_text("# fake autoresearch\n", encoding="utf-8")
            (source / "program.md").write_text("# fake program\n", encoding="utf-8")

            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["baseline", "memory", "dedup", "heartbeat", "full_harness"],
                seeds=[1],
                rounds_per_episode=8,
                dry_run=True,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
            )

            run_metrics = HarnessRunner(config).run_all()

            self.assertEqual(len(run_metrics), 5)
            self.assertEqual((source / "train.py").read_text(encoding="utf-8"), original_train)

            expected_files = {
                "config.json",
                "results.tsv",
                "proposals.jsonl",
                "memories.jsonl",
                "heartbeat.md",
                "events.jsonl",
                "metrics.json",
            }
            for slug in ["baseline", "memory", "dedup", "heartbeat", "full_harness"]:
                run_dir = root / "runs" / f"{slug}_seed1"
                self.assertTrue(run_dir.exists(), slug)
                self.assertTrue((run_dir / "workspace" / "train.py").exists(), slug)
                self.assertTrue(expected_files.issubset({path.name for path in run_dir.iterdir()}), slug)
                metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["method"], slug)
                self.assertEqual(metrics["executed_count"], 8)
                self.assertIn("duplicate_proposal_rate", metrics)
                self.assertIn("keep_ratio", metrics)
                self.assertIn("crash_rate", metrics)

            dedup_metrics = json.loads((root / "runs" / "dedup_seed1" / "metrics.json").read_text(encoding="utf-8"))
            full_metrics = json.loads((root / "runs" / "full_harness_seed1" / "metrics.json").read_text(encoding="utf-8"))
            self.assertGreater(dedup_metrics["dedup_rejected_count"], 0)
            self.assertGreater(full_metrics["dedup_rejected_count"], 0)

            heartbeat_text = (root / "runs" / "heartbeat_seed1" / "heartbeat.md").read_text(encoding="utf-8")
            self.assertIn("Current beliefs:", heartbeat_text)

            baseline_results = (root / "runs" / "baseline_seed1" / "results.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(baseline_results[0], "commit\tval_bpb\tmemory_gb\tstatus\tdescription")
            self.assertEqual(len(baseline_results), 9)

            memory_proposals = [
                json.loads(line)
                for line in (root / "runs" / "memory_seed1" / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(memory_proposals[1]["proposal"]["title"], "Increase model depth")
            self.assertEqual(memory_proposals[1]["memory_context_count"], 0)
            self.assertGreater(memory_proposals[3]["memory_context_count"], 0)

    def test_runner_refuses_to_overwrite_existing_run_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            run_dir = root / "runs" / "baseline_seed1"
            run_dir.mkdir(parents=True)
            marker = run_dir / "marker.txt"
            marker.write_text("keep me\n", encoding="utf-8")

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
            )

            with self.assertRaises(FileExistsError):
                HarnessRunner(config).run_all()

            self.assertEqual(marker.read_text(encoding="utf-8"), "keep me\n")

    def test_runner_overwrites_existing_run_when_config_allows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            run_dir = root / "runs" / "baseline_seed1"
            run_dir.mkdir(parents=True)
            (run_dir / "marker.txt").write_text("replace me\n", encoding="utf-8")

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
                overwrite_runs=True,
            )

            HarnessRunner(config).run_all()

            self.assertFalse((run_dir / "marker.txt").exists())
            self.assertTrue((run_dir / "results.tsv").exists())

    def test_heartbeat_summary_is_injected_into_next_proposal_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "autoresearch"
            source.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            config = ExperimentConfig(
                source_autoresearch_path=source,
                runs_dir=root / "runs",
                methods=["heartbeat"],
                seeds=[1],
                rounds_per_episode=2,
                dry_run=True,
                heartbeat_period=5,
                heartbeat_consecutive_discards=3,
                reject_near_duplicates=True,
            )
            agent = HeartbeatCaptureAgent()

            HarnessRunner(config, agent=agent).run_all()

            self.assertEqual(agent.contexts[0], [])
            heartbeat_items = [
                item
                for item in agent.contexts[1]
                if isinstance(item, dict) and "heartbeat_summary" in item
            ]
            self.assertEqual(len(heartbeat_items), 1)
            self.assertIn("Heartbeat round 1", heartbeat_items[0]["heartbeat_summary"])


if __name__ == "__main__":
    unittest.main()
