import tempfile
import unittest
from pathlib import Path

from harness.memory import MemoryStore
from harness.schemas import ExperimentSignature, MemoryItem, Proposal, TrainingResult


def make_item(experiment_id, target, mechanism, operation, decision="keep", tags=None):
    signature = ExperimentSignature(
        target=target,
        mechanism=mechanism,
        operation=operation,
        params={"value": 1},
        tags=tags or [target, mechanism],
    )
    proposal = Proposal(
        proposal_id=f"p-{experiment_id}",
        title=f"{mechanism} {operation}",
        rationale="deterministic test proposal",
        signature=signature,
        diff_summary="mock diff",
    )
    result = TrainingResult(
        experiment_id=experiment_id,
        val_bpb=0.99,
        peak_vram_mb=8192.0,
        num_steps=900,
        total_tokens_m=480.0,
        status=decision,
    )
    return MemoryItem(
        experiment_id=experiment_id,
        method="full_harness",
        seed=1,
        round_index=1,
        proposal=proposal,
        signature=signature,
        dedup_verdict=None,
        diff_summary="mock diff",
        result=result,
        decision=decision,
        tags=tags or [target, mechanism],
    )


class MemoryStoreTests(unittest.TestCase):
    def test_append_persist_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memories.jsonl"
            store = MemoryStore(path)
            store.append(make_item("dry001", "optimizer", "cosine_lr_decay", "add_schedule"))

            reloaded = MemoryStore(path)

            self.assertEqual(len(reloaded.items), 1)
            self.assertEqual(reloaded.items[0].experiment_id, "dry001")
            self.assertEqual(reloaded.items[0].signature.mechanism, "cosine_lr_decay")

    def test_retrieve_related_prefers_matching_mechanism(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memories.jsonl"
            store = MemoryStore(path)
            store.append(make_item("dry001", "attention", "local_attention", "simplify_pattern"))
            store.append(make_item("dry002", "optimizer", "cosine_lr_decay", "add_schedule"))

            query = ExperimentSignature(
                target="optimizer",
                mechanism="cosine_lr_decay",
                operation="add_schedule",
                params={"value": 2},
                tags=["optimizer", "cosine_lr_decay"],
            )
            matches = store.retrieve_related(query, limit=1)

            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].experiment_id, "dry002")

    def test_latest_returns_recent_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memories.jsonl"
            store = MemoryStore(path)
            store.append(make_item("dry001", "optimizer", "cosine_lr_decay", "add_schedule"))
            store.append(make_item("dry002", "model", "depth_scaling", "increase_depth"))

            latest = store.latest(limit=1)

            self.assertEqual(len(latest), 1)
            self.assertEqual(latest[0].experiment_id, "dry002")


if __name__ == "__main__":
    unittest.main()
