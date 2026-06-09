# Harness Dry-Run Experiment Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic dry-run harness that runs Baseline, +Memory, +Dedup, +Heartbeat, and Full Harness comparisons for the AutoResearch paper project without GPU training, network calls, or edits to the upstream `autoresearch/` checkout.

**Architecture:** The root repository owns a small Python package named `harness`. The package copies `autoresearch/` into per-run workspaces, drives deterministic mock proposals and mock training results, applies method-specific memory/dedup/heartbeat controls, and writes auditable artifacts under `runs/`. All behavior uses the Python standard library and is verified with `unittest`.

**Tech Stack:** Python 3.10+ standard library, dataclasses, argparse, JSON/JSONL/TSV files, unittest.

---

## Scope Check

The approved spec covers one subsystem: the Phase A deterministic dry-run harness. This plan intentionally excludes DeepSeek API calls, real `uv run train.py`, GPU scheduling, real patch application, plotting, and paper result generation.

## File Structure

- Create `harness/__init__.py`: package marker and exported version.
- Create `harness/schemas.py`: JSON-serializable dataclasses shared by all components.
- Create `harness/dedup.py`: structured signature dedup classifier.
- Create `harness/memory.py`: append-only JSONL memory store plus retrieval.
- Create `harness/heartbeat.py`: deterministic heartbeat trigger and summary renderer.
- Create `harness/methods.py`: five method configurations and control switches.
- Create `harness/agent_mock.py`: deterministic mock proposal source.
- Create `harness/trainer_mock.py`: deterministic mock training result mapper.
- Create `harness/sandbox.py`: per-run workspace copy from `autoresearch/`.
- Create `harness/metrics.py`: run and cross-run metrics helpers.
- Create `harness/config.py`: config loading and path resolution.
- Create `harness/runner.py`: episode orchestration and artifact writing.
- Create `harness/cli.py`: `run` and `summarize` commands.
- Create `configs/dry_run_5_methods.json`: default five-method dry-run config.
- Create `tests/test_dedup.py`: exact, near, related, and novel dedup tests.
- Create `tests/test_memory.py`: append, reload, and retrieval tests.
- Create `tests/test_heartbeat.py`: new-best, crash, periodic, and discard-trigger tests.
- Create `tests/test_mock_components.py`: deterministic proposal and training tests.
- Create `tests/test_runner_dry_run.py`: end-to-end five-method artifact test.
- Create `.gitignore`: ignore generated dry-run output and Python/macOS cache files.

## Task 1: Dedup Core And Shared Schemas

**Files:**
- Create: `tests/test_dedup.py`
- Create: `harness/__init__.py`
- Create: `harness/schemas.py`
- Create: `harness/dedup.py`

- [ ] **Step 1: Write the failing dedup tests**

Create `tests/test_dedup.py` with this exact content:

```python
import unittest

from harness.dedup import DedupStore
from harness.schemas import ExperimentSignature


def signature(target, mechanism, operation, params=None):
    return ExperimentSignature(
        target=target,
        mechanism=mechanism,
        operation=operation,
        params=params or {},
        tags=[target, mechanism],
    )


class DedupStoreTests(unittest.TestCase):
    def test_exact_duplicate_is_rejected(self):
        store = DedupStore(reject_near_duplicates=True)
        original = signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1})
        store.record(original)

        verdict = store.classify(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1}))

        self.assertEqual(verdict.label, "exact_duplicate")
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.related_to, original.to_key())

    def test_near_duplicate_can_be_rejected(self):
        store = DedupStore(reject_near_duplicates=True)
        original = signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1})
        store.record(original)

        verdict = store.classify(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.15}))

        self.assertEqual(verdict.label, "near_duplicate")
        self.assertFalse(verdict.allowed)

    def test_related_signature_is_allowed(self):
        store = DedupStore(reject_near_duplicates=True)
        store.record(signature("model", "depth_scaling", "increase_depth", {"layers_delta": 2}))

        verdict = store.classify(signature("model", "depth_scaling", "reduce_depth", {"layers_delta": -1}))

        self.assertEqual(verdict.label, "related")
        self.assertTrue(verdict.allowed)

    def test_novel_signature_is_allowed(self):
        store = DedupStore(reject_near_duplicates=True)
        store.record(signature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1}))

        verdict = store.classify(signature("attention", "local_attention", "simplify_pattern", {"pattern": "all_L"}))

        self.assertEqual(verdict.label, "novel")
        self.assertTrue(verdict.allowed)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
python -m unittest tests/test_dedup.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'harness'`.

- [ ] **Step 3: Add the package marker**

Create `harness/__init__.py` with this exact content:

```python
"""Deterministic dry-run harness for AutoResearch experiments."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Add shared schemas**

Create `harness/schemas.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _sorted_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {key: data[key] for key in sorted(data)}


@dataclass(frozen=True)
class ExperimentSignature:
    target: str
    mechanism: str
    operation: str
    params: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def normalized_params(self) -> dict[str, Any]:
        return _sorted_dict(self.params)

    def to_key(self) -> str:
        params = ",".join(f"{key}={value}" for key, value in self.normalized_params().items())
        return f"{self.target}|{self.mechanism}|{self.operation}|{params}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "mechanism": self.mechanism,
            "operation": self.operation,
            "params": self.normalized_params(),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentSignature":
        return cls(
            target=str(data["target"]),
            mechanism=str(data["mechanism"]),
            operation=str(data["operation"]),
            params=dict(data.get("params", {})),
            tags=list(data.get("tags", [])),
        )


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    title: str
    rationale: str
    signature: ExperimentSignature
    diff_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "title": self.title,
            "rationale": self.rationale,
            "signature": self.signature.to_dict(),
            "diff_summary": self.diff_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Proposal":
        return cls(
            proposal_id=str(data["proposal_id"]),
            title=str(data["title"]),
            rationale=str(data["rationale"]),
            signature=ExperimentSignature.from_dict(data["signature"]),
            diff_summary=str(data["diff_summary"]),
        )


@dataclass(frozen=True)
class DedupVerdict:
    label: str
    allowed: bool
    reason: str
    related_to: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "allowed": self.allowed,
            "reason": self.reason,
            "related_to": self.related_to,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DedupVerdict":
        return cls(
            label=str(data["label"]),
            allowed=bool(data["allowed"]),
            reason=str(data["reason"]),
            related_to=data.get("related_to"),
        )


@dataclass(frozen=True)
class TrainingResult:
    experiment_id: str
    val_bpb: float
    peak_vram_mb: float
    num_steps: int
    total_tokens_m: float
    status: str
    failure_reason: str | None = None

    def memory_gb(self) -> float:
        return round(self.peak_vram_mb / 1024.0, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "val_bpb": self.val_bpb,
            "peak_vram_mb": self.peak_vram_mb,
            "num_steps": self.num_steps,
            "total_tokens_m": self.total_tokens_m,
            "status": self.status,
            "failure_reason": self.failure_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingResult":
        return cls(
            experiment_id=str(data["experiment_id"]),
            val_bpb=float(data["val_bpb"]),
            peak_vram_mb=float(data["peak_vram_mb"]),
            num_steps=int(data["num_steps"]),
            total_tokens_m=float(data["total_tokens_m"]),
            status=str(data["status"]),
            failure_reason=data.get("failure_reason"),
        )


@dataclass(frozen=True)
class MemoryItem:
    experiment_id: str
    method: str
    seed: int
    round_index: int
    proposal: Proposal
    signature: ExperimentSignature
    dedup_verdict: DedupVerdict | None
    diff_summary: str
    result: TrainingResult | None
    decision: str
    failure_reason: str | None = None
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "method": self.method,
            "seed": self.seed,
            "round_index": self.round_index,
            "proposal": self.proposal.to_dict(),
            "signature": self.signature.to_dict(),
            "dedup_verdict": self.dedup_verdict.to_dict() if self.dedup_verdict else None,
            "diff_summary": self.diff_summary,
            "result": self.result.to_dict() if self.result else None,
            "decision": self.decision,
            "failure_reason": self.failure_reason,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        result = data.get("result")
        verdict = data.get("dedup_verdict")
        return cls(
            experiment_id=str(data["experiment_id"]),
            method=str(data["method"]),
            seed=int(data["seed"]),
            round_index=int(data["round_index"]),
            proposal=Proposal.from_dict(data["proposal"]),
            signature=ExperimentSignature.from_dict(data["signature"]),
            dedup_verdict=DedupVerdict.from_dict(verdict) if verdict else None,
            diff_summary=str(data["diff_summary"]),
            result=TrainingResult.from_dict(result) if result else None,
            decision=str(data["decision"]),
            failure_reason=data.get("failure_reason"),
            tags=list(data.get("tags", [])),
        )


@dataclass(frozen=True)
class HeartbeatSummary:
    trigger: str
    round_index: int
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger": self.trigger,
            "round_index": self.round_index,
            "content": self.content,
        }


@dataclass(frozen=True)
class RoundEvent:
    event_type: str
    method: str
    seed: int
    round_index: int
    experiment_id: str | None
    proposal_id: str | None
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "method": self.method,
            "seed": self.seed,
            "round_index": self.round_index,
            "experiment_id": self.experiment_id,
            "proposal_id": self.proposal_id,
            "message": self.message,
            "data": self.data,
        }
```

- [ ] **Step 5: Add dedup implementation**

Create `harness/dedup.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import DedupVerdict, ExperimentSignature


@dataclass
class DedupStore:
    reject_near_duplicates: bool = True
    signatures: list[ExperimentSignature] = field(default_factory=list)

    def classify(self, signature: ExperimentSignature) -> DedupVerdict:
        for prior in self.signatures:
            if signature.to_key() == prior.to_key():
                return DedupVerdict(
                    label="exact_duplicate",
                    allowed=False,
                    reason="same target, mechanism, operation, and parameters",
                    related_to=prior.to_key(),
                )

        for prior in self.signatures:
            same_mechanism = signature.target == prior.target and signature.mechanism == prior.mechanism
            if same_mechanism and signature.operation == prior.operation:
                return DedupVerdict(
                    label="near_duplicate",
                    allowed=not self.reject_near_duplicates,
                    reason="same target, mechanism, and operation with different parameters",
                    related_to=prior.to_key(),
                )
            if same_mechanism or signature.target == prior.target:
                return DedupVerdict(
                    label="related",
                    allowed=True,
                    reason="same target or mechanism family but different operation",
                    related_to=prior.to_key(),
                )

        return DedupVerdict(
            label="novel",
            allowed=True,
            reason="no matching prior signature",
            related_to=None,
        )

    def record(self, signature: ExperimentSignature) -> None:
        self.signatures.append(signature)
```

- [ ] **Step 6: Run the dedup tests to verify they pass**

Run:

```bash
python -m unittest tests/test_dedup.py -v
```

Expected: PASS with 4 tests.

- [ ] **Step 7: Commit Task 1**

Run:

```bash
git add harness/__init__.py harness/schemas.py harness/dedup.py tests/test_dedup.py
git commit -m "feat: add dry-run dedup core"
```

## Task 2: Append-Only Memory Store

**Files:**
- Create: `tests/test_memory.py`
- Create: `harness/memory.py`

- [ ] **Step 1: Write the failing memory tests**

Create `tests/test_memory.py` with this exact content:

```python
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
```

- [ ] **Step 2: Run the memory tests to verify they fail**

Run:

```bash
python -m unittest tests/test_memory.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'harness.memory'`.

- [ ] **Step 3: Add memory implementation**

Create `harness/memory.py` with this exact content:

```python
from __future__ import annotations

import json
from pathlib import Path

from .schemas import ExperimentSignature, MemoryItem


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: list[MemoryItem] = []
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.items.append(MemoryItem.from_dict(json.loads(line)))

    def append(self, item: MemoryItem) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")
        self.items.append(item)

    def latest(self, limit: int = 3) -> list[MemoryItem]:
        return list(reversed(self.items[-limit:]))

    def retrieve_related(self, signature: ExperimentSignature, limit: int = 3) -> list[MemoryItem]:
        scored: list[tuple[int, int, MemoryItem]] = []
        query_tags = set(signature.tags)
        for index, item in enumerate(self.items):
            score = 0
            if item.signature.target == signature.target:
                score += 2
            if item.signature.mechanism == signature.mechanism:
                score += 3
            if item.signature.operation == signature.operation:
                score += 1
            score += len(query_tags.intersection(item.tags))
            if score > 0:
                scored.append((score, index, item))

        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [item for _, _, item in scored[:limit]]
```

- [ ] **Step 4: Run memory tests to verify they pass**

Run:

```bash
python -m unittest tests/test_memory.py -v
```

Expected: PASS with 3 tests.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add harness/memory.py tests/test_memory.py
git commit -m "feat: add dry-run memory store"
```

## Task 3: Heartbeat Controller

**Files:**
- Create: `tests/test_heartbeat.py`
- Create: `harness/heartbeat.py`

- [ ] **Step 1: Write the failing heartbeat tests**

Create `tests/test_heartbeat.py` with this exact content:

```python
import unittest

from harness.heartbeat import HeartbeatController


class HeartbeatControllerTests(unittest.TestCase):
    def test_triggers_on_new_best(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=1,
            decision="keep",
            is_new_best=True,
            consecutive_discards=0,
        )

        self.assertEqual(reasons, ["new_best"])

    def test_triggers_on_crash(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=2,
            decision="crash",
            is_new_best=False,
            consecutive_discards=0,
        )

        self.assertEqual(reasons, ["crash"])

    def test_triggers_on_periodic_interval(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=5,
            decision="discard",
            is_new_best=False,
            consecutive_discards=1,
        )

        self.assertEqual(reasons, ["periodic"])

    def test_triggers_on_consecutive_discards(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        reasons = controller.trigger_reasons(
            executed_count=4,
            decision="discard",
            is_new_best=False,
            consecutive_discards=3,
        )

        self.assertEqual(reasons, ["consecutive_discards"])

    def test_render_summary_uses_structured_sections(self):
        controller = HeartbeatController(period=5, consecutive_discard_threshold=3)

        content = controller.render_summary(
            method="full_harness",
            round_index=5,
            trigger_reasons=["periodic"],
            keep_count=2,
            discard_count=2,
            crash_count=1,
            dedup_rejected_count=1,
            best_val_bpb=0.991,
        ).content

        self.assertIn("Current beliefs:", content)
        self.assertIn("Rejected directions:", content)
        self.assertIn("Open questions:", content)
        self.assertIn("Next priorities:", content)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the heartbeat tests to verify they fail**

Run:

```bash
python -m unittest tests/test_heartbeat.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'harness.heartbeat'`.

- [ ] **Step 3: Add heartbeat implementation**

Create `harness/heartbeat.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass

from .schemas import HeartbeatSummary


@dataclass(frozen=True)
class HeartbeatController:
    period: int = 5
    consecutive_discard_threshold: int = 3

    def trigger_reasons(
        self,
        executed_count: int,
        decision: str,
        is_new_best: bool,
        consecutive_discards: int,
    ) -> list[str]:
        reasons: list[str] = []
        if executed_count > 0 and executed_count % self.period == 0:
            reasons.append("periodic")
        if decision == "discard" and consecutive_discards >= self.consecutive_discard_threshold:
            reasons.append("consecutive_discards")
        if is_new_best:
            reasons.append("new_best")
        if decision == "crash":
            reasons.append("crash")
        return reasons

    def render_summary(
        self,
        method: str,
        round_index: int,
        trigger_reasons: list[str],
        keep_count: int,
        discard_count: int,
        crash_count: int,
        dedup_rejected_count: int,
        best_val_bpb: float,
    ) -> HeartbeatSummary:
        trigger = ",".join(trigger_reasons)
        content = "\n".join(
            [
                f"## Heartbeat round {round_index} ({method})",
                "",
                "Current beliefs:",
                f"- Best val_bpb is {best_val_bpb:.6f}.",
                f"- Kept {keep_count} experiments, discarded {discard_count}, crashed {crash_count}.",
                "",
                "Rejected directions:",
                f"- Dedup rejected {dedup_rejected_count} repeated or near-repeated proposals.",
                "",
                "Open questions:",
                "- Which novel signature should be tried next without repeating rejected directions?",
                "",
                "Next priorities:",
                "1. Prefer proposals related to kept experiments.",
                "2. Avoid signatures that crashed or were rejected before training.",
                "",
            ]
        )
        return HeartbeatSummary(trigger=trigger, round_index=round_index, content=content)
```

- [ ] **Step 4: Run heartbeat tests to verify they pass**

Run:

```bash
python -m unittest tests/test_heartbeat.py -v
```

Expected: PASS with 5 tests.

- [ ] **Step 5: Commit Task 3**

Run:

```bash
git add harness/heartbeat.py tests/test_heartbeat.py
git commit -m "feat: add dry-run heartbeat controller"
```

## Task 4: Mock Agent And Mock Trainer

**Files:**
- Create: `tests/test_mock_components.py`
- Create: `harness/methods.py`
- Create: `harness/agent_mock.py`
- Create: `harness/trainer_mock.py`

- [ ] **Step 1: Write the failing mock component tests**

Create `tests/test_mock_components.py` with this exact content:

```python
import unittest

from harness.agent_mock import MockAgent
from harness.methods import get_method
from harness.trainer_mock import MockTrainer


class MockComponentTests(unittest.TestCase):
    def test_mock_agent_returns_repeatable_cosine_proposals(self):
        agent = MockAgent()
        method = get_method("baseline")

        first = agent.propose(index=0, method=method, related_memory=[])
        repeat = agent.propose(index=3, method=method, related_memory=[])

        self.assertEqual(first.signature.to_key(), repeat.signature.to_key())
        self.assertEqual(first.signature.mechanism, "cosine_lr_decay")

    def test_mock_agent_mentions_memory_when_enabled(self):
        agent = MockAgent()
        method = get_method("memory")
        memory_item = object()

        proposal = agent.propose(index=1, method=method, related_memory=[memory_item])

        self.assertIn("Retrieved 1 memory item", proposal.rationale)

    def test_mock_trainer_marks_improvement_as_keep(self):
        agent = MockAgent()
        trainer = MockTrainer()
        proposal = agent.propose(index=0, method=get_method("baseline"), related_memory=[])

        result = trainer.run(proposal, experiment_id="dry001", best_val_bpb=1.0)

        self.assertEqual(result.status, "keep")
        self.assertLess(result.val_bpb, 1.0)

    def test_mock_trainer_marks_known_dropout_as_crash(self):
        agent = MockAgent()
        trainer = MockTrainer()
        proposal = agent.propose(index=2, method=get_method("baseline"), related_memory=[])

        result = trainer.run(proposal, experiment_id="dry003", best_val_bpb=0.995)

        self.assertEqual(result.status, "crash")
        self.assertEqual(result.val_bpb, 0.0)
        self.assertEqual(result.failure_reason, "mock dropout instability")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run mock component tests to verify they fail**

Run:

```bash
python -m unittest tests/test_mock_components.py -v
```

Expected: FAIL with `ModuleNotFoundError` for the missing mock modules.

- [ ] **Step 3: Add method registry**

Create `harness/methods.py` with this exact content:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodConfig:
    slug: str
    display_name: str
    use_memory: bool
    use_dedup: bool
    use_heartbeat: bool


METHODS: dict[str, MethodConfig] = {
    "baseline": MethodConfig("baseline", "Baseline", False, False, False),
    "memory": MethodConfig("memory", "+Memory", True, False, False),
    "dedup": MethodConfig("dedup", "+Dedup", False, True, False),
    "heartbeat": MethodConfig("heartbeat", "+Heartbeat", False, False, True),
    "full_harness": MethodConfig("full_harness", "Full Harness", True, True, True),
}

DEFAULT_METHOD_ORDER = ["baseline", "memory", "dedup", "heartbeat", "full_harness"]


def get_method(slug: str) -> MethodConfig:
    try:
        return METHODS[slug]
    except KeyError as exc:
        known = ", ".join(DEFAULT_METHOD_ORDER)
        raise ValueError(f"unknown method '{slug}', expected one of: {known}") from exc


def iter_methods(slugs: list[str]) -> list[MethodConfig]:
    return [get_method(slug) for slug in slugs]
```

- [ ] **Step 4: Add deterministic mock agent**

Create `harness/agent_mock.py` with this exact content:

```python
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .methods import MethodConfig
from .schemas import ExperimentSignature, Proposal


class MockAgent:
    def __init__(self) -> None:
        self._templates: list[dict[str, Any]] = [
            {
                "title": "Add cosine learning-rate decay",
                "rationale": "Cosine decay should reduce late-stage optimizer noise.",
                "target": "optimizer",
                "mechanism": "cosine_lr_decay",
                "operation": "add_schedule",
                "params": {"min_lr_ratio": 0.1, "warmup_steps": 100},
                "tags": ["optimizer", "learning_rate"],
                "diff_summary": "Add a cosine LR multiplier after warmup.",
            },
            {
                "title": "Increase model depth",
                "rationale": "A deeper model may improve capacity under the fixed time budget.",
                "target": "model",
                "mechanism": "depth_scaling",
                "operation": "increase_depth",
                "params": {"layers_delta": 2},
                "tags": ["model", "capacity"],
                "diff_summary": "Increase transformer block count by two.",
            },
            {
                "title": "Add dropout",
                "rationale": "Dropout may reduce overfitting if the small corpus memorizes too fast.",
                "target": "regularization",
                "mechanism": "dropout",
                "operation": "add_dropout",
                "params": {"probability": 0.1},
                "tags": ["regularization", "stability"],
                "diff_summary": "Insert dropout in residual pathways.",
            },
            {
                "title": "Repeat cosine learning-rate decay",
                "rationale": "Repeat the previous cosine schedule to test dedup rejection.",
                "target": "optimizer",
                "mechanism": "cosine_lr_decay",
                "operation": "add_schedule",
                "params": {"min_lr_ratio": 0.1, "warmup_steps": 100},
                "tags": ["optimizer", "learning_rate"],
                "diff_summary": "Apply the same cosine LR multiplier again.",
            },
            {
                "title": "Adjust cosine floor",
                "rationale": "A slightly higher cosine floor may preserve learning late in training.",
                "target": "optimizer",
                "mechanism": "cosine_lr_decay",
                "operation": "add_schedule",
                "params": {"min_lr_ratio": 0.15, "warmup_steps": 100},
                "tags": ["optimizer", "learning_rate"],
                "diff_summary": "Use a higher minimum LR ratio for cosine decay.",
            },
            {
                "title": "Simplify attention window pattern",
                "rationale": "A simpler attention pattern may improve throughput and validation loss.",
                "target": "attention",
                "mechanism": "local_attention",
                "operation": "simplify_pattern",
                "params": {"pattern": "all_L"},
                "tags": ["attention", "throughput"],
                "diff_summary": "Replace alternating attention windows with a uniform local pattern.",
            },
            {
                "title": "Increase warmup steps",
                "rationale": "More warmup may stabilize the optimizer after architecture changes.",
                "target": "optimizer",
                "mechanism": "warmup",
                "operation": "increase_warmup_steps",
                "params": {"steps": 200},
                "tags": ["optimizer", "warmup"],
                "diff_summary": "Raise warmup steps before peak learning rate.",
            },
            {
                "title": "Reduce model depth",
                "rationale": "A smaller model may train more steps within the fixed time budget.",
                "target": "model",
                "mechanism": "depth_scaling",
                "operation": "reduce_depth",
                "params": {"layers_delta": -1},
                "tags": ["model", "throughput"],
                "diff_summary": "Remove one transformer block.",
            },
            {
                "title": "Tune weight decay",
                "rationale": "Weight decay can improve generalization without changing architecture.",
                "target": "regularization",
                "mechanism": "weight_decay",
                "operation": "tune_weight_decay",
                "params": {"weight_decay": 0.1},
                "tags": ["regularization", "optimizer"],
                "diff_summary": "Set a stronger AdamW weight decay.",
            },
            {
                "title": "Alternate attention simplification",
                "rationale": "A second attention simplification tests near-duplicate detection.",
                "target": "attention",
                "mechanism": "local_attention",
                "operation": "simplify_pattern",
                "params": {"pattern": "alternating_L"},
                "tags": ["attention", "throughput"],
                "diff_summary": "Use an alternate local attention simplification.",
            },
        ]

    def propose(self, index: int, method: MethodConfig, related_memory: list[object]) -> Proposal:
        template = deepcopy(self._templates[index % len(self._templates)])
        rationale = template["rationale"]
        if method.use_memory and related_memory:
            rationale = f"{rationale} Retrieved {len(related_memory)} memory item(s)."

        signature = ExperimentSignature(
            target=template["target"],
            mechanism=template["mechanism"],
            operation=template["operation"],
            params=template["params"],
            tags=template["tags"],
        )
        return Proposal(
            proposal_id=f"p{index + 1:03d}",
            title=template["title"],
            rationale=rationale,
            signature=signature,
            diff_summary=template["diff_summary"],
        )
```

- [ ] **Step 5: Add deterministic mock trainer**

Create `harness/trainer_mock.py` with this exact content:

```python
from __future__ import annotations

from .schemas import ExperimentSignature, Proposal, TrainingResult


def _result_rows() -> list[tuple[ExperimentSignature, float, float, int, float, str | None]]:
    return [
        (
            ExperimentSignature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.1, "warmup_steps": 100}),
            0.995,
            12288.0,
            940,
            480.0,
            None,
        ),
        (
            ExperimentSignature("model", "depth_scaling", "increase_depth", {"layers_delta": 2}),
            1.003,
            15360.0,
            760,
            390.0,
            None,
        ),
        (
            ExperimentSignature("regularization", "dropout", "add_dropout", {"probability": 0.1}),
            0.0,
            0.0,
            0,
            0.0,
            "mock dropout instability",
        ),
        (
            ExperimentSignature("optimizer", "cosine_lr_decay", "add_schedule", {"min_lr_ratio": 0.15, "warmup_steps": 100}),
            0.996,
            12288.0,
            930,
            475.0,
            None,
        ),
        (
            ExperimentSignature("attention", "local_attention", "simplify_pattern", {"pattern": "all_L"}),
            0.991,
            11264.0,
            1020,
            515.0,
            None,
        ),
        (
            ExperimentSignature("optimizer", "warmup", "increase_warmup_steps", {"steps": 200}),
            0.997,
            12288.0,
            910,
            465.0,
            None,
        ),
        (
            ExperimentSignature("model", "depth_scaling", "reduce_depth", {"layers_delta": -1}),
            0.996,
            10240.0,
            1080,
            540.0,
            None,
        ),
        (
            ExperimentSignature("regularization", "weight_decay", "tune_weight_decay", {"weight_decay": 0.1}),
            0.989,
            12288.0,
            945,
            482.0,
            None,
        ),
        (
            ExperimentSignature("attention", "local_attention", "simplify_pattern", {"pattern": "alternating_L"}),
            0.994,
            11264.0,
            1000,
            505.0,
            None,
        ),
    ]


class MockTrainer:
    def __init__(self) -> None:
        self._table = {signature.to_key(): row for signature, *row in _result_rows()}

    def run(self, proposal: Proposal, experiment_id: str, best_val_bpb: float) -> TrainingResult:
        val_bpb, peak_vram_mb, num_steps, total_tokens_m, failure_reason = self._table.get(
            proposal.signature.to_key(),
            (0.999, 12288.0, 900, 450.0, None),
        )
        if failure_reason:
            return TrainingResult(
                experiment_id=experiment_id,
                val_bpb=0.0,
                peak_vram_mb=0.0,
                num_steps=0,
                total_tokens_m=0.0,
                status="crash",
                failure_reason=failure_reason,
            )

        status = "keep" if val_bpb < best_val_bpb else "discard"
        return TrainingResult(
            experiment_id=experiment_id,
            val_bpb=val_bpb,
            peak_vram_mb=peak_vram_mb,
            num_steps=num_steps,
            total_tokens_m=total_tokens_m,
            status=status,
            failure_reason=None,
        )
```

- [ ] **Step 6: Run mock component tests to verify they pass**

Run:

```bash
python -m unittest tests/test_mock_components.py -v
```

Expected: PASS with 4 tests.

- [ ] **Step 7: Commit Task 4**

Run:

```bash
git add harness/methods.py harness/agent_mock.py harness/trainer_mock.py tests/test_mock_components.py
git commit -m "feat: add deterministic dry-run mocks"
```

## Task 5: Runner, Config, Sandbox, Metrics, And CLI

**Files:**
- Create: `tests/test_runner_dry_run.py`
- Create: `harness/config.py`
- Create: `harness/sandbox.py`
- Create: `harness/metrics.py`
- Create: `harness/runner.py`
- Create: `harness/cli.py`
- Create: `configs/dry_run_5_methods.json`
- Create: `.gitignore`

- [ ] **Step 1: Write the failing end-to-end dry-run test**

Create `tests/test_runner_dry_run.py` with this exact content:

```python
import json
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig
from harness.runner import HarnessRunner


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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the end-to-end test to verify it fails**

Run:

```bash
python -m unittest tests/test_runner_dry_run.py -v
```

Expected: FAIL with `ModuleNotFoundError` for the missing config or runner modules.

- [ ] **Step 3: Add config loading**

Create `harness/config.py` with this exact content:

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


@dataclass(frozen=True)
class ExperimentConfig:
    source_autoresearch_path: Path
    runs_dir: Path
    methods: list[str]
    seeds: list[int]
    rounds_per_episode: int
    dry_run: bool
    heartbeat_period: int
    heartbeat_consecutive_discards: int
    reject_near_duplicates: bool

    @classmethod
    def load(cls, path: str | Path, base_dir: str | Path | None = None) -> "ExperimentConfig":
        config_path = Path(path)
        root = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return cls.from_dict(data, root)

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> "ExperimentConfig":
        heartbeat = dict(data.get("heartbeat", {}))
        dedup = dict(data.get("dedup", {}))
        config = cls(
            source_autoresearch_path=_resolve_path(data["source_autoresearch_path"], base_dir),
            runs_dir=_resolve_path(data["runs_dir"], base_dir),
            methods=list(data["methods"]),
            seeds=[int(seed) for seed in data["seeds"]],
            rounds_per_episode=int(data["rounds_per_episode"]),
            dry_run=bool(data["dry_run"]),
            heartbeat_period=int(heartbeat.get("period", 5)),
            heartbeat_consecutive_discards=int(heartbeat.get("consecutive_discards", 3)),
            reject_near_duplicates=bool(dedup.get("reject_near_duplicates", True)),
        )
        if not config.dry_run:
            raise ValueError("Phase A runner only supports dry_run=true")
        return config

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_autoresearch_path": str(self.source_autoresearch_path),
            "runs_dir": str(self.runs_dir),
            "methods": list(self.methods),
            "seeds": list(self.seeds),
            "rounds_per_episode": self.rounds_per_episode,
            "dry_run": self.dry_run,
            "heartbeat": {
                "period": self.heartbeat_period,
                "consecutive_discards": self.heartbeat_consecutive_discards,
            },
            "dedup": {
                "reject_near_duplicates": self.reject_near_duplicates,
            },
        }
```

- [ ] **Step 4: Add sandbox copying**

Create `harness/sandbox.py` with this exact content:

```python
from __future__ import annotations

import shutil
from pathlib import Path


def prepare_workspace(source_autoresearch_path: str | Path, run_dir: str | Path) -> Path:
    source = Path(source_autoresearch_path)
    target_run_dir = Path(run_dir)
    workspace = target_run_dir / "workspace"

    if not source.exists():
        raise FileNotFoundError(f"source autoresearch path does not exist: {source}")
    if workspace.exists():
        shutil.rmtree(workspace)

    target_run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        workspace,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv", "runs"),
    )
    return workspace
```

- [ ] **Step 5: Add metrics helpers**

Create `harness/metrics.py` with this exact content:

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import TrainingResult


def compute_run_metrics(
    method: str,
    seed: int,
    events: list[dict[str, Any]],
    results: list[TrainingResult],
) -> dict[str, Any]:
    proposal_count = sum(1 for event in events if event["event_type"] == "proposal")
    dedup_rejected_count = sum(1 for event in events if event["event_type"] == "dedup_rejected")
    keep_count = sum(1 for result in results if result.status == "keep")
    discard_count = sum(1 for result in results if result.status == "discard")
    crash_count = sum(1 for result in results if result.status == "crash")
    executed_count = len(results)
    non_crash_vals = [result.val_bpb for result in results if result.status != "crash"]

    return {
        "method": method,
        "seed": seed,
        "proposal_count": proposal_count,
        "executed_count": executed_count,
        "dedup_rejected_count": dedup_rejected_count,
        "duplicate_proposal_rate": round(dedup_rejected_count / proposal_count, 6) if proposal_count else 0.0,
        "keep_count": keep_count,
        "discard_count": discard_count,
        "crash_count": crash_count,
        "keep_ratio": round(keep_count / executed_count, 6) if executed_count else 0.0,
        "crash_rate": round(crash_count / executed_count, 6) if executed_count else 0.0,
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
    return summary
```

- [ ] **Step 6: Add runner orchestration**

Create `harness/runner.py` with this exact content:

```python
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .agent_mock import MockAgent
from .config import ExperimentConfig
from .dedup import DedupStore
from .heartbeat import HeartbeatController
from .memory import MemoryStore
from .methods import MethodConfig, iter_methods
from .metrics import compute_run_metrics
from .sandbox import prepare_workspace
from .schemas import DedupVerdict, MemoryItem, RoundEvent, TrainingResult
from .trainer_mock import MockTrainer


def _append_jsonl(path: Path, data: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")


def _write_result_row(path: Path, result: TrainingResult, description: str) -> None:
    safe_description = description.replace("\t", " ")
    row = (
        f"{result.experiment_id}\t"
        f"{result.val_bpb:.6f}\t"
        f"{result.memory_gb():.1f}\t"
        f"{result.status}\t"
        f"{safe_description}\n"
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row)


class HarnessRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def run_all(self) -> list[dict[str, Any]]:
        all_metrics = []
        for method in iter_methods(self.config.methods):
            for seed in self.config.seeds:
                all_metrics.append(self.run_episode(method, seed))
        return all_metrics

    def run_episode(self, method: MethodConfig, seed: int) -> dict[str, Any]:
        run_dir = self.config.runs_dir / f"{method.slug}_seed{seed}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        prepare_workspace(self.config.source_autoresearch_path, run_dir)
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "method": method.__dict__,
                    "seed": seed,
                    "experiment": self.config.to_dict(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        results_path = run_dir / "results.tsv"
        proposals_path = run_dir / "proposals.jsonl"
        events_path = run_dir / "events.jsonl"
        memories_path = run_dir / "memories.jsonl"
        heartbeat_path = run_dir / "heartbeat.md"
        metrics_path = run_dir / "metrics.json"

        results_path.write_text("commit\tval_bpb\tmemory_gb\tstatus\tdescription\n", encoding="utf-8")
        proposals_path.write_text("", encoding="utf-8")
        events_path.write_text("", encoding="utf-8")
        memories_path.write_text("", encoding="utf-8")
        heartbeat_path.write_text("" if method.use_heartbeat else "Heartbeat disabled.\n", encoding="utf-8")

        agent = MockAgent()
        trainer = MockTrainer()
        dedup = DedupStore(reject_near_duplicates=self.config.reject_near_duplicates)
        memory = MemoryStore(memories_path)
        heartbeat = HeartbeatController(
            period=self.config.heartbeat_period,
            consecutive_discard_threshold=self.config.heartbeat_consecutive_discards,
        )

        events: list[dict[str, Any]] = []
        results: list[TrainingResult] = []
        best_val_bpb = 1.0
        consecutive_discards = 0
        proposal_cursor = 0
        dedup_rejected_count = 0

        for round_index in range(1, self.config.rounds_per_episode + 1):
            attempt = 0
            while True:
                attempt += 1
                related_memory = memory.latest(limit=3) if method.use_memory else []
                proposal = agent.propose(index=proposal_cursor, method=method, related_memory=related_memory)
                proposal_cursor += 1

                proposal_record = {
                    "method": method.slug,
                    "seed": seed,
                    "round_index": round_index,
                    "attempt": attempt,
                    "memory_context_count": len(related_memory),
                    "proposal": proposal.to_dict(),
                }
                _append_jsonl(proposals_path, proposal_record)
                self._record_event(
                    events,
                    events_path,
                    RoundEvent(
                        event_type="proposal",
                        method=method.slug,
                        seed=seed,
                        round_index=round_index,
                        experiment_id=None,
                        proposal_id=proposal.proposal_id,
                        message=proposal.title,
                        data={"attempt": attempt},
                    ),
                )

                verdict = (
                    dedup.classify(proposal.signature)
                    if method.use_dedup
                    else DedupVerdict("not_checked", True, "dedup disabled", None)
                )

                if not verdict.allowed:
                    dedup_rejected_count += 1
                    item = MemoryItem(
                        experiment_id=f"reject{dedup_rejected_count:03d}",
                        method=method.slug,
                        seed=seed,
                        round_index=round_index,
                        proposal=proposal,
                        signature=proposal.signature,
                        dedup_verdict=verdict,
                        diff_summary=proposal.diff_summary,
                        result=None,
                        decision="dedup_rejected",
                        failure_reason=verdict.reason,
                        tags=proposal.signature.tags,
                    )
                    memory.append(item)
                    self._record_event(
                        events,
                        events_path,
                        RoundEvent(
                            event_type="dedup_rejected",
                            method=method.slug,
                            seed=seed,
                            round_index=round_index,
                            experiment_id=item.experiment_id,
                            proposal_id=proposal.proposal_id,
                            message=verdict.reason,
                            data=verdict.to_dict(),
                        ),
                    )
                    if attempt >= 10:
                        raise RuntimeError(f"dedup rejected 10 proposals in round {round_index}")
                    continue

                experiment_id = f"dry{len(results) + 1:03d}"
                result = trainer.run(proposal, experiment_id=experiment_id, best_val_bpb=best_val_bpb)
                if method.use_dedup:
                    dedup.record(proposal.signature)

                is_new_best = result.status == "keep"
                if result.status == "keep":
                    best_val_bpb = result.val_bpb
                    consecutive_discards = 0
                elif result.status == "discard":
                    consecutive_discards += 1
                else:
                    consecutive_discards = 0

                results.append(result)
                _write_result_row(results_path, result, proposal.title)
                item = MemoryItem(
                    experiment_id=result.experiment_id,
                    method=method.slug,
                    seed=seed,
                    round_index=round_index,
                    proposal=proposal,
                    signature=proposal.signature,
                    dedup_verdict=verdict,
                    diff_summary=proposal.diff_summary,
                    result=result,
                    decision=result.status,
                    failure_reason=result.failure_reason,
                    tags=proposal.signature.tags,
                )
                memory.append(item)
                self._record_event(
                    events,
                    events_path,
                    RoundEvent(
                        event_type="training_result",
                        method=method.slug,
                        seed=seed,
                        round_index=round_index,
                        experiment_id=result.experiment_id,
                        proposal_id=proposal.proposal_id,
                        message=result.status,
                        data=result.to_dict(),
                    ),
                )

                if method.use_heartbeat:
                    reasons = heartbeat.trigger_reasons(
                        executed_count=len(results),
                        decision=result.status,
                        is_new_best=is_new_best,
                        consecutive_discards=consecutive_discards,
                    )
                    if reasons:
                        summary = heartbeat.render_summary(
                            method=method.slug,
                            round_index=round_index,
                            trigger_reasons=reasons,
                            keep_count=sum(1 for row in results if row.status == "keep"),
                            discard_count=sum(1 for row in results if row.status == "discard"),
                            crash_count=sum(1 for row in results if row.status == "crash"),
                            dedup_rejected_count=dedup_rejected_count,
                            best_val_bpb=best_val_bpb,
                        )
                        with heartbeat_path.open("a", encoding="utf-8") as handle:
                            handle.write(summary.content)
                        self._record_event(
                            events,
                            events_path,
                            RoundEvent(
                                event_type="heartbeat",
                                method=method.slug,
                                seed=seed,
                                round_index=round_index,
                                experiment_id=result.experiment_id,
                                proposal_id=proposal.proposal_id,
                                message=summary.trigger,
                                data=summary.to_dict(),
                            ),
                        )
                break

        metrics = compute_run_metrics(method.slug, seed, events, results)
        metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return metrics

    def _record_event(
        self,
        events: list[dict[str, Any]],
        events_path: Path,
        event: RoundEvent,
    ) -> None:
        data = event.to_dict()
        events.append(data)
        _append_jsonl(events_path, data)
```

- [ ] **Step 7: Add CLI**

Create `harness/cli.py` with this exact content:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .metrics import summarize_runs
from .runner import HarnessRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m harness.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="execute dry-run harness episodes")
    run_parser.add_argument("--config", required=True, help="path to dry-run config json")

    summarize_parser = subparsers.add_parser("summarize", help="aggregate run metrics")
    summarize_parser.add_argument("--runs-dir", required=True, help="path to runs directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        config = ExperimentConfig.load(args.config)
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
```

- [ ] **Step 8: Add default dry-run config**

Create `configs/dry_run_5_methods.json` with this exact content:

```json
{
  "source_autoresearch_path": "autoresearch",
  "runs_dir": "runs",
  "methods": [
    "baseline",
    "memory",
    "dedup",
    "heartbeat",
    "full_harness"
  ],
  "seeds": [
    1
  ],
  "rounds_per_episode": 8,
  "dry_run": true,
  "heartbeat": {
    "period": 5,
    "consecutive_discards": 3
  },
  "dedup": {
    "reject_near_duplicates": true
  }
}
```

- [ ] **Step 9: Add generated-file ignores**

Create `.gitignore` with this exact content:

```gitignore
.DS_Store
__pycache__/
*.pyc
.pytest_cache/
runs/
```

- [ ] **Step 10: Run the end-to-end test to verify it passes**

Run:

```bash
python -m unittest tests/test_runner_dry_run.py -v
```

Expected: PASS with 1 test.

- [ ] **Step 11: Commit Task 5**

Run:

```bash
git add .gitignore configs/dry_run_5_methods.json harness/config.py harness/sandbox.py harness/metrics.py harness/runner.py harness/cli.py tests/test_runner_dry_run.py
git commit -m "feat: add dry-run harness runner"
```

## Task 6: Full Verification

**Files:**
- Modify only if verification exposes a defect in files created by Tasks 1-5.

- [ ] **Step 1: Run all unit tests**

Run:

```bash
python -m unittest discover -s tests -v
```

Expected: PASS for all tests from:

```text
tests/test_dedup.py
tests/test_memory.py
tests/test_heartbeat.py
tests/test_mock_components.py
tests/test_runner_dry_run.py
```

- [ ] **Step 2: Run the default dry-run CLI**

Run from `/Users/admin/Desktop/claude/lun-wen`:

```bash
python -m harness.cli run --config configs/dry_run_5_methods.json
```

Expected stdout:

```json
{"run_count": 5, "runs_dir": "/Users/admin/Desktop/claude/lun-wen/runs"}
```

Expected filesystem result:

```text
runs/baseline_seed1/
runs/memory_seed1/
runs/dedup_seed1/
runs/heartbeat_seed1/
runs/full_harness_seed1/
```

- [ ] **Step 3: Run metrics summarization**

Run:

```bash
python -m harness.cli summarize --runs-dir runs
```

Expected stdout:

```json
{"executed_total": 40, "run_count": 5}
```

Expected file:

```text
runs/summary.json
```

- [ ] **Step 4: Verify required artifacts for every run**

Run:

```bash
python - <<'PY'
from pathlib import Path

required = {
    "config.json",
    "results.tsv",
    "proposals.jsonl",
    "memories.jsonl",
    "heartbeat.md",
    "events.jsonl",
    "metrics.json",
    "workspace",
}
for run_dir in sorted(Path("runs").glob("*_seed*")):
    missing = required - {path.name for path in run_dir.iterdir()}
    if missing:
        raise SystemExit(f"{run_dir}: missing {sorted(missing)}")
print("all run artifacts present")
PY
```

Expected stdout:

```text
all run artifacts present
```

- [ ] **Step 5: Verify the upstream AutoResearch checkout stayed clean**

Run:

```bash
git -C autoresearch status --short
```

Expected stdout: empty.

- [ ] **Step 6: Verify root git status only contains intended source changes and known untracked paper artifacts**

Run:

```bash
git status --short
```

Expected tracked source changes after implementation:

```text
?? .gitignore
?? configs/
?? harness/
?? tests/
```

Known pre-existing untracked items may still appear:

```text
?? autoresearch/
?? autoresearch_harness_experiment_design.md
?? paper_skeleton.md
?? research_decisions_log.md
```

`runs/`, `.DS_Store`, `__pycache__/`, and `.pytest_cache/` should not appear after `.gitignore` is created.

- [ ] **Step 7: Commit verification fixes if any were made**

If Step 1-6 required a source correction, run:

```bash
git add .gitignore configs harness tests
git commit -m "fix: stabilize dry-run harness verification"
```

If Step 1-6 passed without source corrections after Task 5, skip this commit.

## Self-Review

**Spec coverage:**

- Five methods: Task 4 adds the method registry, Task 5 runs all five methods from config.
- Sandbox copy: Task 5 adds `prepare_workspace()` and runner integration.
- Mock agent: Task 4 adds deterministic proposals with exact and near duplicates.
- Mock training: Task 4 adds deterministic keep, discard, and crash outcomes.
- Dedup: Task 1 classifies exact duplicate, near duplicate, related, and novel signatures.
- Memory: Task 2 stores JSONL records and retrieves related or latest items.
- Heartbeat: Task 3 triggers on periodic, consecutive discards, new best, and crash.
- Output artifacts: Task 5 writes `config.json`, `results.tsv`, `proposals.jsonl`, `memories.jsonl`, `heartbeat.md`, `events.jsonl`, `metrics.json`, and `workspace/`.
- CLI: Task 5 adds `python -m harness.cli run` and `python -m harness.cli summarize`.
- Tests without GPU/API/uv: Tasks 1-5 use only `unittest` and temporary files.
- Upstream cleanliness: Task 6 verifies `git -C autoresearch status --short` is empty.

**Placeholder scan:**

- The plan uses concrete file paths, exact code blocks, exact commands, and expected outputs.
- The plan avoids unresolved markers and unspecified validation language.

**Type consistency:**

- `ExperimentSignature`, `Proposal`, `DedupVerdict`, `TrainingResult`, `MemoryItem`, `HeartbeatSummary`, and `RoundEvent` are defined in Task 1 before use by Tasks 2-5.
- `MethodConfig` is defined in Task 4 before use by mock agent and runner.
- `ExperimentConfig` is defined in Task 5 before runner and CLI use it.
