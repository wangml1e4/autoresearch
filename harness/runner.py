from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .agent_deepseek import DeepSeekAgent
from .agent_mock import MockAgent
from .config import ExperimentConfig
from .dedup import DedupStore
from .heartbeat import HeartbeatController
from .llm_client import LLMClientError
from .memory import MemoryStore
from .methods import MethodConfig, iter_methods
from .metrics import compute_run_metrics
from .patching import PatchResult, apply_and_validate_patch
from .sandbox import prepare_workspace
from .schemas import DedupVerdict, MemoryItem, RoundEvent, TrainingResult
from .trainer_mock import MockTrainer
from .trainer_real import RealTrainer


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
    def __init__(self, config: ExperimentConfig, agent: object | None = None, trainer: object | None = None):
        self.config = config
        self.agent = agent
        self.trainer = trainer

    def run_all(self) -> list[dict[str, Any]]:
        all_metrics = []
        for method in iter_methods(self.config.methods):
            for seed in self.config.seeds:
                all_metrics.append(self.run_episode(method, seed))
        return all_metrics

    def run_episode(self, method: MethodConfig, seed: int) -> dict[str, Any]:
        run_dir = self.config.runs_dir / f"{method.slug}_seed{seed}"
        if run_dir.exists():
            if not self.config.overwrite_runs:
                raise FileExistsError(f"run directory already exists: {run_dir}")
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        workspace_path = prepare_workspace(self.config.source_autoresearch_path, run_dir)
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

        agent = self.agent or self._build_agent()
        trainer = self.trainer or self._build_trainer(workspace_path, run_dir)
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
                proposal_index = proposal_cursor
                preview_signature = self._preview_signature(agent, proposal_index, method)
                if method.use_memory and preview_signature:
                    related_memory = memory.retrieve_related(preview_signature, limit=3)
                elif method.use_memory:
                    related_memory = memory.latest(limit=3)
                else:
                    related_memory = []
                agent_context = list(related_memory)
                if method.use_heartbeat:
                    heartbeat_text = heartbeat_path.read_text(encoding="utf-8").strip()
                    if heartbeat_text:
                        agent_context.append({"heartbeat_summary": heartbeat_text[-2000:]})
                proposal = agent.propose(index=proposal_index, method=method, related_memory=agent_context)
                proposal_cursor += 1
                agent_metadata = dict(getattr(agent, "last_metadata", {}) or {})

                proposal_record = {
                    "method": method.slug,
                    "seed": seed,
                    "round_index": round_index,
                    "attempt": attempt,
                    "memory_context_count": len(related_memory),
                    "heartbeat_context_count": len(agent_context) - len(related_memory),
                    "proposal": proposal.to_dict(),
                    "agent_metadata": agent_metadata,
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
                if agent_metadata:
                    self._record_event(
                        events,
                        events_path,
                        RoundEvent(
                            event_type="llm_usage",
                            method=method.slug,
                            seed=seed,
                            round_index=round_index,
                            experiment_id=None,
                            proposal_id=proposal.proposal_id,
                            message="agent usage metadata",
                            data=agent_metadata,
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
                patch_generator = getattr(agent, "generate_patch", None)
                record_for_dedup = True
                if callable(patch_generator):
                    patch_path = run_dir / "patches" / f"round_{round_index:03d}.diff"
                    patch_repairer = getattr(agent, "repair_patch", None)
                    patch_text = ""
                    patch_attempts = 0
                    while True:
                        patch_attempts += 1
                        phase = "patch_generation" if patch_attempts == 1 else "patch_repair"
                        try:
                            if patch_attempts == 1:
                                patch_text = patch_generator(proposal, workspace_path)
                            else:
                                patch_text = patch_repairer(
                                    proposal,
                                    workspace_path,
                                    patch_text,
                                    patch_result.message,
                                )
                        except LLMClientError as exc:
                            patch_result = PatchResult(
                                event_type="patch_failed",
                                message=f"{phase.replace('_', ' ')} failed: {exc}",
                                changed_files=[],
                                patch_path=patch_path,
                            )
                        else:
                            patch_metadata = dict(getattr(agent, "last_patch_metadata", {}) or {})
                            if patch_metadata:
                                patch_metadata["phase"] = phase
                                patch_metadata["patch_attempt"] = patch_attempts
                                self._record_event(
                                    events,
                                    events_path,
                                    RoundEvent(
                                        event_type="llm_usage",
                                        method=method.slug,
                                        seed=seed,
                                        round_index=round_index,
                                        experiment_id=None,
                                        proposal_id=proposal.proposal_id,
                                        message="agent usage metadata",
                                        data=patch_metadata,
                                    ),
                                )
                            patch_result = apply_and_validate_patch(
                                workspace=workspace_path,
                                patch_text=patch_text,
                                patch_path=patch_path,
                            )
                        patch_event_data = patch_result.to_dict()
                        patch_event_data["patch_attempt"] = patch_attempts
                        patch_event_data["patch_attempts"] = patch_attempts
                        self._record_event(
                            events,
                            events_path,
                            RoundEvent(
                                event_type=patch_result.event_type,
                                method=method.slug,
                                seed=seed,
                                round_index=round_index,
                                experiment_id=experiment_id,
                                proposal_id=proposal.proposal_id,
                                message=patch_result.message,
                                data=patch_event_data,
                            ),
                        )
                        if patch_result.event_type == "patch_applied":
                            break
                        if patch_attempts > self.config.max_patch_retries or not callable(patch_repairer):
                            break
                    if patch_result.event_type == "patch_applied":
                        result = trainer.run(proposal, experiment_id=experiment_id, best_val_bpb=best_val_bpb)
                    else:
                        record_for_dedup = False
                        result = TrainingResult(
                            experiment_id=experiment_id,
                            val_bpb=best_val_bpb,
                            peak_vram_mb=0.0,
                            num_steps=0,
                            total_tokens_m=0.0,
                            status="crash",
                            failure_reason=patch_result.event_type,
                        )
                else:
                    result = trainer.run(proposal, experiment_id=experiment_id, best_val_bpb=best_val_bpb)
                if method.use_dedup and record_for_dedup:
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

    def _build_agent(self) -> object:
        if self.config.agent_mode == "mock":
            return MockAgent()
        if self.config.agent_mode == "deepseek":
            return DeepSeekAgent.from_config(self.config)
        raise ValueError(f"unsupported agent_mode: {self.config.agent_mode}")

    def _build_trainer(self, workspace_path: Path, run_dir: Path) -> object:
        if self.config.dry_run:
            return MockTrainer()
        return RealTrainer(
            workspace=workspace_path,
            run_dir=run_dir,
            timeout_seconds=self.config.trainer_timeout_seconds,
            command=self.config.trainer_command,
        )

    def _preview_signature(self, agent: object, index: int, method: MethodConfig):
        preview = getattr(agent, "preview_signature", None)
        if callable(preview):
            return preview(index)
        if isinstance(agent, MockAgent):
            return agent.propose(index=index, method=method, related_memory=[]).signature
        return None
