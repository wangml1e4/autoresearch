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
    gpu_minutes: float = 0.0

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
            "gpu_minutes": self.gpu_minutes,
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
            gpu_minutes=float(data.get("gpu_minutes", 0.0)),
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
