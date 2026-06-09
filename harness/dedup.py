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
