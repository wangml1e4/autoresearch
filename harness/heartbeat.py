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
