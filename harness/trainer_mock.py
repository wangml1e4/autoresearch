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
        (
            ExperimentSignature("optimizer", "adam_beta2", "tune_beta2", {"beta2": 0.95}),
            0.998,
            12288.0,
            900,
            455.0,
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
