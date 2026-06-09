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
            {
                "title": "Tune Adam beta2",
                "rationale": "A lower beta2 may adapt faster under the short fixed-time budget.",
                "target": "optimizer",
                "mechanism": "adam_beta2",
                "operation": "tune_beta2",
                "params": {"beta2": 0.95},
                "tags": ["optimizer", "adamw"],
                "diff_summary": "Set AdamW beta2 to 0.95.",
            },
        ]

    def preview_signature(self, index: int) -> ExperimentSignature:
        template = deepcopy(self._templates[index % len(self._templates)])
        return ExperimentSignature(
            target=template["target"],
            mechanism=template["mechanism"],
            operation=template["operation"],
            params=template["params"],
            tags=template["tags"],
        )

    def propose(self, index: int, method: MethodConfig, related_memory: list[object]) -> Proposal:
        template = deepcopy(self._templates[index % len(self._templates)])
        rationale = template["rationale"]
        if method.use_memory and related_memory:
            rationale = f"{rationale} Retrieved {len(related_memory)} memory item(s)."

        signature = self.preview_signature(index)
        return Proposal(
            proposal_id=f"p{index + 1:03d}",
            title=template["title"],
            rationale=rationale,
            signature=signature,
            diff_summary=template["diff_summary"],
        )
