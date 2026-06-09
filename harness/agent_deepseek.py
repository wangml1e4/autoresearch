from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .llm_client import DeepSeekClient, LLMResponse
from .methods import MethodConfig
from .proposal_schema import ProposalSchemaError, parse_proposal_content
from .schemas import Proposal


class DeepSeekAgent:
    def __init__(self, client: DeepSeekClient, max_schema_retries: int = 2):
        self.client = client
        self.max_schema_retries = max_schema_retries
        self.last_metadata: dict[str, Any] = {}
        self.last_patch_metadata: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config) -> "DeepSeekAgent":
        client = DeepSeekClient.from_env(
            model=config.model,
            base_url=config.deepseek_base_url,
            timeout_seconds=config.llm_timeout_seconds,
            input_cost_per_mtoken=config.llm_input_cost_per_mtoken,
            output_cost_per_mtoken=config.llm_output_cost_per_mtoken,
        )
        return cls(client=client, max_schema_retries=config.max_schema_retries)

    def propose(self, index: int, method: MethodConfig, related_memory: list[object]) -> Proposal:
        errors: list[str] = []
        responses: list[LLMResponse] = []
        for attempt in range(1, self.max_schema_retries + 1):
            messages = self._build_messages(method, related_memory, errors)
            response = self.client.chat(messages)
            responses.append(response)
            try:
                proposal = parse_proposal_content(response.content, proposal_id=f"p{index + 1:03d}")
            except ProposalSchemaError as exc:
                errors.append(str(exc))
                continue

            self.last_metadata = _metadata_from_responses(responses, attempt, errors)
            return proposal

        self.last_metadata = _metadata_from_responses(responses, self.max_schema_retries, errors)
        raise ProposalSchemaError(f"DeepSeek proposal failed schema validation: {'; '.join(errors)}")

    def _build_messages(
        self,
        method: MethodConfig,
        related_memory: list[object],
        prior_errors: list[str],
    ) -> list[dict[str, str]]:
        system = (
            "You are an AutoResearch proposal agent. Return one strict JSON object only. "
            "Required keys: title, rationale, signature, tags, patch_intent. "
            "signature must include target, mechanism, operation, params."
        )
        user_lines = [
            f"Method: {method.display_name}",
            "Task: propose one next experiment for autoresearch/train.py.",
            "Do not include markdown except a JSON object.",
        ]
        if related_memory:
            user_lines.append("Related memory:")
            for item in related_memory[:3]:
                user_lines.append(f"- {_compact_memory(item)}")
        if prior_errors:
            user_lines.append("Previous schema errors:")
            for error in prior_errors[-3:]:
                user_lines.append(f"- {error}")
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(user_lines)},
        ]

    def generate_patch(self, proposal: Proposal, workspace: str | Path) -> str:
        workspace_path = Path(workspace)
        train_py = workspace_path / "train.py"
        messages = self._build_patch_messages(proposal, train_py.read_text(encoding="utf-8"))
        response = self.client.chat(messages, response_format=None)
        self.last_patch_metadata = _metadata_from_responses([response], 1, [])
        return _strip_patch_fence(response.content)

    def repair_patch(
        self,
        proposal: Proposal,
        workspace: str | Path,
        failed_patch: str,
        failure_message: str,
    ) -> str:
        workspace_path = Path(workspace)
        train_py = workspace_path / "train.py"
        messages = self._build_patch_repair_messages(
            proposal=proposal,
            train_source=train_py.read_text(encoding="utf-8"),
            failed_patch=failed_patch,
            failure_message=failure_message,
        )
        response = self.client.chat(messages, response_format=None)
        self.last_patch_metadata = _metadata_from_responses([response], 1, [])
        return _strip_patch_fence(response.content)

    def _build_patch_messages(self, proposal: Proposal, train_source: str) -> list[dict[str, str]]:
        system = (
            "You convert AutoResearch patch_intent into a unified diff. "
            "Return only a unified diff, with no markdown or explanation. "
            "Only modify train.py. Do not modify prepare.py, pyproject.toml, uv.lock, or any other file."
        )
        user = "\n".join(
            [
                f"Title: {proposal.title}",
                f"Rationale: {proposal.rationale}",
                f"Patch intent: {proposal.diff_summary}",
                f"Signature: {json.dumps(proposal.signature.to_dict(), sort_keys=True)}",
                "Only modify train.py.",
                "Current train.py:",
                "```python",
                train_source,
                "```",
                "Return a unified diff using train.py paths, for example --- train.py and +++ train.py.",
            ]
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _build_patch_repair_messages(
        self,
        proposal: Proposal,
        train_source: str,
        failed_patch: str,
        failure_message: str,
    ) -> list[dict[str, str]]:
        system = (
            "You repair a failed unified diff for AutoResearch. "
            "Return only a corrected unified diff, with no markdown or explanation. "
            "Only modify train.py. Do not modify prepare.py, pyproject.toml, uv.lock, or any other file."
        )
        user = "\n".join(
            [
                f"Title: {proposal.title}",
                f"Patch intent: {proposal.diff_summary}",
                f"Signature: {json.dumps(proposal.signature.to_dict(), sort_keys=True)}",
                f"Failure message: {failure_message}",
                "Failed diff:",
                "```diff",
                failed_patch,
                "```",
                "Current train.py:",
                "```python",
                train_source,
                "```",
                "Return a corrected unified diff using train.py paths, for example --- train.py and +++ train.py.",
            ]
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _compact_memory(item: object) -> str:
    if isinstance(item, dict):
        return ", ".join(f"{key}={value}" for key, value in item.items())
    if hasattr(item, "to_dict"):
        data = item.to_dict()
        return f"experiment_id={data.get('experiment_id')}, decision={data.get('decision')}, tags={data.get('tags')}"
    return str(item)


def _strip_patch_fence(content: str) -> str:
    cleaned = content.strip()
    match = re.fullmatch(r"```(?:diff|patch)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    return cleaned + "\n"


def _metadata_from_responses(
    responses: list[LLMResponse],
    attempts: int,
    schema_errors: list[str],
) -> dict[str, Any]:
    if not responses:
        return {
            "attempts": attempts,
            "schema_errors": list(schema_errors),
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": 0.0,
            "cost_estimate_usd": 0.0,
        }
    prompt_tokens = sum(response.prompt_tokens for response in responses)
    completion_tokens = sum(response.completion_tokens for response in responses)
    total_tokens = sum(response.total_tokens for response in responses)
    return {
        "model": responses[-1].model,
        "attempts": attempts,
        "schema_errors": list(schema_errors),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        "latency_ms": sum(response.latency_ms for response in responses),
        "cost_estimate_usd": sum(response.cost_estimate_usd for response in responses),
    }
