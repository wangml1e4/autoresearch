from __future__ import annotations

import json
import re
from typing import Any

from .schemas import ExperimentSignature, Proposal


class ProposalSchemaError(ValueError):
    pass


REQUIRED_TOP_LEVEL = ["title", "rationale", "signature", "tags", "patch_intent"]
REQUIRED_SIGNATURE = ["target", "mechanism", "operation", "params"]


def parse_proposal_content(content: str, proposal_id: str) -> Proposal:
    data = _load_json_object(content)
    _require_fields(data, REQUIRED_TOP_LEVEL, "proposal")
    signature_data = data["signature"]
    if not isinstance(signature_data, dict):
        raise ProposalSchemaError("signature must be an object")
    _require_fields(signature_data, REQUIRED_SIGNATURE, "signature")
    if not isinstance(signature_data["params"], dict):
        raise ProposalSchemaError("signature.params must be an object")
    tags = data["tags"]
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ProposalSchemaError("tags must be a list of strings")

    signature = ExperimentSignature(
        target=str(signature_data["target"]),
        mechanism=str(signature_data["mechanism"]),
        operation=str(signature_data["operation"]),
        params=dict(signature_data["params"]),
        tags=list(tags),
    )
    return Proposal(
        proposal_id=proposal_id,
        title=str(data["title"]),
        rationale=str(data["rationale"]),
        signature=signature,
        diff_summary=str(data["patch_intent"]),
    )


def _load_json_object(content: str) -> dict[str, Any]:
    cleaned = _strip_markdown_fence(content.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ProposalSchemaError(f"invalid proposal JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ProposalSchemaError("proposal must be a JSON object")
    return data


def _strip_markdown_fence(content: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.DOTALL)
    return match.group(1) if match else content


def _require_fields(data: dict[str, Any], fields: list[str], label: str) -> None:
    missing = [field for field in fields if field not in data]
    if missing:
        raise ProposalSchemaError(f"{label} missing required field(s): {', '.join(missing)}")
