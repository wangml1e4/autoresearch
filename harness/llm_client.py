from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable


class MissingDeepSeekAPIKey(RuntimeError):
    pass


class LLMClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_estimate_usd: float
    raw: dict[str, Any]


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = 60.0,
        transport: Transport | None = None,
        input_cost_per_mtoken: float = 0.0,
        output_cost_per_mtoken: float = 0.0,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport or _default_transport
        self.input_cost_per_mtoken = input_cost_per_mtoken
        self.output_cost_per_mtoken = output_cost_per_mtoken

    @classmethod
    def from_env(
        cls,
        env: dict[str, str] | None = None,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = 60.0,
        input_cost_per_mtoken: float = 0.0,
        output_cost_per_mtoken: float = 0.0,
    ) -> "DeepSeekClient":
        source = os.environ if env is None else env
        api_key = source.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise MissingDeepSeekAPIKey("DEEPSEEK_API_KEY is required for agent_mode=deepseek")
        return cls(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            input_cost_per_mtoken=input_cost_per_mtoken,
            output_cost_per_mtoken=output_cost_per_mtoken,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, str] | None = {"type": "json_object"},
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        start = time.perf_counter()
        try:
            raw = self.transport(f"{self.base_url}/chat/completions", headers, payload, self.timeout_seconds)
        except TimeoutError as exc:
            raise LLMClientError(f"DeepSeek request timed out after {self.timeout_seconds:g}s") from exc
        latency_ms = (time.perf_counter() - start) * 1000.0
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError("DeepSeek response missing choices[0].message.content") from exc

        usage = raw.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
        cost = (
            prompt_tokens / 1_000_000.0 * self.input_cost_per_mtoken
            + completion_tokens / 1_000_000.0 * self.output_cost_per_mtoken
        )
        return LLMResponse(
            content=str(content),
            model=str(raw.get("model", self.model)),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            cost_estimate_usd=cost,
            raw=raw,
        )


def _default_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise LLMClientError(f"DeepSeek HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"DeepSeek request failed: {exc.reason}") from exc
