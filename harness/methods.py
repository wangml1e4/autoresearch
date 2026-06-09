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
