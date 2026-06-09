from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


@dataclass(frozen=True)
class ExperimentConfig:
    source_autoresearch_path: Path
    runs_dir: Path
    methods: list[str]
    seeds: list[int]
    rounds_per_episode: int
    dry_run: bool
    heartbeat_period: int
    heartbeat_consecutive_discards: int
    reject_near_duplicates: bool
    overwrite_runs: bool = False

    @classmethod
    def load(cls, path: str | Path, base_dir: str | Path | None = None) -> "ExperimentConfig":
        config_path = Path(path).expanduser()
        config_file = config_path if config_path.is_absolute() else (Path.cwd() / config_path).resolve()
        root = Path(base_dir).resolve() if base_dir else config_file.parent
        data = json.loads(config_file.read_text(encoding="utf-8"))
        return cls.from_dict(data, root)

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> "ExperimentConfig":
        heartbeat = dict(data.get("heartbeat", {}))
        dedup = dict(data.get("dedup", {}))
        config = cls(
            source_autoresearch_path=_resolve_path(data["source_autoresearch_path"], base_dir),
            runs_dir=_resolve_path(data["runs_dir"], base_dir),
            methods=list(data["methods"]),
            seeds=[int(seed) for seed in data["seeds"]],
            rounds_per_episode=int(data["rounds_per_episode"]),
            dry_run=bool(data["dry_run"]),
            heartbeat_period=int(heartbeat.get("period", 5)),
            heartbeat_consecutive_discards=int(heartbeat.get("consecutive_discards", 3)),
            reject_near_duplicates=bool(dedup.get("reject_near_duplicates", True)),
            overwrite_runs=bool(data.get("overwrite_runs", False)),
        )
        if not config.dry_run:
            raise ValueError("Phase A runner only supports dry_run=true")
        return config

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_autoresearch_path": str(self.source_autoresearch_path),
            "runs_dir": str(self.runs_dir),
            "methods": list(self.methods),
            "seeds": list(self.seeds),
            "rounds_per_episode": self.rounds_per_episode,
            "dry_run": self.dry_run,
            "heartbeat": {
                "period": self.heartbeat_period,
                "consecutive_discards": self.heartbeat_consecutive_discards,
            },
            "dedup": {
                "reject_near_duplicates": self.reject_near_duplicates,
            },
            "overwrite_runs": self.overwrite_runs,
        }
