from __future__ import annotations

import json
from pathlib import Path

from .schemas import ExperimentSignature, MemoryItem


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: list[MemoryItem] = []
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.items.append(MemoryItem.from_dict(json.loads(line)))

    def append(self, item: MemoryItem) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")
        self.items.append(item)

    def latest(self, limit: int = 3) -> list[MemoryItem]:
        return list(reversed(self.items[-limit:]))

    def retrieve_related(self, signature: ExperimentSignature, limit: int = 3) -> list[MemoryItem]:
        scored: list[tuple[int, int, MemoryItem]] = []
        query_tags = set(signature.tags)
        for index, item in enumerate(self.items):
            score = 0
            if item.signature.target == signature.target:
                score += 2
            if item.signature.mechanism == signature.mechanism:
                score += 3
            if item.signature.operation == signature.operation:
                score += 1
            score += len(query_tags.intersection(item.tags))
            if score > 0:
                scored.append((score, index, item))

        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [item for _, _, item in scored[:limit]]
