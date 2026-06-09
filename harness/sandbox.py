from __future__ import annotations

import shutil
from pathlib import Path


def prepare_workspace(source_autoresearch_path: str | Path, run_dir: str | Path) -> Path:
    source = Path(source_autoresearch_path)
    target_run_dir = Path(run_dir)
    workspace = target_run_dir / "workspace"

    if not source.exists():
        raise FileNotFoundError(f"source autoresearch path does not exist: {source}")
    if workspace.exists():
        shutil.rmtree(workspace)

    target_run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        workspace,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv", "runs"),
    )
    return workspace
