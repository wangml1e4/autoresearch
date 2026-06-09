from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


FORBIDDEN_FILES = {"prepare.py", "pyproject.toml", "uv.lock"}
ALLOWED_FILE = Path("train.py")


@dataclass(frozen=True)
class PatchResult:
    event_type: str
    message: str
    changed_files: list[str]
    patch_path: Path
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "message": self.message,
            "changed_files": list(self.changed_files),
            "patch_path": str(self.patch_path),
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def apply_and_validate_patch(workspace: str | Path, patch_text: str, patch_path: str | Path) -> PatchResult:
    workspace_path = Path(workspace).resolve()
    output_path = Path(patch_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_patch = patch_text if patch_text.endswith("\n") else f"{patch_text}\n"
    output_path.write_text(normalized_patch, encoding="utf-8")

    try:
        changed_files = _extract_changed_files(normalized_patch)
        _validate_changed_files(changed_files)
    except ValueError as exc:
        return PatchResult(
            event_type="patch_failed",
            message=str(exc),
            changed_files=[],
            patch_path=output_path,
        )

    check = _run(["git", "apply", "--check", "--recount", str(output_path)], cwd=workspace_path)
    if check.returncode != 0:
        return PatchResult(
            event_type="patch_failed",
            message=f"git apply --check failed: {_compact_output(check)}",
            changed_files=changed_files,
            patch_path=output_path,
            stdout=check.stdout,
            stderr=check.stderr,
        )

    train_path = workspace_path / "train.py"
    original_train = train_path.read_bytes()

    apply = _run(["git", "apply", "--recount", str(output_path)], cwd=workspace_path)
    if apply.returncode != 0:
        return PatchResult(
            event_type="patch_failed",
            message=f"git apply failed: {_compact_output(apply)}",
            changed_files=changed_files,
            patch_path=output_path,
            stdout=apply.stdout,
            stderr=apply.stderr,
        )

    compile_result = _run([sys.executable, "-m", "py_compile", str(workspace_path / "train.py")], cwd=workspace_path)
    if compile_result.returncode != 0:
        train_path.write_bytes(original_train)
        return PatchResult(
            event_type="syntax_error",
            message=f"py_compile failed: {_compact_output(compile_result)}",
            changed_files=changed_files,
            patch_path=output_path,
            stdout=compile_result.stdout,
            stderr=compile_result.stderr,
        )

    return PatchResult(
        event_type="patch_applied",
        message="patch applied and train.py compiled",
        changed_files=changed_files,
        patch_path=output_path,
        stdout=apply.stdout,
        stderr=apply.stderr,
    )


def _extract_changed_files(patch_text: str) -> list[str]:
    paths: list[str] = []
    lines = patch_text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                paths.extend([parts[2], parts[3]])
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            for header in [line, lines[index + 1]]:
                raw_path = header[4:].split("\t", 1)[0].strip()
                if raw_path != "/dev/null":
                    paths.append(raw_path)

    changed_files: list[str] = []
    for raw_path in paths:
        normalized = _normalize_patch_path(raw_path)
        if normalized not in changed_files:
            changed_files.append(normalized)
    if not changed_files:
        raise ValueError("patch_failed: patch must be a unified diff for train.py")
    return changed_files


def _normalize_patch_path(raw_path: str) -> str:
    path_text = raw_path
    if path_text.startswith("a/") or path_text.startswith("b/"):
        path_text = path_text[2:]
    path = Path(path_text)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"patch_failed: path outside workspace is not allowed: {raw_path}")
    return path.as_posix()


def _validate_changed_files(changed_files: list[str]) -> None:
    for filename in changed_files:
        if filename in FORBIDDEN_FILES or Path(filename) != ALLOWED_FILE:
            raise ValueError(f"patch_failed: patch may modify only train.py; received {filename}")


def _run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def _compact_output(result: subprocess.CompletedProcess[str]) -> str:
    output = (result.stderr or result.stdout or "").strip()
    return output.splitlines()[-1] if output else f"exit code {result.returncode}"
