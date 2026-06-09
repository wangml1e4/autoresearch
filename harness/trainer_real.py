from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from .schemas import Proposal, TrainingResult


class RealTrainer:
    def __init__(
        self,
        workspace: str | Path,
        run_dir: str | Path,
        timeout_seconds: float,
        command: list[str] | tuple[str, ...] = ("uv", "run", "train.py"),
    ) -> None:
        self.workspace = Path(workspace)
        self.run_dir = Path(run_dir)
        self.timeout_seconds = timeout_seconds
        self.command = list(command)

    def run(self, proposal: Proposal, experiment_id: str, best_val_bpb: float) -> TrainingResult:
        start = time.monotonic()
        try:
            completed = subprocess.run(
                self.command,
                cwd=self.workspace,
                text=True,
                capture_output=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_minutes = (time.monotonic() - start) / 60.0
            stdout = _coerce_output(exc.stdout)
            stderr = _coerce_output(exc.stderr)
            self._write_logs(experiment_id, stdout, stderr)
            return TrainingResult(
                experiment_id=experiment_id,
                val_bpb=best_val_bpb,
                peak_vram_mb=0.0,
                num_steps=0,
                total_tokens_m=0.0,
                status="crash",
                failure_reason="trainer_timeout",
                gpu_minutes=elapsed_minutes,
            )

        elapsed_minutes = (time.monotonic() - start) / 60.0
        self._write_logs(experiment_id, completed.stdout, completed.stderr)
        if completed.returncode != 0:
            return TrainingResult(
                experiment_id=experiment_id,
                val_bpb=best_val_bpb,
                peak_vram_mb=0.0,
                num_steps=0,
                total_tokens_m=0.0,
                status="crash",
                failure_reason=f"trainer_exit_code_{completed.returncode}",
                gpu_minutes=elapsed_minutes,
            )

        output = f"{completed.stdout}\n{completed.stderr}"
        try:
            val_bpb = _parse_float(output, "val_bpb")
            peak_vram_mb = _parse_float(output, "peak_vram_mb")
            total_tokens_m = _parse_float(output, "total_tokens_M")
            num_steps = _parse_int(output, "num_steps")
        except ValueError as exc:
            return TrainingResult(
                experiment_id=experiment_id,
                val_bpb=best_val_bpb,
                peak_vram_mb=0.0,
                num_steps=0,
                total_tokens_m=0.0,
                status="crash",
                failure_reason=str(exc),
                gpu_minutes=elapsed_minutes,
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
            gpu_minutes=elapsed_minutes,
        )

    def _write_logs(self, experiment_id: str, stdout: str, stderr: str) -> None:
        log_dir = self.run_dir / "trainer_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{experiment_id}.stdout.log").write_text(stdout, encoding="utf-8")
        (log_dir / f"{experiment_id}.stderr.log").write_text(stderr, encoding="utf-8")


def _parse_float(output: str, field: str) -> float:
    match = re.search(rf"^{re.escape(field)}:\s*([0-9]+(?:\.[0-9]+)?)\s*$", output, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"missing_{field}")
    return float(match.group(1))


def _parse_int(output: str, field: str) -> int:
    match = re.search(rf"^{re.escape(field)}:\s*([0-9]+)\s*$", output, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"missing_{field}")
    return int(match.group(1))


def _coerce_output(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)
