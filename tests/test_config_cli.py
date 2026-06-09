import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from harness.config import ExperimentConfig


class ConfigCliTests(unittest.TestCase):
    def test_config_relative_paths_resolve_from_config_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            config_dir = root / "configs"
            source = root / "autoresearch"
            outside = Path(tmp) / "outside"
            config_dir.mkdir(parents=True)
            source.mkdir()
            outside.mkdir()
            config_path = config_dir / "dry_run.json"
            config_path.write_text(
                json.dumps(
                    {
                        "source_autoresearch_path": "../autoresearch",
                        "runs_dir": "../runs",
                        "methods": ["baseline"],
                        "seeds": [1],
                        "rounds_per_episode": 1,
                        "dry_run": True,
                    }
                ),
                encoding="utf-8",
            )

            original_cwd = Path.cwd()
            try:
                os.chdir(outside)
                config = ExperimentConfig.load(config_path)
            finally:
                os.chdir(original_cwd)

            self.assertEqual(config.source_autoresearch_path, source.resolve())
            self.assertEqual(config.runs_dir, (root / "runs").resolve())

    def test_config_loads_agent_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "dry_run.json"
            config_path.write_text(
                json.dumps(
                    {
                        "source_autoresearch_path": "autoresearch",
                        "runs_dir": "runs",
                        "methods": ["baseline"],
                        "seeds": [1],
                        "rounds_per_episode": 1,
                        "dry_run": True,
                        "agent_mode": "deepseek",
                        "model": "deepseek-v4-flash",
                        "deepseek_base_url": "https://api.deepseek.com",
                        "max_schema_retries": 3,
                        "max_patch_retries": 2,
                        "llm_input_cost_per_mtoken": 0.1,
                        "llm_output_cost_per_mtoken": 0.2,
                    }
                ),
                encoding="utf-8",
            )

            config = ExperimentConfig.load(config_path)

            self.assertEqual(config.agent_mode, "deepseek")
            self.assertEqual(config.model, "deepseek-v4-flash")
            self.assertEqual(config.max_schema_retries, 3)
            self.assertEqual(config.max_patch_retries, 2)
            self.assertEqual(config.llm_input_cost_per_mtoken, 0.1)
            self.assertEqual(config.llm_output_cost_per_mtoken, 0.2)

    def test_cli_run_works_from_outside_repo_with_absolute_config(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            config_dir = root / "configs"
            source = root / "autoresearch"
            outside = Path(tmp) / "outside"
            config_dir.mkdir(parents=True)
            source.mkdir()
            outside.mkdir()
            (source / "train.py").write_text("print('source train file')\n", encoding="utf-8")
            config_path = config_dir / "dry_run.json"
            config_path.write_text(
                json.dumps(
                    {
                        "source_autoresearch_path": "../autoresearch",
                        "runs_dir": "../runs",
                        "methods": ["baseline"],
                        "seeds": [1],
                        "rounds_per_episode": 1,
                        "dry_run": True,
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(repo_root)

            result = subprocess.run(
                [sys.executable, "-m", "harness.cli", "run", "--config", str(config_path)],
                cwd=outside,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "runs" / "baseline_seed1" / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
