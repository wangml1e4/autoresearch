import tempfile
import unittest
from pathlib import Path

from harness.patching import apply_and_validate_patch


class PatchingTests(unittest.TestCase):
    def test_applies_train_py_patch_and_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")
            patch_text = """--- train.py
+++ train.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""

            result = apply_and_validate_patch(
                workspace=workspace,
                patch_text=patch_text,
                patch_path=root / "patches" / "round_001.diff",
            )

            self.assertEqual(result.event_type, "patch_applied")
            self.assertEqual(result.changed_files, ["train.py"])
            self.assertEqual((workspace / "train.py").read_text(encoding="utf-8"), "VALUE = 2\n")
            self.assertTrue((root / "patches" / "round_001.diff").exists())

    def test_applies_llm_patch_with_incorrect_hunk_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "train.py").write_text(
                "VALUE = 1\nLEARNING_RATE = 0.04\nOTHER = 2\n",
                encoding="utf-8",
            )
            patch_text = """--- train.py
+++ train.py
@@ -1,7 +1,7 @@
 VALUE = 1
-LEARNING_RATE = 0.04
+LEARNING_RATE = 0.0001
 OTHER = 2
"""

            result = apply_and_validate_patch(
                workspace=workspace,
                patch_text=patch_text,
                patch_path=root / "patches" / "round_001.diff",
            )

            self.assertEqual(result.event_type, "patch_applied")
            self.assertEqual(
                (workspace / "train.py").read_text(encoding="utf-8"),
                "VALUE = 1\nLEARNING_RATE = 0.0001\nOTHER = 2\n",
            )

    def test_rejects_forbidden_project_files(self):
        forbidden_files = ["prepare.py", "pyproject.toml", "uv.lock"]
        for filename in forbidden_files:
            with self.subTest(filename=filename):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    workspace = root / "workspace"
                    workspace.mkdir()
                    (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")
                    (workspace / filename).write_text("original\n", encoding="utf-8")
                    patch_text = f"""--- {filename}
+++ {filename}
@@ -1 +1 @@
-original
+changed
"""

                    result = apply_and_validate_patch(
                        workspace=workspace,
                        patch_text=patch_text,
                        patch_path=root / "patches" / "round_001.diff",
                    )

                    self.assertEqual(result.event_type, "patch_failed")
                    self.assertIn("only train.py", result.message)
                    self.assertEqual((workspace / filename).read_text(encoding="utf-8"), "original\n")

    def test_rejects_paths_outside_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")
            patch_text = """--- ../train.py
+++ ../train.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""

            result = apply_and_validate_patch(
                workspace=workspace,
                patch_text=patch_text,
                patch_path=root / "patches" / "round_001.diff",
            )

            self.assertEqual(result.event_type, "patch_failed")
            self.assertIn("outside workspace", result.message)
            self.assertEqual((workspace / "train.py").read_text(encoding="utf-8"), "VALUE = 1\n")

    def test_reports_syntax_error_after_successful_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "train.py").write_text("VALUE = 1\n", encoding="utf-8")
            patch_text = """--- train.py
+++ train.py
@@ -1 +1 @@
-VALUE = 1
+def broken(:
"""

            result = apply_and_validate_patch(
                workspace=workspace,
                patch_text=patch_text,
                patch_path=root / "patches" / "round_001.diff",
            )

            self.assertEqual(result.event_type, "syntax_error")
            self.assertIn("py_compile", result.message)
            self.assertEqual((workspace / "train.py").read_text(encoding="utf-8"), "def broken(:\n")


if __name__ == "__main__":
    unittest.main()
