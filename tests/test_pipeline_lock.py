from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline_lock import (
    DEFAULT_LOCK_PATH,
    PIPELINE_LOCK_HELD_ENV,
    PipelineLockError,
    pipeline_lock,
)


class PipelineLockTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)
        self.lock_path = self.root / "pipeline.lock"

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_lock_can_be_acquired_and_released(self):
        with pipeline_lock(self.lock_path):
            self.assertTrue(self.lock_path.is_file())
            self.assertGreaterEqual(self.lock_path.stat().st_size, 1)

            marker = os.environ.get(PIPELINE_LOCK_HELD_ENV)
            self.assertRegex(marker or "", r"^[0-9a-f]{64}$")

        self.assertTrue(self.lock_path.is_file())

        with pipeline_lock(self.lock_path):
            pass

    def test_second_process_cannot_acquire_active_lock(self):
        child_script = """
import sys
import time
from pathlib import Path
from src.pipeline_lock import pipeline_lock

with pipeline_lock(Path(sys.argv[1])):
    print("LOCK_ACQUIRED", flush=True)
    time.sleep(1.5)
"""

        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                child_script,
                str(self.lock_path),
            ],
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            self.assertEqual(
                process.stdout.readline().strip(),
                "LOCK_ACQUIRED",
            )

            with self.assertRaises(PipelineLockError):
                with pipeline_lock(self.lock_path):
                    pass

        finally:
            try:
                _, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                _, stderr = process.communicate()
                self.fail(f"Lock test subprocess did not exit: {stderr}")

        self.assertEqual(process.returncode, 0, msg=stderr)

        with pipeline_lock(self.lock_path):
            pass

    def test_lock_is_released_when_work_raises_an_exception(self):
        with self.assertRaisesRegex(
            ValueError,
            "simulated pipeline failure",
        ):
            with pipeline_lock(self.lock_path):
                raise ValueError("simulated pipeline failure")

        with pipeline_lock(self.lock_path):
            pass

    def test_inherited_valid_token_skips_child_reacquisition(self):
        token = "a" * 64

        with patch.dict(
            os.environ,
            {PIPELINE_LOCK_HELD_ENV: token},
        ):
            with pipeline_lock(self.lock_path):
                self.assertFalse(self.lock_path.exists())

    def test_invalid_marker_does_not_bypass_lock(self):
        with patch.dict(
            os.environ,
            {PIPELINE_LOCK_HELD_ENV: "not-a-valid-token"},
        ):
            with pipeline_lock(self.lock_path):
                self.assertTrue(self.lock_path.is_file())

    def test_lock_marker_is_restored_after_release(self):
        previous_marker = os.environ.get(PIPELINE_LOCK_HELD_ENV)

        with pipeline_lock(self.lock_path):
            self.assertRegex(
                os.environ.get(PIPELINE_LOCK_HELD_ENV, ""),
                r"^[0-9a-f]{64}$",
            )

        self.assertEqual(
            os.environ.get(PIPELINE_LOCK_HELD_ENV),
            previous_marker,
        )

    def test_child_process_inherits_parent_lock_without_reacquiring(self):
        child_script = """
import sys
from pathlib import Path
from src.pipeline_lock import pipeline_lock

with pipeline_lock(Path(sys.argv[1])):
    print("CHILD_LOCK_CONTEXT_ENTERED", flush=True)
"""

        with pipeline_lock(self.lock_path):
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child_script,
                    str(self.lock_path),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("CHILD_LOCK_CONTEXT_ENTERED", result.stdout)

    def test_default_lock_path_is_inside_ignored_data_directory(self):
        expected = (
            PROJECT_ROOT
            / "data"
            / "staging"
            / ".mandimitra_pipeline.lock"
        )

        self.assertEqual(DEFAULT_LOCK_PATH, expected)


if __name__ == "__main__":
    unittest.main()
