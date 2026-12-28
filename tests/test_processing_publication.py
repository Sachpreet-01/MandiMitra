from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.processing import publication


class FilePublicationTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.staged = [
            self.root / "staged_manifest.csv",
            self.root / "staged_database.duckdb",
            self.root / "staged_summary.json",
        ]

        self.targets = [
            self.root / "production" / "processing_manifest.csv",
            self.root / "production" / "active_database.duckdb",
            self.root / "production" / "active_summary.json",
        ]

        self.journal = self.root / "publication.journal.json"

    def tearDown(self):
        self.temp_directory.cleanup()

    def create_staged_files(self):
        for index, path in enumerate(self.staged):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"new-content-{index}", encoding="utf-8")

    def create_previous_files(self):
        for index, path in enumerate(self.targets):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"old-content-{index}", encoding="utf-8")

    def publish(self, validate_published=None):
        replacements = list(zip(self.staged, self.targets))

        publication.publish_file_set(
            replacements=replacements,
            journal_path=self.journal,
            validate_published=validate_published,
        )

    def test_successful_publication_replaces_all_files(self):
        self.create_previous_files()
        self.create_staged_files()

        self.publish()

        for index, target in enumerate(self.targets):
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                f"new-content-{index}",
            )

        self.assertFalse(self.journal.exists())
        self.assertTrue(all(not path.exists() for path in self.staged))

    def test_validation_failure_restores_previous_files(self):
        self.create_previous_files()
        self.create_staged_files()

        def fail_validation():
            raise RuntimeError("simulated validation failure")

        with self.assertRaisesRegex(
            RuntimeError,
            "simulated validation failure",
        ):
            self.publish(validate_published=fail_validation)

        for index, target in enumerate(self.targets):
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                f"old-content-{index}",
            )

        self.assertFalse(self.journal.exists())

    def test_replacement_failure_restores_previous_files(self):
        self.create_previous_files()
        self.create_staged_files()

        original_replace = os.replace
        failed = False
        second_staged = self.staged[1].resolve()

        def fail_second_replacement(source, destination):
            nonlocal failed

            if Path(source).resolve() == second_staged and not failed:
                failed = True
                raise OSError("simulated replacement failure")

            return original_replace(source, destination)

        with patch.object(
            publication.os,
            "replace",
            side_effect=fail_second_replacement,
        ):
            with self.assertRaisesRegex(
                OSError,
                "simulated replacement failure",
            ):
                self.publish()

        self.assertTrue(failed)

        for index, target in enumerate(self.targets):
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                f"old-content-{index}",
            )

        self.assertFalse(self.journal.exists())

    def test_failed_first_publication_removes_new_files(self):
        self.create_staged_files()

        def fail_validation():
            raise RuntimeError("simulated first-publication failure")

        with self.assertRaisesRegex(
            RuntimeError,
            "simulated first-publication failure",
        ):
            self.publish(validate_published=fail_validation)

        for target in self.targets:
            self.assertFalse(target.exists())

        self.assertFalse(self.journal.exists())

    def test_recovery_restores_interrupted_publication(self):
        backup_directory = self.root / ".publication.backup-test"
        backup_directory.mkdir()

        existing_target = self.targets[0]
        newly_created_target = self.targets[1]

        existing_target.parent.mkdir(parents=True, exist_ok=True)

        existing_target.write_text("new-content", encoding="utf-8")
        newly_created_target.write_text("new-file", encoding="utf-8")

        backup_file = backup_directory / "previous.backup"
        backup_file.write_text("old-content", encoding="utf-8")

        payload = {
            "format_version": publication.JOURNAL_FORMAT_VERSION,
            "transaction_id": "test-transaction",
            "backup_directory": str(backup_directory.resolve()),
            "entries": [
                {
                    "target": str(existing_target.resolve()),
                    "originally_existed": True,
                    "backup": str(backup_file.resolve()),
                },
                {
                    "target": str(newly_created_target.resolve()),
                    "originally_existed": False,
                    "backup": None,
                },
            ],
        }

        self.journal.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

        recovered = publication.recover_file_publication(self.journal)

        self.assertTrue(recovered)
        self.assertEqual(
            existing_target.read_text(encoding="utf-8"),
            "old-content",
        )
        self.assertFalse(newly_created_target.exists())
        self.assertFalse(self.journal.exists())
        self.assertFalse(backup_directory.exists())



    def test_recovery_validates_all_entries_before_restoring_any_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            journal = root / "publication.journal.json"
            backup_directory = root / ".publication.backup-preflight"
            backup_directory.mkdir()

            transaction_id = "test-preflight"

            first_target = root / "first.txt"
            second_target = root / "second.txt"

            first_target.write_text("new-first", encoding="utf-8")
            second_target.write_text("new-second", encoding="utf-8")

            valid_backup = backup_directory / "first.backup"
            valid_backup.write_text("old-first", encoding="utf-8")

            missing_backup = backup_directory / "missing.backup"

            payload = {
                "format_version": publication.JOURNAL_FORMAT_VERSION,
                "transaction_id": transaction_id,
                "backup_directory": str(backup_directory.resolve()),
                "entries": [
                    {
                        "target": str(second_target.resolve()),
                        "originally_existed": True,
                        "backup": str(missing_backup.resolve()),
                    },
                    {
                        "target": str(first_target.resolve()),
                        "originally_existed": True,
                        "backup": str(valid_backup.resolve()),
                    },
                ],
            }

            journal.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            with self.assertRaises(FileNotFoundError):
                publication.recover_file_publication(journal)

            # Recovery must validate every backup before changing any target.
            self.assertEqual(
                first_target.read_text(encoding="utf-8"),
                "new-first",
            )

            self.assertEqual(
                second_target.read_text(encoding="utf-8"),
                "new-second",
            )

            # Preserve recovery information when preflight validation fails.
            self.assertTrue(journal.is_file())
            self.assertTrue(backup_directory.is_dir())


if __name__ == "__main__":
    unittest.main()
