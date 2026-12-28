from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Callable


JOURNAL_FORMAT_VERSION = 1


def _write_journal(path: Path, payload: dict) -> None:
    """Write the recovery journal before replacing any published files."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def recover_file_publication(journal_path: Path) -> bool:
    """
    Restore a previous file set after an interrupted publication.

    Validate the complete journal and every required backup before changing
    any published file. Retain recovery information if restoration fails.
    """
    if not journal_path.is_file():
        return False

    try:
        payload = json.loads(
            journal_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot read publication recovery journal: {journal_path}"
        ) from exc

    if not isinstance(payload, dict):
        raise RuntimeError("Publication recovery journal must be an object.")

    if payload.get("format_version") != JOURNAL_FORMAT_VERSION:
        raise RuntimeError(
            "Unsupported publication recovery journal version."
        )

    transaction_id = payload.get("transaction_id")
    entries = payload.get("entries")
    backup_directory_value = payload.get("backup_directory")

    if (
        not isinstance(transaction_id, str)
        or not transaction_id
        or not all(
            character.isalnum() or character in "-_"
            for character in transaction_id
        )
    ):
        raise RuntimeError(
            "Invalid transaction ID in publication recovery journal."
        )

    if not isinstance(entries, list) or not entries:
        raise RuntimeError(
            "Publication recovery journal has no valid entries."
        )

    if (
        not isinstance(backup_directory_value, str)
        or not backup_directory_value.strip()
    ):
        raise RuntimeError(
            "Invalid backup directory in publication recovery journal."
        )

    journal_resolved = journal_path.resolve()
    backup_directory = Path(backup_directory_value).resolve()

    if backup_directory.parent != journal_resolved.parent:
        raise RuntimeError(
            "Publication backup directory is outside the expected location."
        )

    if not backup_directory.is_dir():
        raise FileNotFoundError(
            f"Publication backup directory is missing: {backup_directory}"
        )

    # Preflight every journal entry before changing any published file.
    validated_entries = []
    seen_targets: set[Path] = set()
    seen_backups: set[Path] = set()

    for entry in entries:
        if not isinstance(entry, dict):
            raise RuntimeError("Invalid publication journal entry.")

        target_value = entry.get("target")
        originally_existed = entry.get("originally_existed")
        backup_value = entry.get("backup")

        if not isinstance(target_value, str) or not target_value.strip():
            raise RuntimeError(
                "Invalid target path in publication recovery journal."
            )

        if not isinstance(originally_existed, bool):
            raise RuntimeError(
                "Invalid original-file state in publication journal."
            )

        target = Path(target_value).resolve()

        if target == journal_resolved:
            raise RuntimeError(
                "Publication recovery target cannot be the recovery journal."
            )

        if target.is_relative_to(backup_directory):
            raise RuntimeError(
                "Publication recovery target cannot be inside the backup directory."
            )

        if target in seen_targets:
            raise RuntimeError(
                f"Duplicate publication recovery target: {target}"
            )

        if target.exists() and not target.is_file():
            raise ValueError(
                f"Publication recovery target is not a regular file: {target}"
            )

        seen_targets.add(target)

        backup = None

        if originally_existed:
            if not isinstance(backup_value, str) or not backup_value.strip():
                raise RuntimeError(
                    f"Missing backup path for publication target: {target}"
                )

            backup = Path(backup_value).resolve()

            if (
                backup == backup_directory
                or not backup.is_relative_to(backup_directory)
            ):
                raise RuntimeError(
                    "Publication backup path is outside its backup directory."
                )

            if backup in seen_backups:
                raise RuntimeError(
                    f"Duplicate publication backup path: {backup}"
                )

            if not backup.is_file():
                raise FileNotFoundError(
                    f"Required publication backup is missing: {backup}"
                )

            seen_backups.add(backup)

        elif backup_value is not None:
            raise RuntimeError(
                "Unexpected backup path for a target that did not previously exist."
            )

        validated_entries.append({
            "target": target,
            "originally_existed": originally_existed,
            "backup": backup,
        })

    # All entries and required backups are valid. Restoration can now begin.
    for entry in reversed(validated_entries):
        target = entry["target"]

        if entry["originally_existed"]:
            backup = entry["backup"]

            target.parent.mkdir(parents=True, exist_ok=True)

            restore_path = target.with_name(
                f".{target.name}.{transaction_id}.restore.tmp"
            )

            try:
                shutil.copy2(backup, restore_path)
                os.replace(restore_path, target)
            finally:
                restore_path.unlink(missing_ok=True)

        else:
            target.unlink(missing_ok=True)

    # Remove the journal only after every previous file has been restored.
    journal_path.unlink()

    # Backup cleanup is not part of rollback correctness.
    shutil.rmtree(backup_directory, ignore_errors=True)

    return True

def publish_file_set(
    replacements: list[tuple[Path, Path]],
    journal_path: Path,
    validate_published: Callable[[], None] | None = None,
) -> None:
    """
    Publish related files with backup and rollback protection.

    Each replacement is a (staged_path, final_path) pair.

    All staged files must be prepared and validated before this function
    is called. Staged files and their final destinations must be on the
    same filesystem so that os.replace can publish them atomically.

    The recovery journal allows a later process to restore the previous
    file set if publication is interrupted.
    """
    if not replacements:
        raise ValueError("No files were supplied for publication.")

    if journal_path.exists():
        recover_file_publication(journal_path)

    journal_path.parent.mkdir(parents=True, exist_ok=True)

    transaction_id = uuid.uuid4().hex

    backup_directory = journal_path.parent / (
        f".{journal_path.stem}.{transaction_id}.backup"
    )

    seen_targets: set[Path] = set()
    normalized: list[tuple[Path, Path]] = []

    for staged_path, final_path in replacements:
        staged = staged_path.resolve()
        target = final_path.resolve()

        if staged == target:
            raise ValueError(
                f"Staged and final paths must differ: {target}"
            )

        if target == journal_path.resolve():
            raise ValueError(
                "The recovery journal cannot be a publication target."
            )

        if target in seen_targets:
            raise ValueError(
                f"Duplicate publication target: {target}"
            )

        if not staged.is_file():
            raise FileNotFoundError(
                f"Staged publication file not found: {staged}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)

        if staged.stat().st_dev != target.parent.stat().st_dev:
            raise ValueError(
                "Staged and final files must be on the same filesystem: "
                f"{staged} -> {target}"
            )

        seen_targets.add(target)
        normalized.append((staged, target))

    entries = []

    try:
        backup_directory.mkdir(parents=True, exist_ok=False)

        # Preserve every previous file before publishing any replacement.
        for index, (staged, target) in enumerate(normalized):
            originally_existed = target.exists()
            backup_path = None

            if originally_existed:
                if not target.is_file():
                    raise ValueError(
                        f"Publication target is not a regular file: {target}"
                    )

                backup_path = backup_directory / (
                    f"{index:03d}_{target.name}.backup"
                )

                shutil.copy2(target, backup_path)

                if backup_path.stat().st_size != target.stat().st_size:
                    raise RuntimeError(
                        f"Publication backup size mismatch: {target}"
                    )

            entries.append({
                "target": str(target),
                "originally_existed": originally_existed,
                "backup": str(backup_path) if backup_path else None,
            })

        # The journal is written only after all required backups exist.
        journal = {
            "format_version": JOURNAL_FORMAT_VERSION,
            "transaction_id": transaction_id,
            "backup_directory": str(backup_directory.resolve()),
            "entries": entries,
        }

        _write_journal(journal_path, journal)

        # Publish in the supplied order.
        for staged, target in normalized:
            os.replace(staged, target)

        # Validate the complete published file set before committing.
        if validate_published is not None:
            validate_published()

        # Removing the journal marks the publication as committed.
        journal_path.unlink()

    except BaseException:
        if journal_path.is_file():
            try:
                recover_file_publication(journal_path)
            except BaseException as recovery_error:
                raise RuntimeError(
                    "Publication failed and automatic rollback also failed. "
                    f"Preserve the recovery journal at {journal_path} "
                    "and its backup directory. Do not delete either."
                ) from recovery_error
        else:
            shutil.rmtree(backup_directory, ignore_errors=True)

        raise

    # A failed backup cleanup does not invalidate a committed publication.
    shutil.rmtree(backup_directory, ignore_errors=True)
