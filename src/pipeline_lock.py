from __future__ import annotations

import os
import re
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LOCK_PATH = (
    PROJECT_ROOT
    / "data"
    / "staging"
    / ".mandimitra_pipeline.lock"
)

PIPELINE_LOCK_HELD_ENV = "MANDIMITRA_PIPELINE_LOCK_HELD"

_TOKEN_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class PipelineLockError(RuntimeError):
    """Raised when another process already owns the pipeline lock."""


def _has_inherited_lock_token() -> bool:
    """
    Check for a valid handoff token inherited from a lock-owning process.

    The token is generated when the coordinator acquires the lock and
    inherited automatically by its subprocesses.
    """
    marker = os.environ.get(PIPELINE_LOCK_HELD_ENV, "")
    return _TOKEN_PATTERN.fullmatch(marker) is not None


@contextmanager
def pipeline_lock(
    lock_path: Path | str | None = None,
) -> Iterator[None]:
    """
    Prevent overlapping MandiMitra pipeline executions.

    Uses msvcrt on Windows and fcntl on Unix-like systems.

    A child launched by the locked coordinator inherits a temporary
    handoff token and does not attempt to acquire the lock again.

    The lock file is deliberately retained after release.
    """
    if _has_inherited_lock_token():
        yield
        return

    target = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)

        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()

        lock_file.seek(0)

        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_NBLCK,
                    1,
                )
            except OSError as exc:
                raise PipelineLockError(
                    "Another MandiMitra pipeline execution is already active. "
                    f"Lock file: {target}"
                ) from exc

            def release_lock() -> None:
                lock_file.seek(0)
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_UNLCK,
                    1,
                )

        else:
            import fcntl

            try:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except OSError as exc:
                raise PipelineLockError(
                    "Another MandiMitra pipeline execution is already active. "
                    f"Lock file: {target}"
                ) from exc

            def release_lock() -> None:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_UN,
                )

        previous_marker = os.environ.get(PIPELINE_LOCK_HELD_ENV)

        # Generate a fresh handoff token for child processes.
        os.environ[PIPELINE_LOCK_HELD_ENV] = secrets.token_hex(32)

        try:
            yield
        finally:
            try:
                if previous_marker is None:
                    os.environ.pop(PIPELINE_LOCK_HELD_ENV, None)
                else:
                    os.environ[PIPELINE_LOCK_HELD_ENV] = previous_marker
            finally:
                release_lock()
