from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import threading
import urllib.request
import uuid
import zipfile

from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

import duckdb
import streamlit as st

from src.pipeline_lock import pipeline_lock
from src.data_contracts import FORECAST_REQUIRED_COLUMNS


RELEASES_DIRECTORY_NAME = "mandimitra_cloud_releases"
ACTIVE_RELEASE_POINTER_NAME = "active_cloud_release.json"
READY_MARKER_NAME = ".cloud_bundle_ready.json"
BUNDLE_FORMAT_VERSION = 1
EXPECTED_FORECAST_HORIZONS = {1, 3, 7}

_CLOUD_BOOTSTRAP_THREAD_LOCK = threading.RLock()


def get_data_bundle_url() -> str:
    """Read the public data-bundle URL from Streamlit Secrets or an env var."""
    env_value = os.getenv("MANDIMITRA_DATA_BUNDLE_URL", "").strip()

    if env_value:
        return env_value

    try:
        return str(st.secrets.get("DATA_BUNDLE_URL", "")).strip()
    except Exception:
        # Local development normally has no Streamlit secrets file.
        return ""


@contextmanager
def _cloud_bootstrap_lock(data_root: Path) -> Iterator[None]:
    """Serialize cloud bootstrap operations within and across processes."""
    lock_path = data_root / ".mandimitra_cloud_bootstrap.lock"

    with _CLOUD_BOOTSTRAP_THREAD_LOCK:
        with pipeline_lock(lock_path):
            yield


def _safe_relative_path(root: Path, raw_path: str) -> Path:
    """Resolve a portable ZIP/manifest path without allowing traversal."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("A bundle path must be a non-empty string.")

    if "\x00" in raw_path or "\\" in raw_path:
        raise ValueError(f"Unsafe path in data-bundle manifest: {raw_path}")

    relative = PurePosixPath(raw_path)

    if (
        relative.is_absolute()
        or not relative.parts
        or ".." in relative.parts
        or ":" in relative.parts[0]
    ):
        raise ValueError(f"Unsafe path in data-bundle manifest: {raw_path}")

    target = (root / Path(*relative.parts)).resolve()

    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe path in data-bundle manifest: {raw_path}")

    return target


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    """
    Extract regular files only after validating every archive member.

    Manual extraction avoids relying on ZIP path handling for Windows
    backslashes, symlinks and duplicate member names.
    """
    destination.mkdir(parents=True, exist_ok=True)

    seen_members: set[str] = set()

    for member in archive.infolist():
        if member.flag_bits & 0x1:
            raise ValueError(
                f"Encrypted members are not supported: {member.filename}"
            )

        if member.is_dir():
            raw_name = member.filename.rstrip("/")
        else:
            raw_name = member.filename

        target = _safe_relative_path(destination, raw_name)
        normalized_name = PurePosixPath(raw_name).as_posix()

        if normalized_name in seen_members:
            raise ValueError(
                f"Duplicate file in data bundle: {member.filename}"
            )

        seen_members.add(normalized_name)

        unix_mode = member.external_attr >> 16

        if stat.S_ISLNK(unix_mode):
            raise ValueError(
                f"Symbolic links are not permitted in data bundles: {member.filename}"
            )

        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            with archive.open(member, "r") as source:
                with target.open("xb") as output:
                    shutil.copyfileobj(
                        source,
                        output,
                        length=1024 * 1024,
                    )
        except FileExistsError as exc:
            raise ValueError(
                f"Duplicate extraction target: {member.filename}"
            ) from exc


def _sql_file_list(paths: list[Path]) -> str:
    """Create a DuckDB-compatible list of safely quoted file paths."""
    if not paths:
        raise ValueError(
            "Cannot build a DuckDB file list from an empty list."
        )

    quoted = []

    for path in paths:
        value = path.resolve().as_posix().replace("'", "''")
        quoted.append(f"'{value}'")

    return "[" + ", ".join(quoted) + "]"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file through a temporary file and atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(
                payload,
                output,
                indent=2,
                ensure_ascii=False,
            )
            output.flush()
            os.fsync(output.fileno())

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    """Read a JSON object and report malformed deployment metadata clearly."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Could not read {description}: {path}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"{description} must contain a JSON object: {path}"
        )

    return payload


def _validate_iso_date(value: Any, description: str) -> str:
    """Require an exact YYYY-MM-DD date."""
    if not isinstance(value, str):
        raise ValueError(f"{description} must be a YYYY-MM-DD string.")

    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {description}: {value!r}"
        ) from exc

    if parsed.isoformat() != value:
        raise ValueError(
            f"Invalid {description}: {value!r}"
        )

    return value


def _validate_string_path_list(
    value: Any,
    description: str,
    bundle_root: Path,
    required_prefix: str,
) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Bundle manifest must contain a non-empty {description} list."
        )

    result = []
    seen = set()

    for raw_path in value:
        path = _safe_relative_path(bundle_root, raw_path)

        if not path.is_relative_to(
            (bundle_root / required_prefix).resolve()
        ):
            raise ValueError(
                f"{description} path must be inside {required_prefix}/: {raw_path}"
            )

        normalized = path.relative_to(bundle_root.resolve()).as_posix()

        if normalized in seen:
            raise ValueError(
                f"Duplicate path in {description}: {raw_path}"
            )

        seen.add(normalized)
        result.append(normalized)

    return result


def _validate_manifest(
    bundle_root: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Validate the bundle manifest's structure and date relationships."""
    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError("Unsupported MandiMitra data-bundle format version.")

    bundle_id = manifest.get("bundle_id")

    if not isinstance(bundle_id, str) or not bundle_id.strip():
        raise ValueError("The bundle manifest has an invalid bundle_id.")

    as_of_date = _validate_iso_date(
        manifest.get("as_of_date"),
        "bundle as_of_date",
    )

    historical_files = _validate_string_path_list(
        manifest.get("historical_files"),
        "historical_files",
        bundle_root,
        "historical",
    )

    forecast_files = _validate_string_path_list(
        manifest.get("forecast_files"),
        "forecast_files",
        bundle_root,
        "predictions",
    )

    raw_refreshed_dates = manifest.get("refreshed_dates")

    if not isinstance(raw_refreshed_dates, list):
        raise ValueError("Bundle refreshed_dates must be a list.")

    refreshed_dates = [
        _validate_iso_date(value, "refreshed date")
        for value in raw_refreshed_dates
    ]

    if len(refreshed_dates) != len(set(refreshed_dates)):
        raise ValueError("Bundle refreshed_dates contains duplicates.")

    raw_incremental_entries = manifest.get("incremental_files")

    if not isinstance(raw_incremental_entries, list):
        raise ValueError("Bundle incremental_files must be a list.")

    incremental_entries = []
    seen_incremental_dates = set()
    seen_incremental_paths = set()

    for entry in raw_incremental_entries:
        if not isinstance(entry, dict):
            raise ValueError(
                "Invalid incremental file entry in data-bundle manifest."
            )

        arrival_date = _validate_iso_date(
            entry.get("arrival_date"),
            "incremental arrival_date",
        )

        if arrival_date not in refreshed_dates:
            raise ValueError(
                f"Incremental date {arrival_date} is absent from refreshed_dates."
            )

        if arrival_date in seen_incremental_dates:
            raise ValueError(
                f"Duplicate incremental date: {arrival_date}"
            )

        raw_path = entry.get("path")
        path = _safe_relative_path(bundle_root, raw_path)

        if not path.is_relative_to(
            (bundle_root / "incremental").resolve()
        ):
            raise ValueError(
                f"Incremental path must be inside incremental/: {raw_path}"
            )

        normalized_path = path.relative_to(
            bundle_root.resolve()
        ).as_posix()

        if normalized_path in seen_incremental_paths:
            raise ValueError(
                f"Duplicate incremental path: {raw_path}"
            )

        seen_incremental_dates.add(arrival_date)
        seen_incremental_paths.add(normalized_path)

        incremental_entries.append({
            "arrival_date": arrival_date,
            "path": normalized_path,
        })

    return {
        "bundle_id": bundle_id,
        "as_of_date": as_of_date,
        "historical_files": historical_files,
        "refreshed_dates": refreshed_dates,
        "incremental_files": incremental_entries,
        "forecast_files": forecast_files,
    }


def _forecast_date_from_filename(path: Path) -> date:
    suffix = path.stem.rsplit("_", 1)[-1]

    try:
        parsed = datetime.strptime(suffix, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(
            f"Unexpected forecast archive filename: {path.name}"
        ) from exc

    return parsed


def _validate_parquet_file(
    path: Path,
    required_columns: set[str],
) -> set[str]:
    with duckdb.connect(":memory:") as connection:
        schema = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(path)],
        ).fetchall()

    columns = {row[0] for row in schema}
    missing = required_columns - columns

    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    return columns


def _validate_forecast_file(path: Path) -> None:
    """Validate forecast snapshot dates and all expected horizons."""
    expected_date = _forecast_date_from_filename(path)

    _validate_parquet_file(path, FORECAST_REQUIRED_COLUMNS)

    with duckdb.connect(":memory:") as connection:
        row_count, minimum, maximum, mismatched = connection.execute(
            """
            SELECT
                COUNT(*),
                MIN(CAST(Data_Snapshot_Date AS DATE)),
                MAX(CAST(Data_Snapshot_Date AS DATE)),
                COUNT(*) FILTER (
                    WHERE CAST(Data_Snapshot_Date AS DATE)
                        IS DISTINCT FROM ?
                )
            FROM read_parquet(?)
            """,
            [expected_date, str(path)],
        ).fetchone()

        horizons = {
            row[0]
            for row in connection.execute(
                """
                SELECT DISTINCT Horizon_Days
                FROM read_parquet(?)
                """,
                [str(path)],
            ).fetchall()
        }

    if int(row_count) == 0:
        raise ValueError(
            f"Forecast archive contains no rows: {path.name}"
        )

    if (
        int(mismatched) > 0
        or minimum != expected_date
        or maximum != expected_date
    ):
        raise ValueError(
            f"Forecast snapshot date mismatch in {path.name}: "
            f"filename date is {expected_date}, "
            f"internal dates range from {minimum} to {maximum}."
        )

    if horizons != EXPECTED_FORECAST_HORIZONS:
        raise ValueError(
            f"Forecast horizons mismatch in {path.name}: "
            f"expected {sorted(EXPECTED_FORECAST_HORIZONS)}, "
            f"found {sorted(horizons, key=str)}."
        )


def _validate_bundle_directory(
    bundle_root: Path,
) -> dict[str, Any]:
    """Validate every declared bundle file before creating a release."""
    manifest_path = bundle_root / "bundle_manifest.json"

    if not manifest_path.is_file():
        raise ValueError(
            "The downloaded ZIP is missing bundle_manifest.json."
        )

    manifest = _read_json_object(
        manifest_path,
        "data-bundle manifest",
    )

    validated = _validate_manifest(bundle_root, manifest)

    expected_members = {
        "bundle_manifest.json",
        *validated["historical_files"],
        *validated["forecast_files"],
        *[
            entry["path"]
            for entry in validated["incremental_files"]
        ],
    }

    actual_members = {
        path.relative_to(bundle_root).as_posix()
        for path in bundle_root.rglob("*")
        if path.is_file()
    }

    if actual_members != expected_members:
        missing = sorted(expected_members - actual_members)
        unexpected = sorted(actual_members - expected_members)

        raise ValueError(
            "Bundle contents do not match the manifest. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )

    # Historical files must be readable and contain their date column.
    for relative_path in validated["historical_files"]:
        path = _safe_relative_path(bundle_root, relative_path)

        _validate_parquet_file(
            path,
            {"Arrival_Date"},
        )

    # Validate all incremental files and their actual arrival dates.
    for entry in validated["incremental_files"]:
        path = _safe_relative_path(bundle_root, entry["path"])

        _validate_parquet_file(
            path,
            {"Arrival_Date"},
        )

        with duckdb.connect(":memory:") as connection:
            row_count, wrong_dates = connection.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (
                        WHERE CAST(Arrival_Date AS DATE) IS DISTINCT FROM ?
                    )
                FROM read_parquet(?)
                """,
                [
                    date.fromisoformat(entry["arrival_date"]),
                    str(path),
                ],
            ).fetchone()

        if int(row_count) <= 0:
            raise ValueError(
                f"Incremental Parquet file is empty: {entry['arrival_date']}"
            )

        if int(wrong_dates):
            raise ValueError(
                f"Incremental arrival-date mismatch for "
                f"{entry['arrival_date']}: {wrong_dates:,} rows."
            )

    # Validate every forecast and reconcile the bundle's as-of date.
    forecast_dates = []

    for relative_path in validated["forecast_files"]:
        path = _safe_relative_path(bundle_root, relative_path)

        if not path.name.startswith("market_price_forecasts_"):
            raise ValueError(
                f"Unexpected forecast filename: {path.name}"
            )

        _validate_forecast_file(path)
        forecast_dates.append(_forecast_date_from_filename(path))

    if max(forecast_dates).isoformat() != validated["as_of_date"]:
        raise ValueError(
            "Bundle as_of_date does not match the newest forecast archive."
        )

    return validated


def _build_portable_database(
    database_path: Path,
    historical_paths: list[Path],
    incremental_entries: list[dict[str, Any]],
    bundle_root: Path,
    refreshed_dates: list[str],
) -> None:
    """
    Build and validate the database inside its final versioned release folder.

    Its external Parquet references therefore remain valid after activation.
    """
    if not historical_paths:
        raise FileNotFoundError(
            "The data bundle contains no historical Parquet files."
        )

    incremental_paths = []

    for entry in incremental_entries:
        path = _safe_relative_path(
            bundle_root,
            str(entry["path"]),
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Bundle is missing incremental file "
                f"for {entry['arrival_date']}: {path}"
            )

        incremental_paths.append(
            (str(entry["arrival_date"]), path)
        )

    database_path.parent.mkdir(parents=True, exist_ok=True)

    temp_db = database_path.with_name(
        f".{database_path.name}.{uuid.uuid4().hex}.tmp"
    )

    connection = duckdb.connect(str(temp_db))

    try:
        connection.execute(
            """
            CREATE TABLE active_refreshed_dates (
                Arrival_Date DATE PRIMARY KEY
            )
            """
        )

        if refreshed_dates:
            connection.executemany(
                "INSERT INTO active_refreshed_dates VALUES (?)",
                [
                    (date.fromisoformat(value),)
                    for value in refreshed_dates
                ],
            )

        historical_sql = _sql_file_list(historical_paths)

        historical_select = f"""
            SELECT *
            FROM read_parquet({historical_sql}, union_by_name = TRUE)
            WHERE CAST(Arrival_Date AS DATE) NOT IN (
                SELECT Arrival_Date FROM active_refreshed_dates
            )
        """

        if incremental_paths:
            incremental_sql = _sql_file_list(
                [path for _, path in incremental_paths]
            )

            active_query = (
                historical_select
                + "\nUNION ALL BY NAME\n"
                + f"SELECT * FROM read_parquet({incremental_sql}, union_by_name = TRUE)"
            )
        else:
            active_query = historical_select

        connection.execute(
            "CREATE VIEW active_daily_market_prices AS "
            + active_query
        )

        sample_row = connection.execute(
            "SELECT * FROM active_daily_market_prices LIMIT 1"
        ).fetchone()
        if sample_row is None:
            raise ValueError(
                "The cloud bundle produced an empty active market-price view."
            )

        expected_counts = {
            value: 0
            for value in refreshed_dates
        }

        for arrival_date, path in incremental_paths:
            count = connection.execute(
                "SELECT COUNT(*) FROM read_parquet(?)",
                [str(path)],
            ).fetchone()[0]

            expected_counts[arrival_date] = int(count)

        if refreshed_dates:
            placeholders = ", ".join(
                "?" for _ in refreshed_dates
            )

            actual_rows = connection.execute(
                f"""
                SELECT
                    CAST(Arrival_Date AS DATE),
                    COUNT(*)
                FROM active_daily_market_prices
                WHERE CAST(Arrival_Date AS DATE)
                    IN ({placeholders})
                GROUP BY 1
                """,
                [
                    date.fromisoformat(value)
                    for value in refreshed_dates
                ],
            ).fetchall()

            actual_counts = {
                day.isoformat(): int(count)
                for day, count in actual_rows
            }

            for arrival_date, expected in expected_counts.items():
                actual = actual_counts.get(arrival_date, 0)

                if actual != expected:
                    raise RuntimeError(
                        f"Cloud database row-count mismatch for "
                        f"{arrival_date}: expected {expected:,}, "
                        f"got {actual:,}."
                    )

    except Exception:
        connection.close()
        temp_db.unlink(missing_ok=True)
        raise

    else:
        connection.close()
        os.replace(temp_db, database_path)


def _read_active_pointer(
    data_root: Path,
) -> dict[str, Any] | None:
    pointer_path = data_root / ACTIVE_RELEASE_POINTER_NAME

    if not pointer_path.is_file():
        return None

    pointer = _read_json_object(
        pointer_path,
        "active cloud release pointer",
    )

    if pointer.get("format_version") != 1:
        raise ValueError(
            "Unsupported active cloud release pointer version."
        )

    release_id = pointer.get("release_id")

    if (
        not isinstance(release_id, str)
        or not release_id
        or any(
            character not in "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for character in release_id
        )
    ):
        raise ValueError(
            "Invalid release_id in active cloud release pointer."
        )

    expected_relative_path = (
        f"{RELEASES_DIRECTORY_NAME}/{release_id}"
    )

    if pointer.get("release_path") != expected_relative_path:
        raise ValueError(
            "Active cloud release pointer contains an unexpected path."
        )

    release_path = _safe_relative_path(
        data_root,
        expected_relative_path,
    )

    if not release_path.is_relative_to(
        (data_root / RELEASES_DIRECTORY_NAME).resolve()
    ):
        raise ValueError(
            "Active cloud release is outside its releases directory."
        )

    pointer["_release_directory"] = release_path

    return pointer


def _ready_result(
    release_directory: Path,
    ready: dict[str, Any],
) -> dict[str, Any]:
    bundle_root = (
        release_directory
        / str(ready.get("bundle_path", "bundle"))
    ).resolve()

    database_path = (
        release_directory
        / str(ready.get("database_path", "active_market_prices.duckdb"))
    ).resolve()

    if not bundle_root.is_relative_to(release_directory.resolve()):
        raise ValueError("Unsafe bundle path in release marker.")

    if not database_path.is_relative_to(release_directory.resolve()):
        raise ValueError("Unsafe database path in release marker.")

    predictions_directory = bundle_root / "predictions"

    return {
        **ready,
        "bundle_root": str(bundle_root),
        "database_path": str(database_path),
        "predictions_directory": str(predictions_directory),
    }


def _load_cached_release(
    data_root: Path,
    bundle_url: str,
) -> dict[str, Any] | None:
    """Reuse the active release when its URL and required files still match."""
    pointer = _read_active_pointer(data_root)

    if pointer is None or pointer.get("bundle_url") != bundle_url:
        return None

    release_directory = pointer["_release_directory"]
    marker_path = release_directory / READY_MARKER_NAME

    if not marker_path.is_file():
        return None

    ready = _read_json_object(
        marker_path,
        "cloud release ready marker",
    )

    if (
        ready.get("release_id") != pointer["release_id"]
        or ready.get("bundle_url") != bundle_url
    ):
        return None

    result = _ready_result(release_directory, ready)

    database_path = Path(result["database_path"])
    bundle_root = Path(result["bundle_root"])
    predictions_directory = Path(result["predictions_directory"])

    if (
        not database_path.is_file()
        or not bundle_root.is_dir()
        or not predictions_directory.is_dir()
    ):
        return None

    forecast_files = ready.get("forecast_files", [])

    if not isinstance(forecast_files, list):
        return None

    for name in forecast_files:
        if not isinstance(name, str):
            return None

        if not (
            predictions_directory / name
        ).is_file():
            return None

    try:
        with duckdb.connect(
            str(database_path),
            read_only=True,
        ) as connection:
            sample_row = connection.execute(
                "SELECT * FROM active_daily_market_prices LIMIT 1"
            ).fetchone()
            if sample_row is None:
                return None
    except Exception:
        return None

    return result


def _cleanup_old_releases(
    releases_root: Path,
    active_release_id: str,
    previous_release_id: str | None,
) -> None:
    """Retain the active and immediately previous releases."""
    keep = {active_release_id}

    if previous_release_id:
        keep.add(previous_release_id)

    try:
        for child in releases_root.iterdir():
            if (
                child.is_dir()
                and child.name not in keep
            ):
                shutil.rmtree(child, ignore_errors=True)
    except OSError:
        # Cleanup is best-effort and must not invalidate an active release.
        pass


def _prepare_cloud_data(
    project_root_string: str,
    bundle_url: str,
) -> dict[str, Any]:
    """Prepare a new versioned release and atomically activate it."""
    project_root = Path(project_root_string).resolve()
    data_root = project_root / "data"

    data_root.mkdir(parents=True, exist_ok=True)

    with _cloud_bootstrap_lock(data_root):
        return _prepare_cloud_data_locked(
            project_root,
            data_root,
            bundle_url,
        )


def _prepare_cloud_data_locked(
    project_root: Path,
    data_root: Path,
    bundle_url: str,
) -> dict[str, Any]:
    releases_root = data_root / RELEASES_DIRECTORY_NAME
    pointer_path = data_root / ACTIVE_RELEASE_POINTER_NAME

    cached = _load_cached_release(
        data_root,
        bundle_url,
    )

    if cached is not None:
        return cached

    previous_pointer = _read_active_pointer(data_root)

    previous_release_id = (
        previous_pointer.get("release_id")
        if previous_pointer is not None
        else None
    )

    releases_root.mkdir(parents=True, exist_ok=True)

    transaction_id = uuid.uuid4().hex

    staging_directory = (
        data_root / f".mandimitra_cloud_staging_{transaction_id}"
    )

    download_path = (
        data_root / f".mandimitra_cloud_bundle_{transaction_id}.download.zip"
    )

    staging_bundle_root = staging_directory / "bundle"

    release_directory: Path | None = None
    activated = False

    try:
        with st.spinner(
            "Preparing MandiMitra's market-data snapshot for this session..."
        ):
            request = urllib.request.Request(
                bundle_url,
                headers={
                    "User-Agent": "MandiMitra-Streamlit-Cloud"
                },
            )

            with urllib.request.urlopen(
                request,
                timeout=900,
            ) as response:
                with download_path.open("wb") as output:
                    shutil.copyfileobj(
                        response,
                        output,
                        length=1024 * 1024,
                    )

                    output.flush()
                    os.fsync(output.fileno())

            staging_bundle_root.mkdir(
                parents=True,
                exist_ok=False,
            )

            with zipfile.ZipFile(download_path, "r") as archive:
                bad_member = archive.testzip()

                if bad_member is not None:
                    raise ValueError(
                        f"Downloaded ZIP integrity check failed at: {bad_member}"
                    )

                _safe_extract(
                    archive,
                    staging_bundle_root,
                )

            validated = _validate_bundle_directory(
                staging_bundle_root
            )

            # Free the downloaded ZIP before constructing the database.
            download_path.unlink(missing_ok=True)

            release_id = (
                "release-"
                + validated["as_of_date"].replace("-", "")
                + "-"
                + uuid.uuid4().hex[:12]
            )

            release_directory = releases_root / release_id
            release_directory.mkdir(
                parents=True,
                exist_ok=False,
            )

            bundle_root = release_directory / "bundle"

            # Move the extracted bundle before building DuckDB so its external
            # Parquet references point to their permanent release paths.
            os.replace(
                staging_bundle_root,
                bundle_root,
            )

            final_historical_paths = [
                _safe_relative_path(bundle_root, value)
                for value in validated["historical_files"]
            ]

            database_path = (
                release_directory / "active_market_prices.duckdb"
            )

            _build_portable_database(
                database_path=database_path,
                historical_paths=final_historical_paths,
                incremental_entries=validated["incremental_files"],
                bundle_root=bundle_root,
                refreshed_dates=validated["refreshed_dates"],
            )

            ready = {
                "release_id": release_id,
                "bundle_id": validated["bundle_id"],
                "as_of_date": validated["as_of_date"],
                "bundle_url": bundle_url,
                "database_path": "active_market_prices.duckdb",
                "bundle_path": "bundle",
                "historical_file_count": len(
                    validated["historical_files"]
                ),
                "incremental_file_count": len(
                    validated["incremental_files"]
                ),
                "forecast_files": [
                    Path(value).name
                    for value in validated["forecast_files"]
                ],
            }

            _write_json_atomic(
                release_directory / READY_MARKER_NAME,
                ready,
            )

            pointer = {
                "format_version": 1,
                "release_id": release_id,
                "release_path": (
                    f"{RELEASES_DIRECTORY_NAME}/{release_id}"
                ),
                "bundle_url": bundle_url,
            }

            # This pointer replacement is the activation/commit operation.
            _write_json_atomic(
                pointer_path,
                pointer,
            )

            activated = True

            result = _ready_result(
                release_directory,
                ready,
            )

            # Keep the previous release available for rollback.
            _cleanup_old_releases(
                releases_root,
                active_release_id=release_id,
                previous_release_id=previous_release_id,
            )

            return result

    finally:
        shutil.rmtree(
            staging_directory,
            ignore_errors=True,
        )

        download_path.unlink(missing_ok=True)

        if (
            release_directory is not None
            and not activated
        ):
            # Never remove a release if the pointer already references it.
            try:
                current_pointer = _read_active_pointer(data_root)

                pointer_references_new_release = (
                    current_pointer is not None
                    and current_pointer.get("release_id")
                    == release_directory.name
                )
            except Exception:
                pointer_references_new_release = False

            if not pointer_references_new_release:
                shutil.rmtree(
                    release_directory,
                    ignore_errors=True,
                )


def ensure_cloud_data(
    project_root: Path,
    bundle_url: str,
) -> dict[str, Any] | None:
    """
    Prepare a portable DuckDB release when a bundle URL is configured.

    Returns the active release paths. Returns None in local mode.
    """
    if not bundle_url:
        return None

    try:
        return _prepare_cloud_data(
            str(project_root),
            bundle_url,
        )
    except Exception as exc:
        st.error(
            "MandiMitra could not prepare its hosted data files."
        )
        st.exception(exc)
        raise
