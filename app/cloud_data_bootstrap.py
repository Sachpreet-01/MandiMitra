from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import duckdb
import streamlit as st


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


def _sql_file_list(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("Cannot build a DuckDB file list from an empty list.")
    quoted = []
    for path in paths:
        value = path.resolve().as_posix().replace("'", "''")
        quoted.append(f"'{value}'")
    return "[" + ", ".join(quoted) + "]"


def _safe_relative_path(root: Path, raw_path: str) -> Path:
    relative = PurePosixPath(str(raw_path))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe path in data-bundle manifest: {raw_path}")
    target = (root / Path(*relative.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe path in data-bundle manifest: {raw_path}")
    return target


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination_resolved = destination.resolve()
    for member in archive.infolist():
        member_path = PurePosixPath(member.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"Unsafe path in data bundle: {member.filename}")
        target = (destination / Path(*member_path.parts)).resolve()
        if not target.is_relative_to(destination_resolved):
            raise ValueError(f"Unsafe extraction target in data bundle: {member.filename}")
    archive.extractall(destination)


def _build_portable_database(
    database_path: Path,
    historical_paths: list[Path],
    incremental_entries: list[dict[str, Any]],
    bundle_root: Path,
    refreshed_dates: list[str],
) -> None:
    incremental_paths: list[Path] = []
    for entry in incremental_entries:
        arrival_date = str(entry["arrival_date"])
        path = (bundle_root / str(entry["path"])).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Bundle is missing incremental file for {arrival_date}: {path}")
        incremental_paths.append(path)

    if not historical_paths:
        raise FileNotFoundError("The data bundle contains no historical Parquet files.")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    temp_db = database_path.with_name(database_path.stem + ".cloud.tmp.duckdb")
    temp_db.unlink(missing_ok=True)

    connection = duckdb.connect(str(temp_db))
    try:
        connection.execute("CREATE TABLE active_refreshed_dates (Arrival_Date DATE PRIMARY KEY)")
        if refreshed_dates:
            connection.executemany(
                "INSERT INTO active_refreshed_dates VALUES (?)",
                [(value,) for value in refreshed_dates],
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
            incremental_sql = _sql_file_list(incremental_paths)
            active_query = (
                historical_select
                + "\nUNION ALL BY NAME\n"
                + f"SELECT * FROM read_parquet({incremental_sql}, union_by_name = TRUE)"
            )
        else:
            active_query = historical_select

        connection.execute("CREATE VIEW active_daily_market_prices AS " + active_query)
        # Read one row to confirm that the external Parquet references resolve.
        connection.execute("SELECT * FROM active_daily_market_prices LIMIT 1").fetchone()
    except Exception:
        connection.close()
        temp_db.unlink(missing_ok=True)
        raise
    else:
        connection.close()
        os.replace(temp_db, database_path)


def _prepare_cloud_data(project_root_string: str, bundle_url: str) -> dict[str, Any]:
    project_root = Path(project_root_string).resolve()
    data_root = project_root / "data"
    bundle_root = data_root / "mandimitra_cloud_bundle"
    database_path = data_root / "processed" / "modeling" / "active_market_prices.duckdb"
    predictions_dir = data_root / "processed" / "inference" / "predictions"
    ready_marker = bundle_root / ".cloud_bundle_ready.json"

    # Avoid another 300+ MB download on ordinary Streamlit reruns or restarts
    # when this container's ephemeral filesystem still has the prepared files.
    if ready_marker.is_file() and database_path.is_file():
        try:
            ready = json.loads(ready_marker.read_text(encoding="utf-8"))
            expected_forecasts = set(ready.get("forecast_files", []))
            present_forecasts = {
                path.name for path in predictions_dir.glob("market_price_forecasts_*.parquet")
            }
            if ready.get("bundle_url") == bundle_url and expected_forecasts.issubset(present_forecasts):
                return ready
        except (OSError, ValueError, TypeError):
            pass

    data_root.mkdir(parents=True, exist_ok=True)
    staging_dir = data_root / ".mandimitra_cloud_bundle_staging"
    download_path = data_root / ".mandimitra_cloud_bundle.download.zip"
    shutil.rmtree(staging_dir, ignore_errors=True)
    download_path.unlink(missing_ok=True)

    with st.spinner("Preparing MandiMitra's market-data snapshot for this session..."):
        request = urllib.request.Request(
            bundle_url,
            headers={"User-Agent": "MandiMitra-Streamlit-Cloud"},
        )
        with urllib.request.urlopen(request, timeout=900) as response, download_path.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

        staging_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(download_path, "r") as archive:
            _safe_extract(archive, staging_dir)

        manifest_path = staging_dir / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("The downloaded ZIP is missing bundle_manifest.json.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported MandiMitra data-bundle format version.")

        historical_relative_paths = list(manifest.get("historical_files", []))
        historical_paths = [
            _safe_relative_path(staging_dir, relative_path)
            for relative_path in historical_relative_paths
        ]
        forecast_relative_paths = list(manifest.get("forecast_files", []))
        forecast_paths = [
            _safe_relative_path(staging_dir, relative_path)
            for relative_path in forecast_relative_paths
        ]
        for path in historical_paths + forecast_paths:
            if not path.is_file():
                parent = path.parent
                historical_dir = staging_dir / "historical"

                try:
                    parent_entries = (
                        sorted(item.name for item in parent.iterdir())[:20]
                        if parent.is_dir() else []
                    )
                except Exception as exc:
                    parent_entries = [repr(exc)]

                print("=== MANDIMITRA BUNDLE DIAGNOSTICS ===")
                print("Staging directory:", staging_dir)
                print("Staging exists:", staging_dir.is_dir())
                print("Staging folders:", [
                    item.name for item in staging_dir.iterdir()
                ] if staging_dir.is_dir() else [])
                print("Historical folder exists:", historical_dir.is_dir())
                print("Historical file count:", sum(
                    1 for item in historical_dir.iterdir() if item.is_file()
                ) if historical_dir.is_dir() else 0)
                print("Expected path:", repr(str(path)))
                print("Expected parent exists:", parent.is_dir())
                print("Parent contents:", parent_entries)

                raise FileNotFoundError(
                    f"Bundle diagnostic: expected={str(path)!r}; "
                    f"staging_exists={staging_dir.is_dir()}; "
                    f"historical_exists={historical_dir.is_dir()}; "
                    f"parent_contents={parent_entries!r}"
                )

        incremental_entries = list(manifest.get("incremental_files", []))
        for entry in incremental_entries:
            if not isinstance(entry, dict) or "arrival_date" not in entry or "path" not in entry:
                raise ValueError("Invalid incremental file entry in data-bundle manifest.")
            date_value = str(entry["arrival_date"])
            _safe_relative_path(staging_dir, str(entry["path"]))
            if not date_value:
                raise ValueError("An incremental file entry has a blank arrival date.")
        refreshed_dates = [str(value) for value in manifest.get("refreshed_dates", [])]

        # Replace the bundle directory atomically after extraction and checks.
        old_bundle = data_root / ".mandimitra_cloud_bundle_previous"
        shutil.rmtree(old_bundle, ignore_errors=True)
        if bundle_root.exists():
            os.replace(bundle_root, old_bundle)
        os.replace(staging_dir, bundle_root)
        shutil.rmtree(old_bundle, ignore_errors=True)

        # Reconstruct the paths from the portable manifest after the directory move.
        final_historical_paths = [bundle_root / str(value) for value in historical_relative_paths]

        predictions_dir.mkdir(parents=True, exist_ok=True)
        for existing in predictions_dir.glob("market_price_forecasts_*.parquet"):
            existing.unlink()
        final_forecast_paths: list[Path] = []
        for relative_path in forecast_relative_paths:
            source = bundle_root / relative_path
            destination = predictions_dir / Path(relative_path).name
            shutil.copy2(source, destination)
            final_forecast_paths.append(destination)

        _build_portable_database(
            database_path=database_path,
            historical_paths=final_historical_paths,
            incremental_entries=incremental_entries,
            bundle_root=bundle_root,
            refreshed_dates=refreshed_dates,
        )

        ready = {
            "bundle_id": manifest.get("bundle_id", "unknown"),
            "as_of_date": manifest.get("as_of_date"),
            "bundle_url": bundle_url,
            "historical_file_count": len(final_historical_paths),
            "incremental_file_count": len(incremental_entries),
            "forecast_files": [path.name for path in final_forecast_paths],
        }
        ready_marker.write_text(json.dumps(ready, indent=2), encoding="utf-8")
        download_path.unlink(missing_ok=True)
        return ready


def ensure_cloud_data(project_root: Path, bundle_url: str) -> None:
    """Prepare a portable DuckDB view and forecast archives when a bundle URL is configured."""
    if not bundle_url:
        return
    try:
        _prepare_cloud_data(str(project_root), bundle_url)
    except Exception as exc:
        st.error("MandiMitra could not prepare its hosted data files.")
        st.exception(exc)
        raise
