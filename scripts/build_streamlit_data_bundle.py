from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline_lock import PipelineLockError, pipeline_lock


HISTORICAL_DIR = (
    ROOT
    / "data"
    / "processed"
    / "modeling"
    / "daily_market_prices_conflict_aware"
)

INCREMENTAL_DIR = (
    ROOT
    / "data"
    / "processed"
    / "modeling"
    / "daily_market_prices_conflict_aware_incremental"
)

PROCESSING_MANIFEST = INCREMENTAL_DIR / "processing_manifest.csv"

PREDICTIONS_DIR = (
    ROOT
    / "data"
    / "processed"
    / "inference"
    / "predictions"
)

SUCCESS_STATUSES = {
    "PROCESSED",
    "PROCESSED_NO_PROJECT_ROWS",
}

EXPECTED_FORECAST_HORIZONS = {1, 3, 7}


def resolve_manifest_path(value: str) -> Path:
    """Resolve a manifest path relative to the project when necessary."""
    path = Path(value.strip())

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def validate_incremental_parquet(
    source: Path,
    arrival_date: str,
    expected_rows: int,
) -> None:
    """Validate an incremental Parquet file against its manifest entry."""
    try:
        with duckdb.connect(":memory:") as connection:
            schema = connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [str(source)],
            ).fetchall()

            columns = {row[0] for row in schema}

            if "Arrival_Date" not in columns:
                raise RuntimeError(
                    f"Incremental Parquet file has no Arrival_Date column: {source}"
                )

            actual_rows, wrong_date_rows = connection.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (
                        WHERE CAST(Arrival_Date AS DATE) IS DISTINCT FROM ?
                    )
                FROM read_parquet(?)
                """,
                [
                    date.fromisoformat(arrival_date),
                    str(source),
                ],
            ).fetchone()

    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(
            f"Could not validate incremental Parquet file for {arrival_date}: {source}"
        ) from exc

    actual_rows = int(actual_rows)
    wrong_date_rows = int(wrong_date_rows)

    if actual_rows != expected_rows:
        raise RuntimeError(
            f"Incremental row count mismatch for {arrival_date}: "
            f"manifest expects {expected_rows:,}, file contains {actual_rows:,}."
        )

    if wrong_date_rows:
        raise RuntimeError(
            f"Incremental arrival-date mismatch for {arrival_date}: "
            f"{wrong_date_rows:,} rows contain another or missing date."
        )


def read_current_incremental_files() -> tuple[
    list[str],
    list[tuple[str, Path]],
]:
    """Read successful processing dates and validate their Parquet files."""
    if not PROCESSING_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Processing manifest not found: {PROCESSING_MANIFEST}"
        )

    latest_by_date: dict[str, dict[str, str]] = {}

    with PROCESSING_MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            arrival_date = (row.get("Arrival_Date") or "").strip()
            status = (row.get("Status") or "").strip()

            if arrival_date and status in SUCCESS_STATUSES:
                date.fromisoformat(arrival_date)
                latest_by_date[arrival_date] = row

    if not latest_by_date:
        raise RuntimeError(
            "No successfully processed dates were found in the processing manifest."
        )

    refreshed_dates = sorted(latest_by_date)
    incremental_files: list[tuple[str, Path]] = []

    for arrival_date in refreshed_dates:
        row = latest_by_date[arrival_date]
        raw_expected_rows = (
            row.get("Modelling_Rows") or "0"
        ).strip()

        try:
            numeric_rows = float(raw_expected_rows)

            if (
                not math.isfinite(numeric_rows)
                or numeric_rows < 0
                or not numeric_rows.is_integer()
            ):
                raise ValueError

            expected_rows = int(numeric_rows)

        except ValueError as exc:
            raise RuntimeError(
                f"Invalid Modelling_Rows value for {arrival_date}: "
                f"{raw_expected_rows!r}"
            ) from exc

        raw_path = (
            row.get("Modelling_Parquet_Path") or ""
        ).strip()

        # Confirmed zero-row refreshes intentionally have no Parquet file.
        if expected_rows == 0 and not raw_path:
            continue

        if not raw_path:
            raise RuntimeError(
                f"Manifest expects {expected_rows:,} modelling rows "
                f"for {arrival_date}, but its path is blank."
            )

        source = resolve_manifest_path(raw_path)

        try:
            source.relative_to(INCREMENTAL_DIR.resolve())
        except ValueError as exc:
            raise RuntimeError(
                f"Incremental file for {arrival_date} is outside "
                f"the expected folder: {source}"
            ) from exc

        if not source.is_file():
            raise FileNotFoundError(
                f"Incremental Parquet file is missing for "
                f"{arrival_date}: {source}"
            )

        if source.stat().st_size == 0:
            raise RuntimeError(
                f"Incremental Parquet file is empty for {arrival_date}: {source}"
            )

        validate_incremental_parquet(
            source,
            arrival_date,
            expected_rows,
        )

        incremental_files.append((arrival_date, source))

    return refreshed_dates, incremental_files


def validate_forecast_archive(
    path: Path,
    expected_date: date,
) -> None:
    """Validate the internal snapshot date and expected forecast horizons."""
    try:
        with duckdb.connect(":memory:") as connection:
            schema = connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [str(path)],
            ).fetchall()

            columns = {row[0] for row in schema}

            required_columns = {
                "Data_Snapshot_Date",
                "Horizon_Days",
            }

            missing_columns = required_columns - columns

            if missing_columns:
                raise RuntimeError(
                    f"Forecast archive is missing required columns: "
                    f"{sorted(missing_columns)}"
                )

            row_count, min_date, max_date, mismatched_rows = (
                connection.execute(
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
            )

            horizon_rows = connection.execute(
                """
                SELECT DISTINCT Horizon_Days
                FROM read_parquet(?)
                """,
                [str(path)],
            ).fetchall()

    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(
            f"Could not validate forecast archive: {path.name}"
        ) from exc

    if int(row_count) == 0:
        raise RuntimeError(
            f"Forecast archive contains no rows: {path.name}"
        )

    if (
        int(mismatched_rows) > 0
        or min_date != expected_date
        or max_date != expected_date
    ):
        raise RuntimeError(
            f"Forecast snapshot date mismatch in {path.name}: "
            f"filename indicates {expected_date}, "
            f"internal dates range from {min_date} to {max_date}."
        )

    actual_horizons = {
        row[0] for row in horizon_rows
    }

    if actual_horizons != EXPECTED_FORECAST_HORIZONS:
        raise RuntimeError(
            f"Forecast horizons mismatch in {path.name}: "
            f"expected {sorted(EXPECTED_FORECAST_HORIZONS)}, "
            f"found {sorted(actual_horizons, key=str)}."
        )


def forecast_date_from_filename(path: Path) -> date:
    """Extract and validate the snapshot date in a forecast filename."""
    suffix = path.stem.rsplit("_", 1)[-1]

    try:
        return datetime.strptime(
            suffix,
            "%Y%m%d",
        ).date()
    except ValueError as exc:
        raise ValueError(
            f"Unexpected forecast archive filename: {path.name}"
        ) from exc


def validate_temporary_archive(
    temporary_path: Path,
    expected_members: list[str],
    expected_manifest: dict,
) -> None:
    """Verify ZIP integrity, exact members and embedded manifest."""
    with zipfile.ZipFile(temporary_path, "r") as archive:
        bad_member = archive.testzip()

        if bad_member is not None:
            raise RuntimeError(
                f"ZIP integrity check failed at: {bad_member}"
            )

        actual_members = [
            info.filename for info in archive.infolist()
        ]

        if len(actual_members) != len(set(actual_members)):
            raise RuntimeError(
                "ZIP contains duplicate member names."
            )

        if set(actual_members) != set(expected_members):
            raise RuntimeError(
                "ZIP members do not match the expected bundle contents."
            )

        embedded_manifest = json.loads(
            archive.read("bundle_manifest.json")
        )

        if embedded_manifest != expected_manifest:
            raise RuntimeError(
                "ZIP manifest does not match the prepared bundle manifest."
            )


def publish_without_overwrite(
    temporary_path: Path,
    output: Path,
) -> None:
    """
    Atomically publish a complete file without replacing an existing output.

    A same-directory hard link makes the completed file visible under its
    final name in one operation. It also fails safely if that name exists.
    """
    try:
        os.link(temporary_path, output)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output already exists, so it will not be overwritten: {output}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "Could not atomically publish the completed ZIP. "
            "The output filesystem must support same-directory hard links. "
            f"Temporary archive retained until cleanup: {temporary_path}"
        ) from exc

    temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a portable, public-data-only ZIP bundle "
            "for MandiMitra Streamlit Cloud."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path.home()
            / "Documents"
            / "mandimitra_streamlit_data_bundle.zip"
        ),
        help=(
            "Output ZIP path. Default: "
            "Documents/mandimitra_streamlit_data_bundle.zip"
        ),
    )

    args = parser.parse_args()
    output = args.output.expanduser().resolve()

    if output.exists():
        raise FileExistsError(
            f"Output already exists, so it will not be overwritten: {output}\n"
            "Choose a new --output filename if you need another bundle."
        )

    historical_files = sorted(
        HISTORICAL_DIR.glob("*.parquet")
    )

    if not historical_files:
        raise FileNotFoundError(
            f"No historical Parquet files found in {HISTORICAL_DIR}"
        )

    refreshed_dates, incremental_files = (
        read_current_incremental_files()
    )

    forecast_files = sorted(
        PREDICTIONS_DIR.glob("market_price_forecasts_*.parquet")
    )

    if not forecast_files:
        raise FileNotFoundError(
            f"No forecast Parquet archives found in {PREDICTIONS_DIR}"
        )

    forecast_dates: list[date] = []

    for path in forecast_files:
        forecast_date = forecast_date_from_filename(path)
        validate_forecast_archive(path, forecast_date)
        forecast_dates.append(forecast_date)

    as_of_date = max(forecast_dates).isoformat()

    manifest = {
        "format_version": 1,
        "bundle_id": f"mandimitra-{as_of_date}",
        "as_of_date": as_of_date,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "historical_files": [
            f"historical/{path.name}"
            for path in historical_files
        ],
        "refreshed_dates": refreshed_dates,
        "incremental_files": [
            {
                "arrival_date": day,
                "path": f"incremental/{day}.parquet",
            }
            for day, _ in incremental_files
        ],
        "forecast_files": [
            f"predictions/{path.name}"
            for path in forecast_files
        ],
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    expected_members = (
        manifest["historical_files"]
        + [
            entry["path"]
            for entry in manifest["incremental_files"]
        ]
        + manifest["forecast_files"]
        + ["bundle_manifest.json"]
    )

    print("MANDIMITRA STREAMLIT DATA BUNDLE")
    print(f"Snapshot date: {as_of_date}")
    print(f"Historical Parquet files: {len(historical_files)}")
    print(f"Refreshed dates: {len(refreshed_dates)}")
    print(f"Incremental Parquet files: {len(incremental_files)}")
    print(f"Forecast archives: {len(forecast_files)}")
    print(f"Output: {output}")
    print(
        "Preparing a temporary ZIP without recompressing Parquet files..."
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp.zip",
        dir=output.parent,
    )

    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with zipfile.ZipFile(
            temporary_path,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            for path in historical_files:
                archive.write(
                    path,
                    arcname=f"historical/{path.name}",
                )

            for day, path in incremental_files:
                archive.write(
                    path,
                    arcname=f"incremental/{day}.parquet",
                )

            for path in forecast_files:
                archive.write(
                    path,
                    arcname=f"predictions/{path.name}",
                )

            archive.writestr(
                "bundle_manifest.json",
                json.dumps(
                    manifest,
                    indent=2,
                    ensure_ascii=False,
                ).encode("utf-8"),
            )

        validate_temporary_archive(
            temporary_path,
            expected_members,
            manifest,
        )

        publish_without_overwrite(
            temporary_path,
            output,
        )

    finally:
        temporary_path.unlink(missing_ok=True)

    size_mb = output.stat().st_size / (1024 * 1024)

    print("\nBUNDLE CREATED AND ZIP INTEGRITY VERIFIED")
    print(f"File size: {size_mb:,.2f} MB")
    print(f"Archive: {output}")
    print(
        "This bundle contains prepared public market data and forecasts only; "
        "it does not include .env, API keys, model training artifacts, "
        "or raw ingestion files."
    )

    return 0


if __name__ == "__main__":
    try:
        if any(
            argument in sys.argv
            for argument in ("--help", "-h")
        ):
            raise SystemExit(main())

        with pipeline_lock():
            raise SystemExit(main())

    except PipelineLockError as exc:
        print(f"\nBUNDLE BUILD FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)

    except Exception as exc:
        print(f"\nBUNDLE BUILD FAILED: {exc}", file=sys.stderr)
        raise
