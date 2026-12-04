from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_DIR = ROOT / "data" / "processed" / "modeling" / "daily_market_prices_conflict_aware"
INCREMENTAL_DIR = ROOT / "data" / "processed" / "modeling" / "daily_market_prices_conflict_aware_incremental"
PROCESSING_MANIFEST = INCREMENTAL_DIR / "processing_manifest.csv"
PREDICTIONS_DIR = ROOT / "data" / "processed" / "inference" / "predictions"
SUCCESS_STATUSES = {"PROCESSED", "PROCESSED_NO_PROJECT_ROWS"}


def resolve_manifest_path(value: str) -> Path:
    path = Path(value.strip())
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def read_current_incremental_files() -> tuple[list[str], list[tuple[str, Path]]]:
    if not PROCESSING_MANIFEST.is_file():
        raise FileNotFoundError(f"Processing manifest not found: {PROCESSING_MANIFEST}")

    latest_by_date: dict[str, dict[str, str]] = {}
    with PROCESSING_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            arrival_date = (row.get("Arrival_Date") or "").strip()
            status = (row.get("Status") or "").strip()
            if arrival_date and status in SUCCESS_STATUSES:
                date.fromisoformat(arrival_date)
                latest_by_date[arrival_date] = row

    if not latest_by_date:
        raise RuntimeError("No successfully processed dates were found in the processing manifest.")

    refreshed_dates = sorted(latest_by_date)
    incremental_files: list[tuple[str, Path]] = []
    for arrival_date in refreshed_dates:
        row = latest_by_date[arrival_date]
        expected_rows = int(float(row.get("Modelling_Rows") or 0))
        raw_path = (row.get("Modelling_Parquet_Path") or "").strip()

        if expected_rows <= 0 and not raw_path:
            continue
        if not raw_path:
            raise RuntimeError(f"Manifest expects modelling rows for {arrival_date}, but its path is blank.")

        source = resolve_manifest_path(raw_path)
        try:
            source.relative_to(INCREMENTAL_DIR.resolve())
        except ValueError as exc:
            raise RuntimeError(
                f"Incremental file for {arrival_date} is outside the expected folder: {source}"
            ) from exc
        if not source.is_file():
            raise FileNotFoundError(f"Incremental Parquet file is missing for {arrival_date}: {source}")
        if source.stat().st_size == 0:
            raise RuntimeError(f"Incremental Parquet file is empty for {arrival_date}: {source}")
        incremental_files.append((arrival_date, source))

    return refreshed_dates, incremental_files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a portable, public-data-only ZIP bundle for MandiMitra Streamlit Cloud."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Documents" / "mandimitra_streamlit_data_bundle.zip",
        help="Output ZIP path. Default: Documents/mandimitra_streamlit_data_bundle.zip",
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()

    historical_files = sorted(HISTORICAL_DIR.glob("*.parquet"))
    if not historical_files:
        raise FileNotFoundError(f"No historical Parquet files found in {HISTORICAL_DIR}")

    refreshed_dates, incremental_files = read_current_incremental_files()

    forecast_files = sorted(PREDICTIONS_DIR.glob("market_price_forecasts_*.parquet"))
    if not forecast_files:
        raise FileNotFoundError(f"No forecast Parquet archives found in {PREDICTIONS_DIR}")

    forecast_dates: list[str] = []
    for path in forecast_files:
        suffix = path.stem.rsplit("_", 1)[-1]
        try:
            forecast_dates.append(datetime.strptime(suffix, "%Y%m%d").date().isoformat())
        except ValueError as exc:
            raise ValueError(f"Unexpected forecast archive filename: {path.name}") from exc

    as_of_date = max(forecast_dates)
    manifest = {
        "format_version": 1,
        "bundle_id": f"mandimitra-{as_of_date}",
        "as_of_date": as_of_date,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "historical_files": [f"historical/{path.name}" for path in historical_files],
        "refreshed_dates": refreshed_dates,
        "incremental_files": [
            {"arrival_date": day, "path": f"incremental/{day}.parquet"}
            for day, _ in incremental_files
        ],
        "forecast_files": [f"predictions/{path.name}" for path in forecast_files],
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(
            f"Output already exists, so it will not be overwritten: {output}\n"
            "Choose a new --output filename if you need another bundle."
        )

    print("MANDIMITRA STREAMLIT DATA BUNDLE")
    print(f"Snapshot date: {as_of_date}")
    print(f"Historical Parquet files: {len(historical_files)}")
    print(f"Refreshed dates: {len(refreshed_dates)}")
    print(f"Incremental Parquet files: {len(incremental_files)}")
    print(f"Forecast archives: {len(forecast_files)}")
    print(f"Output: {output}")
    print("Writing ZIP without recompressing Parquet files (Parquet is already compressed)...")

    with zipfile.ZipFile(output, mode="x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in historical_files:
            archive.write(path, arcname=f"historical/{path.name}")
        for day, path in incremental_files:
            archive.write(path, arcname=f"incremental/{day}.parquet")
        for path in forecast_files:
            archive.write(path, arcname=f"predictions/{path.name}")
        archive.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"),
        )

    with zipfile.ZipFile(output, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            output.unlink(missing_ok=True)
            raise RuntimeError(f"ZIP integrity check failed at: {bad_member}")
        expected_members = (
            len(historical_files) + len(incremental_files) + len(forecast_files) + 1
        )
        if len(archive.infolist()) != expected_members:
            output.unlink(missing_ok=True)
            raise RuntimeError("ZIP member count did not match the expected file count.")

    size_mb = output.stat().st_size / (1024 * 1024)
    print("\nBUNDLE CREATED AND ZIP INTEGRITY VERIFIED")
    print(f"File size: {size_mb:,.2f} MB")
    print(f"Archive: {output}")
    print("This bundle contains prepared public market data and forecasts only; it does not include .env, API keys, model training artifacts, or raw ingestion files.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nBUNDLE BUILD FAILED: {exc}", file=sys.stderr)
        raise
