
"""
MandiMitra 2.0
Automatic daily price ingestion and historical catch-up.

Finalised daily observations are retrieved from the historical
data.gov.in resource because it supports exact arrival-date filters.

The current Daily Price resource is reserved for the latest-day
provisional feed and is not used to backfill older dates.

The historical base dataset is never modified.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.pipeline_lock import PipelineLockError, pipeline_lock

from .api_client import DataGovClient
from .config import PROJECT_ROOT, settings
from .historical_backfill import (
    fetch_one_date,
    get_field,
    load_commodity_mapping,
    normalize_name,
    to_staging_record,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

DEFAULT_START_DATE = date(2026, 11, 15)
DEFAULT_RECHECK_DAYS = 3

SYNC_ROOT = (
    PROJECT_ROOT / "data" / "staging" / "current_price_sync"
)

DAILY_DIR = SYNC_ROOT / "daily"

RAW_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "current_price_sync"
)

MANIFEST_FILE = SYNC_ROOT / "ingestion_manifest.csv"

SOURCE_SYSTEM = "HISTORICAL_API"
SOURCE_NAME = "DATA_GOV_IN_HISTORICAL_VARIETY_WISE"

MANIFEST_FIELDS = [
    "Arrival_Date",
    "Status",
    "Source_System",
    "Source_Name",
    "Resource_ID",
    "API_Total_All_Commodities",
    "API_Pages",
    "Downloaded_Rows",
    "Mapped_Target_Rows",
    "Mapped_Commodities",
    "Onion_Rows",
    "Unmapped_Rows",
    "Unmapped_Commodity_Counts_JSON",
    "Retrieved_At_UTC",
    "Source_Run_ID",
    "Mapping_SHA256",
    "Raw_Snapshot_Path",
    "Staging_Parquet_Path",
    "Error",
]

SUCCESS_STATUSES = {
    "VALIDATED",
    "VALIDATED_NO_PROJECT_ROWS",
    "NO_RECORDS_CONFIRMED",
    "ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED",
    "NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED",
}


# ------------------------------------------------------------
# Manifest handling
# ------------------------------------------------------------

def load_latest_manifest() -> dict[str, dict]:
    """Return the latest manifest entry for each arrival date."""

    latest = {}

    if not MANIFEST_FILE.exists():
        return latest

    with MANIFEST_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            day = row.get("Arrival_Date")

            if day:
                # Last row for a date is its latest attempt.
                latest[day] = row

    return latest


def append_manifest_row(row: dict) -> None:
    """Append and flush a manifest entry immediately."""

    SYNC_ROOT.mkdir(parents=True, exist_ok=True)

    write_header = not MANIFEST_FILE.exists()

    with MANIFEST_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MANIFEST_FIELDS,
            extrasaction="ignore",
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)
        file.flush()


def make_manifest_row(
    target_date: date,
    status: str,
) -> dict:
    row = {field: "" for field in MANIFEST_FIELDS}

    row["Arrival_Date"] = target_date.isoformat()
    row["Status"] = status
    row["Source_System"] = SOURCE_SYSTEM
    row["Source_Name"] = SOURCE_NAME
    row["Resource_ID"] = settings.historical_resource_id

    return row


# ------------------------------------------------------------
# Automatic catch-up date selection
# ------------------------------------------------------------

def build_date_plan(
    start_date: date,
    end_date: date,
    recheck_days: int,
    force: bool,
) -> list[date]:
    """
    Select missing dates, failed dates and recent dates requiring
    a recheck. Older validated dates are not downloaded repeatedly.
    """

    latest = load_latest_manifest()

    recheck_start = (
        end_date - timedelta(days=recheck_days - 1)
        if recheck_days > 0
        else end_date + timedelta(days=1)
    )

    selected = []

    current = start_date

    while current <= end_date:
        day_text = current.isoformat()
        previous = latest.get(day_text)

        should_process = (
            force
            or previous is None
            or previous.get("Status") not in SUCCESS_STATUSES
            or current >= recheck_start
        )

        if should_process:
            selected.append(current)

        current += timedelta(days=1)

    return selected


# ------------------------------------------------------------
# File writing
# ------------------------------------------------------------

def save_raw_snapshot(
    target_date: date,
    run_id: str,
    raw_records: list[dict],
) -> Path:
    """Save mapped original API dictionaries in a versioned snapshot."""

    output_dir = RAW_ROOT / target_date.isoformat()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{run_id}.json.gz"
    temporary_file = output_file.with_name(
        output_file.name + ".tmp"
    )

    with gzip.open(
        temporary_file,
        "wt",
        encoding="utf-8",
    ) as file:
        json.dump(
            raw_records,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    temporary_file.replace(output_file)

    return output_file


def save_daily_parquet(
    target_date: date,
    staged_records: list[dict],
) -> Path:
    """
    Replace the active daily Parquet only after a complete
    retrieval has succeeded and the staged data has been validated.
    """

    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    output_file = DAILY_DIR / f"{target_date.isoformat()}.parquet"

    temporary_file = DAILY_DIR / (
        f"{target_date.isoformat()}.tmp.parquet"
    )

    frame = pd.DataFrame(staged_records)

    if frame.empty:
        raise ValueError("Refusing to write an empty staged snapshot.")

    if set(frame["Arrival_Date"].dropna()) != {
        target_date.isoformat()
    }:
        raise ValueError(
            f"Staged records contain an unexpected arrival date: "
            f"{target_date}"
        )

    if frame["Canonical_Commodity"].isna().any():
        raise ValueError("Staged records contain unmapped commodities.")

    frame.to_parquet(
        temporary_file,
        index=False,
        compression="zstd",
    )

    # Atomic publication after successful Parquet writing.
    temporary_file.replace(output_file)

    return output_file


# ------------------------------------------------------------
# Process one date
# ------------------------------------------------------------

def process_one_date(
    client: DataGovClient,
    target_date: date,
    mapping: dict[str, str],
    source_to_canonical: dict[str, str],
    mapping_hash: str,
    run_id: str,
) -> dict:
    """Download, map, validate and stage one complete arrival date."""

    print(f"\nRetrieving {target_date} ...", flush=True)

    api_records, api_total, page_count = fetch_one_date(
        client,
        target_date,
    )

    retrieved_at = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    raw_target_records = []
    staged_records = []
    unmapped_names = Counter()
    commodity_counts = Counter()

    for row_number, raw in enumerate(api_records, start=1):

        source_commodity = get_field(raw, "Commodity")

        canonical = source_to_canonical.get(
            normalize_name(source_commodity)
        )

        if canonical is None:
            if source_commodity:
                unmapped_names[str(source_commodity)] += 1
            continue

        commodity_counts[canonical] += 1
        raw_target_records.append(raw)

        staged = to_staging_record(
            raw,
            canonical,
            retrieved_at,
        )

        # Additional provenance for the incremental source.
        staged.update({
            "Source_System": SOURCE_SYSTEM,
            "Source_Name": SOURCE_NAME,
            "Source_Run_ID": run_id,
            "Source_File_Row_Number": row_number,
        })

        staged_records.append(staged)

    if len(api_records) != api_total:
        raise RuntimeError(
            f"Downloaded rows {len(api_records)} do not match "
            f"API total {api_total}."
        )

    # Preserve every mapped original source record.
    raw_file = save_raw_snapshot(
        target_date,
        run_id,
        raw_target_records,
    )

    active_daily_file = (
        DAILY_DIR / f"{target_date.isoformat()}.parquet"
    )

    # Do not destroy an earlier valid snapshot if a later request
    # unexpectedly returns no usable project records.
    if staged_records:

        for record in staged_records:
            record["Source_File"] = str(raw_file)
            record["Source_File_Row_Number"] = int(
                record["Source_File_Row_Number"]
            )

        active_daily_file = save_daily_parquet(
            target_date,
            staged_records,
        )

        status = "VALIDATED"

    elif api_total == 0 and active_daily_file.exists():
        status = "ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED"

    elif api_total == 0:
        status = "NO_RECORDS_CONFIRMED"

    elif active_daily_file.exists():
        status = "NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED"

    else:
        status = "VALIDATED_NO_PROJECT_ROWS"

    row = make_manifest_row(target_date, status)

    row.update({
        "API_Total_All_Commodities": api_total,
        "API_Pages": page_count,
        "Downloaded_Rows": len(api_records),
        "Mapped_Target_Rows": len(staged_records),
        "Mapped_Commodities": len(commodity_counts),
        "Onion_Rows": commodity_counts.get("Onion", 0),
        "Unmapped_Rows": sum(unmapped_names.values()),
        "Unmapped_Commodity_Counts_JSON": json.dumps(
            dict(unmapped_names),
            ensure_ascii=False,
            sort_keys=True,
        ),
        "Retrieved_At_UTC": retrieved_at,
        "Source_Run_ID": run_id,
        "Mapping_SHA256": mapping_hash,
        "Raw_Snapshot_Path": str(raw_file),
        "Staging_Parquet_Path": (
            str(active_daily_file)
            if active_daily_file.exists()
            else ""
        ),
    })

    append_manifest_row(row)

    print(
        f"Status: {status} | "
        f"API rows: {api_total:,} | "
        f"Mapped: {len(staged_records):,} | "
        f"Commodities: {len(commodity_counts)} | "
        f"Pages: {page_count}",
        flush=True,
    )

    return row


# ------------------------------------------------------------
# Command-line options
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Automatically synchronise daily MandiMitra prices."
    )

    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE.isoformat(),
        help="Inclusive start date, YYYY-MM-DD.",
    )

    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive end date. Default: yesterday in India.",
    )

    parser.add_argument(
        "--recheck-days",
        type=int,
        default=DEFAULT_RECHECK_DAYS,
        help="Re-fetch this many recent days to detect late updates.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch every date in the requested range.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the date plan without making API requests.",
    )

    return parser.parse_args()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> int:

    args = parse_args()

    try:
        start_date = date.fromisoformat(args.start_date)

        if args.end_date:
            end_date = date.fromisoformat(args.end_date)
        else:
            today_ist = datetime.now(
                ZoneInfo("Asia/Kolkata")
            ).date()

            end_date = today_ist - timedelta(days=1)

    except ValueError:
        print(
            "ERROR: Dates must use YYYY-MM-DD format.",
            file=sys.stderr,
        )
        return 2

    if start_date < DEFAULT_START_DATE or end_date < start_date:
        print("ERROR: Invalid requested date range.", file=sys.stderr)
        return 2

    if args.recheck_days < 0:
        print("ERROR: recheck-days cannot be negative.", file=sys.stderr)
        return 2

    try:
        mapping, source_to_canonical, mapping_hash = (
            load_commodity_mapping()
        )
    except Exception as exc:
        print(f"ERROR loading commodity mapping: {exc}", file=sys.stderr)
        return 2

    if len(mapping) != 45:
        print(
            f"ERROR: Expected 45 canonical commodities; found {len(mapping)}.",
            file=sys.stderr,
        )
        return 2

    dates_to_process = build_date_plan(
        start_date=start_date,
        end_date=end_date,
        recheck_days=args.recheck_days,
        force=args.force,
    )

    print("=" * 72)
    print("MANDIMITRA 2.0 - AUTOMATIC DAILY PRICE SYNC")
    print("=" * 72)
    print("Source: Historical variety-wise API")
    print("Resource:", settings.historical_resource_id)
    print("Approved commodities:", len(mapping))
    unresolved_names = sorted(
    name for name, api_names in mapping.items()
    if not api_names
)

    print("Unresolved mapping:", ", ".join(unresolved_names) if unresolved_names else "None")
    print("Start date:", start_date)
    print("End date:", end_date)
    print("Recent recheck window:", args.recheck_days, "days")
    print("Dates selected:", len(dates_to_process))

    if dates_to_process:
        print(
            "Selected dates:",
            ", ".join(day.isoformat() for day in dates_to_process),
        )
    else:
        print("No dates require processing.")

    if args.dry_run:
        print("\nDRY RUN: no API requests or file writes were made.")
        return 0

    if not dates_to_process:
        return 0

    SYNC_ROOT.mkdir(parents=True, exist_ok=True)
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    RAW_ROOT.mkdir(parents=True, exist_ok=True)

    client = DataGovClient()

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_" + uuid.uuid4().hex
    )

    failures = []

    for index, target_date in enumerate(dates_to_process, start=1):

        print(
            f"\n[{index}/{len(dates_to_process)}]",
            flush=True,
        )

        try:
            process_one_date(
                client=client,
                target_date=target_date,
                mapping=mapping,
                source_to_canonical=source_to_canonical,
                mapping_hash=mapping_hash,
                run_id=run_id,
            )

        except Exception as exc:
            error_text = str(exc)

            failures.append((target_date, error_text))

            failed_row = make_manifest_row(
                target_date,
                "FAILED",
            )

            failed_row.update({
                "Source_Run_ID": run_id,
                "Mapping_SHA256": mapping_hash,
                "Error": error_text[:1000],
            })

            append_manifest_row(failed_row)

            print(
                f"FAILED {target_date}: {error_text}",
                file=sys.stderr,
                flush=True,
            )

    print("\n" + "=" * 72)
    print("SYNC SUMMARY")
    print("=" * 72)
    print("Dates attempted:", len(dates_to_process))
    print("Dates failed:", len(failures))
    print("Manifest:", MANIFEST_FILE)
    print("Daily staging:", DAILY_DIR)
    print("Raw snapshots:", RAW_ROOT)

    if failures:
        print("\nFailed dates will be retried on the next run.")
        for day, error in failures:
            print(f"  {day}: {error}")
        return 1

    print("\nAll selected dates completed.")
    return 0


if __name__ == "__main__":
    try:
        if any(
            argument in sys.argv
            for argument in ("--dry-run", "--help", "-h")
        ):
            raise SystemExit(main())

        with pipeline_lock():
            raise SystemExit(main())

    except PipelineLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
