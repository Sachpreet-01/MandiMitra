"""
MandiMitra 2.0 - reusable historical API backfill.

Downloads the historical resource one calendar date at a time. This deliberately
avoids relying on the API's global sort order, which was not reliable enough in
our earlier tests.

The request is date-filtered and paginated across the full resource. Returned
records are filtered locally to the 45-commodity project mapping. 44
mapped commodities are written by this script; Yam is mapped to the exact
historical API name observed in recent daily responses.

Nothing in the v1 project is modified. No API records are deduplicated.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .api_client import DataGovAPIError, DataGovClient
from .config import PROJECT_ROOT, settings


# -----------------------------------------------------------------------------
# Fixed project inputs and outputs
# -----------------------------------------------------------------------------

DEFAULT_START_DATE = date(2025, 11, 1)
DEFAULT_PILOT_END_DATE = date(2025, 11, 3)
FULL_END_DATE = date(2026, 11, 15)

MAPPING_FILE = PROJECT_ROOT / "data" / "reference" / "commodity_mapping.csv"
ONION_PILOT_FILE = (
    PROJECT_ROOT
    / "data"
    / "staging"
    / "historical_backfill_pilot"
    / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
)

RAW_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "historical_backfill_45"
STAGING_OUTPUT_DIR = PROJECT_ROOT / "data" / "staging" / "historical_backfill_45"
DAILY_PARQUET_DIR = STAGING_OUTPUT_DIR / "daily"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "historical_backfill_45"
CHECKPOINT_FILE = STAGING_OUTPUT_DIR / "checkpoint.json"

EXPECTED_COMMODITY_COUNT = 45
ONION_CANONICAL_NAME = "Onion"
UNRESOLVED_CANONICAL_NAMES = set()

# Date-level retrieval is retried as a whole if pagination's reported total
# changes. Individual HTTP requests are also retried by DataGovClient.
DATE_RETRY_BACKOFF_SECONDS = 5


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def normalize_name(value: Any) -> str:
    """Normalize case, whitespace and punctuation; do not infer synonyms."""

    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def get_field(record: dict[str, Any], field_name: str) -> Any:
    """Read a field without depending on API field-name capitalization."""

    wanted = field_name.casefold()
    for key, value in record.items():
        if str(key).casefold() == wanted:
            return value
    return None


def parse_api_date(value: Any) -> date | None:
    """Parse the historical API's common date representations."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    return None


def safe_float(value: Any) -> float | None:
    """Convert numeric API values while preserving missing/invalid values."""

    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def record_hash(record: dict[str, Any]) -> str:
    """Stable hash of the original API record; duplicates remain separate rows."""

    payload = json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


# -----------------------------------------------------------------------------
# Load and validate the approved 45-commodity mapping
# -----------------------------------------------------------------------------


def load_commodity_mapping() -> tuple[dict[str, str], dict[str, str], str]:
    """Return normalized API-name -> canonical mapping and audit metadata."""

    if not MAPPING_FILE.exists():
        raise FileNotFoundError(
            f"Commodity mapping not found: {MAPPING_FILE}. "
            "Run the 45-commodity API coverage audit first."
        )

    raw_bytes = MAPPING_FILE.read_bytes()
    mapping_hash = hashlib.sha256(raw_bytes).hexdigest()

    canonical_to_api_name: dict[str, str] = {}
    normalized_to_canonical: dict[str, str] = {}

    with MAPPING_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "Canonical_Commodity",
            "Historical_API_Commodity_Names",
        }
        missing_columns = required.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Commodity mapping is missing columns: "
                + ", ".join(sorted(missing_columns))
            )

        for row in reader:
            canonical = (row.get("Canonical_Commodity") or "").strip()
            if not canonical:
                continue
            if canonical in canonical_to_api_name:
                raise ValueError(f"Duplicate canonical commodity in mapping: {canonical}")

            raw_names = (row.get("Historical_API_Commodity_Names") or "").strip()
            names = [part.strip() for part in raw_names.split(";") if part.strip()]
            if names:
                # Preserve all source aliases, while keeping the first for reports.
                canonical_to_api_name[canonical] = "; ".join(names)
                for source_name in names:
                    normalized = normalize_name(source_name)
                    if not normalized:
                        continue
                    previous = normalized_to_canonical.get(normalized)
                    if previous and previous != canonical:
                        raise ValueError(
                            "Historical API name normalization collision: "
                            f"'{source_name}' maps to both '{previous}' and '{canonical}'."
                        )
                    normalized_to_canonical[normalized] = canonical
            else:
                canonical_to_api_name[canonical] = ""

    if len(canonical_to_api_name) != EXPECTED_COMMODITY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COMMODITY_COUNT} canonical commodities in mapping; "
            f"found {len(canonical_to_api_name)}."
        )

    unresolved = {
        name for name, api_name in canonical_to_api_name.items() if not api_name
    }
    if unresolved != UNRESOLVED_CANONICAL_NAMES:
        raise ValueError(
            "The unresolved mapping set has changed. Review the mapping before "
            f"downloading. Expected {sorted(UNRESOLVED_CANONICAL_NAMES)}, "
            f"found {sorted(unresolved)}."
        )

    if ONION_CANONICAL_NAME not in canonical_to_api_name or not canonical_to_api_name[ONION_CANONICAL_NAME]:
        raise ValueError("Onion must have a historical API name in the mapping.")

    return canonical_to_api_name, normalized_to_canonical, mapping_hash


# -----------------------------------------------------------------------------
# Reuse the completed Onion pilot instead of downloading Onion again
# -----------------------------------------------------------------------------


def load_onion_pilot_daily_counts() -> dict[str, int]:
    if not ONION_PILOT_FILE.exists():
        raise FileNotFoundError(
            "The completed Onion pilot file was not found. Refusing to start a "
            f"45-commodity backfill without it: {ONION_PILOT_FILE}"
        )

    arrival = pd.read_parquet(ONION_PILOT_FILE, columns=["Arrival_Date"])
    parsed = pd.to_datetime(arrival["Arrival_Date"], dayfirst=True, errors="coerce")
    counts = parsed.dt.strftime("%Y-%m-%d").value_counts(dropna=True)
    return {str(day): int(count) for day, count in counts.items()}


# -----------------------------------------------------------------------------
# Checkpoint handling
# -----------------------------------------------------------------------------


def load_checkpoint(mapping_hash: str) -> dict[str, Any]:
    if not CHECKPOINT_FILE.exists():
        return {
            "schema_version": 1,
            "historical_resource_id": settings.historical_resource_id,
            "mapping_sha256": mapping_hash,
            "completed_dates": {},
        }

    with CHECKPOINT_FILE.open("r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    if checkpoint.get("schema_version") != 1:
        raise ValueError("Unsupported historical backfill checkpoint version.")
    if checkpoint.get("historical_resource_id") != settings.historical_resource_id:
        raise ValueError("Checkpoint belongs to a different historical API resource.")
    if checkpoint.get("mapping_sha256") != mapping_hash:
        raise ValueError(
            "The commodity mapping changed after this checkpoint was created. "
            "Do not edit or delete the checkpoint blindly. Review it first."
        )
    if not isinstance(checkpoint.get("completed_dates"), dict):
        raise ValueError("Checkpoint has an invalid completed_dates section.")

    return checkpoint


# -----------------------------------------------------------------------------
# Stable date-filtered download
# -----------------------------------------------------------------------------


def fetch_one_date(
    client: DataGovClient,
    target_date: date,
) -> tuple[list[dict[str, Any]], int, int]:
    """Download every page for one date, restarting if the API total shifts."""

    filter_value = target_date.strftime("%d/%m/%Y")
    page_size = settings.historical_page_size
    attempts = max(1, settings.historical_date_attempts)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        all_records: list[dict[str, Any]] = []
        expected_total: int | None = None
        offset = 0
        page_count = 0

        try:
            first_page = client.get_page(
                offset=0,
                limit=page_size,
                filters={"Arrival_Date": filter_value},
                api_url=settings.historical_api_url,
            )
            expected_total = first_page.total
            page_count = 1
            all_records.extend(first_page.records)

            if expected_total == 0:
                return [], 0, 1

            if not first_page.records:
                raise DataGovAPIError(
                    f"Historical API returned an empty first page for {filter_value}."
                )

            offset = len(first_page.records)
            while offset < expected_total:
                time.sleep(settings.historical_request_pause_seconds)
                page = client.get_page(
                    offset=offset,
                    limit=page_size,
                    filters={"Arrival_Date": filter_value},
                    api_url=settings.historical_api_url,
                )
                page_count += 1

                if page.total != expected_total:
                    raise DataGovAPIError(
                        f"API total changed for {filter_value}: "
                        f"{expected_total} -> {page.total} at offset {offset}."
                    )
                if not page.records:
                    raise DataGovAPIError(
                        f"Unexpected empty page for {filter_value} at offset {offset}."
                    )

                all_records.extend(page.records)
                offset += len(page.records)
                if offset > expected_total:
                    raise DataGovAPIError(
                        f"Downloaded rows exceeded reported total for {filter_value}."
                    )

            if len(all_records) != expected_total:
                raise DataGovAPIError(
                    f"Incomplete date {filter_value}: expected {expected_total}, "
                    f"downloaded {len(all_records)}."
                )

            # Validate the date filter actually returned only the requested date.
            wrong_dates = [
                value
                for value in all_records
                if parse_api_date(get_field(value, "Arrival_Date")) != target_date
            ]
            if wrong_dates:
                raise DataGovAPIError(
                    f"Date filter for {filter_value} returned {len(wrong_dates)} "
                    "record(s) with another or unparseable date."
                )

            return all_records, expected_total, page_count

        except DataGovAPIError as exc:
            last_error = exc
            if attempt < attempts:
                delay = DATE_RETRY_BACKOFF_SECONDS * attempt
                print(
                    f"  Date retrieval attempt {attempt}/{attempts} failed; "
                    f"restarting {target_date} after {delay}s."
                )
                time.sleep(delay)

    raise DataGovAPIError(
        f"Could not obtain a consistent snapshot for {target_date} "
        f"after {attempts} attempts: {last_error}"
    )


# -----------------------------------------------------------------------------
# Stage records without deduplication
# -----------------------------------------------------------------------------


def to_staging_record(
    raw: dict[str, Any],
    canonical: str,
    retrieved_at: str,
) -> dict[str, Any]:
    arrival_raw = get_field(raw, "Arrival_Date")
    arrival_parsed = parse_api_date(arrival_raw)

    return {
        "Canonical_Commodity": canonical,
        "Source_Commodity": str(get_field(raw, "Commodity") or ""),
        "State": str(get_field(raw, "State") or ""),
        "District": str(get_field(raw, "District") or ""),
        "Market": str(get_field(raw, "Market") or ""),
        "Variety": str(get_field(raw, "Variety") or ""),
        "Grade": str(get_field(raw, "Grade") or ""),
        "Arrival_Date": arrival_parsed.isoformat() if arrival_parsed else None,
        "Arrival_Date_Raw": str(arrival_raw or ""),
        "Min_Price": safe_float(get_field(raw, "Min_Price")),
        "Max_Price": safe_float(get_field(raw, "Max_Price")),
        "Modal_Price": safe_float(get_field(raw, "Modal_Price")),
        "Commodity_Code": str(get_field(raw, "Commodity_Code") or ""),
        "Source_API": "historical_variety_wise",
        "Source_Resource_ID": settings.historical_resource_id,
        "Retrieved_At_UTC": retrieved_at,
        "Source_Record_Hash": record_hash(raw),
    }


def write_daily_outputs(
    target_date: date,
    raw_target_records: list[dict[str, Any]],
    staged_records: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Write filtered original records and normalized rows atomically."""

    date_text = target_date.isoformat()
    raw_path_text: str | None = None
    parquet_path_text: str | None = None

    raw_path = RAW_OUTPUT_DIR / f"{date_text}.json.gz"
    if raw_target_records:
        RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        temporary_raw = raw_path.with_suffix(raw_path.suffix + ".tmp")
        with gzip.open(temporary_raw, "wt", encoding="utf-8") as file:
            json.dump(raw_target_records, file, ensure_ascii=False, separators=(",", ":"))
        temporary_raw.replace(raw_path)
        raw_path_text = str(raw_path)
    elif raw_path.exists():
        # Remove a stale output left by an interrupted earlier attempt.
        raw_path.unlink()

    parquet_path = DAILY_PARQUET_DIR / f"{date_text}.parquet"
    if staged_records:
        DAILY_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        temporary_parquet = parquet_path.with_name(parquet_path.stem + ".tmp.parquet")
        frame = pd.DataFrame(staged_records)
        frame.to_parquet(temporary_parquet, index=False, compression="zstd")
        temporary_parquet.replace(parquet_path)
        parquet_path_text = str(parquet_path)
    elif parquet_path.exists():
        # Keep the checkpoint and on-disk files in agreement for zero-row dates.
        parquet_path.unlink()

    return raw_path_text, parquet_path_text


# -----------------------------------------------------------------------------
# Reports
# -----------------------------------------------------------------------------


def build_reports(
    checkpoint: dict[str, Any],
    mapping: dict[str, str],
    onion_counts: dict[str, int],
) -> None:
    completed = checkpoint["completed_dates"]
    progress_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []

    for date_text in sorted(completed):
        entry = completed[date_text]
        counts = entry.get("commodity_counts", {})
        progress_rows.append(
            {
                "Arrival_Date": date_text,
                "API_Total_All_Commodities": entry.get("api_total", 0),
                "API_Pages": entry.get("api_pages", 0),
                "Mapped_Target_Rows_Including_Onion": entry.get("mapped_target_rows", 0),
                "New_Staged_Rows_Excluding_Onion": entry.get("staged_rows", 0),
                "Retrieved_At_UTC": entry.get("retrieved_at_utc", ""),
            }
        )

        for canonical, historical_name in mapping.items():
            if canonical == ONION_CANONICAL_NAME:
                count = onion_counts.get(date_text, 0)
                status = "REUSED_EXISTING_ONION_PILOT"
            elif canonical in UNRESOLVED_CANONICAL_NAMES or not historical_name:
                count = ""
                status = "NO_VERIFIED_HISTORICAL_API_MAPPING"
            else:
                count = int(counts.get(canonical, 0))
                status = "RETRIEVED" if count > 0 else "NO_RECORDS_FOR_DATE"

            coverage_rows.append(
                {
                    "Arrival_Date": date_text,
                    "Canonical_Commodity": canonical,
                    "Historical_API_Commodity_Name": historical_name,
                    "Rows_In_Selected_Source": count,
                    "Status": status,
                }
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        REPORT_DIR / "daily_progress.csv",
        progress_rows,
        [
            "Arrival_Date",
            "API_Total_All_Commodities",
            "API_Pages",
            "Mapped_Target_Rows_Including_Onion",
            "New_Staged_Rows_Excluding_Onion",
            "Retrieved_At_UTC",
        ],
    )
    atomic_write_csv(
        REPORT_DIR / "daily_commodity_coverage.csv",
        coverage_rows,
        [
            "Arrival_Date",
            "Canonical_Commodity",
            "Historical_API_Commodity_Name",
            "Rows_In_Selected_Source",
            "Status",
        ],
    )

    totals_by_commodity: Counter[str] = Counter()
    total_api_rows = 0
    total_mapped_rows = 0
    total_staged_rows = 0
    total_pages = 0
    for entry in completed.values():
        total_api_rows += int(entry.get("api_total", 0))
        total_mapped_rows += int(entry.get("mapped_target_rows", 0))
        total_staged_rows += int(entry.get("staged_rows", 0))
        total_pages += int(entry.get("api_pages", 0))
        totals_by_commodity.update(entry.get("commodity_counts", {}))

    summary_lines = [
        "MANDIMITRA 2.0 - HISTORICAL 45-COMMODITY BACKFILL",
        "=" * 68,
        f"Generated UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Historical resource ID: {settings.historical_resource_id}",
        f"Completed dates: {len(completed)}",
        f"API pages retrieved: {total_pages}",
        f"All-commodity API rows downloaded: {total_api_rows:,}",
        f"Mapped project-commodity rows seen (including Onion): {total_mapped_rows:,}",
        f"New rows staged (excluding reused Onion): {total_staged_rows:,}",
        "",
        "NEW HISTORICAL API ROWS BY CANONICAL COMMODITY (ONION EXCLUDED)",
        "-" * 68,
    ]
    for canonical in sorted(mapping):
        if canonical == ONION_CANONICAL_NAME:
            continue
        if canonical in UNRESOLVED_CANONICAL_NAMES or not mapping[canonical]:
            summary_lines.append(f"{canonical}: NO VERIFIED HISTORICAL API MAPPING")
        else:
            summary_lines.append(f"{canonical}: {totals_by_commodity.get(canonical, 0):,}")

    summary_lines.extend(
        [
            "",
            "ONION SOURCE",
            "-" * 68,
            f"Existing Onion pilot rows: {sum(onion_counts.values()):,}",
            f"Existing Onion pilot dates with records: {len(onion_counts):,}",
            "Onion was not re-downloaded or rewritten by this pipeline.",
            "",
            "IMPORTANT NOTES",
            "-" * 68,
            "The historical API was queried by exact Arrival_Date and fully paginated.",
            "Only mapped project commodities were preserved in the new raw/staging outputs.",
            "All raw observations for the selected commodities are retained; no deduplication was performed.",
            "Yam is mapped to the exact historical API name 'Yam' and remains separate from 'Yam (Ratalu)'.",
            "A date with zero rows means the API returned no matching project records for that date; it is not imputed.",
            "The v1 project and all v1 source files were read-only and were not modified.",
            "",
            "OUTPUTS",
            "- " + str(RAW_OUTPUT_DIR),
            "- " + str(DAILY_PARQUET_DIR),
            "- " + str(REPORT_DIR / "daily_progress.csv"),
            "- " + str(REPORT_DIR / "daily_commodity_coverage.csv"),
            "- " + str(REPORT_DIR / "historical_backfill_summary.txt"),
        ]
    )
    summary_path = REPORT_DIR / "historical_backfill_summary.txt"
    temporary_summary = summary_path.with_suffix(".txt.tmp")
    temporary_summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    temporary_summary.replace(summary_path)


# -----------------------------------------------------------------------------
# Main workflow
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MandiMitra's mapped historical vegetable prices by date."
    )
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE.isoformat(),
        help="Inclusive start date, YYYY-MM-DD (default: 2025-11-01).",
    )
    parser.add_argument(
        "--end-date",
        default=DEFAULT_PILOT_END_DATE.isoformat(),
        help="Inclusive end date, YYYY-MM-DD. Default is a 3-day pilot; use 2026-11-15 for the full range.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and show the date range without making API requests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        start_date = date.fromisoformat(args.start_date)
        end_date = date.fromisoformat(args.end_date)
    except ValueError:
        print("ERROR: Dates must use YYYY-MM-DD format.", file=sys.stderr)
        return 2

    if start_date < DEFAULT_START_DATE or end_date > FULL_END_DATE or end_date < start_date:
        print(
            "ERROR: Requested range must be within 2025-11-01 to 2026-11-15.",
            file=sys.stderr,
        )
        return 2

    try:
        mapping, source_name_to_canonical, mapping_hash = load_commodity_mapping()
        onion_counts = load_onion_pilot_daily_counts()
        checkpoint = load_checkpoint(mapping_hash)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    requested_dates: list[date] = []
    current = start_date
    while current <= end_date:
        requested_dates.append(current)
        current += timedelta(days=1)

    already_done = checkpoint["completed_dates"]
    pending_dates = [day for day in requested_dates if day.isoformat() not in already_done]
    new_download_commodities = [
        name
        for name, api_name in mapping.items()
        if api_name and name not in {ONION_CANONICAL_NAME} and name not in UNRESOLVED_CANONICAL_NAMES
    ]

    print("=" * 78)
    print("MANDIMITRA 2.0 - HISTORICAL 45-COMMODITY BACKFILL")
    print("=" * 78)
    print(f"Historical resource: {settings.historical_resource_id}")
    print(f"Mapping file: {MAPPING_FILE}")
    print(f"Canonical commodities: {len(mapping)}")
    print(f"New historical API commodities to retrieve: {len(new_download_commodities)}")
    print(f"Existing Onion pilot: {ONION_PILOT_FILE}")
    print(f"Unresolved canonical commodity: {', '.join(sorted(UNRESOLVED_CANONICAL_NAMES))}")
    print(f"Requested date range: {start_date} to {end_date} ({len(requested_dates)} days)")
    print(f"Already completed in checkpoint: {len(requested_dates) - len(pending_dates)}")
    print(f"Dates remaining: {len(pending_dates)}")
    print(f"Historical page size: {settings.historical_page_size}")
    print(f"Pause between pages: {settings.historical_request_pause_seconds}s")
    print(f"Raw output: {RAW_OUTPUT_DIR}")
    print(f"Staging output: {DAILY_PARQUET_DIR}")
    print(f"Checkpoint: {CHECKPOINT_FILE}")
    print("No records will be deduplicated.")

    if args.dry_run:
        print("\nDRY RUN: no API requests or data writes were performed.")
        return 0

    if not pending_dates:
        build_reports(checkpoint, mapping, onion_counts)
        print("\nAll requested dates were already complete. Reports refreshed.")
        return 0

    client = DataGovClient()
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failures: list[tuple[str, str]] = []

    for index, target_date in enumerate(pending_dates, start=1):
        date_text = target_date.isoformat()
        print(
            f"\n[{index}/{len(pending_dates)}] Retrieving {date_text} ...",
            flush=True,
        )

        try:
            api_records, api_total, page_count = fetch_one_date(client, target_date)
            retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

            counts: Counter[str] = Counter()
            raw_target_records: list[dict[str, Any]] = []
            staged_records: list[dict[str, Any]] = []
            unmapped_names: Counter[str] = Counter()

            for raw in api_records:
                source_commodity = get_field(raw, "Commodity")
                canonical = source_name_to_canonical.get(normalize_name(source_commodity))
                if canonical is None:
                    if source_commodity:
                        unmapped_names[str(source_commodity)] += 1
                    continue

                counts[canonical] += 1
                if canonical == ONION_CANONICAL_NAME:
                    # The completed Onion pilot is the selected staged source.
                    # We count Onion in the API response but do not duplicate it.
                    continue

                raw_target_records.append(raw)
                staged_records.append(to_staging_record(raw, canonical, retrieved_at))

            raw_path, parquet_path = write_daily_outputs(
                target_date,
                raw_target_records,
                staged_records,
            )

            checkpoint["completed_dates"][date_text] = {
                "api_total": api_total,
                "api_pages": page_count,
                "mapped_target_rows": int(sum(counts.values())),
                "staged_rows": len(staged_records),
                "commodity_counts": dict(counts),
                "unmapped_source_commodity_names": dict(unmapped_names),
                "retrieved_at_utc": retrieved_at,
                "batch_id": batch_id,
                "raw_snapshot_path": raw_path,
                "staging_parquet_path": parquet_path,
            }
            atomic_write_json(CHECKPOINT_FILE, checkpoint)
            build_reports(checkpoint, mapping, onion_counts)

            print(
                f"  API rows: {api_total:,} | pages: {page_count} | "
                f"mapped target rows: {sum(counts.values()):,} | "
                f"new staged rows: {len(staged_records):,}",
                flush=True,
            )

            # Pace consecutive date-filtered requests as well as pages within a date.
            if index < len(pending_dates):
                time.sleep(settings.historical_request_pause_seconds)

        except Exception as exc:
            failures.append((date_text, str(exc)))
            print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
            # Failed dates are deliberately not marked complete. A rerun retries them.
            continue

    build_reports(checkpoint, mapping, onion_counts)

    print("\n" + "=" * 78)
    print("HISTORICAL BACKFILL RUN SUMMARY")
    print("=" * 78)
    print(f"Dates completed in checkpoint: {len(checkpoint['completed_dates'])}")
    print(f"Dates failed in this run: {len(failures)}")
    if failures:
        print("Failed dates:")
        for failed_date, reason in failures:
            print(f"  {failed_date}: {reason}")
        print("\nRerun the same command to retry failed dates; completed dates will be skipped.")
        return 1

    print(f"Summary report: {REPORT_DIR / 'historical_backfill_summary.txt'}")
    print("No source data was merged into v1 or deduplicated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
