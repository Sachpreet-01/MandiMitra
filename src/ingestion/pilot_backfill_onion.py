"""
MANDIMITRA 2.0 - RESUMABLE ONION HISTORICAL BACKFILL PILOT

Run from the Mandimitra_v2 project root:

    python src/ingestion/pilot_backfill_onion.py

Backfill window:
    2025-11-01 through 2026-11-15 (inclusive)

Overlap date:
    2025-10-31 (excluded)

Important:
- Uses exact Arrival_Date filters instead of relying on global sorting.
- Uses page size 1000, verified by a diagnostic request.
- Preserves dates already completed using page size 100.
- Retries inconsistent HTTP 200 responses.
- Saves raw API pages and checkpoint metadata.
- Never modifies v1 source data.
- Never merges or deletes historical records.
- Does not print the API key or full request URL.
"""

from __future__ import annotations

import json
import os
import shutil
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("DATA_GOV_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "DATA_GOV_API_KEY not found. Check the v2 project .env file."
    )

RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"

API_URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"

API_COMMODITY = "Onion"
CANONICAL_COMMODITY = "Onion"

OVERLAP_DATE = pd.Timestamp("2025-10-31")

START_DATE = pd.Timestamp("2025-11-01")
END_DATE = pd.Timestamp("2026-11-15")

# Increased from 100 to 1000 after a successful diagnostic.
PAGE_SIZE = 1000

REQUEST_DELAY_SECONDS = 0.30

MAX_PAGES_PER_DATE = 100

# These retries handle HTTP 200 responses whose totals unexpectedly change.
CONSISTENCY_RETRIES = 4

CONSISTENCY_RETRY_BASE_SECONDS = 2.0


# =============================================================================
# 2. STORAGE PATHS
# =============================================================================

# IMPORTANT:
# Keep this RUN_ID unchanged.
# It allows the existing checkpoint to be resumed.

RUN_ID = (
    "onion_daily_date_backfill_v2_"
    "2025-11-01_to_2026-11-15"
)

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "historical_api_tests"
    / RUN_ID
)

PAGES_DIR = RAW_DIR / "pages"

CHECKPOINT_PATH = RAW_DIR / "checkpoint.json"


STAGING_DIR = (
    PROJECT_ROOT
    / "data"
    / "staging"
    / "historical_backfill_pilot"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "historical_backfill_pilot"
    / "onion_2025-11-01_to_2026-11-15"
)


# =============================================================================
# 3. REQUIRED API FIELDS
# =============================================================================

REQUIRED_FIELDS = [
    "Arrival_Date",
    "Commodity",
    "Commodity_Code",
    "District",
    "Grade",
    "Market",
    "Max_Price",
    "Min_Price",
    "Modal_Price",
    "State",
    "Variety",
]


# =============================================================================
# 4. RUN CONFIGURATION
# =============================================================================

# Keep all fields except page_size identical to the original
# date-specific pilot configuration.
#
# This allows safe migration of the existing checkpoint.

RUN_CONFIG = {
    "schema_version": 2,
    "resource_id": RESOURCE_ID,
    "api_commodity_filter": API_COMMODITY,
    "canonical_commodity": CANONICAL_COMMODITY,
    "start_date_inclusive": START_DATE.date().isoformat(),
    "end_date_inclusive": END_DATE.date().isoformat(),
    "overlap_date_excluded": OVERLAP_DATE.date().isoformat(),
    "page_size": PAGE_SIZE,
    "date_query_strategy": "one_exact_arrival_date_per_query",
}


# =============================================================================
# 5. GENERAL HELPERS
# =============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_text(value: Any) -> str:

    if value is None:
        return ""

    if pd.isna(value):
        return ""

    return " ".join(
        str(value).strip().casefold().split()
    )


def atomic_write_json(
    path: Path,
    value: dict[str, Any]
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            value,
            file,
            ensure_ascii=False,
            indent=2
        )

    temporary_path.replace(path)


# =============================================================================
# 6. HTTP SESSION
# =============================================================================

def create_session() -> requests.Session:

    retry_policy = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1,
        status_forcelist=[
            429,
            500,
            502,
            503,
            504
        ],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        raise_on_status=False
    )

    adapter = HTTPAdapter(
        max_retries=retry_policy
    )

    session = requests.Session()

    session.headers.update({
        "Accept": "application/json",
        "User-Agent": (
            "Mozilla/5.0 "
            "(compatible; MandiMitra/2.0)"
        )
    })

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


# =============================================================================
# 7. CHECKPOINT MANAGEMENT
# =============================================================================

def build_checkpoint() -> dict[str, Any]:

    return {
        "run_config": RUN_CONFIG,
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "completed_dates": {},
        "complete": False
    }


def load_checkpoint() -> dict[str, Any]:

    if not CHECKPOINT_PATH.exists():

        checkpoint = build_checkpoint()

        atomic_write_json(
            CHECKPOINT_PATH,
            checkpoint
        )

        return checkpoint

    with CHECKPOINT_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        checkpoint = json.load(file)

    stored_config = checkpoint.get("run_config")

    if not isinstance(stored_config, dict):

        raise RuntimeError(
            "Checkpoint is missing its run configuration."
        )

    # Compare configurations without page_size.
    # Page size is the only setting we are deliberately changing.

    old_config_without_page_size = {
        key: value
        for key, value in stored_config.items()
        if key != "page_size"
    }

    new_config_without_page_size = {
        key: value
        for key, value in RUN_CONFIG.items()
        if key != "page_size"
    }

    if old_config_without_page_size != new_config_without_page_size:

        raise RuntimeError(
            "The existing checkpoint belongs to a different extraction "
            "configuration. It has NOT been reused.\n"
            f"Checkpoint: {CHECKPOINT_PATH}\n"
            "Do not delete it. Investigate the configuration first."
        )

    old_page_size = stored_config.get("page_size")

    if old_page_size not in (100, 1000):

        raise RuntimeError(
            f"Unexpected previous page size: {old_page_size}. "
            "Automatic checkpoint migration was refused."
        )

    if not isinstance(
        checkpoint.get("completed_dates"),
        dict
    ):

        raise RuntimeError(
            "Checkpoint completed_dates is invalid."
        )

    # Validate every date previously marked complete.

    for date_text, metadata in checkpoint["completed_dates"].items():

        date_dir = PAGES_DIR / f"date={date_text}"

        page_files = metadata.get("page_files", [])

        for filename in page_files:

            page_file = date_dir / filename

            sidecar_file = page_file.with_suffix(
                ".meta.json"
            )

            if not page_file.is_file() or not sidecar_file.is_file():

                raise RuntimeError(
                    f"Checkpoint says {date_text} is complete, "
                    f"but this saved page is missing: {filename}"
                )

    # Migrate page-size metadata while preserving the completed dates.

    if old_page_size != PAGE_SIZE:

        migrations = checkpoint.get(
            "page_size_migrations",
            []
        )

        migrations.append({
            "from": old_page_size,
            "to": PAGE_SIZE,
            "migrated_at_utc": utc_now()
        })

        checkpoint["page_size_migrations"] = migrations

        checkpoint["run_config"] = RUN_CONFIG

        checkpoint["updated_at_utc"] = utc_now()

        atomic_write_json(
            CHECKPOINT_PATH,
            checkpoint
        )

        print(
            f"\nCheckpoint migration: "
            f"{old_page_size} -> {PAGE_SIZE}"
        )

        print(
            "Previously completed dates preserved:",
            len(checkpoint["completed_dates"])
        )

    return checkpoint


# =============================================================================
# 8. RAW PAGE STORAGE
# =============================================================================

def save_page(
    date_dir: Path,
    offset: int,
    payload: dict[str, Any],
    requested_date: pd.Timestamp,
    fetched_at_utc: str
) -> str:

    filename = (
        f"page_offset_{offset:09d}.json"
    )

    page_path = date_dir / filename

    atomic_write_json(
        page_path,
        payload
    )

    sidecar = {
        "resource_id": RESOURCE_ID,
        "requested_commodity_filter": API_COMMODITY,
        "requested_arrival_date": (
            requested_date.date().isoformat()
        ),
        "requested_limit": PAGE_SIZE,
        "requested_offset": offset,
        "fetched_at_utc": fetched_at_utc,
        "http_status": 200
    }

    atomic_write_json(
        page_path.with_suffix(".meta.json"),
        sidecar
    )

    return filename


# =============================================================================
# 9. API REQUEST
# =============================================================================

def request_page(
    session: requests.Session,
    requested_date: pd.Timestamp,
    offset: int
) -> tuple[dict[str, Any], str]:

    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": PAGE_SIZE,
        "offset": offset,
        "filters[Commodity]": API_COMMODITY,
        "filters[Arrival_Date]": (
            requested_date.strftime("%d/%m/%Y")
        )
    }

    try:

        response = session.get(
            API_URL,
            params=params,
            timeout=(15, 120)
        )

    except requests.exceptions.RequestException as error:

        # Do not print str(error).
        # It may contain the complete request URL and API key.

        raise RuntimeError(
            f"Request failed for {requested_date.date()}, "
            f"offset {offset}. "
            f"Error type: {type(error).__name__}. "
            "Sensitive request details suppressed."
        ) from None

    if not 200 <= response.status_code < 300:

        body = response.text[:500].replace(
            API_KEY,
            "[REDACTED]"
        )

        raise RuntimeError(
            f"HTTP {response.status_code} for "
            f"{requested_date.date()}, offset {offset}. "
            f"Response: {body}"
        )

    try:

        payload = response.json()

    except ValueError:

        body = response.text[:500].replace(
            API_KEY,
            "[REDACTED]"
        )

        raise RuntimeError(
            f"Invalid JSON for {requested_date.date()}, "
            f"offset {offset}. Response: {body}"
        ) from None

    if not isinstance(payload, dict):

        raise RuntimeError(
            "API returned an unexpected response structure."
        )

    if "records" not in payload or "total" not in payload:

        raise RuntimeError(
            "API response is missing records or total."
        )

    if not isinstance(payload["records"], list):

        raise RuntimeError(
            "API records field is not a list."
        )

    try:

        int(payload["total"])

    except (TypeError, ValueError):

        raise RuntimeError(
            "API returned an invalid total."
        ) from None

    return payload, utc_now()


# =============================================================================
# 10. RETRY SEMANTICALLY INCONSISTENT API RESPONSES
# =============================================================================

def request_page_with_consistency_retry(
    session: requests.Session,
    requested_date: pd.Timestamp,
    offset: int,
    expected_total: int | None
) -> tuple[dict[str, Any], str]:

    last_problem = "Unknown inconsistency"

    for attempt in range(
        1,
        CONSISTENCY_RETRIES + 1
    ):

        payload, fetched_at = request_page(
            session,
            requested_date,
            offset
        )

        current_total = int(
            payload["total"]
        )

        page_records = payload["records"]

        # First request establishes the expected total.

        if expected_total is None:
            return payload, fetched_at

        # Check whether the total unexpectedly changed.

        if current_total != expected_total:

            last_problem = (
                f"Expected total {expected_total:,}, "
                f"received {current_total:,}"
            )

        # Check whether an unexpected empty page was returned.

        elif (
            not page_records
            and offset < expected_total
        ):

            last_problem = (
                f"Unexpected empty page at offset {offset:,}; "
                f"expected total is {expected_total:,}"
            )

        else:

            return payload, fetched_at

        if attempt < CONSISTENCY_RETRIES:

            wait_seconds = (
                CONSISTENCY_RETRY_BASE_SECONDS
                * (2 ** (attempt - 1))
            )

            print(
                f"    API inconsistency for "
                f"{requested_date.date()}, offset {offset:,}: "
                f"{last_problem}."
            )

            print(
                f"    Retrying in {wait_seconds:.0f} seconds "
                f"({attempt}/{CONSISTENCY_RETRIES - 1})..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError(
        f"API remained inconsistent for "
        f"{requested_date.date()}, offset {offset:,} "
        f"after {CONSISTENCY_RETRIES} attempts. "
        f"Last issue: {last_problem}. "
        "Date was not marked complete."
    )


# =============================================================================
# 11. VALIDATE RETURNED RECORD DATES
# =============================================================================

def validate_page_records(
    records: list[dict[str, Any]],
    requested_date: pd.Timestamp,
    offset: int
) -> None:

    expected_date = requested_date.normalize()

    for index, record in enumerate(records):

        if not isinstance(record, dict):

            raise RuntimeError(
                f"Non-dictionary record at "
                f"{requested_date.date()}, offset {offset}, "
                f"row {index}."
            )

        if "Arrival_Date" not in record:

            raise RuntimeError(
                f"Missing Arrival_Date at "
                f"{requested_date.date()}, offset {offset}, "
                f"row {index}."
            )

        parsed_date = pd.to_datetime(
            record["Arrival_Date"],
            dayfirst=True,
            errors="coerce"
        )

        if pd.isna(parsed_date):

            raise RuntimeError(
                f"Invalid Arrival_Date at "
                f"{requested_date.date()}, offset {offset}, "
                f"row {index}."
            )

        if pd.Timestamp(parsed_date).normalize() != expected_date:

            raise RuntimeError(
                f"Unexpected date returned. "
                f"Requested {expected_date.date()}, "
                f"received {parsed_date}."
            )


# =============================================================================
# 12. DOWNLOAD ONE EXACT DATE
# =============================================================================

def download_one_date(
    session: requests.Session,
    requested_date: pd.Timestamp
) -> dict[str, Any]:

    date_text = requested_date.date().isoformat()

    date_dir = (
        PAGES_DIR / f"date={date_text}"
    )

    # This date has not been marked complete.
    # Discard only its incomplete pages and restart from offset zero.

    if date_dir.exists():

        shutil.rmtree(date_dir)

    date_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    offset = 0

    expected_total: int | None = None

    downloaded_rows = 0

    exact_commodity_rows = 0
    unexpected_commodity_rows = 0

    returned_commodity_names: set[str] = set()

    page_files: list[str] = []

    while True:

        payload, fetched_at = (
            request_page_with_consistency_retry(
                session=session,
                requested_date=requested_date,
                offset=offset,
                expected_total=expected_total
            )
        )

        page_records = payload["records"]

        current_total = int(
            payload["total"]
        )

        if expected_total is None:

            expected_total = current_total

            if expected_total < 0:

                raise RuntimeError(
                    f"Negative API total for {date_text}."
                )

        elif current_total != expected_total:

            raise RuntimeError(
                f"API total changed for {date_text}: "
                f"{expected_total:,} -> {current_total:,}."
            )

        if len(page_records) > PAGE_SIZE:

            raise RuntimeError(
                f"API returned more than the requested page size "
                f"for {date_text}."
            )

        # Handle dates with zero records.

        if expected_total == 0:

            if page_records:

                raise RuntimeError(
                    f"API reported total=0 but returned records "
                    f"for {date_text}."
                )

            filename = save_page(
                date_dir,
                offset,
                payload,
                requested_date,
                fetched_at
            )

            page_files.append(filename)

            break

        if not page_records:

            raise RuntimeError(
                f"Unexpected empty page for {date_text}, "
                f"offset {offset:,}."
            )

        validate_page_records(
            page_records,
            requested_date,
            offset
        )

        # Investigate commodity names returned by the API.

        for record in page_records:

            commodity = str(
                record.get("Commodity", "")
            ).strip()

            returned_commodity_names.add(commodity)

            if normalize_text(commodity) == normalize_text(
                CANONICAL_COMMODITY
            ):

                exact_commodity_rows += 1

            else:

                unexpected_commodity_rows += 1

        # Save the raw page before advancing.

        filename = save_page(
            date_dir,
            offset,
            payload,
            requested_date,
            fetched_at
        )

        page_files.append(filename)

        page_count = len(page_records)

        downloaded_rows += page_count

        next_offset = offset + page_count

        if downloaded_rows > expected_total:

            raise RuntimeError(
                f"Downloaded more than the API total "
                f"for {date_text}."
            )

        print(
            f"    {date_text}: page {len(page_files)} | "
            f"{downloaded_rows:,}/{expected_total:,} rows"
        )

        if downloaded_rows == expected_total:

            break

        if next_offset <= offset:

            raise RuntimeError(
                f"Pagination made no progress for {date_text}."
            )

        if len(page_files) >= MAX_PAGES_PER_DATE:

            raise RuntimeError(
                f"Exceeded page limit for {date_text}."
            )

        offset = next_offset

        time.sleep(REQUEST_DELAY_SECONDS)

    if downloaded_rows != expected_total:

        raise RuntimeError(
            f"Incomplete date {date_text}: "
            f"{downloaded_rows:,}/{expected_total:,} records."
        )

    return {
        "status": "COMPLETED",
        "api_total": int(expected_total),
        "downloaded_rows": downloaded_rows,
        "exact_onion_rows": exact_commodity_rows,
        "unexpected_commodity_rows": unexpected_commodity_rows,
        "returned_commodity_names": sorted(
            returned_commodity_names
        ),
        "pages": len(page_files),
        "page_files": page_files,
        "completed_at_utc": utc_now()
    }


# =============================================================================
# 13. DOWNLOAD THE COMPLETE DATE WINDOW
# =============================================================================

def download_window() -> dict[str, Any]:

    PAGES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = load_checkpoint()

    completed_dates = checkpoint["completed_dates"]

    dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

    total_dates = len(dates)

    session = create_session()

    try:

        for index, requested_date in enumerate(
            dates,
            start=1
        ):

            date_text = requested_date.date().isoformat()

            if date_text in completed_dates:

                print(
                    f"[{index:03d}/{total_dates}] "
                    f"{date_text}: already complete, skipping"
                )

                continue

            print(
                f"\n[{index:03d}/{total_dates}] "
                f"Fetching {date_text}"
            )

            date_result = download_one_date(
                session,
                requested_date
            )

            # Mark date complete only after every page has been saved.

            completed_dates[date_text] = date_result

            checkpoint["updated_at_utc"] = utc_now()

            checkpoint["complete"] = (
                len(completed_dates) == total_dates
            )

            atomic_write_json(
                CHECKPOINT_PATH,
                checkpoint
            )

            print(
                f"    Completed {date_text}: "
                f"API rows={date_result['api_total']:,}, "
                f"exact Onion={date_result['exact_onion_rows']:,}, "
                f"unexpected={date_result['unexpected_commodity_rows']:,}, "
                f"pages={date_result['pages']}"
            )

            time.sleep(REQUEST_DELAY_SECONDS)

    finally:

        session.close()

    if len(completed_dates) != total_dates:

        raise RuntimeError(
            f"Window incomplete: "
            f"{len(completed_dates)}/{total_dates} dates completed."
        )

    checkpoint["complete"] = True

    checkpoint["updated_at_utc"] = utc_now()

    atomic_write_json(
        CHECKPOINT_PATH,
        checkpoint
    )

    return checkpoint


# =============================================================================
# 14. LOAD SAVED RAW PAGES
# =============================================================================

def load_saved_records(
    checkpoint: dict[str, Any]
) -> list[dict[str, Any]]:

    records: list[dict[str, Any]] = []

    for date_text in sorted(
        checkpoint["completed_dates"]
    ):

        date_dir = (
            PAGES_DIR / f"date={date_text}"
        )

        metadata = (
            checkpoint["completed_dates"][date_text]
        )

        page_files = metadata["page_files"]

        date_row_count = 0

        for filename in page_files:

            path = date_dir / filename

            with path.open(
                "r",
                encoding="utf-8"
            ) as file:

                payload = json.load(file)

            page_records = payload.get(
                "records",
                []
            )

            if not isinstance(page_records, list):

                raise RuntimeError(
                    f"Invalid records list in {path}."
                )

            date_row_count += len(page_records)

            records.extend(page_records)

        if date_row_count != int(
            metadata["downloaded_rows"]
        ):

            raise RuntimeError(
                f"Saved row count mismatch for {date_text}."
            )

        if len(page_files) != int(
            metadata["pages"]
        ):

            raise RuntimeError(
                f"Saved page count mismatch for {date_text}."
            )

    return records


# =============================================================================
# 15. BUILD PARQUET AND REPORTS
# =============================================================================

def build_outputs(
    checkpoint: dict[str, Any]
) -> None:

    STAGING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_records = load_saved_records(
        checkpoint
    )

    expected_downloaded = sum(
        int(metadata["downloaded_rows"])
        for metadata in checkpoint["completed_dates"].values()
    )

    if len(all_records) != expected_downloaded:

        raise RuntimeError(
            f"Loaded {len(all_records):,} records, "
            f"but checkpoint expects {expected_downloaded:,}."
        )

    if not all_records:

        raise RuntimeError(
            "No records were downloaded for the entire date window."
        )

    all_df = pd.DataFrame(all_records)
        # --------------------------------------------------
    # NORMALIZE API DATA TYPES BEFORE PARQUET EXPORT
    # --------------------------------------------------

    # Commodity codes and descriptive fields are identifiers,
    # not numerical measurements. Store them consistently
    # as strings, even when the API mixes integers and strings.

    numeric_columns = [
        "Min_Price",
        "Max_Price",
        "Modal_Price"
    ]

    for column in all_df.columns:

        if column not in numeric_columns:

            all_df[column] = all_df[column].astype("string")

    # Prices must be numeric. Convert numeric strings safely
    # and reject unexpected non-numeric values rather than
    # silently losing information.

    for column in numeric_columns:

        if column not in all_df.columns:
            continue

        raw_values = all_df[column].astype("string").str.strip()

        raw_values = raw_values.mask(
            raw_values.eq("").fillna(False)
        )

        numeric_values = pd.to_numeric(
            raw_values,
            errors="coerce"
        )

        invalid_mask = (
            raw_values.notna()
            & numeric_values.isna()
        )

        if invalid_mask.any():

            examples = (
                raw_values[invalid_mask]
                .drop_duplicates()
                .head(10)
                .tolist()
            )

            raise RuntimeError(
                f"Non-numeric values found in {column}: {examples}. "
                "Raw API pages are preserved."
            )

        all_df[column] = numeric_values.astype("Float64")

    print("\nAPI data type normalization: PASSED")
    print("Commodity_Code dtype:", all_df["Commodity_Code"].dtype)

    print("\nNormalized price column types:")

    for column in numeric_columns:
        if column in all_df.columns:
            print(f"{column}: {all_df[column].dtype}")
    # Validate the required schema.

    missing_columns = [
        column
        for column in REQUIRED_FIELDS
        if column not in all_df.columns
    ]

    if missing_columns:

        raise RuntimeError(
            f"Missing required API columns: {missing_columns}"
        )

    # Parse arrival dates.

    all_df["Arrival_Date_Parsed"] = pd.to_datetime(
        all_df["Arrival_Date"],
        dayfirst=True,
        errors="coerce"
    ).dt.normalize()

    if all_df["Arrival_Date_Parsed"].isna().any():

        raise RuntimeError(
            "Invalid arrival dates found in downloaded records."
        )

    # Ensure no records fall outside the requested window.

    within_window = all_df[
        "Arrival_Date_Parsed"
    ].between(
        START_DATE,
        END_DATE,
        inclusive="both"
    )

    if not within_window.all():

        raise RuntimeError(
            "Some downloaded records fall outside the requested date window."
        )

    # Exact commodity-name matching.
    # Do not silently merge Onion Green into Onion.

    commodity_norm = all_df["Commodity"].map(
        normalize_text
    )

    exact_mask = commodity_norm.eq(
        normalize_text(CANONICAL_COMMODITY)
    )

    onion_df = all_df.loc[exact_mask].copy()

    unexpected_df = all_df.loc[~exact_mask].copy()

    if onion_df.empty:

        raise RuntimeError(
            "No exact Onion records found. "
            "Inspect the raw pages before proceeding."
        )

    onion_df["Source_Resource_ID"] = RESOURCE_ID

    onion_df["Requested_API_Commodity"] = API_COMMODITY

    onion_df["Backfill_Run_ID"] = RUN_ID

    # Output paths.

    output_parquet = (
        STAGING_DIR
        / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
    )

    unexpected_parquet = (
        REPORT_DIR
        / "unexpected_commodity_rows.parquet"
    )

    daily_counts_path = (
        REPORT_DIR
        / "onion_daily_record_counts.csv"
    )

    no_record_dates_path = (
        REPORT_DIR
        / "onion_dates_without_records.csv"
    )

    summary_path = (
        REPORT_DIR
        / "pilot_summary.txt"
    )

    # Save Onion Parquet.

    onion_df.to_parquet(
        output_parquet,
        index=False,
        compression="zstd",
        engine="pyarrow"
    )

    # Save unexpected names separately.

    if not unexpected_df.empty:

        unexpected_df.to_parquet(
            unexpected_parquet,
            index=False,
            compression="zstd",
            engine="pyarrow"
        )

    elif unexpected_parquet.exists():

        unexpected_parquet.unlink()

    # Build daily record counts, including dates with zero records.

    daily_rows = []

    for date_text in sorted(
        checkpoint["completed_dates"]
    ):

        metadata = (
            checkpoint["completed_dates"][date_text]
        )

        daily_rows.append({
            "Arrival_Date": date_text,
            "API_Total": int(metadata["api_total"]),
            "Downloaded_Rows": int(metadata["downloaded_rows"]),
            "Exact_Onion_Rows": int(metadata["exact_onion_rows"]),
            "Unexpected_Commodity_Rows": int(
                metadata["unexpected_commodity_rows"]
            ),
            "Pages": int(metadata["pages"]),
            "Status": metadata["status"],
            "Completed_At_UTC": metadata["completed_at_utc"]
        })

    daily_counts = pd.DataFrame(
        daily_rows
    )

    daily_counts.to_csv(
        daily_counts_path,
        index=False
    )

    # Dates with zero exact Onion records.

    no_record_dates = daily_counts.loc[
        daily_counts["Exact_Onion_Rows"].eq(0),
        [
            "Arrival_Date",
            "API_Total",
            "Downloaded_Rows",
            "Unexpected_Commodity_Rows"
        ]
    ].copy()

    no_record_dates.to_csv(
        no_record_dates_path,
        index=False
    )

    # Duplicate investigation.
    # Nothing is automatically removed.

    identity_columns = [
        "State",
        "District",
        "Market",
        "Commodity",
        "Variety",
        "Grade",
        "Arrival_Date"
    ]

    exact_duplicates = int(
        onion_df.duplicated().sum()
    )

    repeated_mask = onion_df.duplicated(
        subset=identity_columns,
        keep=False
    )

    repeated_identity_rows = int(
        repeated_mask.sum()
    )

    repeated_identity_groups = int(
        onion_df.loc[
            repeated_mask,
            identity_columns
        ].drop_duplicates().shape[0]
    )

    unique_identities = int(
        onion_df[identity_columns]
        .drop_duplicates()
        .shape[0]
    )

    returned_commodities = sorted(
        value
        for value in all_df["Commodity"]
        .dropna()
        .astype(str)
        .unique()
    )

    zero_record_dates = int(
        daily_counts["Exact_Onion_Rows"].eq(0).sum()
    )

    dates_with_onion = int(
        daily_counts["Exact_Onion_Rows"].gt(0).sum()
    )

    # Summary report.

    summary_lines = [
        "MANDIMITRA 2.0 - ONION HISTORICAL BACKFILL PILOT",
        "=" * 62,

        f"Generated at UTC: {utc_now()}",
        f"Resource ID: {RESOURCE_ID}",
        f"Requested commodity: {API_COMMODITY}",
        f"Canonical commodity retained: {CANONICAL_COMMODITY}",

        f"Backfill window: {START_DATE.date()} to {END_DATE.date()}",
        f"Overlap date excluded: {OVERLAP_DATE.date()}",

        "Extraction strategy: exact Arrival_Date query per day",
        f"Requested page size: {PAGE_SIZE}",

        "",
        "DOWNLOAD COMPLETENESS",

        f"Calendar dates requested: {len(daily_counts):,}",
        f"Calendar dates completed: {len(checkpoint['completed_dates']):,}",

        f"Total API rows downloaded: {len(all_df):,}",
        f"Exact Onion rows retained: {len(onion_df):,}",
        f"Unexpected commodity rows: {len(unexpected_df):,}",

        f"Dates with Onion records: {dates_with_onion:,}",
        f"Dates with zero Onion records: {zero_record_dates:,}",

        f"Earliest Onion date: {onion_df['Arrival_Date_Parsed'].min().date()}",
        f"Latest Onion date: {onion_df['Arrival_Date_Parsed'].max().date()}",

        "",
        "DUPLICATE INVESTIGATION",

        f"Exact duplicate rows beyond first: {exact_duplicates:,}",
        f"Unique market-day identities: {unique_identities:,}",
        f"Repeated identity groups: {repeated_identity_groups:,}",
        f"Rows in repeated identity groups: {repeated_identity_rows:,}",

        "Repeated identities are reported, not automatically deleted.",

        "",
        "COMMODITY FILTER AUDIT",

        "Returned commodity names: "
        + ", ".join(returned_commodities),

        "Unexpected commodity names are saved separately.",

        "",
        "INTERPRETATION",

        "A date with zero Onion rows does not automatically indicate API failure.",
        "It means no exact Onion records were returned for that date.",
        "The 31 October 2025 overlap date is excluded.",
        "No records were merged into the existing v1 dataset.",

        "",
        "OUTPUTS",

        str(output_parquet),
        str(daily_counts_path),
        str(no_record_dates_path),

        (
            str(unexpected_parquet)
            if not unexpected_df.empty
            else "No unexpected commodity records."
        ),

        str(summary_path),
        str(CHECKPOINT_PATH),

        "",
        "No original source dataset was modified."
    ]

    summary_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    # Console summary.

    print("\n" + "=" * 72)
    print("ONION BACKFILL PILOT SUMMARY")
    print("=" * 72)

    print(
        f"Dates completed: {len(daily_counts):,}"
    )

    print(
        f"API rows downloaded: {len(all_df):,}"
    )

    print(
        f"Exact Onion rows retained: {len(onion_df):,}"
    )

    print(
        f"Unexpected commodity rows: {len(unexpected_df):,}"
    )

    print(
        f"Dates with Onion records: {dates_with_onion:,}"
    )

    print(
        f"Dates with zero Onion records: {zero_record_dates:,}"
    )

    print(
        f"Exact duplicate rows: {exact_duplicates:,}"
    )

    print(
        f"Repeated identity groups: {repeated_identity_groups:,}"
    )

    print("\nParquet:", output_parquet)

    print("Daily counts:", daily_counts_path)

    print("No-record dates:", no_record_dates_path)

    print("Summary:", summary_path)


# =============================================================================
# 16. MAIN
# =============================================================================

def main() -> None:

    if START_DATE > END_DATE:

        raise RuntimeError(
            "START_DATE must be on or before END_DATE."
        )

    if OVERLAP_DATE >= START_DATE:

        raise RuntimeError(
            "OVERLAP_DATE must be earlier than START_DATE."
        )

    expected_days = len(
        pd.date_range(
            START_DATE,
            END_DATE,
            freq="D"
        )
    )

    print("=" * 72)
    print("MANDIMITRA 2.0 - ONION HISTORICAL BACKFILL PILOT")
    print("=" * 72)

    print("Commodity:", API_COMMODITY)

    print(
        "Backfill window:",
        START_DATE.date(),
        "to",
        END_DATE.date()
    )

    print(
        "Overlap date excluded:",
        OVERLAP_DATE.date()
    )

    print(
        "Calendar dates to query:",
        expected_days
    )

    print("Page size:", PAGE_SIZE)

    print("Date-specific queries: enabled")

    print("API key: loaded (not displayed)")

    print("Existing completed dates will be preserved.")

    print("No source data will be modified.")

    checkpoint = download_window()

    build_outputs(checkpoint)

    print("\nPilot completed successfully.")

    print("No records were merged into the main dataset.")


if __name__ == "__main__":
    main()