"""Audit per-commodity date coverage in MandiMitra v1 and the historical API.

Run from the MandiMitra_v2 project root:
    python src/analysis/audit_commodity_date_coverage.py

This script is read-only with respect to both datasets. It scans only two columns
from the v1 cleaned Parquet in batches and makes small, sorted API requests for
commodity names observed in the successful 31-Oct-2025 overlap snapshot.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)
API_KEY = os.getenv("DATA_GOV_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "DATA_GOV_API_KEY was not loaded. Check the .env file in the v2 project root."
    )

HISTORICAL_RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"
HISTORICAL_API_URL = (
    f"https://api.data.gov.in/resource/{HISTORICAL_RESOURCE_ID}"
)

V1_CLEANED_PATH = (
    PROJECT_ROOT.parent
    / "MandiMitra"
    / "data"
    / "processed"
    / "vegetable_prices_cleaned.parquet"
)

MAPPING_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "source_overlap_2025-10-31"
    / "api_commodity_mapping.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "reports" / "commodity_date_coverage"

CANONICAL_COMMODITIES = [
    "Amaranthus", "Beans", "Beetroot", "Bhindi (Ladies Finger)",
    "Bitter gourd", "Bottle gourd", "Brinjal", "Bunch Beans", "Cabbage",
    "Capsicum", "Carrot", "Cauliflower", "Cluster beans",
    "Cowpea (Lobia/Karamani)", "Cowpea (Veg)", "Drumstick", "Duster Beans",
    "Elephant Yam (Suran)", "French Beans (Frasbean)", "Garlic",
    "Ginger (Green)", "Green Chilli", "Green Peas", "Indian Beans (Seam)",
    "Methi (Leaves)", "Mint (Pudina)", "Onion", "Onion Green", "Peas Wet",
    "Pointed gourd (Parval)", "Potato", "Pumpkin", "Rat Tail Radish (Mogari)",
    "Spinach", "Sponge gourd", "Surat Beans (Papadi)", "Sweet Potato",
    "Sweet Pumpkin", "Tapioca", "Tinda", "Tomato", "Turnip", "White Pumpkin",
    "Yam", "Yam (Ratalu)",
]

API_SAMPLE_LIMIT = 50
REQUEST_DELAY_SECONDS = 0.25
BATCH_SIZE = 500_000


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def commodity_key(value: object) -> str:
    if pd.isna(value):
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[^a-z0-9]+", "", normalized)


def parse_api_date(value: object) -> pd.Timestamp:
    return pd.to_datetime(value, dayfirst=True, errors="coerce")


def create_session() -> requests.Session:
    retry_policy = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_policy)
    session = requests.Session()
    session.headers.update({
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (compatible; MandiMitra/2.0)",
    })
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def scan_v1_latest_dates() -> pd.DataFrame:
    """Find latest observed Parsed_Date by Project_Commodity in bounded batches."""
    if not V1_CLEANED_PATH.exists():
        raise FileNotFoundError(f"v1 cleaned dataset not found: {V1_CLEANED_PATH}")

    dataset = ds.dataset(str(V1_CLEANED_PATH), format="parquet")
    required = {"Project_Commodity", "Parsed_Date"}
    missing = sorted(required - set(dataset.schema.names))
    if missing:
        raise RuntimeError(f"v1 cleaned dataset is missing columns: {missing}")

    canonical_lookup = {
        commodity_key(name): name for name in CANONICAL_COMMODITIES
    }
    latest: dict[str, pd.Timestamp] = {}
    counts: defaultdict[str, int] = defaultdict(int)
    invalid_dates = 0
    total_scanned = 0

    scanner = dataset.scanner(
        columns=["Project_Commodity", "Parsed_Date"],
        batch_size=BATCH_SIZE,
        use_threads=True,
    )

    print("\nScanning v1 cleaned source in batches (2 columns only)...")
    for batch_number, batch in enumerate(scanner.to_batches(), start=1):
        chunk = batch.to_pandas()
        total_scanned += len(chunk)

        chunk["Commodity_Canonical"] = chunk["Project_Commodity"].map(
            lambda value: canonical_lookup.get(commodity_key(value))
        )
        chunk = chunk[chunk["Commodity_Canonical"].notna()].copy()
        if chunk.empty:
            continue

        parsed = pd.to_datetime(chunk["Parsed_Date"], errors="coerce")
        invalid_dates += int(parsed.isna().sum())
        chunk["Parsed_Date_Parsed"] = parsed
        chunk = chunk[chunk["Parsed_Date_Parsed"].notna()]
        if chunk.empty:
            continue

        grouped = chunk.groupby("Commodity_Canonical").agg(
            Latest_Date=("Parsed_Date_Parsed", "max"),
            Row_Count=("Parsed_Date_Parsed", "size"),
        )
        for commodity, row in grouped.iterrows():
            counts[commodity] += int(row["Row_Count"])
            candidate = pd.Timestamp(row["Latest_Date"])
            if commodity not in latest or candidate > latest[commodity]:
                latest[commodity] = candidate

        if batch_number % 10 == 0:
            print(f"  Scanned {total_scanned:,} rows...")

    rows = []
    for commodity in CANONICAL_COMMODITIES:
        rows.append({
            "Commodity": commodity,
            "V1_Row_Count": counts.get(commodity, 0),
            "V1_Latest_Date": (
                latest[commodity].date().isoformat()
                if commodity in latest else ""
            ),
        })

    print(f"v1 rows scanned: {total_scanned:,}")
    if invalid_dates:
        print(f"WARNING: {invalid_dates:,} invalid Parsed_Date values encountered.")
    return pd.DataFrame(rows)


def load_api_commodity_names() -> pd.DataFrame:
    if not MAPPING_PATH.exists():
        raise FileNotFoundError(
            "The previous overlap report is missing its API commodity mapping: "
            f"{MAPPING_PATH}"
        )

    mapping = pd.read_csv(MAPPING_PATH)
    required = {"API_Commodity", "Canonical_Commodity", "In_45_Commodity_Scope"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise RuntimeError(f"API commodity mapping is missing columns: {missing}")

    in_scope = mapping["In_45_Commodity_Scope"].astype(str).str.strip().str.casefold().isin(
        ["true", "1", "yes"]
    )
    mapping = mapping[in_scope].copy()
    mapping = mapping.dropna(subset=["API_Commodity", "Canonical_Commodity"])
    mapping["API_Commodity"] = mapping["API_Commodity"].astype(str).str.strip()
    mapping["Canonical_Commodity"] = mapping["Canonical_Commodity"].astype(str).str.strip()
    mapping = mapping[mapping["API_Commodity"] != ""]
    return mapping.drop_duplicates(["API_Commodity", "Canonical_Commodity"])


def query_api_commodity_latest(
    session: requests.Session,
    api_commodity: str,
    canonical_commodity: str,
) -> dict[str, object]:
    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": API_SAMPLE_LIMIT,
        "offset": 0,
        "filters[Commodity]": api_commodity,
        "sort[Arrival_Date]": "desc",
    }

    try:
        response = session.get(
            HISTORICAL_API_URL,
            params=params,
            timeout=(15, 120),
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # preserve per-commodity result and continue
        return {
            "Canonical_Commodity": canonical_commodity,
            "API_Commodity": api_commodity,
            "API_Total_Records": None,
            "API_Sample_Rows": 0,
            "API_Sample_Date_Count": 0,
            "API_Sample_Latest_Date": "",
            "API_Sort_Check": "REQUEST_FAILED",
            "API_Error": f"{type(exc).__name__}: {exc}",
        }

    records = payload.get("records", []) or []
    total = int(payload.get("total", 0) or 0)
    parsed_dates = [parse_api_date(row.get("Arrival_Date")) for row in records]
    parsed_dates = [date for date in parsed_dates if not pd.isna(date)]

    if not parsed_dates:
        sort_check = "NO_DATE_ROWS"
        sample_latest = ""
        date_count = 0
    else:
        date_count = len(set(parsed_dates))
        sample_latest = max(parsed_dates).date().isoformat()
        is_descending = all(
            parsed_dates[index] >= parsed_dates[index + 1]
            for index in range(len(parsed_dates) - 1)
        )
        is_ascending = all(
            parsed_dates[index] <= parsed_dates[index + 1]
            for index in range(len(parsed_dates) - 1)
        )
        if date_count == 1:
            sort_check = "ONE_DATE_IN_SAMPLE_UNVERIFIED"
        elif is_descending:
            sort_check = "DESCENDING_ORDER_CONFIRMED_IN_SAMPLE"
            sample_latest = parsed_dates[0].date().isoformat()
        elif is_ascending:
            sort_check = "ASCENDING_ORDER_RETURNED"
            sample_latest = parsed_dates[-1].date().isoformat()
        else:
            sort_check = "SORT_NOT_DESCENDING"

    return {
        "Canonical_Commodity": canonical_commodity,
        "API_Commodity": api_commodity,
        "API_Total_Records": total,
        "API_Sample_Rows": len(records),
        "API_Sample_Date_Count": date_count,
        "API_Sample_Latest_Date": sample_latest,
        "API_Sort_Check": sort_check,
        "API_Error": "",
    }


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main() -> None:
    if len(CANONICAL_COMMODITIES) != 45:
        raise RuntimeError(f"Expected 45 commodities, got {len(CANONICAL_COMMODITIES)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("MANDIMITRA 2.0 - PER-COMMODITY DATE COVERAGE AUDIT")
    print("=" * 76)
    print("Scope: 45 v1 application commodities")
    print("Historical resource:", HISTORICAL_RESOURCE_ID)
    print("v1 cleaned source:", V1_CLEANED_PATH)

    v1_coverage = scan_v1_latest_dates()
    api_mapping = load_api_commodity_names()

    print("\nAPI commodity names to check:", len(api_mapping))
    session = create_session()
    api_results: list[dict[str, object]] = []

    try:
        for index, row in enumerate(api_mapping.itertuples(index=False), start=1):
            result = query_api_commodity_latest(
                session,
                str(row.API_Commodity),
                str(row.Canonical_Commodity),
            )
            api_results.append(result)
            print(
                f"[{index:02d}/{len(api_mapping):02d}] "
                f"{row.Canonical_Commodity} ({row.API_Commodity}): "
                f"total={result['API_Total_Records']} | "
                f"sample_latest={result['API_Sample_Latest_Date'] or 'N/A'} | "
                f"sort={result['API_Sort_Check']}"
            )
            time.sleep(REQUEST_DELAY_SECONDS)
    finally:
        session.close()

    api_detail = pd.DataFrame(api_results)
    api_detail.to_csv(OUTPUT_DIR / "historical_api_recency_by_name.csv", index=False)

    # Only trust API dates where the returned page demonstrates descending order.
    verified_statuses = {"DESCENDING_ORDER_CONFIRMED_IN_SAMPLE"}
    verified = api_detail[
        api_detail["API_Sort_Check"].isin(verified_statuses)
        & api_detail["API_Sample_Latest_Date"].astype(str).ne("")
    ].copy()

    api_by_canonical = {}
    for commodity, group in verified.groupby("Canonical_Commodity"):
        latest_date = max(group["API_Sample_Latest_Date"].astype(str))
        api_by_canonical[commodity] = latest_date

    # Also record sample dates that are not sufficiently verified, rather than
    # silently treating them as the true latest dates.
    result_rows = []
    for row in v1_coverage.itertuples(index=False):
        commodity = row.Commodity
        names = api_detail[api_detail["Canonical_Commodity"] == commodity]
        verified_date = api_by_canonical.get(commodity, "")
        sample_dates = [
            value for value in names["API_Sample_Latest_Date"].astype(str).tolist()
            if value and value.lower() != "nan"
        ]
        sort_states = sorted(set(names["API_Sort_Check"].astype(str)))
        result_rows.append({
            "Commodity": commodity,
            "V1_Row_Count": row.V1_Row_Count,
            "V1_Latest_Date": row.V1_Latest_Date,
            "Historical_API_Name_Count": len(names),
            "Historical_API_Names": " | ".join(names["API_Commodity"].astype(str).tolist()),
            "Historical_API_Total_Records_Sum": pd.to_numeric(
                names["API_Total_Records"], errors="coerce"
            ).sum(min_count=1),
            "Historical_API_Latest_Date_Verified": verified_date,
            "Historical_API_Latest_Date_In_Sample": (
                max(sample_dates) if sample_dates else ""
            ),
            "Historical_API_Sort_Checks": " | ".join(sort_states),
            "Backfill_Can_Be_Planned": bool(verified_date and row.V1_Latest_Date),
        })

    coverage = pd.DataFrame(result_rows)
    coverage.to_csv(OUTPUT_DIR / "commodity_date_coverage.csv", index=False)

    verified_count = int(coverage["Historical_API_Latest_Date_Verified"].astype(str).ne("").sum())
    v1_count = int(coverage["V1_Latest_Date"].astype(str).ne("").sum())
    total_api_records = pd.to_numeric(
        api_detail["API_Total_Records"], errors="coerce"
    ).sum(min_count=1)
    failed = int((api_detail["API_Sort_Check"] == "REQUEST_FAILED").sum())

    summary_lines = [
        "MANDIMITRA 2.0 - PER-COMMODITY DATE COVERAGE AUDIT",
        "=" * 62,
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "Scope: 45 canonical vegetables",
        "",
        "V1 CLEANED SOURCE",
        f"Commodities with at least one row: {v1_count}/45",
        "Latest dates calculated by scanning only Project_Commodity and Parsed_Date in batches.",
        "",
        "HISTORICAL API",
        f"Distinct API commodity names queried: {len(api_mapping)}",
        f"Requests that failed: {failed}",
        f"Commodity names with descending sort demonstrated in multi-date sample: {verified_count}",
        f"Sum of API totals across queried names (may include alias overlap): {total_api_records}",
        "",
        "IMPORTANT INTERPRETATION",
        "- API latest dates are marked verified only when the returned sample contains multiple dates in descending order.",
        "- A single-date sample is not proof that the API sort parameter worked.",
        "- This is a recency/coverage audit, not a download or merge.",
        "- Neither source dataset is modified.",
        "",
        "OUTPUT FILES",
        "commodity_date_coverage.csv",
        "historical_api_recency_by_name.csv",
    ]
    (OUTPUT_DIR / "audit_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("DATE COVERAGE AUDIT SUMMARY")
    print("=" * 76)
    print(f"v1 commodities with records: {v1_count}/45")
    print(f"API commodity names queried: {len(api_mapping)}")
    print(f"API sort verified for commodities: {verified_count}/45")
    print(f"API requests failed: {failed}")
    print("\nPer-commodity coverage:")
    display_columns = [
        "Commodity", "V1_Latest_Date", "Historical_API_Latest_Date_Verified",
        "Historical_API_Latest_Date_In_Sample", "Historical_API_Sort_Checks",
    ]
    print(coverage[display_columns].to_string(index=False))
    print("\nReports saved to:", OUTPUT_DIR)
    print("Audit completed. No source data was modified.")


if __name__ == "__main__":
    main()
