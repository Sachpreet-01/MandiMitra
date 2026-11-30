from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import pyarrow.parquet as pq
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# MandiMitra 2.0: Phase 1 commodity-name coverage audit
# - Reads the saved all-commodity historical API snapshot (31-Oct-2025).
# - Reads all pages currently exposed by the Current Daily Price API.
# - Matches names using case/whitespace/punctuation normalization ONLY.
# - Does not invent semantic aliases and does not modify source datasets.
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

HISTORICAL_SNAPSHOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "historical_api_tests"
    / "all_commodities_2025-10-31.parquet"
)

CURRENT_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
CURRENT_API_URL = f"https://api.data.gov.in/resource/{CURRENT_RESOURCE_ID}"

PAGE_SIZE = 1000
MAX_RETRIES = 4
REQUEST_TIMEOUT = (15, 60)

CANONICAL_COMMODITIES = [
    "Amaranthus",
    "Beans",
    "Beetroot",
    "Bhindi (Ladies Finger)",
    "Bitter gourd",
    "Bottle gourd",
    "Brinjal",
    "Bunch Beans",
    "Cabbage",
    "Capsicum",
    "Carrot",
    "Cauliflower",
    "Cluster beans",
    "Cowpea (Lobia/Karamani)",
    "Cowpea (Veg)",
    "Drumstick",
    "Duster Beans",
    "Elephant Yam (Suran)",
    "French Beans (Frasbean)",
    "Garlic",
    "Ginger (Green)",
    "Green Chilli",
    "Green Peas",
    "Indian Beans (Seam)",
    "Methi (Leaves)",
    "Mint (Pudina)",
    "Onion",
    "Onion Green",
    "Peas Wet",
    "Pointed gourd (Parval)",
    "Potato",
    "Pumpkin",
    "Rat Tail Radish (Mogari)",
    "Spinach",
    "Sponge gourd",
    "Surat Beans (Papadi)",
    "Sweet Potato",
    "Sweet Pumpkin",
    "Tapioca",
    "Tinda",
    "Tomato",
    "Turnip",
    "White Pumpkin",
    "Yam",
    "Yam (Ratalu)",
]


def normalize_name(value: Any) -> str:
    """Normalize only case, whitespace, and punctuation; do not infer aliases."""
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def find_column(columns: list[str], expected: str) -> str:
    lookup = {str(col).casefold(): str(col) for col in columns}
    found = lookup.get(expected.casefold())
    if not found:
        raise ValueError(
            f"Required column '{expected}' was not found. Available columns: {columns}"
        )
    return found


def read_historical_commodity_names(path: Path) -> tuple[list[str], int]:
    if not path.exists():
        raise FileNotFoundError(
            "The saved historical API snapshot was not found at:\n"
            f"{path}\n"
            "Do not download it again yet. Check that the existing snapshot is in this location."
        )

    parquet_file = pq.ParquetFile(path)
    commodity_column = find_column(parquet_file.schema.names, "Commodity")
    frame = pd.read_parquet(path, columns=[commodity_column])
    names = sorted(
        {
            str(value).strip()
            for value in frame[commodity_column].dropna().tolist()
            if str(value).strip()
        },
        key=str.casefold,
    )
    return names, len(frame)


def request_json(session: requests.Session, params: dict[str, Any]) -> dict[str, Any]:
    last_status: int | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(
                CURRENT_API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            last_status = response.status_code
            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt < MAX_RETRIES:
                    time.sleep(min(2 ** (attempt - 1), 8))
                    continue
                raise RuntimeError(
                    f"Current API returned HTTP {response.status_code} after {MAX_RETRIES} attempts."
                )
            if not response.ok:
                raise RuntimeError(
                    f"Current API returned HTTP {response.status_code}. Check the API key and resource."
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError("Current API returned a response that was not valid JSON.") from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Current API returned an unexpected JSON structure.")
            return payload
        except requests.RequestException:
            if attempt < MAX_RETRIES:
                time.sleep(min(2 ** (attempt - 1), 8))
                continue
            status_note = f" Last HTTP status: {last_status}." if last_status else ""
            raise RuntimeError(
                f"Could not connect to the Current Daily Price API after {MAX_RETRIES} attempts.{status_note}"
            ) from None
    raise RuntimeError("Current API request failed unexpectedly.")


def fetch_current_commodity_names(api_key: str) -> tuple[list[str], int, int, list[str]]:
    session = requests.Session()
    session.headers.update({"User-Agent": "MandiMitra-2.0-coverage-audit/1.0"})

    all_names: set[str] = set()
    total_rows_seen = 0
    page_count = 0
    observed_dates: set[str] = set()
    offset = 0
    reported_total: int | None = None

    while True:
        params = {
            "api-key": api_key,
            "format": "json",
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        payload = request_json(session, params)
        records = payload.get("records")
        if records is None:
            records = payload.get("data")
        if not isinstance(records, list):
            raise RuntimeError(
                "The Current Daily Price API response did not contain a records/data list."
            )

        page_count += 1
        if reported_total is None:
            try:
                reported_total = int(payload.get("total", len(records)))
            except (TypeError, ValueError):
                reported_total = None

        for record in records:
            if not isinstance(record, dict):
                continue
            lowered = {str(key).casefold(): value for key, value in record.items()}
            commodity = lowered.get("commodity")
            if commodity is not None and str(commodity).strip():
                all_names.add(str(commodity).strip())
            arrival_date = lowered.get("arrival_date")
            if arrival_date is not None and str(arrival_date).strip():
                observed_dates.add(str(arrival_date).strip())

        total_rows_seen += len(records)
        print(
            f"  Current API page {page_count}: {len(records):,} rows "
            f"(total retrieved: {total_rows_seen:,})"
        )

        if not records:
            break
        offset += len(records)
        if reported_total is not None and offset >= reported_total:
            break
        if len(records) < PAGE_SIZE:
            break
        if page_count >= 100:
            raise RuntimeError("Safety stop: more than 100 API pages would be required.")

    return sorted(all_names, key=str.casefold), total_rows_seen, page_count, sorted(observed_dates)


def names_for_canonical(canonical: str, source_names: list[str]) -> list[str]:
    target = normalize_name(canonical)
    return [name for name in source_names if normalize_name(name) == target]


def write_csv(rows: list[dict[str, Any]], path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    print("=" * 84)
    print("MANDIMITRA 2.0 - 45 COMMODITY API NAME / COVERAGE AUDIT")
    print("=" * 84)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Historical sample: {HISTORICAL_SNAPSHOT}")

    if len(CANONICAL_COMMODITIES) != 45:
        raise RuntimeError(
            f"Internal scope error: expected 45 canonical commodities, found {len(CANONICAL_COMMODITIES)}."
        )
    if len({normalize_name(x) for x in CANONICAL_COMMODITIES}) != 45:
        raise RuntimeError("Internal scope error: canonical commodity names are not unique after normalization.")

    load_dotenv(ENV_FILE, override=True)
    api_key = os.getenv("DATA_GOV_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"DATA_GOV_API_KEY was not found in {ENV_FILE}. Add it there; do not paste it into the script."
        )

    historical_names, historical_rows = read_historical_commodity_names(HISTORICAL_SNAPSHOT)
    print(f"\nHistorical snapshot rows: {historical_rows:,}")
    print(f"Distinct historical API commodity names: {len(historical_names):,}")

    print("\nReading the Current Daily Price API (all pages)...")
    current_names, current_rows, current_pages, current_dates = fetch_current_commodity_names(api_key)
    print(f"Current API rows retrieved: {current_rows:,}")
    print(f"Distinct current API commodity names: {len(current_names):,}")
    print(f"Current API pages retrieved: {current_pages}")
    if current_dates:
        print(f"Arrival dates present in current snapshot: {', '.join(current_dates[:8])}")
        if len(current_dates) > 8:
            print(f"  (plus {len(current_dates) - 8} additional distinct date values)")

    mapping_rows: list[dict[str, Any]] = []
    matched_historical_names: set[str] = set()
    matched_current_names: set[str] = set()

    for canonical in CANONICAL_COMMODITIES:
        historical_matches = names_for_canonical(canonical, historical_names)
        current_matches = names_for_canonical(canonical, current_names)
        matched_historical_names.update(historical_matches)
        matched_current_names.update(current_matches)

        if historical_matches and current_matches:
            overall_status = "NAME_MATCHED_IN_BOTH_SNAPSHOTS"
        elif historical_matches:
            overall_status = "NAME_MATCHED_HISTORICAL_SAMPLE_ONLY"
        elif current_matches:
            overall_status = "NAME_MATCHED_CURRENT_SNAPSHOT_ONLY"
        else:
            overall_status = "NOT_OBSERVED_IN_EITHER_SAMPLE_REVIEW_REQUIRED"

        mapping_rows.append(
            {
                "Canonical_Commodity": canonical,
                "Historical_API_Commodity_Names": " | ".join(historical_matches),
                "Current_API_Commodity_Names": " | ".join(current_matches),
                "Historical_Name_Status": (
                    "MATCHED_BY_CASE_SPACE_PUNCTUATION_NORMALIZATION"
                    if historical_matches
                    else "NOT_SEEN_IN_2025-10-31_SAMPLE"
                ),
                "Current_Name_Status": (
                    "MATCHED_BY_CASE_SPACE_PUNCTUATION_NORMALIZATION"
                    if current_matches
                    else "NOT_SEEN_IN_CURRENT_SNAPSHOT"
                ),
                "Overall_Status": overall_status,
                "Mapping_Rule": "Case/whitespace/punctuation normalization only; no semantic aliases inferred",
            }
        )

    report_dir = PROJECT_ROOT / "data" / "reports"
    reference_dir = PROJECT_ROOT / "data" / "reference"
    mapping_path = reference_dir / "commodity_mapping.csv"
    coverage_path = report_dir / "45_commodity_api_coverage.csv"
    historical_unmapped_path = report_dir / "historical_api_names_not_mapped.csv"
    current_unmapped_path = report_dir / "current_api_names_not_mapped.csv"
    summary_path = report_dir / "45_commodity_api_coverage_summary.txt"

    mapping_columns = [
        "Canonical_Commodity",
        "Historical_API_Commodity_Names",
        "Current_API_Commodity_Names",
        "Historical_Name_Status",
        "Current_Name_Status",
        "Overall_Status",
        "Mapping_Rule",
    ]
    write_csv(mapping_rows, mapping_path, mapping_columns)
    write_csv(mapping_rows, coverage_path, mapping_columns)

    historical_unmapped = [
        {"Historical_API_Commodity_Name": name}
        for name in historical_names
        if name not in matched_historical_names
    ]
    current_unmapped = [
        {"Current_API_Commodity_Name": name}
        for name in current_names
        if name not in matched_current_names
    ]
    write_csv(historical_unmapped, historical_unmapped_path, ["Historical_API_Commodity_Name"])
    write_csv(current_unmapped, current_unmapped_path, ["Current_API_Commodity_Name"])

    both = sum(row["Overall_Status"] == "NAME_MATCHED_IN_BOTH_SNAPSHOTS" for row in mapping_rows)
    historical_only = sum(
        row["Overall_Status"] == "NAME_MATCHED_HISTORICAL_SAMPLE_ONLY" for row in mapping_rows
    )
    current_only = sum(
        row["Overall_Status"] == "NAME_MATCHED_CURRENT_SNAPSHOT_ONLY" for row in mapping_rows
    )
    review = sum(
        row["Overall_Status"] == "NOT_OBSERVED_IN_EITHER_SAMPLE_REVIEW_REQUIRED" for row in mapping_rows
    )

    summary_lines = [
        "MANDIMITRA 2.0 - 45 COMMODITY API NAME / COVERAGE AUDIT",
        "=" * 68,
        f"Historical resource ID: 35985678-0d79-46b4-9ed6-6f13308a1d24 (saved 2025-10-31 all-commodity snapshot)",
        f"Current resource ID: {CURRENT_RESOURCE_ID}",
        f"Historical sample rows: {historical_rows:,}",
        f"Historical distinct commodity names: {len(historical_names):,}",
        f"Current rows retrieved: {current_rows:,}",
        f"Current distinct commodity names: {len(current_names):,}",
        f"Current API pages retrieved: {current_pages}",
        "",
        "CANONICAL 45-COMMODITY NAME MATCH SUMMARY",
        f"Matched by conservative normalization in both samples: {both}",
        f"Matched in historical sample only: {historical_only}",
        f"Matched in current snapshot only: {current_only}",
        f"Not observed in either sample; review required: {review}",
        "",
        "IMPORTANT LIMITATION",
        "This is a commodity-name discovery audit, not proof of full date-range coverage.",
        "A commodity absent from the current daily snapshot may simply have no record in that snapshot.",
        "The historical sample is the saved all-commodity snapshot for 2025-10-31.",
        "Names are matched by case, whitespace, and punctuation normalization only.",
        "No semantic aliases (for example, treating Yam and Yam (Ratalu) as equivalent) are inferred.",
        "No historical bulk download or source-data modification is performed.",
        "",
        "OUTPUTS",
        str(mapping_path),
        str(coverage_path),
        str(historical_unmapped_path),
        str(current_unmapped_path),
        str(summary_path),
    ]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 84)
    print("MAPPING SUMMARY")
    print("=" * 84)
    print(f"Matched in both samples: {both}/45")
    print(f"Historical sample only: {historical_only}/45")
    print(f"Current snapshot only: {current_only}/45")
    print(f"Not observed in either sample; review required: {review}/45")
    print("\nOutputs saved:")
    for path in [mapping_path, coverage_path, historical_unmapped_path, current_unmapped_path, summary_path]:
        print(f"  {path}")
    print("\nNo source datasets were modified. No historical backfill was downloaded.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Do not print request URLs or exception objects that could expose the API key.
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
