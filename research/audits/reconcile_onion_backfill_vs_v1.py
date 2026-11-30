"""MandiMitra 2.0: read-only Onion backfill vs v1 source reconciliation audit.

Run from the Mandimitra_v2 project root:
    python src/analysis/reconcile_onion_backfill_vs_v1.py

Compares the API backfill with v1's cleaned source only over their shared
coverage window (2025-11-01 through 2026-04-20). Also reports the API-only
extension after 2026-04-20 through 2026-11-15.

No input data is modified, merged, or deduplicated.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import re

import pandas as pd
import pyarrow.parquet as pq


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_ROOT = PROJECT_ROOT.parent / "MandiMitra"

API_FILE = (
    PROJECT_ROOT / "data" / "staging" / "historical_backfill_pilot"
    / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
)
V1_FILE = V1_ROOT / "data" / "processed" / "vegetable_prices_cleaned.parquet"

START_DATE = pd.Timestamp("2025-11-01")
V1_END_DATE = pd.Timestamp("2026-04-20")
API_END_DATE = pd.Timestamp("2026-11-15")
BATCH_SIZE = 500_000
PRICE_COLUMNS = ["Min_Price", "Max_Price", "Modal_Price"]
IDENTITY_FIELDS = ["State", "District", "Market", "Commodity", "Variety", "Grade", "Arrival_Date"]

OUTPUT_DIR = PROJECT_ROOT / "data" / "reports" / "onion_source_reconciliation_2025-11-01_to_2026-11-15"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# NORMALIZATION
# -----------------------------------------------------------------------------
def text_norm(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    # Intentionally normalize case and repeated whitespace only.
    # Punctuation and market-name wording are preserved.
    return " ".join(str(value).strip().casefold().split())


def price_norm(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if not s or s.casefold() in {"nan", "none", "null", "<na>"}:
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return f"NON_NUMERIC:{s}"
    if not d.is_finite():
        return None
    # Avoid binary float representation differences while retaining precision.
    d = d.normalize()
    return format(d, "f")


def to_date(value: Any) -> pd.Timestamp | pd.NaT:
    if value is None or pd.isna(value):
        return pd.NaT
    return pd.to_datetime(value, errors="coerce", dayfirst=True).normalize()


def make_identity(row: pd.Series, source: str) -> tuple[str, ...]:
    commodity_field = "Commodity" if source == "API" else "Project_Commodity"
    date_field = "Arrival_Date_Parsed" if source == "API" else "Parsed_Date"
    values = [
        row.get("State"), row.get("District"), row.get("Market"),
        row.get(commodity_field), row.get("Variety"), row.get("Grade"),
        row.get(date_field),
    ]
    normalized = [text_norm(v) for v in values[:6]]
    date_value = pd.to_datetime(values[6], errors="coerce")
    date_text = "" if pd.isna(date_value) else date_value.strftime("%Y-%m-%d")
    return tuple(normalized + [date_text])


def price_signature(row: pd.Series) -> tuple[str | None, str | None, str | None]:
    return tuple(price_norm(row.get(c)) for c in PRICE_COLUMNS)  # type: ignore[return-value]


# -----------------------------------------------------------------------------
# LOAD API BACKFILL
# -----------------------------------------------------------------------------
def load_api() -> pd.DataFrame:
    if not API_FILE.is_file():
        raise FileNotFoundError(f"API backfill Parquet not found: {API_FILE}")

    df = pd.read_parquet(API_FILE)
    required = set(IDENTITY_FIELDS + PRICE_COLUMNS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"API backfill is missing required columns: {missing}")

    if "Arrival_Date_Parsed" in df.columns:
        df["Arrival_Date_Parsed"] = pd.to_datetime(
            df["Arrival_Date_Parsed"], errors="coerce"
        ).dt.normalize()
    else:
        df["Arrival_Date_Parsed"] = pd.to_datetime(
            df["Arrival_Date"], dayfirst=True, errors="coerce"
        ).dt.normalize()

    bad_dates = int(df["Arrival_Date_Parsed"].isna().sum())
    if bad_dates:
        raise RuntimeError(f"API backfill contains {bad_dates:,} invalid arrival dates.")

    outside = ~df["Arrival_Date_Parsed"].between(START_DATE, API_END_DATE, inclusive="both")
    if outside.any():
        raise RuntimeError(f"API backfill contains {int(outside.sum()):,} rows outside the configured period.")

    wrong_commodity = df["Commodity"].map(text_norm).ne("onion")
    if wrong_commodity.any():
        names = sorted(df.loc[wrong_commodity, "Commodity"].dropna().astype(str).unique().tolist())
        raise RuntimeError(f"Expected exact Onion backfill, found other commodity names: {names[:20]}")

    return df


# -----------------------------------------------------------------------------
# LOAD ONLY V1 ONION ROWS IN THE SHARED WINDOW
# -----------------------------------------------------------------------------
def load_v1_overlap() -> pd.DataFrame:
    if not V1_FILE.is_file():
        raise FileNotFoundError(f"v1 cleaned Parquet not found: {V1_FILE}")

    parquet = pq.ParquetFile(V1_FILE)
    available = set(parquet.schema.names)
    needed = [
        "State", "District", "Market", "Source_Commodity", "Project_Commodity",
        "Variety", "Grade", "Parsed_Date", "Min_Price", "Max_Price",
        "Modal_Price", "Commodity_Code",
    ]
    missing = [c for c in needed if c not in available]
    if missing:
        raise RuntimeError(f"v1 cleaned source is missing required columns: {missing}")

    kept: list[pd.DataFrame] = []
    scanned = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=needed):
        chunk = batch.to_pandas()
        scanned += len(chunk)
        dates = pd.to_datetime(chunk["Parsed_Date"], errors="coerce").dt.normalize()
        mask = (
            chunk["Project_Commodity"].map(text_norm).eq("onion")
            & dates.between(START_DATE, V1_END_DATE, inclusive="both")
        )
        if mask.any():
            selected = chunk.loc[mask].copy()
            selected["Parsed_Date"] = dates.loc[mask]
            kept.append(selected)
        if scanned % (BATCH_SIZE * 2) == 0:
            print(f"  Scanned {scanned:,} v1 rows...")

    print(f"  Total v1 rows scanned: {scanned:,}")
    if not kept:
        return pd.DataFrame(columns=needed)
    return pd.concat(kept, ignore_index=True)


# -----------------------------------------------------------------------------
# IDENTITY / PRICE GROUPING
# -----------------------------------------------------------------------------
def build_groups(df: pd.DataFrame, source: str) -> dict[tuple[str, ...], dict[str, Any]]:
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    for _, row in df.iterrows():
        key = make_identity(row, source)
        item = groups.setdefault(key, {"rows": 0, "price_sets": set(), "raw_market_names": set(), "raw_varieties": set(), "raw_grades": set()})
        item["rows"] += 1
        item["price_sets"].add(price_signature(row))
        if pd.notna(row.get("Market")):
            item["raw_market_names"].add(str(row.get("Market")))
        if pd.notna(row.get("Variety")):
            item["raw_varieties"].add(str(row.get("Variety")))
        if pd.notna(row.get("Grade")):
            item["raw_grades"].add(str(row.get("Grade")))
    return groups


def format_key(key: tuple[str, ...]) -> dict[str, str]:
    return dict(zip(IDENTITY_FIELDS, key))


def format_price_sets(values: set[tuple[Any, ...]]) -> str:
    return " || ".join(
        "(" + ", ".join("NULL" if x is None else str(x) for x in combo) + ")"
        for combo in sorted(values, key=lambda x: tuple("" if y is None else str(y) for y in x))
    )


def group_report_rows(groups: dict[tuple[str, ...], dict[str, Any]], source: str) -> list[dict[str, Any]]:
    rows = []
    for key, info in groups.items():
        if info["rows"] > 1:
            row = format_key(key)
            row.update({
                "Source": source,
                "Row_Count": info["rows"],
                "Extra_Rows_Beyond_First": info["rows"] - 1,
                "Distinct_Price_Combinations": len(info["price_sets"]),
                "Price_Combinations": format_price_sets(info["price_sets"]),
                "Raw_Market_Names": " | ".join(sorted(info["raw_market_names"])),
                "Raw_Varieties": " | ".join(sorted(info["raw_varieties"])),
                "Raw_Grades": " | ".join(sorted(info["raw_grades"])),
            })
            rows.append(row)
    return rows


# -----------------------------------------------------------------------------
# MAIN AUDIT
# -----------------------------------------------------------------------------
def main() -> None:
    print("=" * 76)
    print("MANDIMITRA 2.0 - ONION BACKFILL / V1 SOURCE RECONCILIATION")
    print("=" * 76)
    print(f"API backfill: {API_FILE}")
    print(f"v1 cleaned source: {V1_FILE}")
    print(f"Shared comparison window: {START_DATE.date()} to {V1_END_DATE.date()}")
    print(f"API extension after v1 endpoint: 2026-04-21 to {API_END_DATE.date()}")

    api_all = load_api()
    api_overlap = api_all.loc[
        api_all["Arrival_Date_Parsed"].between(START_DATE, V1_END_DATE, inclusive="both")
    ].copy()
    api_extension = api_all.loc[
        api_all["Arrival_Date_Parsed"].between(V1_END_DATE + pd.Timedelta(days=1), API_END_DATE, inclusive="both")
    ].copy()

    print(f"\nAPI rows in full backfill: {len(api_all):,}")
    print(f"API rows in shared comparison window: {len(api_overlap):,}")
    print(f"API rows after v1 endpoint (21-Apr to 15-Nov): {len(api_extension):,}")

    print("\nReading v1 cleaned source in batches...")
    v1_overlap = load_v1_overlap()
    print(f"v1 Onion rows in shared comparison window: {len(v1_overlap):,}")

    api_groups = build_groups(api_overlap, "API")
    v1_groups = build_groups(v1_overlap, "V1")

    api_keys = set(api_groups)
    v1_keys = set(v1_groups)
    matched_keys = api_keys & v1_keys
    api_only_keys = api_keys - v1_keys
    v1_only_keys = v1_keys - api_keys

    matched_rows = []
    for key in sorted(matched_keys):
        a = api_groups[key]
        v = v1_groups[key]
        a_prices = a["price_sets"]
        v_prices = v["price_sets"]
        intersection = a_prices & v_prices
        if not a_prices or not v_prices:
            status = "MISSING_PRICE_DATA"
        elif a_prices == v_prices:
            status = "EXACT_PRICE_SET_MATCH"
        elif intersection:
            status = "PARTIAL_PRICE_SET_OVERLAP"
        else:
            status = "DIFFERENT_PRICE_SETS"

        out = format_key(key)
        out.update({
            "API_Rows": a["rows"],
            "V1_Rows": v["rows"],
            "API_Distinct_Price_Combinations": len(a_prices),
            "V1_Distinct_Price_Combinations": len(v_prices),
            "Shared_Price_Combinations": len(intersection),
            "Price_Status": status,
            "API_Price_Combinations": format_price_sets(a_prices),
            "V1_Price_Combinations": format_price_sets(v_prices),
        })
        matched_rows.append(out)

    matched_df = pd.DataFrame(matched_rows)
    api_only_df = pd.DataFrame([
        {**format_key(k), "API_Rows": api_groups[k]["rows"],
         "API_Price_Combinations": format_price_sets(api_groups[k]["price_sets"])}
        for k in sorted(api_only_keys)
    ])
    v1_only_df = pd.DataFrame([
        {**format_key(k), "V1_Rows": v1_groups[k]["rows"],
         "V1_Price_Combinations": format_price_sets(v1_groups[k]["price_sets"])}
        for k in sorted(v1_only_keys)
    ])

    # Repeated identity details in API backfill's full 380-day window.
    api_full_groups = build_groups(api_all, "API")
    repeated_api_df = pd.DataFrame(group_report_rows(api_full_groups, "API"))
    repeated_v1_df = pd.DataFrame(group_report_rows(v1_groups, "V1 overlap"))

    # Full-row duplicate counts are reported separately and never removed.
    api_exact_duplicate_rows = int(api_all.duplicated().sum())
    api_identity_extra_rows = int(len(api_all) - len(api_full_groups))
    api_repeated_group_count = sum(1 for v in api_full_groups.values() if v["rows"] > 1)
    api_repeated_group_rows = sum(v["rows"] for v in api_full_groups.values() if v["rows"] > 1)
    api_nonexact_identity_extras = max(0, api_identity_extra_rows - api_exact_duplicate_rows)

    v1_exact_duplicate_rows = int(v1_overlap.duplicated().sum()) if not v1_overlap.empty else 0
    v1_identity_extra_rows = int(len(v1_overlap) - len(v1_groups))
    v1_repeated_group_count = sum(1 for v in v1_groups.values() if v["rows"] > 1)
    v1_repeated_group_rows = sum(v["rows"] for v in v1_groups.values() if v["rows"] > 1)

    # Monthly source coverage comparison over the shared period.
    api_month = api_overlap.assign(Month=api_overlap["Arrival_Date_Parsed"].dt.strftime("%Y-%m"))
    v1_month = v1_overlap.assign(Month=pd.to_datetime(v1_overlap["Parsed_Date"]).dt.strftime("%Y-%m")) if not v1_overlap.empty else v1_overlap.assign(Month=pd.Series(dtype=str))
    month_index = pd.period_range(START_DATE, V1_END_DATE, freq="M").astype(str)
    monthly_rows = []
    for month in month_index:
        a = api_month.loc[api_month["Month"].eq(month)]
        v = v1_month.loc[v1_month["Month"].eq(month)]
        monthly_rows.append({
            "Month": month,
            "API_Rows": len(a),
            "V1_Rows": len(v),
            "API_Reporting_Dates": a["Arrival_Date_Parsed"].nunique(),
            "V1_Reporting_Dates": pd.to_datetime(v["Parsed_Date"], errors="coerce").dt.normalize().nunique() if len(v) else 0,
            "API_Unique_Identities": len({k for k in api_keys if k[-1].startswith(month)}),
            "V1_Unique_Identities": len({k for k in v1_keys if k[-1].startswith(month)}),
        })
    monthly_df = pd.DataFrame(monthly_rows)

    # Save outputs.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matched_path = OUTPUT_DIR / "matched_identity_price_comparison.csv"
    api_only_path = OUTPUT_DIR / "api_only_identities.csv"
    v1_only_path = OUTPUT_DIR / "v1_only_identities.csv"
    repeated_api_path = OUTPUT_DIR / "api_repeated_identity_groups_full_period.csv"
    repeated_v1_path = OUTPUT_DIR / "v1_repeated_identity_groups_overlap.csv"
    monthly_path = OUTPUT_DIR / "monthly_source_comparison.csv"
    summary_path = OUTPUT_DIR / "reconciliation_summary.txt"

    matched_df.to_csv(matched_path, index=False)
    api_only_df.to_csv(api_only_path, index=False)
    v1_only_df.to_csv(v1_only_path, index=False)
    repeated_api_df.to_csv(repeated_api_path, index=False)
    repeated_v1_df.to_csv(repeated_v1_path, index=False)
    monthly_df.to_csv(monthly_path, index=False)

    if not matched_df.empty:
        price_status_counts = matched_df["Price_Status"].value_counts().to_dict()
    else:
        price_status_counts = {}

    summary_lines = [
        "MANDIMITRA 2.0 - ONION BACKFILL / V1 SOURCE RECONCILIATION",
        "=" * 70,
        f"Generated UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"API backfill file: {API_FILE}",
        f"v1 cleaned source: {V1_FILE}",
        f"Shared comparison window: {START_DATE.date()} to {V1_END_DATE.date()}",
        f"API-only extension window: {V1_END_DATE.date() + pd.Timedelta(days=1)} to {API_END_DATE.date()}",
        "",
        "ROW COUNTS",
        f"API rows in full 380-day backfill: {len(api_all):,}",
        f"API rows in shared comparison window: {len(api_overlap):,}",
        f"API rows after v1 latest date: {len(api_extension):,}",
        f"v1 cleaned Onion rows in shared comparison window: {len(v1_overlap):,}",
        "",
        "IDENTITY COMPARISON (normalized case/whitespace; punctuation preserved)",
        f"API unique identities in shared window: {len(api_keys):,}",
        f"v1 unique identities in shared window: {len(v1_keys):,}",
        f"Matched identities: {len(matched_keys):,}",
        f"API-only identities: {len(api_only_keys):,}",
        f"v1-only identities: {len(v1_only_keys):,}",
        "",
        "PRICE COMPARISON (sets of Min/Max/Modal price tuples per identity)",
        *[f"{k}: {v:,}" for k, v in sorted(price_status_counts.items())],
        "",
        "API DUPLICATE INVESTIGATION (full 380-day period; nothing removed)",
        f"API exact duplicate rows beyond first: {api_exact_duplicate_rows:,}",
        f"API unique identities: {len(api_full_groups):,}",
        f"API rows beyond one per identity: {api_identity_extra_rows:,}",
        f"API repeated identity groups: {api_repeated_group_count:,}",
        f"API rows belonging to repeated identity groups: {api_repeated_group_rows:,}",
        f"Approx. identity-extra rows not explained by exact whole-row duplicates: {api_nonexact_identity_extras:,}",
        "",
        "V1 DUPLICATE INVESTIGATION (shared comparison period; nothing removed)",
        f"v1 exact duplicate rows beyond first: {v1_exact_duplicate_rows:,}",
        f"v1 unique identities: {len(v1_groups):,}",
        f"v1 rows beyond one per identity: {v1_identity_extra_rows:,}",
        f"v1 repeated identity groups: {v1_repeated_group_count:,}",
        f"v1 rows belonging to repeated identity groups: {v1_repeated_group_rows:,}",
        "",
        "IMPORTANT INTERPRETATION",
        "An API-only identity is not automatically a valid new record; it may reflect source coverage or naming differences.",
        "A price-set overlap is not proof that the complete source records are equivalent.",
        "Repeated identities and exact duplicates are reported, not deleted.",
        "This is a read-only audit. No source data was merged or modified.",
        "",
        "OUTPUTS",
        str(summary_path), str(monthly_path), str(matched_path),
        str(api_only_path), str(v1_only_path), str(repeated_api_path), str(repeated_v1_path),
    ]
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n" + "=" * 76)
    print("RECONCILIATION RESULTS")
    print("=" * 76)
    print(f"API rows in shared window: {len(api_overlap):,}")
    print(f"v1 rows in shared window: {len(v1_overlap):,}")
    print(f"Matched identities: {len(matched_keys):,}")
    print(f"API-only identities: {len(api_only_keys):,}")
    print(f"v1-only identities: {len(v1_only_keys):,}")
    print("\nMatched identity price statuses:")
    for status, count in sorted(price_status_counts.items()):
        print(f"  {status}: {count:,}")
    print("\nAPI duplicate audit:")
    print(f"  Exact duplicate rows: {api_exact_duplicate_rows:,}")
    print(f"  Repeated identity groups: {api_repeated_group_count:,}")
    print(f"  Rows in repeated identity groups: {api_repeated_group_rows:,}")
    print(f"  Identity-extra rows not explained by exact full-row duplicates: {api_nonexact_identity_extras:,}")
    print("\nReports saved to:", OUTPUT_DIR)
    print("No source datasets were modified.")


if __name__ == "__main__":
    main()
