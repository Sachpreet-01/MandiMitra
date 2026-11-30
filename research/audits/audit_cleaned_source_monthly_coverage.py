"""Audit monthly coverage in the frozen v1 cleaned source dataset.

Run from the MandiMitra_v2 project root:
    python src/analysis/audit_cleaned_source_monthly_coverage.py

Reads only Project_Commodity and Parsed_Date from the v1 cleaned Parquet file.
Does not access the API and does not modify either source dataset.
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_SOURCE = (
    PROJECT_ROOT.parent
    / "MandiMitra"
    / "data"
    / "processed"
    / "vegetable_prices_cleaned.parquet"
)

START_DATE = pd.Timestamp("2025-11-01")
END_DATE = pd.Timestamp("2026-04-30")
BATCH_SIZE = 500_000

TARGET_COMMODITIES = [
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

REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "cleaned_source_monthly_coverage"
MONTHLY_REPORT = REPORT_DIR / "monthly_commodity_coverage.csv"
COMMODITY_REPORT = REPORT_DIR / "commodity_period_summary.csv"
SUMMARY_REPORT = REPORT_DIR / "audit_summary.txt"


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------


def normalize_name(value: Any) -> str | None:
    """Normalize case and repeated whitespace only; do not guess aliases."""
    if value is None or pd.isna(value):
        return None
    return " ".join(str(value).strip().split()).casefold()


def month_sequence(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Period]:
    return list(pd.period_range(start=start, end=end, freq="M"))


def update_date_bounds(stat: dict[str, Any], dates: pd.Series) -> None:
    if dates.empty:
        return
    current_min = dates.min().normalize()
    current_max = dates.max().normalize()
    if stat["first_date"] is None or current_min < stat["first_date"]:
        stat["first_date"] = current_min
    if stat["last_date"] is None or current_max > stat["last_date"]:
        stat["last_date"] = current_max


def write_csv_safely(df: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


# -----------------------------------------------------------------------------
# MAIN AUDIT
# -----------------------------------------------------------------------------


def main() -> None:
    if not V1_SOURCE.exists():
        raise FileNotFoundError(
            "Could not find the v1 cleaned source dataset:\n"
            f"{V1_SOURCE}\n\n"
            "Check that MandiMitra and Mandimitra_v2 are sibling folders."
        )

    parquet_file = pq.ParquetFile(V1_SOURCE)
    available_columns = set(parquet_file.schema.names)
    required_columns = {"Project_Commodity", "Parsed_Date"}
    missing_columns = required_columns - available_columns
    if missing_columns:
        raise RuntimeError(
            f"The v1 Parquet file is missing required columns: {sorted(missing_columns)}"
        )

    canonical_by_normalized = {
        normalize_name(name): name for name in TARGET_COMMODITIES
    }
    months = month_sequence(START_DATE, END_DATE)

    # Keyed by (canonical commodity, YYYY-MM).
    monthly_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"rows": 0, "dates": set(), "first_date": None, "last_date": None}
    )
    period_stats: dict[str, dict[str, Any]] = {
        name: {"rows": 0, "dates": set(), "first_date": None, "last_date": None}
        for name in TARGET_COMMODITIES
    }

    rows_scanned = 0
    target_rows_in_period = 0
    target_rows_with_invalid_dates = 0

    print("=" * 76)
    print("MANDIMITRA 2.0 - V1 CLEANED-SOURCE MONTHLY COVERAGE AUDIT")
    print("=" * 76)
    print(f"Source: {V1_SOURCE}")
    print(f"Period: {START_DATE.date()} through {END_DATE.date()} (inclusive)")
    print(f"Target commodities: {len(TARGET_COMMODITIES)}")
    print(f"Rows in Parquet metadata: {parquet_file.metadata.num_rows:,}")
    print(f"Batch size: {BATCH_SIZE:,}")
    print("Reading only Project_Commodity and Parsed_Date...\n")

    for batch_number, batch in enumerate(
        parquet_file.iter_batches(
            columns=["Project_Commodity", "Parsed_Date"],
            batch_size=BATCH_SIZE,
        ),
        start=1,
    ):
        chunk = batch.to_pandas()
        rows_scanned += len(chunk)

        normalized_names = chunk["Project_Commodity"].map(normalize_name)
        canonical_names = normalized_names.map(canonical_by_normalized)
        in_scope = canonical_names.notna()
        if not in_scope.any():
            if batch_number % 5 == 0:
                print(f"  Scanned {rows_scanned:,} rows...")
            continue

        dates = pd.to_datetime(chunk["Parsed_Date"], errors="coerce")
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        dates = dates.dt.normalize()

        invalid_in_scope = in_scope & dates.isna()
        target_rows_with_invalid_dates += int(invalid_in_scope.sum())

        in_period = (
            in_scope
            & dates.notna()
            & dates.ge(START_DATE)
            & dates.le(END_DATE)
        )
        if not in_period.any():
            if batch_number % 5 == 0:
                print(f"  Scanned {rows_scanned:,} rows...")
            continue

        selected = pd.DataFrame(
            {
                "Commodity": canonical_names.loc[in_period].to_numpy(),
                "Date": dates.loc[in_period].to_numpy(),
            }
        )
        target_rows_in_period += len(selected)

        selected["Month"] = pd.to_datetime(selected["Date"]).dt.strftime("%Y-%m")

        for (commodity, month), group in selected.groupby(
            ["Commodity", "Month"], sort=False
        ):
            stat = monthly_stats[(commodity, month)]
            stat["rows"] += len(group)
            group_dates = pd.to_datetime(group["Date"]).dt.normalize()
            stat["dates"].update(group_dates.dt.date.unique().tolist())
            update_date_bounds(stat, group_dates)

        for commodity, group in selected.groupby("Commodity", sort=False):
            stat = period_stats[commodity]
            stat["rows"] += len(group)
            group_dates = pd.to_datetime(group["Date"]).dt.normalize()
            stat["dates"].update(group_dates.dt.date.unique().tolist())
            update_date_bounds(stat, group_dates)

        if batch_number % 5 == 0:
            print(f"  Scanned {rows_scanned:,} rows...")

    # Build a complete 45 x 6 table, including commodity-month combinations
    # with zero rows. A date without records is not automatically a data failure.
    monthly_rows: list[dict[str, Any]] = []
    for commodity in TARGET_COMMODITIES:
        for month in months:
            month_key = str(month)
            stat = monthly_stats.get(
                (commodity, month_key),
                {"rows": 0, "dates": set(), "first_date": None, "last_date": None},
            )
            calendar_days = calendar.monthrange(month.year, month.month)[1]
            reporting_dates = len(stat["dates"])
            monthly_rows.append(
                {
                    "Commodity": commodity,
                    "Month": month_key,
                    "Rows": int(stat["rows"]),
                    "Distinct_Reporting_Dates": reporting_dates,
                    "Calendar_Days": calendar_days,
                    "Calendar_Days_Without_Any_Records": calendar_days - reporting_dates,
                    "First_Reporting_Date": (
                        stat["first_date"].date().isoformat()
                        if stat["first_date"] is not None else ""
                    ),
                    "Last_Reporting_Date": (
                        stat["last_date"].date().isoformat()
                        if stat["last_date"] is not None else ""
                    ),
                }
            )

    monthly_df = pd.DataFrame(monthly_rows)

    commodity_rows: list[dict[str, Any]] = []
    for commodity in TARGET_COMMODITIES:
        stat = period_stats[commodity]
        commodity_months = monthly_df[
            (monthly_df["Commodity"] == commodity) & (monthly_df["Rows"] > 0)
        ]
        commodity_rows.append(
            {
                "Commodity": commodity,
                "Rows_Nov2025_to_Apr2026": int(stat["rows"]),
                "Distinct_Reporting_Dates": len(stat["dates"]),
                "Months_With_Records": int(len(commodity_months)),
                "Months_In_Audit": len(months),
                "First_Reporting_Date": (
                    stat["first_date"].date().isoformat()
                    if stat["first_date"] is not None else ""
                ),
                "Last_Reporting_Date": (
                    stat["last_date"].date().isoformat()
                    if stat["last_date"] is not None else ""
                ),
            }
        )

    commodity_df = pd.DataFrame(commodity_rows)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv_safely(monthly_df, MONTHLY_REPORT)
    write_csv_safely(commodity_df, COMMODITY_REPORT)

    total_reporting_dates = int(monthly_df["Distinct_Reporting_Dates"].sum())
    months_with_any_records = int(
        monthly_df.groupby("Month")["Rows"].sum().gt(0).sum()
    )
    total_rows = int(monthly_df["Rows"].sum())

    summary_lines = [
        "MANDIMITRA 2.0 - V1 CLEANED-SOURCE MONTHLY COVERAGE AUDIT",
        "=" * 66,
        f"Generated at local time: {pd.Timestamp.now().isoformat(timespec='seconds')}",
        f"Source file: {V1_SOURCE}",
        f"Audit period inclusive: {START_DATE.date()} to {END_DATE.date()}",
        f"Target commodities: {len(TARGET_COMMODITIES)}",
        "",
        "SCAN",
        f"Rows scanned: {rows_scanned:,}",
        f"Rows belonging to target commodities in audit period: {target_rows_in_period:,}",
        f"Target-commodity rows with invalid Parsed_Date (all dates): {target_rows_with_invalid_dates:,}",
        "",
        "COVERAGE",
        f"Rows in audit period: {total_rows:,}",
        f"Commodity-month combinations: {len(monthly_df):,}",
        f"Commodity-month combinations with records: {int((monthly_df['Rows'] > 0).sum()):,}",
        f"Months with at least one record across the 45 commodities: {months_with_any_records}/{len(months)}",
        f"Sum of commodity-level distinct reporting dates across months: {total_reporting_dates:,}",
        "",
        "INTERPRETATION",
        "Distinct_Reporting_Dates counts calendar dates with at least one row for that commodity.",
        "Calendar_Days_Without_Any_Records is descriptive only; non-reporting days are not automatically errors.",
        "No records were fetched from the API, deleted, merged, or written back to the source dataset.",
        "Commodity matching uses Project_Commodity and ignores case/repeated whitespace only.",
        "No semantic commodity aliases were guessed.",
        "",
        "OUTPUTS",
        str(MONTHLY_REPORT),
        str(COMMODITY_REPORT),
        str(SUMMARY_REPORT),
    ]
    SUMMARY_REPORT.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n" + "=" * 76)
    print("MONTHLY COVERAGE RESULTS")
    print("=" * 76)
    print(f"Rows scanned: {rows_scanned:,}")
    print(f"Target-commodity rows in date window: {target_rows_in_period:,}")
    print(f"Rows in monthly report: {total_rows:,}")
    print(
        "Commodity-months with records: "
        f"{int((monthly_df['Rows'] > 0).sum()):,}/{len(monthly_df):,}"
    )
    print(f"Target rows with invalid Parsed_Date: {target_rows_with_invalid_dates:,}")

    print("\nRows by month across all 45 commodities:")
    print(
        monthly_df.groupby("Month", as_index=False)["Rows"]
        .sum()
        .to_string(index=False)
    )

    print("\nPer-commodity period summary:")
    print(
        commodity_df[
            [
                "Commodity",
                "Rows_Nov2025_to_Apr2026",
                "Distinct_Reporting_Dates",
                "Months_With_Records",
                "Last_Reporting_Date",
            ]
        ].to_string(index=False)
    )

    print("\nReports saved to:")
    print(MONTHLY_REPORT)
    print(COMMODITY_REPORT)
    print(SUMMARY_REPORT)
    print("\nAudit completed. The source dataset was not modified.")


if __name__ == "__main__":
    main()
