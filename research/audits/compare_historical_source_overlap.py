"""Read-only comparison of the historical API snapshot against the full v1 cleaned source.

Run from the MandiMitra_v2 project root:
    python src/analysis/compare_historical_source_overlap.py

This is deliberately NOT a comparison against the derived v1 app parquet. It uses
v1's source-level cleaned dataset and the 45-commodity scope from the v1 app.
Neither input dataset is modified.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_DATE = "2025-10-31"
TARGET_DATE_DISPLAY = "31/10/2025"

API_PARQUET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "historical_api_tests"
    / "all_commodities_2025-10-31.parquet"
)

V1_ROOT = PROJECT_ROOT.parent / "MandiMitra"
V1_APP_PARQUET_PATH = (
    V1_ROOT / "data" / "app" / "market_comparison_app.parquet"
)
V1_CLEANED_PARQUET_PATH = (
    V1_ROOT / "data" / "processed" / "vegetable_prices_cleaned.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "reports" / "source_overlap_2025-10-31"

# The exact application scope. We derive the canonical commodity names from this
# list and use Source_Commodity -> Project_Commodity aliases from the v1 cleaned
# source. No semantic aliases are invented.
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

API_COLUMNS = [
    "State", "District", "Market", "Commodity", "Variety", "Grade",
    "Arrival_Date", "Modal_Price",
]
V1_COLUMNS = [
    "State", "District", "Market", "Source_Commodity", "Project_Commodity",
    "Variety", "Grade", "Parsed_Date", "Modal_Price",
]

DIMENSION_COLUMNS = ["State", "District", "Market", "Variety", "Grade"]
KEY_COLUMNS = [
    "State_key", "District_key", "Market_key", "Commodity_Canonical",
    "Variety_key", "Grade_key", "Arrival_Date_key",
]


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def stop(message: str) -> None:
    print(f"\nERROR: {message}")
    raise SystemExit(1)


def validate_columns(df: pd.DataFrame, required: Iterable[str], source_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        stop(
            f"{source_name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def commodity_key(value: object) -> str:
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def dimension_key(series: pd.Series) -> pd.Series:
    return (
        series.fillna("").astype(str)
        .map(lambda value: unicodedata.normalize("NFKC", value))
        .str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
    )


def read_v1_target_date(path: Path) -> pd.DataFrame:
    """Use Arrow predicate filtering and column projection on the 30m-row file."""
    dataset = ds.dataset(str(path), format="parquet")
    required = set(V1_COLUMNS)
    missing = sorted(required - set(dataset.schema.names))
    if missing:
        stop(
            f"v1 cleaned dataset is missing columns: {missing}\n"
            f"Available columns: {dataset.schema.names}"
        )

    date_type = dataset.schema.field("Parsed_Date").type
    target_dt = datetime.strptime(TARGET_DATE, "%Y-%m-%d")

    if pa.types.is_timestamp(date_type):
        scalar = pa.scalar(target_dt, type=date_type)
    elif pa.types.is_date32(date_type):
        scalar = pa.scalar(date.fromisoformat(TARGET_DATE), type=date_type)
    elif pa.types.is_date64(date_type):
        scalar = pa.scalar(target_dt, type=date_type)
    elif pa.types.is_string(date_type) or pa.types.is_large_string(date_type):
        scalar = pa.scalar(TARGET_DATE, type=date_type)
    else:
        stop(
            "Unsupported Parsed_Date type in v1 cleaned parquet: "
            f"{date_type}. Do not load the entire file blindly; inspect its schema."
        )

    table = dataset.to_table(
        columns=V1_COLUMNS,
        filter=(ds.field("Parsed_Date") == scalar),
    )
    result = table.to_pandas()
    return result


def parse_api_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
    invalid = int(parsed.isna().sum())
    if invalid:
        print(f"WARNING: {invalid:,} API rows have unparseable Arrival_Date values.")
    return parsed.dt.strftime("%Y-%m-%d")


def modal_price_set(values: pd.Series) -> tuple[float, ...]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return tuple(sorted({round(float(value), 6) for value in numeric}))


def format_price_set(values: object) -> str:
    if not isinstance(values, tuple) or not values:
        return ""
    return " | ".join(f"{value:g}" for value in values)


def make_source_summary(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    aggregations: dict[str, tuple[str, object]] = {
        f"{prefix}_Row_Count": ("Modal_Price", "size"),
        f"{prefix}_Non_Null_Price_Rows": ("Modal_Price", "count"),
        f"{prefix}_Modal_Price_Set": ("Modal_Price", modal_price_set),
    }
    for column in [*DIMENSION_COLUMNS, "Commodity"]:
        aggregations[f"{prefix}_{column}_Example"] = (column, "first")
    if prefix == "V1" and "Source_Commodity" in df.columns:
        aggregations["V1_Source_Commodity_Example"] = ("Source_Commodity", "first")

    return (
        df.groupby(KEY_COLUMNS, dropna=False, sort=False)
        .agg(**aggregations)
        .reset_index()
    )


def repeated_identity_report(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    grouped = (
        df.groupby(KEY_COLUMNS, dropna=False, sort=False)
        .agg(
            Row_Count=("Modal_Price", "size"),
            Unique_Modal_Prices=("Modal_Price", modal_price_set),
        )
        .reset_index()
    )
    repeated = grouped[grouped["Row_Count"] > 1].copy()
    repeated.insert(0, "Source", prefix)
    repeated["Unique_Modal_Prices"] = repeated["Unique_Modal_Prices"].map(format_price_set)
    return repeated


def classify_price_sets(api_prices: object, v1_prices: object) -> str:
    if not isinstance(api_prices, tuple) or not isinstance(v1_prices, tuple):
        return "MISSING_PRICE_DATA"
    if not api_prices or not v1_prices:
        return "MISSING_PRICE_DATA"
    if api_prices == v1_prices:
        return "EXACT_PRICE_SET_MATCH"
    if set(api_prices).intersection(v1_prices):
        return "PARTIAL_PRICE_SET_OVERLAP"
    return "DIFFERENT_PRICE_SETS"


def csv_safe_price_sets(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in ["API_Modal_Price_Set", "V1_Modal_Price_Set"]:
        if column in result.columns:
            result[column] = result[column].map(format_price_set)
    return result


def build_source_alias_map(v1: pd.DataFrame, canonical_lookup: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    """Build only observed Source_Commodity -> Project_Commodity mappings."""
    candidates: dict[str, set[str]] = defaultdict(set)
    pairs = v1[["Source_Commodity", "Project_Commodity"]].dropna().drop_duplicates()
    for source_name, project_name in pairs.itertuples(index=False, name=None):
        canonical = canonical_lookup.get(commodity_key(project_name))
        source_key = commodity_key(source_name)
        if canonical and source_key:
            candidates[source_key].add(canonical)

    ambiguous = {key for key, values in candidates.items() if len(values) > 1}
    aliases = {key: next(iter(values)) for key, values in candidates.items() if len(values) == 1}

    # Canonical labels map to themselves even when they do not appear as raw source labels.
    for key, canonical in canonical_lookup.items():
        aliases.setdefault(key, canonical)
    return aliases, ambiguous


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main() -> None:
    print("=" * 76)
    print("MANDIMITRA 2.0 - SOURCE-LEVEL HISTORICAL OVERLAP COMPARISON")
    print("=" * 76)
    print("Target date:", TARGET_DATE_DISPLAY)
    print("45-commodity scope:", len(CANONICAL_COMMODITIES))
    print("Historical API file:", API_PARQUET_PATH)
    print("v1 cleaned source file:", V1_CLEANED_PARQUET_PATH)

    if len(CANONICAL_COMMODITIES) != 45:
        stop(f"Expected 45 canonical commodities, found {len(CANONICAL_COMMODITIES)}.")
    for path, label in [
        (API_PARQUET_PATH, "Historical API parquet"),
        (V1_APP_PARQUET_PATH, "v1 app parquet (used only as a scope reference)"),
        (V1_CLEANED_PARQUET_PATH, "v1 cleaned source parquet"),
    ]:
        if not path.exists():
            stop(f"{label} not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nReading the 20,521-row API snapshot...")
    api = pd.read_parquet(API_PARQUET_PATH, columns=API_COLUMNS)
    validate_columns(api, API_COLUMNS, "Historical API dataset")

    print("Reading only 31-Oct-2025 rows from the v1 cleaned source...")
    print("(Arrow applies a date filter and reads only the required columns.)")
    v1 = read_v1_target_date(V1_CLEANED_PARQUET_PATH)
    validate_columns(v1, V1_COLUMNS, "v1 cleaned source dataset")

    api_rows_loaded = len(api)
    v1_rows_on_date = len(v1)
    print(f"API rows loaded: {api_rows_loaded:,}")
    print(f"v1 cleaned-source rows on target date: {v1_rows_on_date:,}")

    api["Arrival_Date_key"] = parse_api_dates(api["Arrival_Date"])
    api = api[api["Arrival_Date_key"] == TARGET_DATE].copy()

    v1_parsed = pd.to_datetime(v1["Parsed_Date"], errors="coerce")
    v1["Arrival_Date_key"] = v1_parsed.dt.strftime("%Y-%m-%d")
    v1 = v1[v1["Arrival_Date_key"] == TARGET_DATE].copy()

    canonical_lookup = {commodity_key(name): name for name in CANONICAL_COMMODITIES}
    alias_map, ambiguous_aliases = build_source_alias_map(v1, canonical_lookup)

    # Preserve the API's raw names in this report, but map them using observed v1
    # source aliases plus formatting-only canonical matches.
    api_name_counts = api["Commodity"].fillna("<NULL>").value_counts(dropna=False)
    api_mapping = pd.DataFrame({
        "API_Commodity": api_name_counts.index.astype(str),
        "API_Rows": api_name_counts.values,
    })
    api_mapping["Canonical_Commodity"] = api_mapping["API_Commodity"].map(
        lambda value: alias_map.get(commodity_key(value))
    )
    api_mapping["In_45_Commodity_Scope"] = api_mapping["Canonical_Commodity"].notna()
    api_mapping.to_csv(OUTPUT_DIR / "api_commodity_mapping.csv", index=False)

    api["Commodity_Canonical"] = api["Commodity"].map(
        lambda value: alias_map.get(commodity_key(value))
    )
    v1["Commodity_Canonical"] = v1["Project_Commodity"].map(
        lambda value: canonical_lookup.get(commodity_key(value))
    )

    api_scope = api[api["Commodity_Canonical"].notna()].copy()
    v1_scope = v1[v1["Commodity_Canonical"].notna()].copy()

    # Align the column names used by the common identity-comparison functions.
    api_scope["Commodity"] = api_scope["Commodity_Canonical"]
    v1_scope["Commodity"] = v1_scope["Commodity_Canonical"]
    v1_scope["Source_Commodity"] = v1_scope["Source_Commodity"].astype("string")

    for frame in (api_scope, v1_scope):
        for column in DIMENSION_COLUMNS:
            frame[f"{column}_key"] = dimension_key(frame[column])
        frame["Modal_Price"] = pd.to_numeric(
            frame["Modal_Price"].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )

    api_summary = make_source_summary(api_scope, "API")
    v1_summary = make_source_summary(v1_scope, "V1")
    comparison = api_summary.merge(
        v1_summary, on=KEY_COLUMNS, how="outer", indicator=True, validate="one_to_one"
    )
    comparison["Identity_Status"] = comparison["_merge"].map({
        "both": "MATCHED_IDENTITY",
        "left_only": "API_ONLY_IDENTITY",
        "right_only": "V1_ONLY_IDENTITY",
    })
    comparison["Price_Status"] = "NOT_COMPARABLE"
    matched_mask = comparison["_merge"] == "both"
    comparison.loc[matched_mask, "Price_Status"] = comparison.loc[matched_mask].apply(
        lambda row: classify_price_sets(row["API_Modal_Price_Set"], row["V1_Modal_Price_Set"]),
        axis=1,
    )

    api_only = comparison[comparison["_merge"] == "left_only"].copy()
    v1_only = comparison[comparison["_merge"] == "right_only"].copy()
    matched = comparison[matched_mask].copy()

    report_columns = [
        *KEY_COLUMNS, "Identity_Status", "Price_Status", "API_Row_Count", "V1_Row_Count",
        "API_Non_Null_Price_Rows", "V1_Non_Null_Price_Rows", "API_Modal_Price_Set",
        "V1_Modal_Price_Set", "API_State_Example", "V1_State_Example",
        "API_District_Example", "V1_District_Example", "API_Market_Example",
        "V1_Market_Example", "API_Commodity_Example", "V1_Commodity_Example",
        "V1_Source_Commodity_Example", "API_Variety_Example", "V1_Variety_Example",
        "API_Grade_Example", "V1_Grade_Example",
    ]
    for filename, frame in [
        ("api_only_identities.csv", api_only),
        ("v1_only_identities.csv", v1_only),
        ("matched_identity_price_comparison.csv", matched),
    ]:
        columns = [column for column in report_columns if column in frame.columns]
        csv_safe_price_sets(frame[columns]).to_csv(OUTPUT_DIR / filename, index=False)

    api_repeated = repeated_identity_report(api_scope, "API")
    v1_repeated = repeated_identity_report(v1_scope, "V1")
    api_repeated.to_csv(OUTPUT_DIR / "repeated_api_identities.csv", index=False)
    v1_repeated.to_csv(OUTPUT_DIR / "repeated_v1_identities.csv", index=False)

    api_counts = api_scope["Commodity_Canonical"].value_counts()
    v1_counts = v1_scope["Commodity_Canonical"].value_counts()
    matched_counts = matched["Commodity_Canonical"].value_counts()
    api_only_counts = api_only["Commodity_Canonical"].value_counts()
    v1_only_counts = v1_only["Commodity_Canonical"].value_counts()

    coverage = pd.DataFrame({"Commodity": CANONICAL_COMMODITIES})
    for col, counts in [
        ("API_Rows", api_counts), ("V1_Cleaned_Rows", v1_counts),
        ("Matched_Identities", matched_counts),
        ("API_Only_Identities", api_only_counts),
        ("V1_Only_Identities", v1_only_counts),
    ]:
        coverage[col] = coverage["Commodity"].map(counts).fillna(0).astype(int)
    coverage.to_csv(OUTPUT_DIR / "commodity_overlap_summary.csv", index=False)

    price_status_counts = matched["Price_Status"].value_counts()
    api_repeated_rows = int(api_repeated["Row_Count"].sum()) if not api_repeated.empty else 0
    v1_repeated_rows = int(v1_repeated["Row_Count"].sum()) if not v1_repeated.empty else 0
    api_unmapped = api_mapping[~api_mapping["In_45_Commodity_Scope"]]

    summary_lines = [
        "MANDIMITRA 2.0 - SOURCE-LEVEL HISTORICAL OVERLAP COMPARISON",
        "=" * 68,
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        f"Target date: {TARGET_DATE_DISPLAY}",
        "",
        "INPUTS",
        f"Historical API file: {API_PARQUET_PATH}",
        f"v1 cleaned source file: {V1_CLEANED_PARQUET_PATH}",
        f"API rows loaded: {api_rows_loaded:,}",
        f"v1 cleaned-source rows on target date: {v1_rows_on_date:,}",
        "",
        "TARGET-DATE ROW COUNTS",
        f"API rows on target date: {len(api):,}",
        f"v1 cleaned-source rows on target date: {len(v1):,}",
        f"API rows mapped to 45-commodity scope: {len(api_scope):,}",
        f"v1 cleaned-source rows mapped to scope: {len(v1_scope):,}",
        f"API target commodities present: {api_scope['Commodity_Canonical'].nunique()}/45",
        f"v1 target commodities present: {v1_scope['Commodity_Canonical'].nunique()}/45",
        f"Unmapped API commodity names: {len(api_unmapped):,}",
        f"Ambiguous observed source aliases (not applied): {len(ambiguous_aliases):,}",
        "",
        "IDENTITY COMPARISON",
        f"API unique identities: {len(api_summary):,}",
        f"v1 cleaned-source unique identities: {len(v1_summary):,}",
        f"Matched identities: {len(matched):,}",
        f"API-only identities: {len(api_only):,}",
        f"v1-only identities: {len(v1_only):,}",
        "",
        "PRICE COMPARISON FOR MATCHED IDENTITIES",
        f"Exact price-set matches: {int(price_status_counts.get('EXACT_PRICE_SET_MATCH', 0)):,}",
        f"Partial price-set overlaps: {int(price_status_counts.get('PARTIAL_PRICE_SET_OVERLAP', 0)):,}",
        f"Different price sets: {int(price_status_counts.get('DIFFERENT_PRICE_SETS', 0)):,}",
        f"Missing price data: {int(price_status_counts.get('MISSING_PRICE_DATA', 0)):,}",
        "",
        "REPEATED IDENTITIES (retained, not deleted)",
        f"API repeated identity groups: {len(api_repeated):,}",
        f"API rows in repeated groups: {api_repeated_rows:,}",
        f"v1 repeated identity groups: {len(v1_repeated):,}",
        f"v1 rows in repeated groups: {v1_repeated_rows:,}",
        "",
        "METHOD NOTES",
        "- v1 cleaned source is the comparison baseline; the derived app parquet is not compared.",
        "- Commodity aliases are taken only from observed Source_Commodity -> Project_Commodity pairs.",
        "- Ambiguous source aliases are not applied.",
        "- State/district/market/variety/grade matching ignores case and repeated spaces only.",
        "- Market punctuation is preserved; no fuzzy market matching is performed.",
        "- Repeated identities are reported, never silently removed.",
        "- Price sets contain distinct observed Modal_Price values per identity.",
        "",
        "OUTPUT FILES",
        "api_commodity_mapping.csv",
        "commodity_overlap_summary.csv",
        "matched_identity_price_comparison.csv",
        "api_only_identities.csv",
        "v1_only_identities.csv",
        "repeated_api_identities.csv",
        "repeated_v1_identities.csv",
    ]
    summary_path = OUTPUT_DIR / "comparison_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n" + "=" * 76)
    print("SOURCE-LEVEL COMPARISON RESULTS")
    print("=" * 76)
    print(f"API rows in 45-commodity scope:          {len(api_scope):,}")
    print(f"v1 cleaned-source rows in scope:         {len(v1_scope):,}")
    print(f"Matched identities:                      {len(matched):,}")
    print(f"API-only identities:                     {len(api_only):,}")
    print(f"v1-only identities:                      {len(v1_only):,}")
    print("\nMatched identity price statuses:")
    print(price_status_counts.to_string() if not price_status_counts.empty else "No matches")
    print("\nPer-commodity summary:")
    print(coverage.to_string(index=False))
    print("\nReports saved to:", OUTPUT_DIR)
    print("Completed. Both input datasets remain unchanged.")


if __name__ == "__main__":
    main()
