"""Read-only drill-down of Onion identity mismatches between MandiMitra API and v1.

Run from the Mandimitra_v2 project root:
    python src/analysis/diagnose_onion_identity_mismatches.py

This script does not modify, merge, or deduplicate source data. It reports how
much of the API/v1 mismatch is associated with Market, Variety, and Grade keys,
and prints only a few anonymization-free sample key values for inspection.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_ROOT = PROJECT_ROOT.parent / "MandiMitra"
API_FILE = (
    PROJECT_ROOT / "data" / "staging" / "historical_backfill_pilot"
    / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
)
V1_FILE = V1_ROOT / "data" / "processed" / "vegetable_prices_cleaned.parquet"
START_DATE = pd.Timestamp("2025-11-01")
END_DATE = pd.Timestamp("2026-04-20")
BATCH_SIZE = 500_000


def norm_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().casefold().split())


def prepare_keys(df: pd.DataFrame, source: str) -> dict[str, set[tuple[str, ...]]]:
    """Build comparable key sets using the exact normalisation from reconciliation."""
    date_col = "Arrival_Date_Parsed" if source == "API" else "Parsed_Date"
    out = pd.DataFrame(index=df.index)
    for col in ["State", "District", "Market", "Variety", "Grade"]:
        out[col.lower()] = df[col].map(norm_text)
    dates = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    out["date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    out = out.loc[out["date"].ne("")]

    # Onion is already filtered in both source frames, so Commodity is omitted.
    columns = {
        "FULL (market + variety + grade)": ["state", "district", "market", "variety", "grade", "date"],
        "IGNORE GRADE": ["state", "district", "market", "variety", "date"],
        "IGNORE VARIETY": ["state", "district", "market", "grade", "date"],
        "LOCATION + DATE ONLY": ["state", "district", "market", "date"],
        "IGNORE MARKET": ["state", "district", "variety", "grade", "date"],
        "DISTRICT + DATE ONLY": ["state", "district", "date"],
    }
    return {
        label: set(map(tuple, out[cols].itertuples(index=False, name=None)))
        for label, cols in columns.items()
    }


def load_api() -> pd.DataFrame:
    if not API_FILE.is_file():
        raise FileNotFoundError(f"API backfill file not found: {API_FILE}")
    df = pd.read_parquet(API_FILE)
    df["Arrival_Date_Parsed"] = pd.to_datetime(
        df.get("Arrival_Date_Parsed", df["Arrival_Date"]), errors="coerce", dayfirst=True
    ).dt.normalize()
    df = df.loc[df["Arrival_Date_Parsed"].between(START_DATE, END_DATE)].copy()
    df = df.loc[df["Commodity"].map(norm_text).eq("onion")].copy()
    return df


def load_v1() -> pd.DataFrame:
    if not V1_FILE.is_file():
        raise FileNotFoundError(f"v1 cleaned source not found: {V1_FILE}")
    parquet = pq.ParquetFile(V1_FILE)
    needed = ["State", "District", "Market", "Project_Commodity", "Variety", "Grade", "Parsed_Date"]
    missing = [col for col in needed if col not in parquet.schema.names]
    if missing:
        raise RuntimeError(f"v1 source is missing columns: {missing}")

    kept: list[pd.DataFrame] = []
    scanned = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=needed):
        chunk = batch.to_pandas()
        scanned += len(chunk)
        dates = pd.to_datetime(chunk["Parsed_Date"], errors="coerce").dt.normalize()
        mask = (
            chunk["Project_Commodity"].map(norm_text).eq("onion")
            & dates.between(START_DATE, END_DATE)
        )
        if mask.any():
            selected = chunk.loc[mask].copy()
            selected["Parsed_Date"] = dates.loc[mask]
            kept.append(selected)
        if scanned % (BATCH_SIZE * 5) == 0:
            print(f"  Scanned {scanned:,} v1 rows...")
    print(f"  Total v1 rows scanned: {scanned:,}")
    return pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=needed)


def classify_unmatched(
    full_keys: set[tuple[str, ...]],
    other_full: set[tuple[str, ...]],
    other_sets: dict[str, set[tuple[str, ...]]],
) -> tuple[dict[str, int], dict[str, list[tuple[str, ...]]]]:
    """Mutually-exclusive diagnostic buckets for keys absent from other source."""
    counts = {
        "Same market + date + variety; grade differs": 0,
        "Same market + date + grade; variety differs": 0,
        "Same market + date; variety/grade differs": 0,
        "Same district + date only; market differs or is missing": 0,
        "No same district + date in other source": 0,
    }
    samples: dict[str, list[tuple[str, ...]]] = {k: [] for k in counts}
    other_ignore_grade = other_sets["IGNORE GRADE"]
    other_ignore_variety = other_sets["IGNORE VARIETY"]
    other_location = other_sets["LOCATION + DATE ONLY"]
    other_district = other_sets["DISTRICT + DATE ONLY"]

    for key in full_keys - other_full:
        state, district, market, variety, grade, date = key
        if (state, district, market, variety, date) in other_ignore_grade:
            bucket = "Same market + date + variety; grade differs"
        elif (state, district, market, grade, date) in other_ignore_variety:
            bucket = "Same market + date + grade; variety differs"
        elif (state, district, market, date) in other_location:
            bucket = "Same market + date; variety/grade differs"
        elif (state, district, date) in other_district:
            bucket = "Same district + date only; market differs or is missing"
        else:
            bucket = "No same district + date in other source"
        counts[bucket] += 1
        if len(samples[bucket]) < 5:
            samples[bucket].append(key)
    return counts, samples


def main() -> None:
    print("=" * 78)
    print("ONION IDENTITY MISMATCH DRILL-DOWN (READ ONLY)")
    print("=" * 78)
    print(f"Shared window: {START_DATE.date()} to {END_DATE.date()}")

    api = load_api()
    print(f"API rows in shared window: {len(api):,}")
    print("Reading v1 cleaned source in batches...")
    v1 = load_v1()
    print(f"v1 Onion rows in shared window: {len(v1):,}")

    api_sets = prepare_keys(api, "API")
    v1_sets = prepare_keys(v1, "V1")

    print("\nOVERLAP AT DIFFERENT IDENTITY LEVELS")
    print("(These are diagnostic comparisons only; no relaxed key is approved for merging.)")
    print(f"{'Key level':48} {'API unique':>12} {'v1 unique':>12} {'Matched':>12}")
    print("-" * 88)
    for label in api_sets:
        a, v = api_sets[label], v1_sets[label]
        print(f"{label:48} {len(a):12,} {len(v):12,} {len(a & v):12,}")

    print("\nWHY FULL IDENTITIES DO NOT MATCH")
    api_counts, api_samples = classify_unmatched(
        api_sets["FULL (market + variety + grade)"],
        v1_sets["FULL (market + variety + grade)"], v1_sets
    )
    v1_counts, v1_samples = classify_unmatched(
        v1_sets["FULL (market + variety + grade)"],
        api_sets["FULL (market + variety + grade)"], api_sets
    )

    for source, counts, samples in [("API-only full identities", api_counts, api_samples),
                                    ("v1-only full identities", v1_counts, v1_samples)]:
        total = sum(counts.values())
        print(f"\n{source}: {total:,}")
        for bucket, count in counts.items():
            pct = (count / total * 100) if total else 0
            print(f"  {bucket}: {count:,} ({pct:.1f}%)")
            for example in samples[bucket][:2]:
                print("    sample:", example)

    print("\nINTERPRETATION GUIDE")
    print("- Big increase at IGNORE GRADE suggests Grade-label mismatch.")
    print("- Big increase at IGNORE VARIETY suggests Variety-label mismatch.")
    print("- Big increase at LOCATION + DATE ONLY suggests Variety and/or Grade mismatch.")
    print("- Big increase at IGNORE MARKET suggests Market-name mismatch, but may also be another market.")
    print("- Low overlap even at DISTRICT + DATE suggests genuinely different coverage or broader naming differences.")
    print("No source datasets were changed.")


if __name__ == "__main__":
    main()
