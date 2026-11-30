from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
# Expected location when this script is saved in src/analysis/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_PATH = PROJECT_ROOT / "data/staging/historical_backfill_pilot/onion_historical_api_2025-11-01_to_2026-11-15.parquet"
V1_PATH = PROJECT_ROOT.parent / "MandiMitra/data/processed/vegetable_prices_cleaned.parquet"

API_COLS = [
    "State", "District", "Market", "Commodity", "Variety", "Grade",
    "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price",
]
V1_COLS = [
    "State", "District", "Market", "Source_Commodity", "Project_Commodity",
    "Variety", "Grade", "Arrival_Date", "Parsed_Date", "Min_Price",
    "Max_Price", "Modal_Price",
]


def norm(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


def date_text(series: pd.Series) -> pd.Series:
    # Data.gov.in often uses DD/MM/YYYY, while processed Parquet may use ISO dates.
    # Try ISO first, then the API's day-first representation.
    parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    remaining = parsed.isna() & series.notna()
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            series.loc[remaining], format="%d/%m/%Y", errors="coerce"
        )
    remaining = parsed.isna() & series.notna()
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            series.loc[remaining], errors="coerce", dayfirst=True
        )
    return parsed.dt.strftime("%Y-%m-%d")


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Cannot find {label}: {path}")


def load_api() -> pd.DataFrame:
    require_file(API_PATH, "API backfill Parquet")
    df = pd.read_parquet(API_PATH, columns=API_COLS)
    df["_date"] = date_text(df["Arrival_Date"])
    for c in ["State", "District", "Market", "Commodity", "Variety", "Grade"]:
        df[f"_{c.lower()}"] = df[c].map(norm)
    return df


def load_v1_cases(targets: list[tuple[str, str, str]]) -> pd.DataFrame:
    require_file(V1_PATH, "v1 cleaned-source Parquet")
    wanted = {(s, d, dt) for s, d, dt in targets}
    pf = pq.ParquetFile(V1_PATH)
    pieces: list[pd.DataFrame] = []
    scanned = 0

    for batch in pf.iter_batches(batch_size=500_000, columns=V1_COLS):
        frame = batch.to_pandas()
        scanned += len(frame)
        frame = frame[frame["Project_Commodity"].map(norm).eq("onion")].copy()
        if frame.empty:
            continue
        frame["_date"] = date_text(frame["Parsed_Date"])
        for c in ["State", "District", "Market", "Variety", "Grade"]:
            frame[f"_{c.lower()}"] = frame[c].map(norm)
        mask = [
            (s, d, dt) in wanted
            for s, d, dt in zip(frame["_state"], frame["_district"], frame["_date"])
        ]
        selected = frame.loc[mask]
        if not selected.empty:
            pieces.append(selected)

    print(f"Scanned {scanned:,} v1 source rows to isolate the four cases.")
    if not pieces:
        return pd.DataFrame(columns=V1_COLS + ["_date"])
    return pd.concat(pieces, ignore_index=True)


def display_case(
    title: str,
    api: pd.DataFrame,
    v1: pd.DataFrame,
    state: str,
    district: str,
    date: str,
    market: str | None = None,
) -> None:
    print("\n" + "=" * 88)
    print(title)
    print(f"Target: {state} | {district} | {date}" + (f" | market={market}" if market else ""))
    print("=" * 88)

    base_api = api[
        api["_state"].eq(state)
        & api["_district"].eq(district)
        & api["_date"].eq(date)
    ].copy()
    base_v1 = v1[
        v1["_state"].eq(state)
        & v1["_district"].eq(district)
        & v1["_date"].eq(date)
    ].copy()

    if market is not None:
        # For market-specific duplicate cases, show the target market only.
        base_api = base_api[base_api["_market"].eq(market)]
        base_v1 = base_v1[base_v1["_market"].eq(market)]

    api_show = [c for c in API_COLS if c in base_api.columns]
    v1_show = [c for c in V1_COLS if c in base_v1.columns]
    print(f"\nAPI rows: {len(base_api):,}")
    if base_api.empty:
        print("  (none)")
    else:
        print(base_api[api_show].sort_values(["Market", "Variety", "Grade", "Modal_Price"]).to_string(index=False, max_rows=30))

    print(f"\nv1 cleaned-source rows: {len(base_v1):,}")
    if base_v1.empty:
        print("  (none)")
    else:
        print(base_v1[v1_show].sort_values(["Market", "Variety", "Grade", "Modal_Price"]).to_string(index=False, max_rows=30))


def main() -> int:
    print("=" * 88)
    print("MANDIMITRA 2.0 - TARGETED ONION CASE INSPECTION (READ ONLY)")
    print("=" * 88)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"API file: {API_PATH}")
    print(f"v1 file: {V1_PATH}")

    api = load_api()
    targets = [
        ("andhra pradesh", "kurnool", "2025-11-03"),
        ("assam", "kamrup", "2025-12-22"),
        ("madhya pradesh", "shajapur", "2025-11-01"),
    ]
    v1 = load_v1_cases(targets)

    display_case(
        "CASE 1: API-ONLY KURNOOL MARKET-NAME VARIANT",
        api, v1, "andhra pradesh", "kurnool", "2025-11-03"
    )
    display_case(
        "CASE 2: V1-ONLY PAMOHI (GARCHUK) EXAMPLE",
        api, v1, "assam", "kamrup", "2025-12-22"
    )
    display_case(
        "CASE 3: API REPEATED IDENTITY WITH MULTIPLE PRICE COMBINATIONS - SHUJALPUR",
        api, v1, "madhya pradesh", "shajapur", "2025-11-01", "shujalpur"
    )
    display_case(
        "CASE 4: API REPEATED IDENTITY WITH MULTIPLE PRICE COMBINATIONS - KALAPIPAL",
        api, v1, "madhya pradesh", "shajapur", "2025-11-01", "kalapipal(f&v)"
    )

    print("\n" + "=" * 88)
    print("END OF READ-ONLY INSPECTION. NO SOURCE DATA WAS CHANGED.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
