from __future__ import annotations

import argparse
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd


SERIES_KEY_COLUMNS = [
    "Canonical_Commodity",
    "State",
    "District",
    "Market",
    "Variety",
    "Grade",
]

EXPECTED_COLUMNS = SERIES_KEY_COLUMNS + [
    "Total_Model_Rows",
    "Eligible_Observation_Count",
    "First_Eligible_Date",
    "Last_Eligible_Date",
    "Eligible_Obs_Last_30_Days",
    "Eligible_Obs_Last_90_Days",
    "Eligible_Obs_Last_180_Days",
    "Dataset_End_Date",
    "Eligible_History_Span_Days",
    "Days_Since_Last_Eligible",
    "At_Least_30_Observations",
    "At_Least_90_Observations",
    "At_Least_180_Observations",
    "At_Least_365_Observations",
    "Active_Within_30_Days",
    "Active_Within_90_Days",
    "Active_Within_180_Days",
    "Active_90d_With_90_Observations",
    "Active_90d_With_180_Observations",
    "Eligible_Observations_Last_365_Days",
    "Reporting_Intervals",
    "Median_Gap_Days",
    "P90_Gap_Days",
    "Maximum_Gap_Days",
    "Gaps_Over_3_Days",
    "Gaps_Over_7_Days",
    "Gaps_Over_14_Days",
    "Gaps_Over_30_Days",
    "Provisional_Forecasting_Tier",
    "Long_Gap_Warning",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild the MandiMitra forecasting candidate profile from the "
            "active conflict-aware market-price view. No files are written "
            "unless --write is supplied."
        )
    )
    parser.add_argument(
        "--as-of-date",
        required=True,
        help="Dataset cutoff date in YYYY-MM-DD format, e.g. 2026-12-02.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write a date-stamped Parquet profile after validation.",
    )
    return parser.parse_args()


def build_profile(con: duckdb.DuckDBPyConnection, as_of_date: str) -> pd.DataFrame:
    population_query = """
    WITH dataset_bounds AS MATERIALIZED (
        SELECT MAX(Arrival_Date) AS Dataset_End_Date
        FROM active_daily_market_prices
        WHERE Arrival_Date <= CAST(? AS DATE)
    ),
    series_stats AS (
        SELECT
            d.Canonical_Commodity,
            d.State,
            d.District,
            d.Market,
            d.Variety,
            d.Grade,
            COUNT(*) AS Total_Model_Rows,
            COUNT(*) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
            ) AS Eligible_Observation_Count,
            MIN(d.Arrival_Date) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
            ) AS First_Eligible_Date,
            MAX(d.Arrival_Date) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
            ) AS Last_Eligible_Date,
            COUNT(*) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
                  AND d.Arrival_Date >= b.Dataset_End_Date - INTERVAL 29 DAY
            ) AS Eligible_Obs_Last_30_Days,
            COUNT(*) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
                  AND d.Arrival_Date >= b.Dataset_End_Date - INTERVAL 89 DAY
            ) AS Eligible_Obs_Last_90_Days,
            COUNT(*) FILTER (
                WHERE d.Forecast_Target_Eligible = TRUE
                  AND d.Modal_Price IS NOT NULL
                  AND d.Arrival_Date >= b.Dataset_End_Date - INTERVAL 179 DAY
            ) AS Eligible_Obs_Last_180_Days
        FROM active_daily_market_prices AS d
        CROSS JOIN dataset_bounds AS b
        WHERE d.Arrival_Date <= b.Dataset_End_Date
        GROUP BY
            d.Canonical_Commodity,
            d.State,
            d.District,
            d.Market,
            d.Variety,
            d.Grade
    )
    SELECT
        s.*,
        b.Dataset_End_Date,
        date_diff(
            'day', s.First_Eligible_Date, s.Last_Eligible_Date
        ) + 1 AS Eligible_History_Span_Days,
        date_diff(
            'day', s.Last_Eligible_Date, b.Dataset_End_Date
        ) AS Days_Since_Last_Eligible
    FROM series_stats AS s
    CROSS JOIN dataset_bounds AS b
    WHERE s.Eligible_Observation_Count > 0
    """

    print("[1/3] Building eligible market-series population...")
    series_population = con.execute(population_query, [as_of_date]).fetchdf()
    if series_population.empty:
        raise RuntimeError(
            f"No eligible market observations found on or before {as_of_date}."
        )

    actual_end_date = pd.to_datetime(
        series_population["Dataset_End_Date"].iloc[0]
    ).date()
    if actual_end_date.isoformat() != as_of_date:
        raise ValueError(
            f"Requested as-of date {as_of_date}, but active data only reaches "
            f"{actual_end_date.isoformat()} on or before that date."
        )

    candidate_mask = (
        (series_population["Eligible_Observation_Count"] >= 30)
        & (series_population["Days_Since_Last_Eligible"] <= 90)
    )
    candidate_rows = series_population.loc[candidate_mask].copy()
    candidate_keys = (
        candidate_rows
        .dropna(subset=SERIES_KEY_COLUMNS)[SERIES_KEY_COLUMNS]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if candidate_keys.empty:
        raise RuntimeError("The broad forecasting candidate population is empty.")

    print(f"      Eligible series with any history: {len(series_population):,}")
    print(f"      Broad candidate series: {len(candidate_keys):,}")
    print("[2/3] Calculating reporting gaps over the latest 365 calendar days...")

    con.register("forecast_candidate_keys", candidate_keys)
    try:
        gap_query = """
        WITH dataset_bounds AS (
            SELECT MAX(Arrival_Date) AS Dataset_End_Date
            FROM active_daily_market_prices
            WHERE Arrival_Date <= CAST(? AS DATE)
        ),
        recent_observations AS (
            SELECT
                d.Canonical_Commodity,
                d.State,
                d.District,
                d.Market,
                d.Variety,
                d.Grade,
                d.Arrival_Date
            FROM active_daily_market_prices AS d
            INNER JOIN forecast_candidate_keys AS c
                ON d.Canonical_Commodity = c.Canonical_Commodity
                AND d.State = c.State
                AND d.District = c.District
                AND d.Market = c.Market
                AND d.Variety = c.Variety
                AND d.Grade = c.Grade
            CROSS JOIN dataset_bounds AS b
            WHERE d.Forecast_Target_Eligible = TRUE
              AND d.Modal_Price IS NOT NULL
              AND d.Arrival_Date BETWEEN
                  b.Dataset_End_Date - INTERVAL 364 DAY
                  AND b.Dataset_End_Date
        ),
        observations_with_gaps AS (
            SELECT
                *,
                date_diff(
                    'day',
                    LAG(Arrival_Date) OVER (
                        PARTITION BY
                            Canonical_Commodity,
                            State,
                            District,
                            Market,
                            Variety,
                            Grade
                        ORDER BY Arrival_Date
                    ),
                    Arrival_Date
                ) AS Gap_Days
            FROM recent_observations
        )
        SELECT
            Canonical_Commodity,
            State,
            District,
            Market,
            Variety,
            Grade,
            COUNT(*) AS Eligible_Observations_Last_365_Days,
            COUNT(Gap_Days) AS Reporting_Intervals,
            MEDIAN(Gap_Days) AS Median_Gap_Days,
            QUANTILE_CONT(Gap_Days, 0.90) AS P90_Gap_Days,
            MAX(Gap_Days) AS Maximum_Gap_Days,
            COUNT(*) FILTER (WHERE Gap_Days > 3) AS Gaps_Over_3_Days,
            COUNT(*) FILTER (WHERE Gap_Days > 7) AS Gaps_Over_7_Days,
            COUNT(*) FILTER (WHERE Gap_Days > 14) AS Gaps_Over_14_Days,
            COUNT(*) FILTER (WHERE Gap_Days > 30) AS Gaps_Over_30_Days
        FROM observations_with_gaps
        GROUP BY
            Canonical_Commodity,
            State,
            District,
            Market,
            Variety,
            Grade
        """
        gap_summary = con.execute(gap_query, [as_of_date]).fetchdf()
    finally:
        con.unregister("forecast_candidate_keys")

    profile = series_population.merge(
        gap_summary,
        on=SERIES_KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    # Match the original Notebook 03 diagnostic columns and tier assignment.
    for threshold in [30, 90, 180, 365]:
        profile[f"At_Least_{threshold}_Observations"] = (
            profile["Eligible_Observation_Count"] >= threshold
        )

    profile["Active_Within_30_Days"] = (
        profile["Days_Since_Last_Eligible"] <= 30
    )
    profile["Active_Within_90_Days"] = (
        profile["Days_Since_Last_Eligible"] <= 90
    )
    profile["Active_Within_180_Days"] = (
        profile["Days_Since_Last_Eligible"] <= 180
    )
    profile["Active_90d_With_90_Observations"] = (
        profile["Active_Within_90_Days"]
        & profile["At_Least_90_Observations"]
    )
    profile["Active_90d_With_180_Observations"] = (
        profile["Active_Within_90_Days"]
        & profile["At_Least_180_Observations"]
    )

    quality_mask = (
        (profile["Days_Since_Last_Eligible"] <= 30)
        & (profile["P90_Gap_Days"] <= 7)
    )
    recent_count = profile["Eligible_Observations_Last_365_Days"]
    profile["Provisional_Forecasting_Tier"] = np.select(
        [
            quality_mask & (recent_count >= 180),
            quality_mask & (recent_count >= 90),
            quality_mask & (recent_count >= 30),
        ],
        ["Strong", "Standard", "Limited"],
        default="Not Currently Eligible",
    )
    profile["Long_Gap_Warning"] = profile["Maximum_Gap_Days"].gt(30)

    profile = profile[EXPECTED_COLUMNS].copy()

    if profile.duplicated(subset=SERIES_KEY_COLUMNS).any():
        raise RuntimeError("Duplicate six-key market-series profiles were produced.")
    if profile[SERIES_KEY_COLUMNS].isna().any().any():
        raise RuntimeError("Missing values found in market-series identity columns.")
    if profile["Provisional_Forecasting_Tier"].isna().any():
        raise RuntimeError("At least one series has no forecasting tier.")

    print(f"      Final profile rows: {len(profile):,}")
    print("[3/3] Applying validation checks...")
    return profile


def compare_historical_snapshot(
    profile: pd.DataFrame,
    research_profile_path: Path,
    as_of_date: str,
) -> None:
    if not research_profile_path.exists():
        print("      Research profile not found; historical parity check skipped.")
        return

    research = pd.read_parquet(research_profile_path)
    research_date = pd.to_datetime(research["Dataset_End_Date"].max()).date().isoformat()

    if as_of_date == research_date:
        if list(research.columns) != list(profile.columns):
            raise RuntimeError(
                "Historical parity FAILED: profile column order differs from "
                "the saved research snapshot. No output was written."
            )
        left = research.sort_values(SERIES_KEY_COLUMNS).reset_index(drop=True)
        right = profile.sort_values(SERIES_KEY_COLUMNS).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(
                left,
                right,
                check_dtype=False,
                check_exact=False,
                rtol=1e-10,
                atol=1e-10,
            )
        except AssertionError as exc:
            raise RuntimeError(
                "Historical parity FAILED against the saved November 25 "
                "research profile. No output was written.\n" + str(exc)
            ) from exc
        print("      Historical parity: PASSED against the saved research snapshot.")
        print(f"      Matched rows and columns: {len(profile):,} x {len(profile.columns)}")
    else:
        old_keys = research[SERIES_KEY_COLUMNS].drop_duplicates()
        new_keys = profile[SERIES_KEY_COLUMNS].drop_duplicates()
        key_comparison = old_keys.merge(
            new_keys,
            on=SERIES_KEY_COLUMNS,
            how="outer",
            indicator=True,
        )
        print(f"      Previous research snapshot: {research_date}")
        print(
            "      Series present in both snapshots: "
            f"{int((key_comparison['_merge'] == 'both').sum()):,}"
        )
        print(
            "      Series newly present: "
            f"{int((key_comparison['_merge'] == 'right_only').sum()):,}"
        )
        print(
            "      Series no longer in broad candidate population: "
            f"{int((key_comparison['_merge'] == 'left_only').sum()):,}"
        )


def main() -> int:
    args = parse_args()
    try:
        requested_date = pd.Timestamp(args.as_of_date).date().isoformat()
    except Exception as exc:
        raise SystemExit(f"Invalid --as-of-date: {args.as_of_date!r}") from exc

    project_root = Path(__file__).resolve().parents[1]
    database_path = (
        project_root / "data" / "processed" / "modeling" / "active_market_prices.duckdb"
    )
    research_profile_path = (
        project_root
        / "data"
        / "processed"
        / "modeling"
        / "forecasting_candidate_series_profile.parquet"
    )

    if not database_path.exists():
        raise FileNotFoundError(f"Active DuckDB database not found: {database_path}")
    if not research_profile_path.exists():
        raise FileNotFoundError(
            f"Saved research profile not found: {research_profile_path}"
        )

    print("MANDIMITRA - FORECASTING CANDIDATE PROFILE BUILD")
    print(f"As-of date: {requested_date}")
    print(f"Database: {database_path}")
    print("Mode:", "WRITE" if args.write else "DRY RUN (no files will be written)")

    con = duckdb.connect(str(database_path), read_only=True)
    try:
        profile = build_profile(con, requested_date)
    finally:
        con.close()

    tier_counts = (
        profile["Provisional_Forecasting_Tier"]
        .value_counts()
        .reindex(
            ["Strong", "Standard", "Limited", "Not Currently Eligible"],
            fill_value=0,
        )
    )
    print("\nFORECASTING TIER COUNTS")
    print(tier_counts.to_string())
    print(f"\nUnique commodities: {profile['Canonical_Commodity'].nunique():,}")
    print(f"Unique states: {profile['State'].nunique():,}")
    print("Profile shape:", profile.shape)

    compare_historical_snapshot(profile, research_profile_path, requested_date)

    if args.write:
        output_dir = project_root / "data" / "processed" / "inference" / "candidate_profiles"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"forecasting_candidate_series_profile_{requested_date.replace('-', '')}.parquet"
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing profile: {output_path}"
            )
        profile.to_parquet(output_path, index=False, compression="zstd")
        saved = pd.read_parquet(output_path)
        if saved.shape != profile.shape or list(saved.columns) != list(profile.columns):
            output_path.unlink(missing_ok=True)
            raise RuntimeError("Written profile failed read-back validation; file removed.")
        print("\nPROFILE WRITTEN AND READ-BACK VALIDATED")
        print(f"Output: {output_path}")
    else:
        print("\nDRY RUN COMPLETE. No project files were written.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
