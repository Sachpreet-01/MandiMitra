from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "processed" / "modeling" / "active_market_prices.duckdb"
DEFAULT_PROFILE_DIR = PROJECT_ROOT / "data" / "processed" / "inference" / "candidate_profiles"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "inference" / "features"

SERIES_KEY_COLUMNS = [
    "Canonical_Commodity",
    "State",
    "District",
    "Market",
    "Variety",
    "Grade",
]

CATEGORICAL_FEATURES = SERIES_KEY_COLUMNS.copy()
NUMERIC_FEATURES = [
    "Origin_Price",
    "Price_Lag_1_Obs",
    "Price_Lag_2_Obs",
    "Price_Lag_3_Obs",
    "Price_Lag_7_Obs",
    "Price_Lag_14_Obs",
    "Price_Lag_30_Obs",
    "Price_Change_Abs_1_Obs",
    "Price_Change_Pct_1_Obs",
    "Price_Rolling_Mean_7_Obs",
    "Price_Rolling_Std_7_Obs",
    "Price_Rolling_Mean_14_Obs",
    "Price_Rolling_Std_14_Obs",
    "Price_Rolling_Mean_30_Obs",
    "Price_Rolling_Std_30_Obs",
    "Days_Since_Previous_Observation",
    "Reports_Last_30_Days",
    "Reports_Last_90_Days",
    "Reports_Last_365_Days",
    "Origin_Year",
    "Origin_Month",
    "Origin_Day_Of_Week",
    "Origin_Day_Of_Year",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EXPECTED_PROFILE_TIERS = {"Strong", "Standard", "Limited", "Not Currently Eligible"}
SELECTED_TIERS = {"Strong", "Standard", "Limited"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one latest, leakage-safe 29-feature row per currently "
            "forecast-eligible market series. Dry-run by default."
        )
    )
    parser.add_argument(
        "--as-of-date",
        required=True,
        help="Snapshot date matching the candidate profile, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB,
        help="Active DuckDB database path.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional candidate profile Parquet path. Defaults to the dated profile.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output Parquet path. Defaults to a dated inference path.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write the feature Parquet and manifest. Without this flag, no files are written.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def build_query(as_of_date: date) -> str:
    # This mirrors Notebook 04's feature definitions. The reporting windows
    # use the corrected 29/89/364-day RANGE boundaries (inclusive of origin).
    return """
    WITH candidates AS (
        SELECT
            Canonical_Commodity,
            State,
            District,
            Market,
            Variety,
            Grade,
            Provisional_Forecasting_Tier AS Forecasting_Tier,
            Last_Eligible_Date,
            Days_Since_Last_Eligible,
            Long_Gap_Warning
        FROM candidate_profile_df
        WHERE Provisional_Forecasting_Tier IN ('Strong', 'Standard', 'Limited')
    ),

    eligible_observations AS (
        SELECT
            d.Canonical_Commodity,
            d.State,
            d.District,
            d.Market,
            d.Variety,
            d.Grade,
            d.Arrival_Date,
            d.Modal_Price,
            d.Has_V1_Source,
            d.Has_Historical_API_Source
        FROM active_daily_market_prices AS d
        INNER JOIN candidates AS c
            ON d.Canonical_Commodity = c.Canonical_Commodity
           AND d.State = c.State
           AND d.District = c.District
           AND d.Market = c.Market
           AND d.Variety = c.Variety
           AND d.Grade = c.Grade
        WHERE d.Arrival_Date <= CAST(? AS DATE)
          AND d.Forecast_Target_Eligible = TRUE
          AND d.Modal_Price IS NOT NULL
          AND d.Modal_Price > 0
          AND isfinite(d.Modal_Price)
    ),

    windowed AS (
        SELECT
            *,
            LAG(Arrival_Date, 1) OVER series_window AS Previous_Observation_Date,
            LAG(Modal_Price, 1) OVER series_window AS Price_Lag_1_Obs,
            LAG(Modal_Price, 2) OVER series_window AS Price_Lag_2_Obs,
            LAG(Modal_Price, 3) OVER series_window AS Price_Lag_3_Obs,
            LAG(Modal_Price, 7) OVER series_window AS Price_Lag_7_Obs,
            LAG(Modal_Price, 14) OVER series_window AS Price_Lag_14_Obs,
            LAG(Modal_Price, 30) OVER series_window AS Price_Lag_30_Obs,

            AVG(Modal_Price) OVER (
                series_window ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Mean_7_Obs,
            STDDEV_SAMP(Modal_Price) OVER (
                series_window ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Std_7_Obs,
            AVG(Modal_Price) OVER (
                series_window ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Mean_14_Obs,
            STDDEV_SAMP(Modal_Price) OVER (
                series_window ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Std_14_Obs,
            AVG(Modal_Price) OVER (
                series_window ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Mean_30_Obs,
            STDDEV_SAMP(Modal_Price) OVER (
                series_window ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS Price_Rolling_Std_30_Obs,

            COUNT(*) OVER (
                PARTITION BY Canonical_Commodity, State, District, Market, Variety, Grade
                ORDER BY Arrival_Date
                RANGE BETWEEN INTERVAL 29 DAYS PRECEDING AND CURRENT ROW
            ) AS Reports_Last_30_Days,
            COUNT(*) OVER (
                PARTITION BY Canonical_Commodity, State, District, Market, Variety, Grade
                ORDER BY Arrival_Date
                RANGE BETWEEN INTERVAL 89 DAYS PRECEDING AND CURRENT ROW
            ) AS Reports_Last_90_Days,
            COUNT(*) OVER (
                PARTITION BY Canonical_Commodity, State, District, Market, Variety, Grade
                ORDER BY Arrival_Date
                RANGE BETWEEN INTERVAL 364 DAYS PRECEDING AND CURRENT ROW
            ) AS Reports_Last_365_Days

        FROM eligible_observations
        WINDOW series_window AS (
            PARTITION BY Canonical_Commodity, State, District, Market, Variety, Grade
            ORDER BY Arrival_Date
        )
    ),

    latest AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY Canonical_Commodity, State, District, Market, Variety, Grade
                ORDER BY Arrival_Date DESC
            ) AS Latest_Row_Number
        FROM windowed
    )

    SELECT
        l.Canonical_Commodity,
        l.State,
        l.District,
        l.Market,
        l.Variety,
        l.Grade,

        c.Forecasting_Tier,
        CAST(? AS DATE) AS Dataset_End_Date,
        c.Last_Eligible_Date,
        c.Days_Since_Last_Eligible,
        c.Long_Gap_Warning,

        l.Arrival_Date AS Origin_Date,
        l.Modal_Price AS Origin_Price,
        l.Previous_Observation_Date,
        date_diff('day', l.Previous_Observation_Date, l.Arrival_Date)
            AS Days_Since_Previous_Observation,

        l.Price_Lag_1_Obs,
        l.Price_Lag_2_Obs,
        l.Price_Lag_3_Obs,
        l.Price_Lag_7_Obs,
        l.Price_Lag_14_Obs,
        l.Price_Lag_30_Obs,

        l.Modal_Price - l.Price_Lag_1_Obs AS Price_Change_Abs_1_Obs,
        CASE
            WHEN l.Price_Lag_1_Obs > 0
            THEN 100.0 * (l.Modal_Price / l.Price_Lag_1_Obs - 1)
            ELSE NULL
        END AS Price_Change_Pct_1_Obs,

        l.Price_Rolling_Mean_7_Obs,
        l.Price_Rolling_Std_7_Obs,
        l.Price_Rolling_Mean_14_Obs,
        l.Price_Rolling_Std_14_Obs,
        l.Price_Rolling_Mean_30_Obs,
        l.Price_Rolling_Std_30_Obs,

        l.Reports_Last_30_Days,
        l.Reports_Last_90_Days,
        l.Reports_Last_365_Days,

        EXTRACT(YEAR FROM l.Arrival_Date) AS Origin_Year,
        EXTRACT(MONTH FROM l.Arrival_Date) AS Origin_Month,
        EXTRACT(DOW FROM l.Arrival_Date) AS Origin_Day_Of_Week,
        EXTRACT(DOY FROM l.Arrival_Date) AS Origin_Day_Of_Year,

        l.Has_V1_Source,
        l.Has_Historical_API_Source

    FROM latest AS l
    INNER JOIN candidates AS c
        ON l.Canonical_Commodity = c.Canonical_Commodity
       AND l.State = c.State
       AND l.District = c.District
       AND l.Market = c.Market
       AND l.Variety = c.Variety
       AND l.Grade = c.Grade
    WHERE l.Latest_Row_Number = 1
    ORDER BY
        l.Canonical_Commodity,
        l.State,
        l.District,
        l.Market,
        l.Variety,
        l.Grade
    """


def validate_profile(profile: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    required = SERIES_KEY_COLUMNS + [
        "Provisional_Forecasting_Tier",
        "Last_Eligible_Date",
        "Days_Since_Last_Eligible",
        "Long_Gap_Warning",
        "Dataset_End_Date",
    ]
    missing = [column for column in required if column not in profile.columns]
    if missing:
        raise ValueError(f"Candidate profile is missing required columns: {missing}")

    if profile.empty:
        raise ValueError("Candidate profile is empty.")

    if profile[SERIES_KEY_COLUMNS].isna().any().any():
        raise ValueError("Candidate profile contains null values in the six-field series identity.")

    duplicates = int(profile.duplicated(subset=SERIES_KEY_COLUMNS).sum())
    if duplicates:
        raise ValueError(f"Candidate profile contains {duplicates:,} duplicate market-series keys.")

    actual_as_of = pd.to_datetime(profile["Dataset_End_Date"], errors="coerce").dt.date.unique()
    if len(actual_as_of) != 1 or actual_as_of[0] != as_of_date:
        raise ValueError(
            f"Profile snapshot date does not match --as-of-date {as_of_date}. "
            f"Found: {actual_as_of.tolist()}"
        )

    unexpected_tiers = set(profile["Provisional_Forecasting_Tier"].dropna().unique()) - EXPECTED_PROFILE_TIERS
    if unexpected_tiers:
        raise ValueError(f"Unexpected forecasting tiers in profile: {sorted(unexpected_tiers)}")

    selected = profile.loc[
        profile["Provisional_Forecasting_Tier"].isin(SELECTED_TIERS)
    ].copy()
    if selected.empty:
        raise ValueError("No Strong, Standard, or Limited market series are present in the profile.")

    selected["Last_Eligible_Date"] = pd.to_datetime(
        selected["Last_Eligible_Date"], errors="coerce"
    ).dt.date
    if selected["Last_Eligible_Date"].isna().any():
        raise ValueError("Selected profile contains a missing Last_Eligible_Date.")

    calculated_age = (pd.Timestamp(as_of_date).date() - selected["Last_Eligible_Date"]).apply(
        lambda delta_date: delta_date.days
    )
    profile_age = pd.to_numeric(selected["Days_Since_Last_Eligible"], errors="coerce")
    if profile_age.isna().any() or not (calculated_age.to_numpy() == profile_age.to_numpy()).all():
        raise ValueError("Days_Since_Last_Eligible does not agree with the profile snapshot and Last_Eligible_Date.")

    return selected


def main() -> int:
    args = parse_args()
    try:
        as_of_date = date.fromisoformat(args.as_of_date)
    except ValueError as exc:
        raise SystemExit(f"Invalid --as-of-date. Expected YYYY-MM-DD: {args.as_of_date}") from exc

    database_path = resolve_path(args.database)
    profile_path = resolve_path(args.profile) if args.profile else (
        DEFAULT_PROFILE_DIR / f"forecasting_candidate_series_profile_{as_of_date:%Y%m%d}.parquet"
    )
    output_path = resolve_path(args.output) if args.output else (
        DEFAULT_OUTPUT_DIR / f"latest_forecasting_features_{as_of_date:%Y%m%d}.parquet"
    )
    manifest_path = output_path.with_suffix(".manifest.json")

    print("MANDIMITRA - LATEST FORECASTING FEATURE BUILD")
    print(f"As-of date: {as_of_date}")
    print(f"Database: {database_path}")
    print(f"Candidate profile: {profile_path}")
    print(f"Output: {output_path}")
    print(f"Mode: {'WRITE' if args.write else 'DRY RUN (no files will be written)'}")

    if not database_path.is_file():
        raise FileNotFoundError(f"Active DuckDB database not found: {database_path}")
    if not profile_path.is_file():
        raise FileNotFoundError(f"Candidate profile not found: {profile_path}")
    if args.write and (output_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            "Refusing to overwrite an existing inference output. "
            f"Existing output or manifest: {output_path} / {manifest_path}"
        )

    profile = pd.read_parquet(profile_path)
    selected_profile = validate_profile(profile, as_of_date)
    print(f"Selected market series: {len(selected_profile):,}")
    print("Selected tiers:")
    print(selected_profile["Provisional_Forecasting_Tier"].value_counts().to_string())

    con = duckdb.connect(str(database_path), read_only=True)
    try:
        max_date_rows = con.execute(
    "SELECT MAX(Arrival_Date) FROM active_daily_market_prices"
).fetchall()

        database_max_date = max_date_rows[0][0]
        if database_max_date is None:
            raise ValueError("active_daily_market_prices contains no dated observations.")
        if database_max_date < as_of_date:
            raise ValueError(
                f"Database maximum date {database_max_date} is earlier than profile snapshot {as_of_date}."
            )
        if database_max_date != as_of_date:
            print(
                f"NOTE: Database currently extends to {database_max_date}; "
                f"features will be limited to the requested snapshot {as_of_date}."
            )

        con.register("candidate_profile_df", selected_profile)
        query = build_query(as_of_date)
        print("[1/3] Building latest eligible feature row for each selected series...")
        features = con.execute(query, [as_of_date, as_of_date]).fetchdf()
        con.unregister("candidate_profile_df")

        print(f"      Feature rows returned: {len(features):,}")
        print("[2/3] Validating series coverage, origin dates, and model schema...")

        if len(features) != len(selected_profile):
            missing_count = len(selected_profile) - len(features)
            raise ValueError(
                f"Expected one feature row for each selected series ({len(selected_profile):,}); "
                f"received {len(features):,}. Difference: {missing_count:+,}."
            )

        duplicate_features = int(features.duplicated(subset=SERIES_KEY_COLUMNS).sum())
        if duplicate_features:
            raise ValueError(f"Feature output contains {duplicate_features:,} duplicate market-series rows.")

        if features["Origin_Date"].isna().any() or features["Origin_Price"].isna().any():
            raise ValueError("Feature output has a missing origin date or origin price.")
        if (pd.to_numeric(features["Origin_Price"], errors="coerce") <= 0).any():
            raise ValueError("Feature output contains a non-positive origin price.")

        profile_dates = selected_profile.set_index(SERIES_KEY_COLUMNS)["Last_Eligible_Date"]
        feature_dates = features.set_index(SERIES_KEY_COLUMNS)["Origin_Date"].map(
            lambda value: pd.Timestamp(value).date()
        )
        mismatched_dates = int((profile_dates.sort_index() != feature_dates.sort_index()).sum())
        if mismatched_dates:
            raise ValueError(
                f"Origin_Date differs from candidate profile Last_Eligible_Date for "
                f"{mismatched_dates:,} market series."
            )

        missing_model_features = [column for column in MODEL_FEATURES if column not in features.columns]
        if missing_model_features:
            raise ValueError(f"Missing model features: {missing_model_features}")
        if len(MODEL_FEATURES) != 29:
            raise AssertionError(f"Internal model feature definition has {len(MODEL_FEATURES)} features, not 29.")

        # Check the 29 model columns in the exact training-manifest order.
        model_frame = features[MODEL_FEATURES]
        if list(model_frame.columns) != MODEL_FEATURES:
            raise AssertionError("Model feature order validation failed.")

        # Reporting-window counts must be valid and monotonic.
        invalid_windows = features.loc[
            (features["Reports_Last_30_Days"] < 1)
            | (features["Reports_Last_30_Days"] > 30)
            | (features["Reports_Last_90_Days"] < 1)
            | (features["Reports_Last_90_Days"] > 90)
            | (features["Reports_Last_365_Days"] < 1)
            | (features["Reports_Last_365_Days"] > 365)
            | (features["Reports_Last_30_Days"] > features["Reports_Last_90_Days"])
            | (features["Reports_Last_90_Days"] > features["Reports_Last_365_Days"])
        ]
        if not invalid_windows.empty:
            raise ValueError(f"Invalid reporting-window feature values found in {len(invalid_windows):,} rows.")

        print(f"      One row per eligible market series: {len(features):,}")
        print(f"      Exact model features: {len(MODEL_FEATURES)} (6 categorical + 23 numeric)")
        print(f"      Origin date range: {features['Origin_Date'].min()} to {features['Origin_Date'].max()}")
        print(f"      Series where origin date is before snapshot: {(pd.to_datetime(features['Origin_Date']).dt.date < as_of_date).sum():,}")
        print("      Reporting-window and profile-date checks: PASSED")

        # A horizon is operationally forward-looking only when its target
        # date is later than this dataset snapshot. Keep all feature rows,
        # but flag horizons whose target date has already elapsed.
        origin_dates = pd.to_datetime(features["Origin_Date"]).dt.date
        future_target_counts: dict[str, int] = {}
        for horizon in (1, 3, 7):
            target_column = f"Target_Date_{horizon}d"
            future_column = f"Is_Future_Target_{horizon}d"
            features[target_column] = origin_dates.map(
                lambda origin, days=horizon: origin + timedelta(days=days)
            )
            features[future_column] = features[target_column] > as_of_date
            future_target_counts[str(horizon)] = int(features[future_column].sum())

        print("      Rows with target dates after the snapshot:")
        for horizon in (1, 3, 7):
            print(
                f"        {horizon}-day horizon: "
                f"{future_target_counts[str(horizon)]:,} / {len(features):,}"
            )

        print("[3/3] Preparing inference feature output...")
        preview_columns = [
            "Canonical_Commodity", "State", "Market", "Variety", "Grade",
            "Forecasting_Tier", "Origin_Date", "Origin_Price",
            "Days_Since_Last_Eligible", "Reports_Last_30_Days",
            "Reports_Last_90_Days", "Reports_Last_365_Days",
        ]
        print("\nFEATURE PREVIEW (first 8 rows)")
        print(features[preview_columns].head(8).to_string(index=False))

        if args.write:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            features.to_parquet(output_path, index=False, compression="zstd")

            saved_features = pd.read_parquet(output_path)
            if saved_features.shape != features.shape:
                raise ValueError(
                    f"Parquet read-back shape mismatch: {saved_features.shape} != {features.shape}"
                )
            if list(saved_features.columns) != list(features.columns):
                raise ValueError("Parquet read-back column order does not match the in-memory output.")
            if not saved_features[SERIES_KEY_COLUMNS].equals(features[SERIES_KEY_COLUMNS]):
                raise ValueError("Parquet read-back market-series keys do not match.")

            manifest = {
                "project": "MandiMitra",
                "artifact_type": "latest_forecasting_inference_features",
                "as_of_date": as_of_date.isoformat(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "database_path": str(database_path),
                "database_max_arrival_date": database_max_date.isoformat(),
                "candidate_profile_path": str(profile_path),
                "candidate_profile_rows": int(len(profile)),
                "selected_candidate_series": int(len(selected_profile)),
                "feature_rows": int(len(features)),
                "categorical_features": CATEGORICAL_FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "model_features_in_order": MODEL_FEATURES,
                "future_target_rows_by_horizon": future_target_counts,
                "origin_policy": "Latest actual eligible report date per market series; no synthetic origin rows.",
                "reporting_window_policy": "Inclusive calendar windows ending on the origin date: 29, 89, and 364 days preceding plus current day.",
                "missing_value_policy": "Preserve null historical features; no imputation.",
                "future_target_policy": "At scoring time, only expose horizon targets later than the dataset as-of date.",
                "output_path": str(output_path),
                "read_back_validation": "passed",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("\nFEATURES WRITTEN AND READ-BACK VALIDATED")
            print(f"Parquet: {output_path}")
            print(f"Manifest: {manifest_path}")
        else:
            print("\nDRY RUN COMPLETE. No project files were written.")

    finally:
        con.close()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
