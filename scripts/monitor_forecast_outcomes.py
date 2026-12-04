from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data/processed/modeling/active_market_prices.duckdb"
KEY_COLUMNS = [
    "Canonical_Commodity",
    "State",
    "District",
    "Market",
    "Variety",
    "Grade",
]
HORIZONS = [1, 3, 7]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Match saved MandiMitra forecasts to exact-date eligible "
            "actual mandi prices and calculate monitoring metrics."
        )
    )
    parser.add_argument(
        "--forecast-date",
        required=True,
        help="Forecast snapshot date, YYYY-MM-DD (for example 2026-12-02).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write a versioned outcome-status Parquet and JSON summary.",
    )
    return parser.parse_args()


def get_db_max_date(con: duckdb.DuckDBPyConnection) -> date:
    # fetchall() fully consumes the one-row query result before another
    # operation is issued on this DuckDB connection.
    rows = con.execute(
        "SELECT MAX(Arrival_Date) FROM active_daily_market_prices"
    ).fetchall()
    if not rows or rows[0][0] is None:
        raise RuntimeError("active_daily_market_prices contains no dates.")
    return rows[0][0]


def calculate_metrics(observed: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    if observed.empty:
        return rows

    for horizon in HORIZONS:
        group = observed.loc[
            observed["Horizon_Days"] == horizon
        ].copy()
        if group.empty:
            continue

        actual = group["Actual_Price"].to_numpy(dtype="float64")
        predicted = group["Predicted_Price"].to_numpy(dtype="float64")
        persistence = group["Persistence_Prediction"].to_numpy(dtype="float64")

        lightgbm_error = actual - predicted
        persistence_error = actual - persistence

        actual_abs_sum = float(np.abs(actual).sum())
        lightgbm_wape = (
            float(np.abs(lightgbm_error).sum() / actual_abs_sum * 100)
            if actual_abs_sum > 0 else None
        )
        persistence_wape = (
            float(np.abs(persistence_error).sum() / actual_abs_sum * 100)
            if actual_abs_sum > 0 else None
        )
        wape_improvement = None
        if (
            lightgbm_wape is not None
            and persistence_wape is not None
            and persistence_wape > 0
        ):
            wape_improvement = (
                1 - lightgbm_wape / persistence_wape
            ) * 100

        rows.append({
            "Horizon_Days": horizon,
            "Observed_Forecasts": int(len(group)),
            "MAE_LightGBM": float(np.mean(np.abs(lightgbm_error))),
            "RMSE_LightGBM": float(np.sqrt(np.mean(lightgbm_error ** 2))),
            "WAPE_LightGBM_Percent": lightgbm_wape,
            "MAE_Persistence": float(np.mean(np.abs(persistence_error))),
            "RMSE_Persistence": float(np.sqrt(np.mean(persistence_error ** 2))),
            "WAPE_Persistence_Percent": persistence_wape,
            "WAPE_Improvement_vs_Persistence_Percent": wape_improvement,
        })

    return rows


def main():
    args = parse_args()
    try:
        forecast_date = date.fromisoformat(args.forecast_date)
    except ValueError as exc:
        raise ValueError("--forecast-date must use YYYY-MM-DD.") from exc

    date_tag = forecast_date.strftime("%Y%m%d")
    forecast_path = (
        PROJECT_ROOT
        / "data/processed/inference/predictions"
        / f"market_price_forecasts_{date_tag}.parquet"
    )
    forecast_manifest_path = (
        PROJECT_ROOT
        / "data/processed/inference/predictions"
        / f"market_price_forecasts_{date_tag}.manifest.json"
    )

    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)
    if not forecast_path.exists():
        raise FileNotFoundError(forecast_path)
    if not forecast_manifest_path.exists():
        raise FileNotFoundError(forecast_manifest_path)

    with forecast_manifest_path.open("r", encoding="utf-8") as f:
        forecast_manifest = json.load(f)

    if forecast_manifest.get("data_snapshot_date") != str(forecast_date):
        raise ValueError("Forecast manifest snapshot date does not match the requested date.")

    forecasts = pd.read_parquet(forecast_path)
    required = KEY_COLUMNS + [
        "Horizon_Days",
        "Origin_Date",
        "Target_Date",
        "Origin_Price",
        "Predicted_Price",
        "Persistence_Prediction",
    ]
    missing = [col for col in required if col not in forecasts.columns]
    if missing:
        raise ValueError(f"Forecast file is missing columns: {missing}")
    if forecasts.empty:
        raise ValueError("Forecast file contains no rows.")
    if forecasts.duplicated(KEY_COLUMNS + ["Horizon_Days"]).any():
        raise ValueError("Duplicate market-series/horizon forecasts found.")
    if set(forecasts["Horizon_Days"].unique()) != set(HORIZONS):
        raise ValueError("Forecast file does not contain all three horizons.")

    forecasts["Target_Date"] = pd.to_datetime(
        forecasts["Target_Date"], errors="raise"
    ).dt.date
    forecasts["Origin_Date"] = pd.to_datetime(
        forecasts["Origin_Date"], errors="raise"
    ).dt.date

    output_dir = PROJECT_ROOT / "data/processed/inference/monitoring"
    output_date_tag = None
    output_path = None
    summary_path = None

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        database_max_date = get_db_max_date(con)

        # The daily view is conflict-aware and one row per exact market series/date.
        con.register("forecast_input", forecasts)
        try:
            matched = con.execute("""
                SELECT
                    p.*,
                    d.Arrival_Date AS Matched_Active_Date,
                    d.Modal_Price AS Matched_Modal_Price,
                    d.Forecast_Target_Eligible AS Matched_Target_Eligible,
                    d.Price_Quality_Status AS Matched_Price_Quality_Status,
                    CASE
                        WHEN d.Arrival_Date IS NULL THEN FALSE
                        ELSE TRUE
                    END AS Exact_Target_Row_Found
                FROM forecast_input AS p
                LEFT JOIN active_daily_market_prices AS d
                    ON d.Canonical_Commodity = p.Canonical_Commodity
                   AND d.State = p.State
                   AND d.District = p.District
                   AND d.Market = p.Market
                   AND d.Variety = p.Variety
                   AND d.Grade = p.Grade
                   AND d.Arrival_Date = CAST(p.Target_Date AS DATE)
            """).fetchdf()
        finally:
            con.unregister("forecast_input")
    finally:
        con.close()

    if len(matched) != len(forecasts):
        raise RuntimeError(
            "Exact-date join changed the number of forecast rows. "
            "Check uniqueness of the active daily market view."
        )

    matched["Target_Date"] = pd.to_datetime(matched["Target_Date"]).dt.date
    matched["Matched_Active_Date"] = pd.to_datetime(
        matched["Matched_Active_Date"], errors="coerce"
    ).dt.date

    has_valid_actual = (
        matched["Exact_Target_Row_Found"]
        & matched["Matched_Target_Eligible"].fillna(False).astype(bool)
        & matched["Matched_Modal_Price"].notna()
        & (pd.to_numeric(matched["Matched_Modal_Price"], errors="coerce") > 0)
        & np.isfinite(
            pd.to_numeric(matched["Matched_Modal_Price"], errors="coerce")
            .fillna(np.nan)
            .to_numpy(dtype="float64")
        )
    )

    target_is_past_in_dataset = matched["Target_Date"] <= database_max_date
    exact_row_found = matched["Exact_Target_Row_Found"].fillna(False).astype(bool)

    matched["Outcome_Status"] = np.select(
        [
            has_valid_actual,
            ~target_is_past_in_dataset,
            target_is_past_in_dataset & ~exact_row_found,
            target_is_past_in_dataset & exact_row_found,
        ],
        [
            "OBSERVED",
            "PENDING_TARGET_DATE",
            "NO_EXACT_TARGET_ROW",
            "TARGET_ROW_NOT_ELIGIBLE",
        ],
        default="UNCLASSIFIED",
    )

    matched["Actual_Price"] = np.where(
        has_valid_actual,
        pd.to_numeric(matched["Matched_Modal_Price"], errors="coerce"),
        np.nan,
    )

    observed = matched.loc[
        matched["Outcome_Status"] == "OBSERVED"
    ].copy()

    if not observed.empty:
        observed["LightGBM_Absolute_Error"] = (
            observed["Actual_Price"] - observed["Predicted_Price"]
        ).abs()
        observed["Persistence_Absolute_Error"] = (
            observed["Actual_Price"] - observed["Persistence_Prediction"]
        ).abs()
        observed["LightGBM_Absolute_Percent_Error"] = (
            observed["LightGBM_Absolute_Error"]
            / observed["Actual_Price"].abs()
        ) * 100

    status_counts = (
        matched.groupby(["Horizon_Days", "Outcome_Status"])
        .size()
        .to_dict()
    )

    total_by_horizon = (
        matched.groupby("Horizon_Days").size().to_dict()
    )
    observed_by_horizon = (
        observed.groupby("Horizon_Days").size().to_dict()
    )

    metrics = calculate_metrics(observed)

    print("=" * 65)
    print("MANDIMITRA - FORECAST OUTCOME MONITORING")
    print("=" * 65)
    print("Forecast snapshot:", forecast_date)
    print("Latest active data date:", database_max_date)
    print("Forecast rows:", f"{len(matched):,}")
    print("Actual target observations matched:", f"{len(observed):,}")
    print("Mode:", "WRITE" if args.write else "DRY RUN")

    print("\nOUTCOME STATUS BY HORIZON")
    for horizon in HORIZONS:
        total = int(total_by_horizon.get(horizon, 0))
        obs = int(observed_by_horizon.get(horizon, 0))
        coverage = (obs / total * 100) if total else 0.0
        print(f"\n{horizon}-day: {obs:,} / {total:,} observed ({coverage:.2f}%)")
        for status in [
            "PENDING_TARGET_DATE",
            "NO_EXACT_TARGET_ROW",
            "TARGET_ROW_NOT_ELIGIBLE",
            "OBSERVED",
        ]:
            count = int(status_counts.get((horizon, status), 0))
            print(f"  {status}: {count:,}")

    if metrics:
        print("\nPERFORMANCE AGAINST PERSISTENCE")
        print(pd.DataFrame(metrics).round(4).to_string(index=False))
    else:
        print(
            "\nNo eligible actual target prices are available yet. "
            "No accuracy metrics can be calculated."
        )

    summary = {
        "project": "MandiMitra",
        "forecast_snapshot_date": str(forecast_date),
        "active_dataset_end_date": str(database_max_date),
        "forecast_file": forecast_path.name,
        "forecast_rows": int(len(matched)),
        "observed_actual_rows": int(len(observed)),
        "outcome_status_counts_by_horizon": {
            str(h): {
                status: int(status_counts.get((h, status), 0))
                for status in [
                    "OBSERVED",
                    "PENDING_TARGET_DATE",
                    "NO_EXACT_TARGET_ROW",
                    "TARGET_ROW_NOT_ELIGIBLE",
                ]
            }
            for h in HORIZONS
        },
        "metrics_by_horizon": metrics,
        "matching_policy": (
            "Exact six-column market-series identity and exact Target_Date; "
            "actual must be Forecast_Target_Eligible with finite positive Modal_Price."
        ),
        "interpretation": (
            "Only OBSERVED rows are used for accuracy metrics. "
            "No exact target match is not treated as a zero price."
        ),
    }

    if args.write:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_date_tag = database_max_date.strftime("%Y%m%d")
        output_path = (
            output_dir
            / f"forecast_outcomes_{date_tag}_asof_{output_date_tag}.parquet"
        )
        summary_path = (
            output_dir
            / f"forecast_outcomes_{date_tag}_asof_{output_date_tag}.summary.json"
        )

        if output_path.exists() or summary_path.exists():
            raise FileExistsError(
                "This monitoring snapshot already exists. "
                "Refusing to overwrite it."
            )

        matched.to_parquet(
            output_path,
            index=False,
            compression="zstd",
        )
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)

        saved = pd.read_parquet(output_path)
        if saved.shape != matched.shape:
            raise RuntimeError("Monitoring read-back dimensions do not match.")
        if len(saved) != len(forecasts):
            raise RuntimeError("Monitoring read-back row count does not match.")

        print("\nMONITORING SNAPSHOT SAVED AND READ-BACK VALIDATED")
        print("Parquet:", output_path)
        print("Summary:", summary_path)
    else:
        print("\nDRY RUN COMPLETE. No files were written.")
        print("Use --write to preserve this monitoring snapshot.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise
