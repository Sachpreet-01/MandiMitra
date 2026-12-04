
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile

from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ARCHIVE = (
    PROJECT_ROOT
    / "reports/forecasting/model_artifacts_v1"
    / "mandimitra_models_v1.zip"
)

KEY_COLUMNS = [
    "Canonical_Commodity",
    "State",
    "District",
    "Market",
    "Variety",
    "Grade",
]

EXPECTED_HORIZONS = [1, 3, 7]

ALLOWED_TIERS = [
    "Strong",
    "Standard",
    "Limited",
]


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate latest MandiMitra price forecasts."
    )

    parser.add_argument(
        "--as-of-date",
        required=True,
        help="Data snapshot date, YYYY-MM-DD",
    )

    parser.add_argument(
        "--write",
        action="store_true",
        help="Save forecasts and manifest.",
    )

    return parser.parse_args()


# ============================================================
# LOAD AND VALIDATE MODEL MANIFEST
# ============================================================

def load_model_manifest():

    if not MODEL_ARCHIVE.exists():
        raise FileNotFoundError(
            f"Model archive not found: {MODEL_ARCHIVE}"
        )

    if not zipfile.is_zipfile(MODEL_ARCHIVE):
        raise ValueError(
            "Model archive is not a valid ZIP file."
        )

    with zipfile.ZipFile(MODEL_ARCHIVE, "r") as archive:

        bad_member = archive.testzip()

        if bad_member is not None:
            raise ValueError(
                f"Corrupt archive member: {bad_member}"
            )

        if "model_manifest.json" not in archive.namelist():
            raise FileNotFoundError(
                "model_manifest.json missing from model archive."
            )

        manifest = json.loads(
            archive.read("model_manifest.json")
        )

    model_features = manifest["features"]
    categorical_features = manifest["categorical_features"]
    numeric_features = manifest["numeric_features"]

    if len(model_features) != 29:
        raise ValueError(
            f"Expected 29 model features, got {len(model_features)}."
        )

    if len(categorical_features) != 6:
        raise ValueError(
            "Expected exactly 6 categorical features."
        )

    if len(numeric_features) != 23:
        raise ValueError(
            "Expected exactly 23 numeric features."
        )

    if model_features != (
        categorical_features + numeric_features
    ):
        raise ValueError(
            "Manifest feature order is inconsistent."
        )

    if set(manifest["models"].keys()) != {"1", "3", "7"}:
        raise ValueError(
            "Manifest must contain 1-day, 3-day and 7-day models."
        )

    alpha = float(manifest["calibration_alpha"])

    if not np.isfinite(alpha):
        raise ValueError(
            "Invalid calibration alpha."
        )

    return manifest


# ============================================================
# LOAD AND VALIDATE LATEST FEATURE DATA
# ============================================================

def load_features(feature_path, as_of_date, model_features):

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_path}"
        )

    features = pd.read_parquet(feature_path)

    required_columns = (
        KEY_COLUMNS
        + [
            "Forecasting_Tier",
            "Origin_Date",
            "Origin_Price",
            "Days_Since_Last_Eligible",
        ]
        + model_features
    )

    missing_columns = [
        col
        for col in required_columns
        if col not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    features = features.copy()

    features["Origin_Date"] = pd.to_datetime(
        features["Origin_Date"],
        errors="raise",
    ).dt.normalize()

    features["Origin_Price"] = pd.to_numeric(
        features["Origin_Price"],
        errors="raise",
    )

    # Complete market-series identity is mandatory.
    if features[KEY_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values in market-series identity."
        )

    # Exactly one latest feature row per market series.
    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate market-series feature rows found."
        )

    # Only selected forecasting tiers are accepted.
    if features["Forecasting_Tier"].isna().any():
        raise ValueError(
            "Missing forecasting tiers."
        )

    if not features["Forecasting_Tier"].isin(
        ALLOWED_TIERS
    ).all():
        raise ValueError(
            "Unexpected forecasting tier."
        )

    # Validate origin prices.
    origin_prices = features["Origin_Price"].to_numpy(
        dtype="float64"
    )

    if (
        not np.isfinite(origin_prices).all()
        or (origin_prices <= 0).any()
    ):
        raise ValueError(
            "Invalid origin prices found."
        )

    # Feature origins cannot be later than the snapshot.
    if (
        features["Origin_Date"].dt.date > as_of_date
    ).any():
        raise ValueError(
            "An origin date is later than the data snapshot."
        )

    return features


# ============================================================
# GENERATE FORECASTS FOR ONE HORIZON
# ============================================================

def generate_horizon_forecasts(
    features,
    horizon,
    as_of_date,
    manifest,
    archive,
    temporary_directory,
):
    horizon_key = str(horizon)

    model_info = manifest["models"][horizon_key]

    model_features = manifest["features"]
    categorical_features = manifest["categorical_features"]
    numeric_features = manifest["numeric_features"]

    calibration_alpha = float(
        manifest["calibration_alpha"]
    )

    model_filename = model_info["model_file"]

    # Protect against unexpected paths in the archive manifest.
    if Path(model_filename).name != model_filename:
        raise ValueError(
            f"Unexpected model filename: {model_filename}"
        )

    if model_filename not in archive.namelist():
        raise FileNotFoundError(
            f"Model file missing from archive: {model_filename}"
        )

    model_path = (
        temporary_directory / model_filename
    )

    model_path.write_bytes(
        archive.read(model_filename)
    )

    # Load the corresponding horizon-specific model.
    booster = lgb.Booster(
        model_file=str(model_path)
    )

    best_iteration = int(
        model_info["best_iteration"]
    )

    # Verify model schema.
    if booster.num_feature() != len(model_features):
        raise ValueError(
            f"{horizon}-day model feature-count mismatch."
        )

    if booster.current_iteration() != best_iteration:
        raise ValueError(
            f"{horizon}-day model iteration mismatch."
        )

    if booster.feature_name() != model_features:
        raise ValueError(
            f"{horizon}-day model feature-order mismatch."
        )

    # --------------------------------------------------------
    # Select only future target dates.
    # --------------------------------------------------------

    target_dates = (
        features["Origin_Date"]
        + pd.to_timedelta(horizon, unit="D")
    )

    future_mask = (
        target_dates.dt.date > as_of_date
    )

    horizon_data = features.loc[
        future_mask
    ].copy()

    horizon_target_dates = (
        target_dates.loc[future_mask]
        .reset_index(drop=True)
    )

    if horizon_data.empty:
        raise ValueError(
            f"No future rows available for {horizon}-day horizon."
        )

    horizon_data = horizon_data.reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Prepare model input in exact feature order.
    # --------------------------------------------------------

    X = horizon_data[model_features].copy()

    unseen_flags = {}
    category_diagnostics = {}

    for col in categorical_features:

        categories = model_info[
            "categorical_levels"
        ][col]

        if not isinstance(categories, list):
            raise ValueError(
                f"Invalid category vocabulary for {col}."
            )

        if len(categories) != len(set(categories)):
            raise ValueError(
                f"Duplicate categories in vocabulary: {col}"
            )

        # Use pandas StringDtype.
        original_values = X[col].astype("string")

        # Values not seen during model training.
        unknown_mask = (
            ~original_values.isin(categories)
        )

        unseen_flags[
            f"Unseen_{col}_Category"
        ] = unknown_mask.to_numpy()

        # Explicitly replace unseen categories with missing values.
        # This matches the handling used in Notebook 07.
        safe_values = original_values.where(
            ~unknown_mask,
            pd.NA,
        )

        X[col] = pd.Categorical(
            safe_values,
            categories=categories,
        )

        category_diagnostics[col] = {
            "unseen_rows": int(
                unknown_mask.sum()
            ),
            "unseen_distinct_values": int(
                original_values[
                    unknown_mask
                ].nunique()
            ),
        }

    # --------------------------------------------------------
    # Validate numeric features.
    # --------------------------------------------------------

    for col in numeric_features:

        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    numeric_matrix = X[
        numeric_features
    ].to_numpy(dtype="float64")

    # Missing numeric values are permitted by the model.
    # Infinite numeric values are not.
    if np.isinf(numeric_matrix).any():
        raise ValueError(
            f"Infinite numeric values in {horizon}-day inputs."
        )

    if list(X.columns) != model_features:
        raise ValueError(
            "Model input feature order changed."
        )

    # --------------------------------------------------------
    # Predict log relative price movement.
    # --------------------------------------------------------

    predicted_movement = booster.predict(
        X,
        num_iteration=best_iteration,
    )

    predicted_movement = np.asarray(
        predicted_movement,
        dtype="float64",
    )

    if not np.isfinite(
        predicted_movement
    ).all():
        raise ValueError(
            f"Invalid {horizon}-day movement predictions."
        )

    # --------------------------------------------------------
    # Reconstruct predicted mandi prices.
    #
    # Predicted price =
    # Origin price * exp(alpha * predicted movement)
    # --------------------------------------------------------

    origin_price = horizon_data[
        "Origin_Price"
    ].to_numpy(dtype="float64")

    with np.errstate(
        over="raise",
        invalid="raise",
    ):
        predicted_price = (
            origin_price
            * np.exp(
                calibration_alpha * predicted_movement
            )
        )

    if (
        not np.isfinite(predicted_price).all()
        or (predicted_price <= 0).any()
    ):
        raise ValueError(
            f"Invalid reconstructed {horizon}-day prices."
        )

    # --------------------------------------------------------
    # Construct output rows.
    # --------------------------------------------------------

    result = horizon_data[
        KEY_COLUMNS
        + [
            "Forecasting_Tier",
            "Origin_Date",
            "Origin_Price",
            "Days_Since_Last_Eligible",
        ]
    ].copy()

    result["Horizon_Days"] = horizon

    result["Target_Date"] = (
        horizon_target_dates.to_numpy()
    )

    result["Predicted_Relative_Movement"] = (
        predicted_movement
    )

    result["Calibration_Alpha"] = (
        calibration_alpha
    )

    result["Predicted_Price"] = (
        predicted_price
    )

    result["Persistence_Prediction"] = (
        origin_price
    )

    result["Estimated_Change"] = (
        predicted_price - origin_price
    )

    result["Estimated_Change_Percent"] = (
        predicted_price / origin_price - 1
    ) * 100

    # Preserve categorical unfamiliarity diagnostics.
    for name, values in unseen_flags.items():
        result[name] = values

    unseen_columns = list(unseen_flags.keys())

    result["Unseen_Category_Count"] = (
        result[unseen_columns]
        .astype("int8")
        .sum(axis=1)
    )

    result["Has_Unseen_Categories"] = (
        result["Unseen_Category_Count"] > 0
    )

    result["Data_Snapshot_Date"] = (
        pd.Timestamp(as_of_date)
    )

    result["Model_Version"] = (
        manifest["model_version"]
    )

    result["Model_Best_Iteration"] = (
        best_iteration
    )

    # Every output target must be strictly after the snapshot.
    if not (
        result["Target_Date"].dt.date > as_of_date
    ).all():
        raise ValueError(
            "A non-future target date entered the forecast output."
        )

    summary = {
        "forecast_rows": int(len(result)),
        "best_iteration": best_iteration,
        "target_date_min": str(
            result["Target_Date"].min().date()
        ),
        "target_date_max": str(
            result["Target_Date"].max().date()
        ),
        "category_diagnostics": category_diagnostics,
    }

    print(
        f"\n{horizon}-day model: "
        f"{len(result):,} forecasts"
    )

    for col, diagnostic in category_diagnostics.items():

        print(
            f"  {col}: "
            f"{diagnostic['unseen_rows']:,} unseen rows "
            f"({diagnostic['unseen_distinct_values']} distinct values)"
        )

    return result, summary


# ============================================================
# PRICE MOVEMENT AUDIT
# ============================================================

def build_movement_audit(predictions):

    audit = {}

    print("\nPREDICTED PRICE MOVEMENT AUDIT")

    for horizon in EXPECTED_HORIZONS:

        group = predictions.loc[
            predictions["Horizon_Days"] == horizon
        ].copy()

        if group.empty:
            raise ValueError(
                f"No predictions found for {horizon}-day horizon."
            )

        changes = group[
            "Estimated_Change_Percent"
        ]

        if not np.isfinite(
            changes.to_numpy(dtype="float64")
        ).all():
            raise ValueError(
                f"Non-finite percentage movements for {horizon}-day horizon."
            )

        print(f"\n{horizon}-DAY HORIZON")

        print(
            changes.describe(
                percentiles=[0.50, 0.90, 0.95, 0.99]
            ).round(3).to_string()
        )

        # Display five largest absolute percentage movements.
        extreme_indices = (
            changes.abs()
            .nlargest(5)
            .index
        )

        extreme_rows = group.loc[
            extreme_indices,
            [
                "Canonical_Commodity",
                "State",
                "Market",
                "Origin_Price",
                "Predicted_Price",
                "Estimated_Change_Percent",
                "Has_Unseen_Categories",
            ],
        ]

        print("\nFive largest absolute movements:")

        print(
            extreme_rows.to_string(index=False)
        )

        audit[str(horizon)] = {
            "forecast_rows": int(len(group)),
            "mean_change_percent": float(
                changes.mean()
            ),
            "median_change_percent": float(
                changes.median()
            ),
            "p90_change_percent": float(
                changes.quantile(0.90)
            ),
            "p95_change_percent": float(
                changes.quantile(0.95)
            ),
            "p99_change_percent": float(
                changes.quantile(0.99)
            ),
            "minimum_change_percent": float(
                changes.min()
            ),
            "maximum_change_percent": float(
                changes.max()
            ),
            "maximum_absolute_change_percent": float(
                changes.abs().max()
            ),
        }

    return audit


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    try:
        as_of_date = date.fromisoformat(
            args.as_of_date
        )
    except ValueError as exc:
        raise ValueError(
            "--as-of-date must use YYYY-MM-DD format."
        ) from exc

    date_tag = as_of_date.strftime("%Y%m%d")

    feature_path = (
        PROJECT_ROOT
        / "data/processed/inference/features"
        / f"latest_forecasting_features_{date_tag}.parquet"
    )

    output_dir = (
        PROJECT_ROOT
        / "data/processed/inference/predictions"
    )

    output_path = (
        output_dir
        / f"market_price_forecasts_{date_tag}.parquet"
    )

    manifest_path = (
        output_dir
        / f"market_price_forecasts_{date_tag}.manifest.json"
    )

    print("=" * 65)
    print("MANDIMITRA - FORECASTING INFERENCE")
    print("=" * 65)

    print("Data snapshot:", as_of_date)
    print("Feature file:", feature_path)
    print("Model archive:", MODEL_ARCHIVE)
    print("Mode:", "WRITE" if args.write else "DRY RUN")

    # --------------------------------------------------------
    # 1. Verify files and prevent accidental overwrites.
    # --------------------------------------------------------

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    if not MODEL_ARCHIVE.exists():
        raise FileNotFoundError(MODEL_ARCHIVE)

    if args.write and (
        output_path.exists() or manifest_path.exists()
    ):
        raise FileExistsError(
            "Forecast output already exists. "
            "Refusing to overwrite it."
        )

    # --------------------------------------------------------
    # 2. Load model manifest.
    # --------------------------------------------------------

    model_manifest = load_model_manifest()

    model_features = model_manifest["features"]

    categorical_features = (
        model_manifest["categorical_features"]
    )

    numeric_features = (
        model_manifest["numeric_features"]
    )

    calibration_alpha = float(
        model_manifest["calibration_alpha"]
    )

    print("\nMODEL METADATA VERIFIED")
    print("Model version:", model_manifest["model_version"])
    print("Training LightGBM version:", model_manifest["lightgbm_version"])
    print("Features:", len(model_features))
    print("Categorical features:", len(categorical_features))
    print("Numeric features:", len(numeric_features))
    print("Calibration alpha:", calibration_alpha)

    # --------------------------------------------------------
    # 3. Load feature data.
    # --------------------------------------------------------

    features = load_features(
        feature_path=feature_path,
        as_of_date=as_of_date,
        model_features=model_features,
    )

    print("\nFeature rows loaded:", f"{len(features):,}")
    print("Model features:", len(model_features))

    print("\nSelected tier counts:")
    print(
        features["Forecasting_Tier"]
        .value_counts()
        .to_string()
    )

    print("\n[1/3] Preparing horizon-specific forecasts...")

    # --------------------------------------------------------
    # 4. Generate all three horizons.
    # --------------------------------------------------------

    all_predictions = []
    horizon_summaries = {}

    with tempfile.TemporaryDirectory(
        prefix="mandimitra_inference_"
    ) as temporary_directory:

        temporary_directory = Path(
            temporary_directory
        )

        with zipfile.ZipFile(
            MODEL_ARCHIVE,
            "r",
        ) as archive:

            for horizon in EXPECTED_HORIZONS:

                result, summary = generate_horizon_forecasts(
                    features=features,
                    horizon=horizon,
                    as_of_date=as_of_date,
                    manifest=model_manifest,
                    archive=archive,
                    temporary_directory=temporary_directory,
                )

                all_predictions.append(result)

                horizon_summaries[str(horizon)] = summary

    if not all_predictions:
        raise ValueError(
            "No forecast outputs were generated."
        )

    # --------------------------------------------------------
    # 5. Combine and validate forecasts.
    # --------------------------------------------------------

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    duplicate_keys = (
        KEY_COLUMNS + ["Horizon_Days"]
    )

    if predictions.duplicated(
        duplicate_keys
    ).any():
        raise ValueError(
            "Duplicate series-horizon predictions found."
        )

    if predictions["Predicted_Price"].isna().any():
        raise ValueError(
            "Missing predicted prices found."
        )

    if not np.isfinite(
        predictions["Predicted_Price"].to_numpy(
            dtype="float64"
        )
    ).all():
        raise ValueError(
            "Non-finite predicted prices found."
        )

    if (
        predictions["Predicted_Price"] <= 0
    ).any():
        raise ValueError(
            "Non-positive predicted prices found."
        )

    if set(
        predictions["Horizon_Days"].unique()
    ) != set(EXPECTED_HORIZONS):
        raise ValueError(
            "Forecast output does not contain all three horizons."
        )

    if not (
        predictions["Target_Date"].dt.date > as_of_date
    ).all():
        raise ValueError(
            "Non-future target dates found in combined output."
        )

    print("\n[2/3] Forecast validation passed.")

    # --------------------------------------------------------
    # 6. Forecast counts and movement diagnostics.
    # --------------------------------------------------------

    print("\nFORECAST COUNTS")

    for horizon in EXPECTED_HORIZONS:

        count = int(
            (
                predictions["Horizon_Days"] == horizon
            ).sum()
        )

        print(
            f"{horizon}-day: {count:,}"
        )

    print(
        "\nTotal forecasts:",
        f"{len(predictions):,}",
    )

    unique_series = (
        predictions[KEY_COLUMNS]
        .drop_duplicates()
        .shape[0]
    )

    print(
        "Unique market series:",
        f"{unique_series:,}",
    )

    movement_audit = build_movement_audit(
        predictions
    )

    # --------------------------------------------------------
    # 7. Forecast preview.
    # --------------------------------------------------------

    preview_columns = [
        "Canonical_Commodity",
        "State",
        "Market",
        "Variety",
        "Forecasting_Tier",
        "Origin_Date",
        "Target_Date",
        "Horizon_Days",
        "Origin_Price",
        "Predicted_Price",
        "Estimated_Change_Percent",
        "Has_Unseen_Categories",
    ]

    print("\nFORECAST PREVIEW")

    print(
        predictions[preview_columns]
        .head(15)
        .to_string(index=False)
    )

    print("\n[3/3] Preparing output...")

    # --------------------------------------------------------
    # 8. Build output manifest.
    # --------------------------------------------------------

    output_manifest = {
        "project": "MandiMitra",
        "data_snapshot_date": str(as_of_date),
        "model_version": model_manifest["model_version"],
        "model_archive": MODEL_ARCHIVE.name,
        "target_definition": model_manifest[
            "target_definition"
        ],
        "prediction_reconstruction": model_manifest[
            "prediction_reconstruction"
        ],
        "calibration_alpha": calibration_alpha,
        "feature_count": len(model_features),
        "categorical_feature_count": len(
            categorical_features
        ),
        "numeric_feature_count": len(
            numeric_features
        ),
        "input_feature_rows": int(len(features)),
        "unique_market_series_with_forecasts": int(
            unique_series
        ),
        "total_forecasts": int(len(predictions)),
        "forecasts_by_horizon": horizon_summaries,
        "price_movement_audit": movement_audit,
        "unknown_category_policy": (
            "Unknown categorical values are converted to missing "
            "categories using each horizon model's saved vocabulary, "
            "consistent with Notebook 07."
        ),
        "target_date_policy": (
            "Only target dates strictly later than the data snapshot "
            "are included."
        ),
        "model_retrained": False,
        "output_file": output_path.name,
    }

    # --------------------------------------------------------
    # 9. Save only when explicitly requested.
    # --------------------------------------------------------

    if args.write:

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        predictions.to_parquet(
            output_path,
            index=False,
            compression="zstd",
        )

        with open(
            manifest_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                output_manifest,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # Read-back validation.
        saved = pd.read_parquet(
            output_path
        )

        if saved.shape != predictions.shape:
            raise ValueError(
                "Saved forecast dimensions do not match."
            )

        if saved.duplicated(
            duplicate_keys
        ).any():
            raise ValueError(
                "Duplicate predictions found after read-back."
            )

        if not np.isfinite(
            saved["Predicted_Price"].to_numpy(
                dtype="float64"
            )
        ).all():
            raise ValueError(
                "Invalid saved forecast prices."
            )

        if not (
            saved["Target_Date"].dt.date > as_of_date
        ).all():
            raise ValueError(
                "Saved output contains a non-future target date."
            )

        print("\nFORECASTS SAVED AND READ-BACK VALIDATED")
        print("Parquet:", output_path)
        print("Manifest:", manifest_path)

    else:

        print(
            "\nDRY RUN COMPLETE. No project files were written."
        )

        print(
            "Use --write only after reviewing these results."
        )

    print("\nINFERENCE BUILD COMPLETED.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(f"\nERROR: {exc}")
        raise
