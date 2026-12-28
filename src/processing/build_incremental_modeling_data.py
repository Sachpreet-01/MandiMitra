"""Build incremental source, canonical, and conflict-aware modelling data.

This module consumes the validated daily staging output created by
src.ingestion.sync_current_prices. It does not modify historical Parquet files.

Outputs (production mode):
  data/processed/current_price_sync/source_observations/<run_id>/<date>.parquet
  data/processed/current_price_sync/canonical_price_observations/<run_id>/<date>.parquet
  data/processed/modeling/daily_market_prices_conflict_aware_incremental/<run_id>/<date>.parquet
  data/processed/modeling/daily_market_prices_conflict_aware_incremental/processing_manifest.csv
  data/processed/modeling/active_market_prices.duckdb

Test mode writes to data/staging/current_price_sync_processing_test and does not
update the processing manifest or active database.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import uuid
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Any

import duckdb

from .publication import publish_file_set, recover_file_publication
from src.pipeline_lock import PipelineLockError, pipeline_lock


# -----------------------------------------------------------------------------
# Paths and source statuses
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INGESTION_DIR = ROOT / "data" / "staging" / "current_price_sync"
INGESTION_MANIFEST = INGESTION_DIR / "ingestion_manifest.csv"

HISTORICAL_MODEL_DIR = (
    ROOT
    / "data"
    / "processed"
    / "modeling"
    / "daily_market_prices_conflict_aware"
)

PROCESSED_ROOT = ROOT / "data" / "processed" / "current_price_sync"
SOURCE_ROOT = PROCESSED_ROOT / "source_observations"
CANONICAL_ROOT = PROCESSED_ROOT / "canonical_price_observations"

INCREMENTAL_MODEL_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "modeling"
    / "daily_market_prices_conflict_aware_incremental"
)
PROCESSING_MANIFEST = INCREMENTAL_MODEL_ROOT / "processing_manifest.csv"
ACTIVE_DB = ROOT / "data" / "processed" / "modeling" / "active_market_prices.duckdb"
ACTIVE_SUMMARY = ROOT / "data" / "processed" / "modeling" / "active_dataset_manifest.json"
PUBLICATION_JOURNAL = ACTIVE_DB.parent / ".processing_publication.journal.json"

TEST_ROOT = ROOT / "data" / "staging" / "current_price_sync_processing_test"

SUCCESS_INGESTION_STATUSES = {
    "VALIDATED",
    "VALIDATED_NO_PROJECT_ROWS",
    "NO_RECORDS_CONFIRMED",
    "ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED",
    "NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED",
}

SUCCESS_PROCESSING_STATUSES = {
    "PROCESSED",
    "PROCESSED_NO_PROJECT_ROWS",
}

SOURCE_NAME = "DATA_GOV_IN_HISTORICAL_VARIETY_WISE"
SOURCE_SYSTEM = "HISTORICAL_API"


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def sql_string(value: str | Path) -> str:
    """Safely quote a DuckDB SQL string literal."""
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def sql_file_list(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("Cannot create a SQL file list from no paths.")
    return "[" + ", ".join(sql_string(p.resolve()) for p in paths) + "]"


def atomic_replace(temp_path: Path, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.replace(final_path)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atomic_replace(temp, path)


def latest_manifest_by_date(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Keep the latest manifest row for each date, using retrieval timestamp."""
    latest: dict[str, dict[str, str]] = {}
    for row in rows:
        day = (row.get("Arrival_Date") or "").strip()
        if not day:
            continue
        prior = latest.get(day)
        timestamp = (row.get("Retrieved_At_UTC") or "")
        prior_timestamp = (prior or {}).get("Retrieved_At_UTC", "")
        if prior is None or timestamp >= prior_timestamp:
            latest[day] = row
    return latest


def validate_date_text(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid Arrival_Date in manifest: {value!r}") from exc


def identity_component(column: str, remove_punctuation: bool = False) -> str:
    """Match the identity normalization in build_historical_dataset.py."""
    base = (
        "regexp_replace("
        f"lower(trim(CAST({column} AS VARCHAR))), "
        "'[[:space:]]+', ' ', 'g')"
    )
    if not remove_punctuation:
        return f"NULLIF({base}, '')"

    punctuation_removed = (
        "regexp_replace("
        f"{base}, "
        r"'[^\p{L}\p{M}\p{N}]', '', 'g')"
    )
    return (
        "CASE "
        f"WHEN NULLIF({base}, '') IS NULL THEN NULL "
        f"WHEN {punctuation_removed} = '' THEN {base} "
        f"ELSE {punctuation_removed} END"
    )


def structured_hash(fields: list[tuple[str, str]]) -> str:
    packed = ", ".join(f"{name} := {expr}" for name, expr in fields)
    return f"sha256(to_json(struct_pack({packed})))"


def identity_hash(remove_punctuation: bool = False) -> str:
    fields = [
        ("commodity", "Canonical_Commodity"),
        ("state", "State"),
        ("district", "District"),
        ("market", "Market"),
        ("variety", "Variety"),
        ("grade", "Grade"),
    ]
    expressions = [
        (name, identity_component(column, remove_punctuation))
        for name, column in fields
    ]
    expressions.append(("arrival_date", "Arrival_Date"))
    return structured_hash(expressions)


def copy_query(con: duckdb.DuckDBPyConnection, query: str, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".tmp.parquet")
    if temp.exists():
        temp.unlink()
    con.execute(
        f"COPY ({query}) TO {sql_string(temp)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)"
    )
    if not temp.exists():
        raise RuntimeError(f"DuckDB did not create expected output: {temp}")
    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet({sql_string(temp)})"
    ).fetchone()[0]
    atomic_replace(temp, output)
    return int(row_count)


def get_staging_file(row: dict[str, str]) -> Path | None:
    raw = (row.get("Staging_Parquet_Path") or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def parquet_row_count(path: Path) -> int:
    """Count rows in a Parquet file without loading it into pandas."""
    con = duckdb.connect(database=":memory:")
    try:
        return int(
            con.execute(
                f"SELECT COUNT(*) FROM read_parquet({sql_string(path)})"
            ).fetchone()[0]
        )
    finally:
        con.close()


# -----------------------------------------------------------------------------
# Build source -> canonical -> modelling for one date
# -----------------------------------------------------------------------------

def build_one_date(
    con: duckdb.DuckDBPyConnection,
    day_text: str,
    staging_file: Path | None,
    expected_staging_rows: int,
    source_output: Path,
    canonical_output: Path,
    modelling_output: Path,
) -> dict[str, int]:
    """Transform a single staged date while preserving historical builder rules."""

    target_date = validate_date_text(day_text)
    # The historical builder only cross-source matches in the V1/API overlap,
    # which ended 2026-04-20. This incremental pipeline starts after that.
    if target_date <= date(2026, 4, 20):
        raise ValueError(
            f"{day_text} falls in the historical V1/API overlap. "
            "This incremental extension processor is only for dates after 2026-04-20."
        )

    if expected_staging_rows == 0:
        if staging_file and staging_file.exists():
            actual = con.execute(
                f"SELECT COUNT(*) FROM read_parquet({sql_string(staging_file)})"
            ).fetchone()[0]
            if int(actual) != 0:
                raise ValueError(
                    f"Manifest reports zero mapped rows for {day_text}, "
                    f"but staging Parquet contains {actual:,}."
                )
        return {
            "staging_rows": 0,
            "source_rows": 0,
            "canonical_rows": 0,
            "canonical_source_observation_sum": 0,
            "modelling_rows": 0,
            "ambiguous_rows": 0,
            "range_disagreement_rows": 0,
            "high_severity_rows": 0,
            "eligible_target_rows": 0,
        }

    if staging_file is None or not staging_file.is_file():
        raise FileNotFoundError(
            f"Manifest reports {expected_staging_rows:,} mapped rows for {day_text}, "
            "but the staging Parquet path is missing."
        )

    staging_sql = sql_string(staging_file)
    con.execute("DROP VIEW IF EXISTS stage_raw")
    con.execute(
        f"CREATE TEMP VIEW stage_raw AS SELECT * FROM read_parquet({staging_sql})"
    )

    required = {
        "Canonical_Commodity", "Source_Commodity", "State", "District", "Market",
        "Variety", "Grade", "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price",
        "Commodity_Code", "Source_API", "Source_Resource_ID", "Retrieved_At_UTC",
        "Source_Record_Hash", "Source_System", "Source_Name", "Source_Run_ID",
        "Source_File_Row_Number", "Source_File",
    }
    actual_columns = {
        row[0] for row in con.execute("DESCRIBE SELECT * FROM stage_raw").fetchall()
    }
    missing = sorted(required - actual_columns)
    if missing:
        raise ValueError(
            f"Staging file {staging_file} is missing columns: {', '.join(missing)}"
        )

    staged_stats = con.execute(
        """
        SELECT
            COUNT(*) AS rows,
            COUNT(*) FILTER (WHERE TRY_CAST(Arrival_Date AS DATE) IS NULL) AS bad_dates,
            COUNT(*) FILTER (WHERE TRY_CAST(Arrival_Date AS DATE) <> ?) AS wrong_dates,
            COUNT(*) FILTER (WHERE Source_System <> 'HISTORICAL_API') AS wrong_system,
            COUNT(*) FILTER (WHERE Source_Name <> ?) AS wrong_source,
            COUNT(*) FILTER (WHERE Source_File IS NULL OR trim(Source_File) = '') AS missing_source_file,
            COUNT(*) FILTER (WHERE Source_File_Row_Number IS NULL) AS missing_row_number,
            COUNT(DISTINCT Canonical_Commodity) AS commodities
        FROM stage_raw
        """,
        [target_date, SOURCE_NAME],
    ).fetchone()
    (
        staging_rows, bad_dates, wrong_dates, wrong_system, wrong_source,
        missing_source_file, missing_row_number, commodity_count,
    ) = staged_stats

    if int(staging_rows) != expected_staging_rows:
        raise ValueError(
            f"Staging/manifest count mismatch for {day_text}: "
            f"manifest={expected_staging_rows:,}, file={staging_rows:,}."
        )
    for label, count in [
        ("invalid dates", bad_dates),
        ("wrong dates", wrong_dates),
        ("wrong source system", wrong_system),
        ("wrong source name", wrong_source),
        ("missing source file", missing_source_file),
        ("missing source row number", missing_row_number),
    ]:
        if int(count):
            raise ValueError(f"{day_text} staging validation failed: {count:,} {label}.")

    if int(commodity_count) > 45:
        raise ValueError(
            f"{day_text} contains {commodity_count} commodities, more than the approved 45."
        )

    # Source observation construction follows the historical builder. Since
    # these dates are outside the V1/API overlap, identities remain source-local.
    strict_identity = identity_hash(False)
    punctuation_identity = identity_hash(True)
    complete_identity = """(
        Canonical_Commodity IS NOT NULL AND trim(CAST(Canonical_Commodity AS VARCHAR)) <> ''
        AND State IS NOT NULL AND trim(CAST(State AS VARCHAR)) <> ''
        AND District IS NOT NULL AND trim(CAST(District AS VARCHAR)) <> ''
        AND Market IS NOT NULL AND trim(CAST(Market AS VARCHAR)) <> ''
        AND Variety IS NOT NULL AND trim(CAST(Variety AS VARCHAR)) <> ''
        AND Grade IS NOT NULL AND trim(CAST(Grade AS VARCHAR)) <> ''
        AND Arrival_Date IS NOT NULL
    )"""

    observation_id = structured_hash([
        ("source_system", "u.Source_System"),
        ("source_name", "u.Source_Name"),
        ("source_file", "u.Source_File"),
        ("source_file_row_number", "u.Source_File_Row_Number"),
    ])
    price_tuple_hash = structured_hash([
        ("min_price", "round(Min_Price, 6)"),
        ("max_price", "round(Max_Price, 6)"),
        ("modal_price", "round(Modal_Price, 6)"),
    ])

    canonical_local_identity = structured_hash([
        ("link_type", "'SOURCE_LOCAL'"),
        ("source_system", "k.Source_System"),
        ("source_name", "k.Source_Name"),
        ("strict_identity_key", "k.Strict_Identity_Key"),
    ])
    incomplete_identity = structured_hash([
        ("link_type", "'OBSERVATION_LOCAL'"),
        ("observation_id", "k.Observation_ID"),
    ])
    canonical_record_hash = structured_hash([
        ("canonical_identity_id", "Canonical_Identity_ID"),
        ("price_tuple_key", "Price_Tuple_Key"),
    ])
    individual_record_hash = structured_hash([
        ("observation_id", "Observation_ID"),
    ])

    source_query = f"""
        WITH normalized AS (
            SELECT
                CAST(Source_System AS VARCHAR) AS Source_System,
                CAST(Source_Name AS VARCHAR) AS Source_Name,
                CAST(Canonical_Commodity AS VARCHAR) AS Canonical_Commodity,
                CAST(Source_Commodity AS VARCHAR) AS Source_Commodity,
                CAST(State AS VARCHAR) AS State,
                CAST(District AS VARCHAR) AS District,
                CAST(Market AS VARCHAR) AS Market,
                CAST(Variety AS VARCHAR) AS Variety,
                CAST(Grade AS VARCHAR) AS Grade,
                TRY_CAST(Arrival_Date AS DATE) AS Arrival_Date,
                TRY_CAST(Min_Price AS DOUBLE) AS Min_Price,
                TRY_CAST(Max_Price AS DOUBLE) AS Max_Price,
                TRY_CAST(Modal_Price AS DOUBLE) AS Modal_Price,
                CAST(Commodity_Code AS VARCHAR) AS Commodity_Code,
                CAST(Source_API AS VARCHAR) AS Source_API,
                CAST(Source_Resource_ID AS VARCHAR) AS Source_Resource_ID,
                CAST(Retrieved_At_UTC AS VARCHAR) AS Retrieved_At_UTC,
                CAST(Source_File AS VARCHAR) AS Source_File,
                CAST(Source_Run_ID AS VARCHAR) AS Source_Run_ID,
                TRY_CAST(Source_File_Row_Number AS BIGINT) AS Source_File_Row_Number,
                CAST(Source_Record_Hash AS VARCHAR) AS Source_Record_Hash,
                CAST(NULL AS BOOLEAN) AS V1_Is_Forecast_Eligible,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Missing_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Negative_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Zero_Range_Positive_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Modal_Outside_Range,
                CAST(NULL AS VARCHAR) AS V1_Quality_Flags_JSON
            FROM stage_raw
        ),
        keyed AS (
            SELECT
                u.*,
                {strict_identity} AS Strict_Identity_Key,
                {punctuation_identity} AS Punctuation_Identity_Key,
                {complete_identity} AS Identity_Complete,
                COALESCE(
                    Min_Price IS NOT NULL AND Max_Price IS NOT NULL AND Modal_Price IS NOT NULL
                    AND isfinite(Min_Price) AND isfinite(Max_Price) AND isfinite(Modal_Price),
                    FALSE
                ) AS Has_Complete_Price_Tuple,
                COALESCE(
                    Min_Price IS NOT NULL AND Max_Price IS NOT NULL AND Modal_Price IS NOT NULL
                    AND isfinite(Min_Price) AND isfinite(Max_Price) AND isfinite(Modal_Price)
                    AND Min_Price > 0 AND Max_Price > 0 AND Modal_Price > 0
                    AND Min_Price <= Max_Price
                    AND Modal_Price >= Min_Price AND Modal_Price <= Max_Price,
                    FALSE
                ) AS Price_Evidence_Eligible,
                {observation_id} AS Observation_ID
            FROM normalized u
        ),
        with_price_key AS (
            SELECT
                *,
                CASE WHEN Price_Evidence_Eligible
                     THEN {price_tuple_hash}
                     ELSE NULL END AS Price_Tuple_Key
            FROM keyed
        ),
        linked AS (
            SELECT
                k.*,
                CASE WHEN NOT k.Identity_Complete
                     THEN 'INCOMPLETE_IDENTITY'
                     ELSE 'SOURCE_ONLY_IDENTITY' END AS Cross_Source_Link_Status,
                CASE WHEN NOT k.Identity_Complete
                     THEN {incomplete_identity}
                     ELSE {canonical_local_identity} END AS Canonical_Identity_ID
            FROM with_price_key k
        )
        SELECT
            *,
            CASE WHEN Identity_Complete AND Price_Evidence_Eligible
                 THEN {canonical_record_hash}
                 ELSE {individual_record_hash} END AS Canonical_Record_ID,
            CAST(year(Arrival_Date) AS INTEGER) AS partition_year,
            CAST(month(Arrival_Date) AS INTEGER) AS partition_month
        FROM linked
    """

    source_rows = copy_query(con, source_query, source_output)
    if source_rows != expected_staging_rows:
        raise AssertionError(
            f"Source-observation count mismatch for {day_text}: "
            f"expected {expected_staging_rows:,}, wrote {source_rows:,}."
        )

    source_sql = sql_string(source_output)
    source_id_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT Observation_ID) AS distinct_ids,
            COUNT(*) FILTER (WHERE Observation_ID IS NULL) AS null_ids
        FROM read_parquet({source_sql})
        """
    ).fetchone()
    if int(source_id_stats[0]) != int(source_id_stats[1]) or int(source_id_stats[2]) != 0:
        raise AssertionError(f"Observation_ID uniqueness failed for {day_text}.")

    # Canonical aggregation is the same as the historical builder. Eligible
    # identical identity/price tuples are grouped; ineligible observations
    # retain observation-local Canonical_Record_ID values.
    canonical_query = f"""
        WITH aggregated AS (
            SELECT
                Canonical_Record_ID,
                Canonical_Identity_ID,
                Arrival_Date,
                MIN(Canonical_Commodity) AS Canonical_Commodity,
                CAST(MIN(round(Min_Price, 6)) AS DOUBLE) AS Min_Price,
                CAST(MIN(round(Max_Price, 6)) AS DOUBLE) AS Max_Price,
                CAST(MIN(round(Modal_Price, 6)) AS DOUBLE) AS Modal_Price,
                MIN(Price_Tuple_Key) AS Price_Tuple_Key,
                MIN(State) AS State,
                MIN(District) AS District,
                MIN(Market) AS Market,
                MIN(Variety) AS Variety,
                MIN(Grade) AS Grade,
                string_agg(DISTINCT State, ' || ' ORDER BY State) AS State_Label_Variants,
                string_agg(DISTINCT District, ' || ' ORDER BY District) AS District_Label_Variants,
                string_agg(DISTINCT Market, ' || ' ORDER BY Market) AS Market_Label_Variants,
                string_agg(DISTINCT Variety, ' || ' ORDER BY Variety) AS Variety_Label_Variants,
                string_agg(DISTINCT Grade, ' || ' ORDER BY Grade) AS Grade_Label_Variants,
                string_agg(DISTINCT Cross_Source_Link_Status, '; ' ORDER BY Cross_Source_Link_Status)
                    AS Cross_Source_Link_Status,
                COUNT(*) AS Source_Observation_Count,
                SUM(CASE WHEN Source_System = 'V1' THEN 1 ELSE 0 END) AS V1_Observation_Count,
                SUM(CASE WHEN Source_System = 'HISTORICAL_API' THEN 1 ELSE 0 END)
                    AS Historical_API_Observation_Count,
                SUM(CASE WHEN V1_Is_Forecast_Eligible IS TRUE THEN 1 ELSE 0 END)
                    AS V1_Forecast_Eligible_Observation_Count,
                CAST(MAX(CASE WHEN Source_System = 'V1' THEN 1 ELSE 0 END) AS BOOLEAN)
                    AS Has_V1_Source,
                CAST(MAX(CASE WHEN Source_System = 'HISTORICAL_API' THEN 1 ELSE 0 END) AS BOOLEAN)
                    AS Has_Historical_API_Source,
                CAST(MAX(CASE WHEN Source_Name = 'DATA_GOV_IN_HISTORICAL_VARIETY_WISE_ONION_PILOT'
                              THEN 1 ELSE 0 END) AS BOOLEAN) AS Has_Onion_Pilot_Source,
                CAST(MAX(CASE WHEN Source_Name = '{SOURCE_NAME}' THEN 1 ELSE 0 END) AS BOOLEAN)
                    AS Has_Regular_Historical_API_Source,
                bool_and(Identity_Complete) AS Identity_Complete,
                bool_and(Has_Complete_Price_Tuple) AS Has_Complete_Price_Tuple,
                bool_and(Price_Evidence_Eligible) AS Price_Evidence_Eligible
            FROM read_parquet({source_sql})
            GROUP BY Canonical_Record_ID, Canonical_Identity_ID, Arrival_Date
        )
        SELECT
            *,
            (CAST(Has_V1_Source AS INTEGER) + CAST(Has_Historical_API_Source AS INTEGER))
                AS Source_System_Count,
            (CAST(Has_V1_Source AS INTEGER) + CAST(Has_Onion_Pilot_Source AS INTEGER)
             + CAST(Has_Regular_Historical_API_Source AS INTEGER)) AS Source_Dataset_Count,
            concat_ws('; ',
                CASE WHEN Has_V1_Source THEN 'V1' END,
                CASE WHEN Has_Historical_API_Source THEN 'HISTORICAL_API' END
            ) AS Source_Systems,
            concat_ws('; ',
                CASE WHEN Has_V1_Source THEN 'V1_CLEANED_KAGGLE_AGMARKNET' END,
                CASE WHEN Has_Onion_Pilot_Source THEN 'HISTORICAL_API_ONION_PILOT' END,
                CASE WHEN Has_Regular_Historical_API_Source THEN 'HISTORICAL_API_DAILY_FILES' END
            ) AS Source_Datasets
        FROM aggregated
    """

    canonical_rows = copy_query(con, canonical_query, canonical_output)
    canonical_sql = sql_string(canonical_output)
    canonical_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS canonical_rows,
            COUNT(DISTINCT Canonical_Record_ID) AS distinct_record_ids,
            COALESCE(SUM(Source_Observation_Count), 0) AS source_sum
        FROM read_parquet({canonical_sql})
        """
    ).fetchone()
    if int(canonical_stats[0]) != int(canonical_stats[1]):
        raise AssertionError(f"Canonical_Record_ID uniqueness failed for {day_text}.")
    if int(canonical_stats[2]) != expected_staging_rows:
        raise AssertionError(
            f"Canonical source-count conservation failed for {day_text}: "
            f"expected {expected_staging_rows:,}, represented {canonical_stats[2]:,}."
        )

    # Conflict-aware modelling aggregation copied from Notebook 02.
    modelling_query = f"""
        WITH daily AS (
            SELECT
                Canonical_Commodity,
                State,
                District,
                Market,
                Variety,
                Grade,
                Arrival_Date,
                COUNT(*) AS Eligible_Canonical_Record_Count,
                COUNT(DISTINCT (Min_Price, Max_Price, Modal_Price))
                    AS Distinct_Complete_Price_Tuple_Count,
                COUNT(DISTINCT Modal_Price) AS Distinct_Modal_Price_Count,
                MEDIAN(Min_Price) AS Min_Price,
                MEDIAN(Max_Price) AS Max_Price,
                MIN(Modal_Price) AS Lowest_Variant_Modal_Price,
                MAX(Modal_Price) AS Highest_Variant_Modal_Price,
                CAST(COALESCE(SUM(Source_Observation_Count), 0) AS BIGINT)
                    AS Source_Observation_Count,
                CAST(COALESCE(SUM(V1_Observation_Count), 0) AS BIGINT)
                    AS V1_Observation_Count,
                CAST(COALESCE(SUM(Historical_API_Observation_Count), 0) AS BIGINT)
                    AS Historical_API_Observation_Count,
                MAX(CASE WHEN Has_V1_Source THEN 1 ELSE 0 END) = 1 AS Has_V1_Source,
                MAX(CASE WHEN Has_Historical_API_Source THEN 1 ELSE 0 END) = 1
                    AS Has_Historical_API_Source
            FROM read_parquet({canonical_sql})
            WHERE Identity_Complete = TRUE
              AND Has_Complete_Price_Tuple = TRUE
              AND Price_Evidence_Eligible = TRUE
              AND Modal_Price IS NOT NULL
              AND ISFINITE(Modal_Price)
              AND Modal_Price > 0
            GROUP BY
                Canonical_Commodity, State, District, Market, Variety, Grade, Arrival_Date
        )
        SELECT
            *,
            CASE WHEN Distinct_Modal_Price_Count = 1
                 THEN Lowest_Variant_Modal_Price ELSE NULL END AS Modal_Price,
            Distinct_Modal_Price_Count > 1 AS Has_Modal_Price_Conflict,
            (Distinct_Complete_Price_Tuple_Count > 1
             AND Distinct_Modal_Price_Count = 1) AS Has_Range_Disagreement,
            (Distinct_Modal_Price_Count > 1
             AND Highest_Variant_Modal_Price
                 / NULLIF(Lowest_Variant_Modal_Price, 0) >= 10)
                AS Has_High_Severity_Price_Conflict,
            Distinct_Modal_Price_Count = 1 AS Forecast_Target_Eligible,
            CASE
                WHEN Distinct_Modal_Price_Count > 1 THEN 'AMBIGUOUS_MODAL_PRICE'
                WHEN Distinct_Complete_Price_Tuple_Count > 1
                    THEN 'SAME_MODAL_RANGE_DISAGREEMENT'
                ELSE 'SINGLE_PRICE_TUPLE'
            END AS Price_Quality_Status
        FROM daily
    """

    modelling_rows = copy_query(con, modelling_query, modelling_output)
    modelling_sql = sql_string(modelling_output)
    modelling_checks = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(*) FILTER (WHERE Has_Modal_Price_Conflict) AS ambiguous_rows,
            COUNT(*) FILTER (WHERE Has_Modal_Price_Conflict AND Modal_Price IS NOT NULL)
                AS invalid_ambiguous,
            COUNT(*) FILTER (
                WHERE Forecast_Target_Eligible
                  AND (Modal_Price IS NULL OR NOT ISFINITE(Modal_Price) OR Modal_Price <= 0)
            ) AS invalid_eligible,
            COUNT(*) FILTER (WHERE Has_Range_Disagreement) AS range_disagreements,
            COUNT(*) FILTER (WHERE Has_High_Severity_Price_Conflict) AS high_severity,
            COUNT(*) FILTER (WHERE Forecast_Target_Eligible) AS eligible_targets
        FROM read_parquet({modelling_sql})
        """
    ).fetchone()
    (
        model_count, ambiguous_rows, invalid_ambiguous, invalid_eligible,
        range_disagreements, high_severity, eligible_targets,
    ) = modelling_checks
    if int(invalid_ambiguous) or int(invalid_eligible):
        raise AssertionError(f"Conflict-aware target validation failed for {day_text}.")

    # One row per market-series/date is a core modelling grain constraint.
    duplicate_daily_groups = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT Canonical_Commodity, State, District, Market, Variety, Grade, Arrival_Date
            FROM read_parquet({modelling_sql})
            GROUP BY ALL
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    if int(duplicate_daily_groups):
        raise AssertionError(f"Duplicate modelling market-date groups found for {day_text}.")

    return {
        "staging_rows": int(staging_rows),
        "source_rows": int(source_rows),
        "canonical_rows": int(canonical_rows),
        "canonical_source_observation_sum": int(canonical_stats[2]),
        "modelling_rows": int(model_count),
        "ambiguous_rows": int(ambiguous_rows),
        "range_disagreement_rows": int(range_disagreements),
        "high_severity_rows": int(high_severity),
        "eligible_target_rows": int(eligible_targets),
    }


# -----------------------------------------------------------------------------
# Active dataset view
# -----------------------------------------------------------------------------

def build_active_database(
    processed_rows: list[dict[str, str]],
) -> tuple[Path, dict[str, Any]]:
    """
    Prepare and validate a temporary active database.

    The caller is responsible for publishing the returned database together
    with the processing manifest and active dataset summary.
    """
    historical_files = sorted(HISTORICAL_MODEL_DIR.glob("*.parquet"))

    if not historical_files:
        raise FileNotFoundError(
            f"No historical conflict-aware modelling Parquet files found in {HISTORICAL_MODEL_DIR}"
        )

    valid_rows = [
        row for row in processed_rows
        if row.get("Status") in SUCCESS_PROCESSING_STATUSES
    ]

    refreshed_dates = sorted({
        row["Arrival_Date"] for row in valid_rows
    })

    incremental_files = sorted({
        Path(row["Modelling_Parquet_Path"])
        for row in valid_rows
        if (row.get("Modelling_Parquet_Path") or "").strip()
        and Path(row["Modelling_Parquet_Path"]).is_file()
    })

    for row in valid_rows:
        expected = int(row.get("Modelling_Rows") or 0)
        raw_path = (row.get("Modelling_Parquet_Path") or "").strip()

        if expected > 0 and (not raw_path or not Path(raw_path).is_file()):
            raise FileNotFoundError(
                f"Processed manifest expects {expected:,} modelling rows for "
                f"{row['Arrival_Date']}, but its Parquet file is missing."
            )

    ACTIVE_DB.parent.mkdir(parents=True, exist_ok=True)

    temp_db = ACTIVE_DB.with_name(
        f"{ACTIVE_DB.stem}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.tmp.duckdb"
    )

    temp_db.unlink(missing_ok=True)

    con = duckdb.connect(str(temp_db))
    con.execute("SET threads = 1")

    try:
        con.execute(
            "CREATE TABLE active_refreshed_dates (Arrival_Date DATE PRIMARY KEY)"
        )

        if refreshed_dates:
            con.executemany(
                "INSERT INTO active_refreshed_dates VALUES (?)",
                [(validate_date_text(value),) for value in refreshed_dates],
            )

        historical_sql = sql_file_list(historical_files)

        historical_select = f"""
            SELECT *
            FROM read_parquet({historical_sql}, union_by_name = TRUE)
            WHERE CAST(Arrival_Date AS DATE) NOT IN (
                SELECT Arrival_Date FROM active_refreshed_dates
            )
        """

        if incremental_files:
            incremental_sql = sql_file_list(incremental_files)

            combined_query = (
                historical_select
                + "\nUNION ALL BY NAME\n"
                + f"SELECT * FROM read_parquet({incremental_sql}, union_by_name = TRUE)"
            )
        else:
            combined_query = historical_select

        con.execute(
            "CREATE VIEW active_daily_market_prices AS " + combined_query
        )

        # Reconcile the refreshed dates without scanning the entire
        # historical dataset on every incremental update.
        actual_by_date = con.execute(
            """
            SELECT CAST(Arrival_Date AS DATE) AS Arrival_Date, COUNT(*) AS Rows
            FROM active_daily_market_prices
            WHERE CAST(Arrival_Date AS DATE) IN (
                SELECT Arrival_Date FROM active_refreshed_dates
            )
            GROUP BY 1
            """
        ).fetchall()

        actual_counts = {
            day.isoformat(): int(count)
            for day, count in actual_by_date
        }

        errors = []

        for row in valid_rows:
            expected = int(row.get("Modelling_Rows") or 0)
            actual = actual_counts.get(row["Arrival_Date"], 0)

            if actual != expected:
                errors.append((row["Arrival_Date"], expected, actual))

        if errors:
            raise AssertionError(
                "Active view does not reconcile on refreshed dates: "
                + "; ".join(
                    f"{day}: expected {expected:,}, got {actual:,}"
                    for day, expected, actual in errors
                )
            )

        summary = {
            "database": str(ACTIVE_DB),
            "view": "active_daily_market_prices",
            "historical_parquet_file_count": len(historical_files),
            "incremental_parquet_file_count": len(incremental_files),
            "refreshed_dates": refreshed_dates,
            "refreshed_date_count": len(refreshed_dates),
            "replacement_date_validation": "PASSED",
            "historical_files_modified": False,
        }

    except Exception:
        con.close()
        temp_db.unlink(missing_ok=True)
        raise

    else:
        con.close()

    return temp_db, summary


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build incremental conflict-aware MandiMitra modelling data."
    )
    parser.add_argument(
        "--test-date",
        help="Process one date into an isolated test directory; do not update production or active DB.",
    )
    parser.add_argument(
        "--ingestion-run-id",
        help=(
            "Process only successful dates retrieved in this ingestion batch. "
            "Used by the daily orchestrator to avoid rebuilding older dates."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and input files and print the planned dates without writing outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.test_date and args.ingestion_run_id:
        raise ValueError("Use either --test-date or --ingestion-run-id, not both.")
    if args.ingestion_run_id and not args.ingestion_run_id.strip():
        raise ValueError("--ingestion-run-id cannot be empty.")
    if not args.dry_run and PUBLICATION_JOURNAL.is_file():
        print("\nRecovering an interrupted processing publication...")
        recover_file_publication(PUBLICATION_JOURNAL)

    if not INGESTION_MANIFEST.is_file():
        raise FileNotFoundError(INGESTION_MANIFEST)
    if not HISTORICAL_MODEL_DIR.is_dir():
        raise FileNotFoundError(HISTORICAL_MODEL_DIR)

    manifest_rows = read_csv_dicts(INGESTION_MANIFEST)
    latest = latest_manifest_by_date(manifest_rows)
    selected = []
    skipped = []

    for day_text, row in sorted(latest.items()):
        validate_date_text(day_text)
        status = (row.get("Status") or "").strip()
        if status not in SUCCESS_INGESTION_STATUSES:
            skipped.append((day_text, status))
            continue
        mapped_rows = int(float(row.get("Mapped_Target_Rows") or 0))
        staging_file = get_staging_file(row)

        # When the API returns zero project rows but the downloader explicitly
        # retains the previous good snapshot, process the rows actually present
        # in that retained Parquet file rather than treating the date as empty.
        retained_statuses = {
            "ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED",
            "NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED",
        }
        if status in retained_statuses:
            if staging_file is None or not staging_file.is_file():
                raise FileNotFoundError(
                    f"{day_text} is marked as retaining a previous snapshot, "
                    f"but its staging Parquet file is missing: {staging_file}"
                )
            effective_rows = parquet_row_count(staging_file)
        else:
            effective_rows = mapped_rows

        if effective_rows > 0 and (staging_file is None or not staging_file.is_file()):
            raise FileNotFoundError(
                f"Successful ingestion date {day_text} reports {effective_rows:,} staged rows, "
                f"but its staging file is missing: {staging_file}"
            )
        selected.append((day_text, row, effective_rows, staging_file))

    if args.ingestion_run_id:
        requested_run_id = args.ingestion_run_id.strip()
        selected = [
            item for item in selected
            if (item[1].get("Source_Run_ID") or "").strip() == requested_run_id
        ]
        if not selected:
            raise ValueError(
                f"No successfully ingested dates found for Source_Run_ID "
                f"{requested_run_id!r}. Check the ingestion manifest."
            )

    if args.test_date:
        requested = validate_date_text(args.test_date).isoformat()
        matches = [item for item in selected if item[0] == requested]
        if not matches:
            raise ValueError(
                f"Test date {requested} is not a successfully ingested date in the manifest."
            )
        selected = matches

    if not selected:
        raise RuntimeError("No successfully ingested dates are available to process.")

    print("=" * 76)
    print("MANDIMITRA 2.0 - INCREMENTAL CONFLICT-AWARE MODELLING BUILD")
    print("=" * 76)
    print("Ingestion manifest:", INGESTION_MANIFEST)
    if args.ingestion_run_id:
        print("Selected ingestion run ID:", args.ingestion_run_id.strip())
    print("Selected dates:", len(selected))
    print("Skipped non-successful manifest dates:", len(skipped))
    for day_text, row, mapped_rows, staging_file in selected:
        print(
            f"  {day_text} | status={row.get('Status')} | "
            f"staged_rows={mapped_rows:,} | file={staging_file if staging_file else 'NO ROWS'}"
        )
    if skipped:
        print("Skipped dates:")
        for day_text, status in skipped:
            print(f"  {day_text}: {status}")

    if args.dry_run:
        print("\nDRY RUN: no files or databases were written.")
        return 0

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "_" + uuid.uuid4().hex
    )
    test_mode = bool(args.test_date)
    if test_mode:
        run_root = TEST_ROOT / run_id
        source_dir = run_root / "source_observations"
        canonical_dir = run_root / "canonical_price_observations"
        model_dir = run_root / "daily_market_prices_conflict_aware_incremental"
    else:
        source_dir = SOURCE_ROOT / run_id
        canonical_dir = CANONICAL_ROOT / run_id
        model_dir = INCREMENTAL_MODEL_ROOT / run_id

    source_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute("SET threads = 1")
    con.execute("SET preserve_insertion_order = false")

    new_rows: list[dict[str, Any]] = []
    try:
        for index, (day_text, ingestion_row, mapped_rows, staging_file) in enumerate(selected, start=1):
            source_output = source_dir / f"{day_text}.parquet"
            canonical_output = canonical_dir / f"{day_text}.parquet"
            modelling_output = model_dir / f"{day_text}.parquet"

            print(f"\n[{index}/{len(selected)}] Processing {day_text} ...", flush=True)
            if mapped_rows == 0:
                # No Parquet data files are required for a confirmed zero-row date.
                metrics = {
                    "staging_rows": 0,
                    "source_rows": 0,
                    "canonical_rows": 0,
                    "canonical_source_observation_sum": 0,
                    "modelling_rows": 0,
                    "ambiguous_rows": 0,
                    "range_disagreement_rows": 0,
                    "high_severity_rows": 0,
                    "eligible_target_rows": 0,
                }
                status = "PROCESSED_NO_PROJECT_ROWS"
            else:
                metrics = build_one_date(
                    con=con,
                    day_text=day_text,
                    staging_file=staging_file,
                    expected_staging_rows=mapped_rows,
                    source_output=source_output,
                    canonical_output=canonical_output,
                    modelling_output=modelling_output,
                )
                status = "PROCESSED"

            new_rows.append({
                "Arrival_Date": day_text,
                "Status": status,
                "Source_Run_ID": ingestion_row.get("Source_Run_ID", ""),
                "Mapping_SHA256": ingestion_row.get("Mapping_SHA256", ""),
                "Ingestion_Status": ingestion_row.get("Status", ""),
                "Staging_Rows": metrics["staging_rows"],
                "Source_Observation_Rows": metrics["source_rows"],
                "Canonical_Rows": metrics["canonical_rows"],
                "Canonical_Source_Observation_Sum": metrics["canonical_source_observation_sum"],
                "Modelling_Rows": metrics["modelling_rows"],
                "Ambiguous_Target_Rows": metrics["ambiguous_rows"],
                "Range_Disagreement_Rows": metrics["range_disagreement_rows"],
                "High_Severity_Conflict_Rows": metrics["high_severity_rows"],
                "Eligible_Target_Rows": metrics["eligible_target_rows"],
                "Source_Parquet_Path": str(source_output.resolve()) if mapped_rows else "",
                "Canonical_Parquet_Path": str(canonical_output.resolve()) if mapped_rows else "",
                "Modelling_Parquet_Path": str(modelling_output.resolve()) if mapped_rows else "",
                "Processed_At_UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "Run_ID": run_id,
            })
            print(
                f"  Source: {metrics['source_rows']:,} | "
                f"Canonical: {metrics['canonical_rows']:,} | "
                f"Model: {metrics['modelling_rows']:,} | "
                f"Eligible targets: {metrics['eligible_target_rows']:,}"
            )

    finally:
        con.close()

    if test_mode:
        print("\n" + "=" * 76)
        print("ISOLATED TEST BUILD COMPLETED")
        print("=" * 76)
        print("Test outputs:", run_root)
        print("Production processing manifest was not changed.")
        print("Active modelling database was not changed.")
        return 0

    # Preserve prior processed dates not present in the latest ingestion manifest.
    existing_by_date: dict[str, dict[str, str]] = {}

    if PROCESSING_MANIFEST.is_file():
        for row in read_csv_dicts(PROCESSING_MANIFEST):
            day_text = (row.get("Arrival_Date") or "").strip()

            if day_text:
                existing_by_date[day_text] = row

    for row in new_rows:
        existing_by_date[row["Arrival_Date"]] = {
            k: str(v) for k, v in row.items()
        }

    fieldnames = [
        "Arrival_Date", "Status", "Source_Run_ID", "Mapping_SHA256", "Ingestion_Status",
        "Staging_Rows", "Source_Observation_Rows", "Canonical_Rows",
        "Canonical_Source_Observation_Sum", "Modelling_Rows", "Ambiguous_Target_Rows",
        "Range_Disagreement_Rows", "High_Severity_Conflict_Rows", "Eligible_Target_Rows",
        "Source_Parquet_Path", "Canonical_Parquet_Path", "Modelling_Parquet_Path",
        "Processed_At_UTC", "Run_ID",
    ]

    final_manifest_rows = [
        existing_by_date[k] for k in sorted(existing_by_date)
    ]

    publication_tag = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    staged_manifest = PROCESSING_MANIFEST.with_name(
        f".{PROCESSING_MANIFEST.name}.{publication_tag}.staged"
    )

    staged_summary = ACTIVE_SUMMARY.with_name(
        f".{ACTIVE_SUMMARY.name}.{publication_tag}.staged"
    )

    staged_database: Path | None = None

    try:
        # Prepare and validate the temporary database first.
        staged_database, active_summary = build_active_database(
            final_manifest_rows
        )

        # Prepare the two accompanying files without publishing them.
        write_csv_atomic(
            staged_manifest,
            final_manifest_rows,
            fieldnames,
        )

        staged_summary.write_text(
            json.dumps(active_summary, indent=2),
            encoding="utf-8",
        )

        def validate_published_state() -> None:
            """Verify the complete published file set."""
            published_manifest = read_csv_dicts(PROCESSING_MANIFEST)

            if len(published_manifest) != len(final_manifest_rows):
                raise RuntimeError(
                    "Published processing manifest row count does not match."
                )

            for expected, actual in zip(
                final_manifest_rows,
                published_manifest,
            ):
                for field in fieldnames:
                    if (expected.get(field) or "") != (actual.get(field) or ""):
                        raise RuntimeError(
                            f"Published processing manifest mismatch in {field}."
                        )

            published_summary = json.loads(
                ACTIVE_SUMMARY.read_text(encoding="utf-8")
            )

            if published_summary != active_summary:
                raise RuntimeError(
                    "Published active dataset summary does not match."
                )

            connection = duckdb.connect(
                str(ACTIVE_DB),
                read_only=True,
            )

            try:
                connection.execute(
                    "SELECT * FROM active_daily_market_prices LIMIT 0"
                )

                valid_published_rows = [
                    row for row in final_manifest_rows
                    if row.get("Status") in SUCCESS_PROCESSING_STATUSES
                ]

                refreshed = sorted({
                    row["Arrival_Date"]
                    for row in valid_published_rows
                })

                if refreshed:
                    placeholders = ", ".join("?" for _ in refreshed)

                    query = f"""
                        SELECT
                            CAST(Arrival_Date AS DATE) AS Arrival_Date,
                            COUNT(*) AS Rows
                        FROM active_daily_market_prices
                        WHERE CAST(Arrival_Date AS DATE) IN ({placeholders})
                        GROUP BY 1
                    """

                    actual_rows = connection.execute(
                        query,
                        [validate_date_text(value) for value in refreshed],
                    ).fetchall()

                    actual_counts = {
                        day.isoformat(): int(count)
                        for day, count in actual_rows
                    }

                    for row in valid_published_rows:
                        expected = int(row.get("Modelling_Rows") or 0)
                        actual = actual_counts.get(row["Arrival_Date"], 0)

                        if actual != expected:
                            raise RuntimeError(
                                "Published database row count mismatch for "
                                f"{row['Arrival_Date']}: "
                                f"expected {expected:,}, got {actual:,}."
                            )

            finally:
                connection.close()

        # The processing manifest is published last. The recovery journal
        # remains present until the complete replacement has been validated.
        publish_file_set(
            replacements=[
                (staged_database, ACTIVE_DB),
                (staged_summary, ACTIVE_SUMMARY),
                (staged_manifest, PROCESSING_MANIFEST),
            ],
            journal_path=PUBLICATION_JOURNAL,
            validate_published=validate_published_state,
        )

    finally:
        if staged_database is not None:
            staged_database.unlink(missing_ok=True)

        staged_manifest.unlink(missing_ok=True)
        staged_summary.unlink(missing_ok=True)

    print("\n" + "=" * 76)
    print("INCREMENTAL MODELLING BUILD COMPLETED")
    print("=" * 76)
    print("Dates processed in this run:", len(new_rows))
    print("Source observations:", f"{sum(int(r['Source_Observation_Rows']) for r in new_rows):,}")
    print("Canonical records:", f"{sum(int(r['Canonical_Rows']) for r in new_rows):,}")
    print("Conflict-aware modelling rows:", f"{sum(int(r['Modelling_Rows']) for r in new_rows):,}")
    print("Processing manifest:", PROCESSING_MANIFEST)
    print("Active database:", ACTIVE_DB)
    print("Active view: active_daily_market_prices")
    print("Refreshed dates:", active_summary["refreshed_date_count"])
    print("Historical Parquet files modified: no")
    return 0


if __name__ == "__main__":
    try:
        if any(
            argument in sys.argv
            for argument in ("--dry-run", "--help", "-h")
        ):
            raise SystemExit(main())

        with pipeline_lock():
            raise SystemExit(main())

    except PipelineLockError as exc:
        print(f"\nINCREMENTAL BUILD FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)

    except Exception as exc:
        print(f"\nINCREMENTAL BUILD FAILED: {exc}", file=sys.stderr)
        raise
