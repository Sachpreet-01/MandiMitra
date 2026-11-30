from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile

from datetime import date, timedelta
from pathlib import Path

import duckdb


# ============================================================
# 1. PROJECT PATHS AND PERIOD RULES
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

V1_SOURCE = (
    ROOT.parent
    / "MandiMitra"
    / "data"
    / "processed"
    / "vegetable_prices_cleaned.parquet"
)

MAPPING_FILE = ROOT / "data" / "reference" / "commodity_mapping.csv"

API_DAILY_DIR = (
    ROOT
    / "data"
    / "staging"
    / "historical_backfill_45"
    / "daily"
)

ONION_PILOT = (
    ROOT
    / "data"
    / "staging"
    / "historical_backfill_pilot"
    / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "historical_merge"
REPORT_DIR = ROOT / "data" / "reports" / "historical_merge"

BUILD_STAGING_PARENT = ROOT / "data" / "staging"

# V1 historical source period.
V1_START = date(2001, 1, 10)
V1_END = date(2026, 4, 20)

# Historical API period.
API_START = date(2025, 11, 1)
API_END = date(2026, 11, 15)

# Derived period boundaries.
V1_BASELINE_END = date(2025, 10, 31)
API_EXTENSION_START = date(2026, 4, 21)
CURRENT_DAILY_START = date(2026, 11, 16)

EXPECTED_DAILY_FILES = 380

# Known discrepancy from the earlier Onion checkpoint audit.
# This script does not claim to resolve it.
KNOWN_ONION_CHECKPOINT_DIFFERENCE_ROWS = 332

# Minimum shared, complete, finite, positive and
# range-consistent price tuples required for a rule match.
MIN_SHARED_PRICE_TUPLES_FOR_LINK = 1


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def sql_string(value: str | Path) -> str:
    """Safely quote a value as a DuckDB SQL string literal."""
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def sql_file_list(paths: list[Path]) -> str:
    """Build a DuckDB SQL list containing quoted file paths."""
    if not paths:
        raise ValueError("Cannot create a SQL file list from no files.")

    return "[" + ", ".join(sql_string(path) for path in paths) + "]"


def scalar(conn, query: str):
    """Return the first column of the first query result."""
    result = conn.execute(query).fetchone()

    if result is None:
        raise RuntimeError("A scalar query returned no rows.")

    return result[0]


def normalise_mapping_name(value: str) -> str:
    """Case and whitespace normalisation only."""
    return re.sub(r"\s+", " ", value.strip().lower())


def parse_size_bytes(value: str) -> int:
    """Convert a storage string such as 20GB or 500MB into bytes."""

    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?\s*",
        value.upper(),
    )

    if not match:
        raise ValueError(
            f"Invalid storage size: {value}. "
            "Examples: 500MB, 20GB, 1TB."
        )

    amount = float(match.group(1))
    unit = match.group(2) or "B"

    multipliers = {
        "B": 1,
        "KB": 1024,
        "KIB": 1024,
        "MB": 1024 ** 2,
        "MIB": 1024 ** 2,
        "GB": 1024 ** 3,
        "GIB": 1024 ** 3,
        "TB": 1024 ** 4,
        "TIB": 1024 ** 4,
    }

    return int(amount * multipliers[unit])


def read_commodity_mapping() -> list[str]:
    """Read and validate the controlled 45-commodity list."""

    if not MAPPING_FILE.exists():
        raise FileNotFoundError(MAPPING_FILE)

    with MAPPING_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if (
            reader.fieldnames is None
            or "Canonical_Commodity" not in reader.fieldnames
        ):
            raise ValueError(
                "Mapping CSV must contain Canonical_Commodity."
            )

        rows = list(reader)

    commodities = [
        row["Canonical_Commodity"].strip()
        for row in rows
        if row.get("Canonical_Commodity", "").strip()
    ]

    keys = [
        normalise_mapping_name(value)
        for value in commodities
    ]

    if len(commodities) != 45:
        raise ValueError(
            f"Expected exactly 45 canonical commodities. "
            f"Found {len(commodities)}."
        )

    if len(set(keys)) != 45:
        raise ValueError(
            "Duplicate canonical commodity names found after "
            "case/whitespace normalisation."
        )

    if "Onion" not in commodities:
        raise ValueError(
            "Onion is not present in the 45-commodity mapping."
        )

    return commodities


def expected_api_files() -> list[Path]:
    """Return the expected 380 daily API files."""

    paths = []
    current = API_START

    while current <= API_END:
        paths.append(
            API_DAILY_DIR / f"{current.isoformat()}.parquet"
        )
        current += timedelta(days=1)

    missing = [
        path
        for path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} expected daily API files are missing.\n"
            + "\n".join(str(path) for path in missing[:10])
        )

    if len(paths) != EXPECTED_DAILY_FILES:
        raise AssertionError(
            f"Expected {EXPECTED_DAILY_FILES} API files. "
            f"Found {len(paths)}."
        )

    # Detect unexpected Parquet files in the daily directory.
    expected_names = {
        path.name
        for path in paths
    }

    actual_names = {
        path.name
        for path in API_DAILY_DIR.glob("*.parquet")
        if path.is_file()
    }

    unexpected = sorted(actual_names - expected_names)

    if unexpected:
        raise ValueError(
            "Unexpected Parquet files found in the historical API "
            "daily directory. They are not part of the expected "
            "380-day input set:\n"
            + "\n".join(unexpected[:20])
        )

    return paths


def require_columns(
    conn,
    relation_name: str,
    required_columns: set[str],
):
    """Fail early if an input schema changes."""

    actual = {
        row[0]
        for row in conn.execute(
            f"DESCRIBE SELECT * FROM {relation_name}"
        ).fetchall()
    }

    missing = sorted(required_columns - actual)

    if missing:
        raise ValueError(
            f"Input relation '{relation_name}' is missing columns:\n"
            + "\n".join(missing)
        )


def structured_hash_expression(
    fields: list[tuple[str, str]],
) -> str:
    """Build a SHA-256 hash from a structured JSON representation."""

    fields_sql = ", ".join(
        f"{name} := {expression}"
        for name, expression in fields
    )

    return (
        "sha256("
        f"to_json(struct_pack({fields_sql}))"
        ")"
    )


def identity_component(
    column: str,
    remove_punctuation: bool = False,
) -> str:
    """
    Build a normalised identity component.

    Strict:
        Lowercase, trim and collapse whitespace.

    Punctuation-insensitive:
        Additionally remove punctuation while preserving Unicode
        letters, combining marks and numbers.

        If punctuation removal would make a non-empty value empty,
        retain the original normalised value.
    """

    base = (
        "regexp_replace("
        f"lower(trim(CAST({column} AS VARCHAR))), "
        "'[[:space:]]+', "
        "' ', "
        "'g'"
        ")"
    )

    if not remove_punctuation:
        return f"NULLIF({base}, '')"

    punctuation_removed = (
        "regexp_replace("
        f"{base}, "
        r"'[^\p{L}\p{M}\p{N}]', "
        "'', "
        "'g'"
        ")"
    )

    return (
        "CASE "
        f"WHEN NULLIF({base}, '') IS NULL THEN NULL "
        f"WHEN {punctuation_removed} = '' THEN {base} "
        f"ELSE {punctuation_removed} "
        "END"
    )


def make_identity_hash(
    remove_punctuation: bool = False,
) -> str:
    """Build the full market-day identity hash."""

    fields = [
        ("commodity", "Canonical_Commodity"),
        ("state", "State"),
        ("district", "District"),
        ("market", "Market"),
        ("variety", "Variety"),
        ("grade", "Grade"),
    ]

    identity_fields = [
        (
            name,
            identity_component(
                column,
                remove_punctuation=remove_punctuation,
            ),
        )
        for name, column in fields
    ]

    identity_fields.append(
        ("arrival_date", "Arrival_Date")
    )

    return structured_hash_expression(identity_fields)


def copy_query(
    conn,
    query: str,
    destination: Path,
    file_format: str = "PARQUET",
):
    """Write a SQL query to a Parquet or CSV file."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if file_format.upper() == "PARQUET":

        conn.execute(
            f"""
            COPY ({query})
            TO {sql_string(destination)}
            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 250000
            )
            """
        )

    elif file_format.upper() == "CSV":

        conn.execute(
            f"""
            COPY ({query})
            TO {sql_string(destination)}
            (
                FORMAT CSV,
                HEADER,
                DELIMITER ','
            )
            """
        )

    else:
        raise ValueError(
            f"Unsupported output format: {file_format}"
        )


def get_parquet_files(folder: Path) -> list[Path]:
    """Return all Parquet files below a dataset directory."""

    if not folder.exists():
        return []

    return sorted(folder.rglob("*.parquet"))


def get_partition_value(
    path: Path,
    partition_name: str,
) -> int | None:
    """Extract an integer Hive partition value from a file path."""

    prefix = partition_name + "="

    for part in path.parts:

        if part.startswith(prefix):

            try:
                return int(part[len(prefix):])
            except ValueError:
                return None

    return None


def get_months(
    start: date,
    end: date,
) -> list[tuple[int, int]]:
    """Return every year/month pair between two dates."""

    months = []

    year = start.year
    month = start.month

    while (year, month) <= (end.year, end.month):

        months.append((year, month))

        if month == 12:
            year += 1
            month = 1
        else:
            month += 1

    return months


def month_bounds(
    year: int,
    month: int,
) -> tuple[date, date]:
    """Return the inclusive first and last dates of a month."""

    start = date(year, month, 1)

    if month == 12:
        next_start = date(year + 1, 1, 1)
    else:
        next_start = date(year, month + 1, 1)

    end = next_start - timedelta(days=1)

    return start, end


def check_disk_budget(
    input_paths: list[Path],
    disk_multiplier: float,
    disk_reserve_gb: float,
    max_temp_size: str,
):
    """
    Estimate disk requirements before starting.

    This is a conservative estimate, not a guarantee of actual
    Parquet output or temporary-spill size.
    """

    input_bytes = sum(
        path.stat().st_size
        for path in input_paths
    )

    temp_bytes = parse_size_bytes(max_temp_size)

    reserve_bytes = int(
        disk_reserve_gb * 1024 ** 3
    )

    estimated_output_bytes = int(
        input_bytes * disk_multiplier
    )

    required_free_bytes = (
        estimated_output_bytes
        + temp_bytes
        + reserve_bytes
    )

    free_bytes = shutil.disk_usage(ROOT).free

    report = {
        "input_gb": input_bytes / 1024 ** 3,
        "estimated_output_gb": estimated_output_bytes / 1024 ** 3,
        "max_temp_gb": temp_bytes / 1024 ** 3,
        "reserve_gb": reserve_bytes / 1024 ** 3,
        "required_free_gb": required_free_bytes / 1024 ** 3,
        "available_free_gb": free_bytes / 1024 ** 3,
        "disk_multiplier": disk_multiplier,
        "passes_preflight": free_bytes >= required_free_bytes,
    }

    print("\nDISK-SPACE PREFLIGHT")
    print("--------------------")

    print(f"Input size:             {report['input_gb']:.2f} GB")
    print(f"Estimated output size:  {report['estimated_output_gb']:.2f} GB")
    print(f"Temporary-storage cap:  {report['max_temp_gb']:.2f} GB")
    print(f"Safety reserve:         {report['reserve_gb']:.2f} GB")
    print(f"Estimated required:     {report['required_free_gb']:.2f} GB")
    print(f"Available free space:   {report['available_free_gb']:.2f} GB")

    if not report["passes_preflight"]:
        raise RuntimeError(
            "Disk-space preflight failed. The build has not started.\n"
            f"Estimated required: {report['required_free_gb']:.2f} GB\n"
            f"Available: {report['available_free_gb']:.2f} GB"
        )

    print("Disk-space preflight passed.")

    return report


def promote_outputs(
    staged_to_final: list[tuple[Path, Path]],
    backup_root: Path,
):
    """
    Publish staged outputs after validation.

    Existing files/directories are backed up first.
    If publication fails, new outputs are removed and old outputs restored.
    """

    backup_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    moved_old = []
    published_new = []

    try:

        for index, (staged, final) in enumerate(staged_to_final):

            if final.exists():

                backup = backup_root / f"{index}_{final.name}"

                backup.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                os.replace(final, backup)

                moved_old.append(
                    (final, backup)
                )

        for staged, final in staged_to_final:

            final.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            os.replace(staged, final)

            published_new.append(final)

    except Exception:

        # Remove newly published outputs.
        for final in reversed(published_new):

            if final.exists():

                if final.is_dir() and not final.is_symlink():
                    shutil.rmtree(final)
                else:
                    final.unlink()

        # Restore previous outputs.
        for final, backup in reversed(moved_old):

            if backup.exists():

                final.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                os.replace(backup, final)

        raise


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict],
):
    """Write a CSV report using UTF-8 with BOM for Windows compatibility."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 3. MAIN BUILD
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build MandiMitra v2 historical source and canonical datasets."
        )
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing production outputs only after the new "
            "full build passes validation."
        ),
    )

    parser.add_argument(
        "--test-month",
        default=None,
        help=(
            "Run a non-production monthly test. Use 'auto' to select "
            "the highest-volume month in the overlap, or YYYY-MM."
        ),
    )

    parser.add_argument(
        "--memory-limit",
        default="4GB",
        help="DuckDB memory limit. Default: 4GB.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="DuckDB threads. Default: 2.",
    )

    parser.add_argument(
        "--max-temp-size",
        default="20GB",
        help="DuckDB temporary-storage ceiling. Default: 20GB.",
    )

    parser.add_argument(
        "--disk-multiplier",
        type=float,
        default=None,
        help="Staged-output disk estimate multiplier.",
    )

    parser.add_argument(
        "--disk-reserve-gb",
        type=float,
        default=None,
        help="Free-space safety reserve in GB.",
    )

    args = parser.parse_args()

    if args.threads < 1:
        raise ValueError("--threads must be at least 1.")

    if not args.memory_limit.strip():
        raise ValueError("--memory-limit cannot be empty.")

    if not args.max_temp_size.strip():
        raise ValueError("--max-temp-size cannot be empty.")

    if args.test_month and args.overwrite:
        raise ValueError(
            "--overwrite is not applicable to --test-month."
        )

    test_mode = args.test_month is not None

    if args.disk_multiplier is None:
        disk_multiplier = 0.5 if test_mode else 2.5
    else:
        disk_multiplier = args.disk_multiplier

    if args.disk_reserve_gb is None:
        disk_reserve_gb = 8.0 if test_mode else 15.0
    else:
        disk_reserve_gb = args.disk_reserve_gb

    if disk_multiplier <= 0:
        raise ValueError("--disk-multiplier must be positive.")

    if disk_reserve_gb < 0:
        raise ValueError("--disk-reserve-gb cannot be negative.")

    # --------------------------------------------------------
    # 3A. Validate inputs
    # --------------------------------------------------------

    required_inputs = [
        V1_SOURCE,
        MAPPING_FILE,
        ONION_PILOT,
    ]

    for path in required_inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    api_files = expected_api_files()
    commodities = read_commodity_mapping()

    # Each physical source file must occur only once in the build.
    source_paths = [
        V1_SOURCE.resolve(),
        ONION_PILOT.resolve(),
        *[path.resolve() for path in api_files],
    ]

    normalised_source_paths = [
        os.path.normcase(str(path))
        for path in source_paths
    ]

    if len(normalised_source_paths) != len(set(normalised_source_paths)):
        raise ValueError(
            "A physical source file appears more than once in the "
            "historical build input list."
        )

    print(f"Project root: {ROOT}")
    print(f"DuckDB version: {duckdb.__version__}")
    print(f"Canonical commodities: {len(commodities)}")
    print(f"Historical API daily files: {len(api_files)}")

    # --------------------------------------------------------
    # 3B. Final output paths
    # --------------------------------------------------------

    source_final = (
        OUTPUT_DIR / "source_observations_historical"
    )

    canonical_final = (
        OUTPUT_DIR / "canonical_price_observations_historical"
    )

    crosswalk_final = (
        OUTPUT_DIR / "source_identity_crosswalk.parquet"
    )

    report_names = [
        "source_summary_by_commodity.csv",
        "identity_link_status_summary.csv",
        "canonical_source_summary.csv",
        "commodity_coverage.csv",
        "v1_outside_target_commodities.csv",
        "historical_api_daily_file_inventory.csv",
        "onion_pilot_daily_counts.csv",
        "source_monthly_id_uniqueness.csv",
        "merge_summary.json",
    ]

    report_finals = [
        REPORT_DIR / name
        for name in report_names
    ]

    final_outputs = [
        source_final,
        canonical_final,
        crosswalk_final,
        *report_finals,
    ]

    if not test_mode:

        existing = [
            path
            for path in final_outputs
            if path.exists()
        ]

        if existing and not args.overwrite:
            raise FileExistsError(
                "Existing historical merge outputs were found. "
                "Nothing has been overwritten.\n"
                "Review these paths before using --overwrite:\n"
                + "\n".join(str(path) for path in existing)
            )

    # --------------------------------------------------------
    # 3C. Disk-space preflight
    # --------------------------------------------------------

    input_paths = [
        V1_SOURCE,
        MAPPING_FILE,
        ONION_PILOT,
        *api_files,
    ]

    disk_report = check_disk_budget(
        input_paths=input_paths,
        disk_multiplier=disk_multiplier,
        disk_reserve_gb=disk_reserve_gb,
        max_temp_size=args.max_temp_size,
    )

    # --------------------------------------------------------
    # 3D. Create temporary build directory
    # --------------------------------------------------------

    BUILD_STAGING_PARENT.mkdir(
        parents=True,
        exist_ok=True,
    )

    build_root = Path(
        tempfile.mkdtemp(
            prefix="historical_merge_build_",
            dir=BUILD_STAGING_PARENT,
        )
    )

    staged_source_dir = (
        build_root
        / "processed"
        / "source_observations_historical"
    )

    staged_canonical_dir = (
        build_root
        / "processed"
        / "canonical_price_observations_historical"
    )

    staged_crosswalk = (
        build_root
        / "processed"
        / "source_identity_crosswalk.parquet"
    )

    staged_report_dir = (
        build_root
        / "reports"
        / "historical_merge"
    )

    staged_source_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    staged_canonical_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    staged_report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    staged_reports = [
        staged_report_dir / name
        for name in report_names
    ]

    staged_outputs = [
        staged_source_dir,
        staged_canonical_dir,
        staged_crosswalk,
        *staged_reports,
    ]

    staged_to_final = list(
        zip(staged_outputs, final_outputs)
    )

    conn = None
    build_succeeded = False
    selected_test_month = None

    try:

        # ----------------------------------------------------
        # 3E. Configure DuckDB
        # ----------------------------------------------------

        print("\nConfiguring DuckDB...")

        conn = duckdb.connect(database=":memory:")

        conn.execute(
            f"SET memory_limit = {sql_string(args.memory_limit)}"
        )

        conn.execute(
            f"SET threads = {int(args.threads)}"
        )

        conn.execute(
            "SET preserve_insertion_order = false"
        )

        temp_dir = build_root / "duckdb_temp"

        temp_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        conn.execute(
            f"SET temp_directory = {sql_string(temp_dir)}"
        )

        conn.execute(
            "SET max_temp_directory_size = "
            f"{sql_string(args.max_temp_size)}"
        )

        # ----------------------------------------------------
        # 3F. Controlled commodity mapping
        # ----------------------------------------------------

        conn.execute(
            """
            CREATE TEMP TABLE commodity_mapping (
                Canonical_Commodity VARCHAR,
                Commodity_Key VARCHAR
            )
            """
        )

        mapping_rows = [
            (
                commodity,
                normalise_mapping_name(commodity),
            )
            for commodity in commodities
        ]

        conn.executemany(
            "INSERT INTO commodity_mapping VALUES (?, ?)",
            mapping_rows,
        )

        # ----------------------------------------------------
        # 3G. V1 source
        # ----------------------------------------------------

        print("\nPreparing V1 cleaned source...")

        conn.execute(
            f"""
            CREATE TEMP VIEW v1_raw AS

            SELECT *

            FROM read_parquet(
                {sql_string(V1_SOURCE)},
                filename = true,
                file_row_number = true
            )
            """
        )

        require_columns(
            conn,
            "v1_raw",
            {
                "Parsed_Date",
                "Arrival_Date",
                "Project_Commodity",
                "Source_Commodity",
                "State",
                "District",
                "Market",
                "Variety",
                "Grade",
                "Min_Price",
                "Max_Price",
                "Modal_Price",
                "Commodity_Code",
                "flag_missing_modal",
                "flag_negative_modal",
                "flag_zero_range_positive_modal",
                "flag_zero_max_positive_min",
                "flag_zero_min_positive_max",
                "flag_incomplete_range",
                "flag_any_price_zero",
                "flag_min_gt_max",
                "flag_modal_outside_range",
                "is_forecast_eligible",
                "filename",
                "file_row_number",
            },
        )

        conn.execute(
            """
            CREATE TEMP VIEW v1_parsed AS

            SELECT
                *,

                COALESCE(

                    TRY_STRPTIME(
                        CAST(Parsed_Date AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Parsed_Date AS DATE),

                    TRY_STRPTIME(
                        CAST(Arrival_Date AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Arrival_Date AS DATE)

                ) AS Parsed_Arrival_Date

            FROM v1_raw
            """
        )

        conn.execute(
            """
            CREATE TEMP VIEW v1_target AS

            SELECT
                v.*,

                m.Canonical_Commodity

            FROM v1_parsed v

            INNER JOIN commodity_mapping m

                ON m.Commodity_Key =
                   regexp_replace(
                       lower(
                           trim(
                               CAST(v.Project_Commodity AS VARCHAR)
                           )
                       ),
                       '[[:space:]]+',
                       ' ',
                       'g'
                   )
            """
        )

        v1_stats = conn.execute(
            f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date IS NULL
                ),

                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date
                          BETWEEN DATE '{V1_START}'
                              AND DATE '{V1_END}'
                ),

                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date
                          BETWEEN DATE '{V1_START}'
                              AND DATE '{V1_BASELINE_END}'
                ),

                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date
                          BETWEEN DATE '{API_START}'
                              AND DATE '{V1_END}'
                ),

                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date < DATE '{V1_START}'
                ),

                COUNT(*) FILTER (
                    WHERE Parsed_Arrival_Date > DATE '{V1_END}'
                )

            FROM v1_target
            """
        ).fetchone()

        (
            v1_bad_dates,
            v1_rows,
            v1_baseline_rows,
            v1_overlap_rows,
            v1_before_start,
            v1_after_end,
        ) = v1_stats

        if v1_bad_dates:
            raise ValueError(
                f"{v1_bad_dates:,} V1 target rows have invalid dates."
            )

        if v1_rows == 0:
            raise ValueError("No V1 target observations were found.")

        if v1_rows != v1_baseline_rows + v1_overlap_rows:
            raise AssertionError(
                "V1 baseline and overlap counts do not reconcile."
            )

        print(f"V1 observations selected: {v1_rows:,}")
        print(f"  Baseline: {v1_baseline_rows:,}")
        print(f"  Overlap:  {v1_overlap_rows:,}")

        # ----------------------------------------------------
        # 3H. Historical API daily files
        # ----------------------------------------------------

        print("\nPreparing historical API daily files...")

        conn.execute(
            f"""
            CREATE TEMP VIEW api_daily_raw AS

            SELECT *

            FROM read_parquet(
                {sql_file_list(api_files)},
                union_by_name = true,
                filename = true,
                file_row_number = true
            )
            """
        )

        require_columns(
            conn,
            "api_daily_raw",
            {
                "Canonical_Commodity",
                "Source_Commodity",
                "State",
                "District",
                "Market",
                "Variety",
                "Grade",
                "Arrival_Date",
                "Arrival_Date_Raw",
                "Min_Price",
                "Max_Price",
                "Modal_Price",
                "Commodity_Code",
                "Source_API",
                "Source_Resource_ID",
                "Retrieved_At_UTC",
                "Source_Record_Hash",
                "filename",
                "file_row_number",
            },
        )

        # Detect whether the regular daily files contain Onion.
        api_daily_onion_rows = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM api_daily_raw

            WHERE regexp_replace(
                lower(
                    trim(
                        COALESCE(
                            CAST(Canonical_Commodity AS VARCHAR),
                            ''
                        )
                    )
                ),
                '[[:space:]]+',
                ' ',
                'g'
            ) = 'onion'
            """,
        )

        if api_daily_onion_rows:
            raise ValueError(
                f"Regular daily API files contain {api_daily_onion_rows:,} "
                "Onion rows. Onion is being loaded from the separate pilot."
            )

        # ----------------------------------------------------
        # 3H-1. Daily API file inventory
        #
        # This inventory includes empty files.
        # Empty files are reported, not automatically rejected.
        # ----------------------------------------------------

        print("\nBuilding 380-file API inventory...")

        conn.execute(
            """
            CREATE TEMP TABLE expected_api_file_manifest (
                File_Date DATE,
                File_Name VARCHAR,
                File_Path VARCHAR
            )
            """
        )

        manifest_rows = [
            (
                date.fromisoformat(path.stem),
                path.name,
                str(path.resolve()),
            )
            for path in api_files
        ]

        conn.executemany(
            """
            INSERT INTO expected_api_file_manifest
            VALUES (?, ?, ?)
            """,
            manifest_rows,
        )

        conn.execute(
            """
            CREATE TEMP VIEW actual_api_file_counts AS

            SELECT
                regexp_extract(
                    replace(
                        CAST(filename AS VARCHAR),
                        chr(92),
                        '/'
                    ),
                    '([^/]+)$',
                    1
                ) AS File_Name,

                COUNT(*) AS Row_Count

            FROM api_daily_raw

            GROUP BY File_Name
            """
        )

        unexpected_api_file_rows = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM actual_api_file_counts a

            LEFT JOIN expected_api_file_manifest e
                ON e.File_Name = a.File_Name

            WHERE e.File_Name IS NULL
            """,
        )

        if unexpected_api_file_rows:
            raise ValueError(
                "Rows were read from API filenames not present in "
                "the expected 380-file manifest."
            )

        conn.execute(
            """
            CREATE TEMP TABLE api_file_inventory AS

            SELECT
                e.File_Date,
                e.File_Name,
                e.File_Path,

                COALESCE(
                    a.Row_Count,
                    0
                ) AS Row_Count,

                CASE
                    WHEN a.File_Name IS NULL THEN 'EMPTY'
                    ELSE 'HAS_ROWS'
                END AS File_Status

            FROM expected_api_file_manifest e

            LEFT JOIN actual_api_file_counts a
                ON a.File_Name = e.File_Name

            ORDER BY e.File_Date
            """
        )

        api_inventory_file_count = scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM api_file_inventory
            """,
        )

        api_empty_file_count = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM api_file_inventory

            WHERE File_Status = 'EMPTY'
            """,
        )

        api_inventory_row_sum = scalar(
            conn,
            """
            SELECT SUM(Row_Count)
            FROM api_file_inventory
            """,
        )

        api_daily_rows = scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM api_daily_raw
            """,
        )

        if api_inventory_file_count != EXPECTED_DAILY_FILES:
            raise AssertionError(
                "API file inventory does not contain exactly 380 files."
            )

        if api_inventory_row_sum != api_daily_rows:
            raise AssertionError(
                "API file inventory row-count sum does not reconcile "
                "to the API daily input row count."
            )

        print(f"API files inventoried: {api_inventory_file_count}")
        print(f"API observations: {api_daily_rows:,}")
        print(f"Empty API files: {api_empty_file_count}")

        if api_empty_file_count:
            print(
                "Note: empty API files are recorded in the inventory "
                "and are not automatically rejected."
            )

        # ----------------------------------------------------
        # 3H-2. Map API commodity names
        # ----------------------------------------------------

        conn.execute(
            """
            CREATE TEMP VIEW api_daily_mapped AS

            SELECT
                a.*,

                m.Canonical_Commodity
                    AS Mapped_Canonical_Commodity

            FROM api_daily_raw a

            LEFT JOIN commodity_mapping m

                ON m.Commodity_Key =
                   regexp_replace(
                       lower(
                           trim(
                               CAST(a.Canonical_Commodity AS VARCHAR)
                           )
                       ),
                       '[[:space:]]+',
                       ' ',
                       'g'
                   )
            """
        )

        api_unmapped_rows = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM api_daily_mapped

            WHERE Mapped_Canonical_Commodity IS NULL
            """,
        )

        if api_unmapped_rows:
            raise ValueError(
                f"{api_unmapped_rows:,} API rows do not match "
                "the controlled 45-commodity mapping."
            )

        # ----------------------------------------------------
        # 3H-3. Parse API dates and validate against filenames
        # ----------------------------------------------------

        conn.execute(
            """
            CREATE TEMP VIEW api_daily_parsed AS

            SELECT
                *,

                COALESCE(

                    TRY_STRPTIME(
                        CAST(Arrival_Date AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Arrival_Date AS DATE),

                    TRY_STRPTIME(
                        CAST(Arrival_Date_Raw AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Arrival_Date_Raw AS DATE)

                ) AS Parsed_Arrival_Date,

                TRY_CAST(
                    regexp_extract(
                        CAST(filename AS VARCHAR),
                        '([0-9]{4}-[0-9]{2}-[0-9]{2})[.]parquet$',
                        1
                    ) AS DATE
                ) AS Filename_Date

            FROM api_daily_mapped
            """
        )

        api_bad_dates = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM api_daily_parsed

            WHERE Parsed_Arrival_Date IS NULL
            """,
        )

        api_outside_window = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM api_daily_parsed

            WHERE Parsed_Arrival_Date
                  NOT BETWEEN DATE '{API_START}'
                      AND DATE '{API_END}'
            """,
        )

        api_filename_mismatches = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM api_daily_parsed

            WHERE Filename_Date IS NULL
               OR Parsed_Arrival_Date <> Filename_Date
            """,
        )

        if api_bad_dates:
            raise ValueError(
                f"{api_bad_dates:,} API observations have invalid dates."
            )

        if api_outside_window:
            raise ValueError(
                f"{api_outside_window:,} API observations fall outside "
                "the permitted date window."
            )

        if api_filename_mismatches:
            raise ValueError(
                f"{api_filename_mismatches:,} API observations do not "
                "match the dates embedded in their filenames."
            )

        # ----------------------------------------------------
        # 3I. Separate Onion pilot
        # ----------------------------------------------------

        print("\nPreparing Onion pilot...")

        conn.execute(
            f"""
            CREATE TEMP VIEW onion_pilot_raw AS

            SELECT *

            FROM read_parquet(
                {sql_string(ONION_PILOT)},
                filename = true,
                file_row_number = true
            )
            """
        )

        require_columns(
            conn,
            "onion_pilot_raw",
            {
                "Arrival_Date_Parsed",
                "Arrival_Date",
                "Commodity",
                "State",
                "District",
                "Market",
                "Variety",
                "Grade",
                "Min_Price",
                "Max_Price",
                "Modal_Price",
                "Commodity_Code",
                "Source_Resource_ID",
                "Backfill_Run_ID",
                "filename",
                "file_row_number",
            },
        )

        conn.execute(
            """
            CREATE TEMP VIEW onion_pilot_parsed AS

            SELECT
                *,

                COALESCE(

                    TRY_STRPTIME(
                        CAST(Arrival_Date_Parsed AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Arrival_Date_Parsed AS DATE),

                    TRY_STRPTIME(
                        CAST(Arrival_Date AS VARCHAR),
                        '%d/%m/%Y'
                    )::DATE,

                    TRY_CAST(Arrival_Date AS DATE)

                ) AS Parsed_Arrival_Date

            FROM onion_pilot_raw
            """
        )

        onion_bad_dates = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM onion_pilot_parsed

            WHERE Parsed_Arrival_Date IS NULL
            """,
        )

        onion_non_onion_rows = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM onion_pilot_parsed

            WHERE COALESCE(
                regexp_replace(
                    lower(
                        trim(
                            CAST(Commodity AS VARCHAR)
                        )
                    ),
                    '[[:space:]]+',
                    ' ',
                    'g'
                ),
                ''
            ) <> 'onion'
            """,
        )

        onion_outside_window = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM onion_pilot_parsed

            WHERE Parsed_Arrival_Date
                  NOT BETWEEN DATE '{API_START}'
                      AND DATE '{API_END}'
            """,
        )

        if onion_bad_dates:
            raise ValueError(
                f"{onion_bad_dates:,} Onion pilot rows have invalid dates."
            )

        if onion_non_onion_rows:
            raise ValueError(
                f"{onion_non_onion_rows:,} Onion pilot rows contain "
                "a blank, NULL or non-Onion commodity label."
            )

        if onion_outside_window:
            raise ValueError(
                f"{onion_outside_window:,} Onion pilot rows are "
                "outside the permitted date window."
            )

        onion_rows = scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM onion_pilot_parsed
            """,
        )

        onion_unique_dates = scalar(
            conn,
            """
            SELECT COUNT(DISTINCT Parsed_Arrival_Date)
            FROM onion_pilot_parsed
            """,
        )

        onion_first_date = scalar(
            conn,
            """
            SELECT MIN(Parsed_Arrival_Date)
            FROM onion_pilot_parsed
            """,
        )

        onion_last_date = scalar(
            conn,
            """
            SELECT MAX(Parsed_Arrival_Date)
            FROM onion_pilot_parsed
            """,
        )

        if onion_rows == 0:
            raise ValueError("The Onion pilot contains no observations.")

        print(f"Onion pilot observations: {onion_rows:,}")
        print(
            f"Onion dates with observations: "
            f"{onion_unique_dates}/{EXPECTED_DAILY_FILES}"
        )

        # ----------------------------------------------------
        # 3J. Standardised source views
        # ----------------------------------------------------

        print("\nPreparing standardised source views...")

        v1_source_hash = structured_hash_expression([
            ("canonical_commodity", "CAST(Canonical_Commodity AS VARCHAR)"),
            ("source_commodity", "CAST(Source_Commodity AS VARCHAR)"),
            ("state", "CAST(State AS VARCHAR)"),
            ("district", "CAST(District AS VARCHAR)"),
            ("market", "CAST(Market AS VARCHAR)"),
            ("variety", "CAST(Variety AS VARCHAR)"),
            ("grade", "CAST(Grade AS VARCHAR)"),
            ("arrival_date", "Parsed_Arrival_Date"),
            ("min_price", "TRY_CAST(Min_Price AS DOUBLE)"),
            ("max_price", "TRY_CAST(Max_Price AS DOUBLE)"),
            ("modal_price", "TRY_CAST(Modal_Price AS DOUBLE)"),
            ("commodity_code", "CAST(Commodity_Code AS VARCHAR)"),
        ])

        api_fallback_hash = structured_hash_expression([
            (
                "canonical_commodity",
                "CAST(Mapped_Canonical_Commodity AS VARCHAR)",
            ),
            ("source_commodity", "CAST(Source_Commodity AS VARCHAR)"),
            ("state", "CAST(State AS VARCHAR)"),
            ("district", "CAST(District AS VARCHAR)"),
            ("market", "CAST(Market AS VARCHAR)"),
            ("variety", "CAST(Variety AS VARCHAR)"),
            ("grade", "CAST(Grade AS VARCHAR)"),
            ("arrival_date", "Parsed_Arrival_Date"),
            ("min_price", "TRY_CAST(Min_Price AS DOUBLE)"),
            ("max_price", "TRY_CAST(Max_Price AS DOUBLE)"),
            ("modal_price", "TRY_CAST(Modal_Price AS DOUBLE)"),
            ("commodity_code", "CAST(Commodity_Code AS VARCHAR)"),
        ])

        onion_source_hash = structured_hash_expression([
            ("canonical_commodity", "'Onion'"),
            ("source_commodity", "CAST(Commodity AS VARCHAR)"),
            ("state", "CAST(State AS VARCHAR)"),
            ("district", "CAST(District AS VARCHAR)"),
            ("market", "CAST(Market AS VARCHAR)"),
            ("variety", "CAST(Variety AS VARCHAR)"),
            ("grade", "CAST(Grade AS VARCHAR)"),
            ("arrival_date", "Parsed_Arrival_Date"),
            ("min_price", "TRY_CAST(Min_Price AS DOUBLE)"),
            ("max_price", "TRY_CAST(Max_Price AS DOUBLE)"),
            ("modal_price", "TRY_CAST(Modal_Price AS DOUBLE)"),
            ("commodity_code", "CAST(Commodity_Code AS VARCHAR)"),
        ])

        conn.execute(
            f"""
            CREATE TEMP VIEW v1_source AS

            SELECT
                'V1' AS Source_System,

                'V1_CLEANED_KAGGLE_AGMARKNET' AS Source_Name,

                CAST(Canonical_Commodity AS VARCHAR)
                    AS Canonical_Commodity,

                CAST(Source_Commodity AS VARCHAR)
                    AS Source_Commodity,

                CAST(State AS VARCHAR) AS State,
                CAST(District AS VARCHAR) AS District,
                CAST(Market AS VARCHAR) AS Market,
                CAST(Variety AS VARCHAR) AS Variety,
                CAST(Grade AS VARCHAR) AS Grade,

                Parsed_Arrival_Date AS Arrival_Date,

                TRY_CAST(Min_Price AS DOUBLE) AS Min_Price,
                TRY_CAST(Max_Price AS DOUBLE) AS Max_Price,
                TRY_CAST(Modal_Price AS DOUBLE) AS Modal_Price,

                CAST(Commodity_Code AS VARCHAR)
                    AS Commodity_Code,

                'V1_CLEANED_SOURCE' AS Source_API,

                CAST(NULL AS VARCHAR) AS Source_Resource_ID,
                CAST(NULL AS VARCHAR) AS Retrieved_At_UTC,

                CAST(filename AS VARCHAR) AS Source_File,

                CAST(NULL AS VARCHAR) AS Source_Run_ID,

                TRY_CAST(file_row_number AS BIGINT)
                    AS Source_File_Row_Number,

                TRY_CAST(is_forecast_eligible AS BOOLEAN)
                    AS V1_Is_Forecast_Eligible,

                TRY_CAST(flag_missing_modal AS BOOLEAN)
                    AS V1_Flag_Missing_Modal,

                TRY_CAST(flag_negative_modal AS BOOLEAN)
                    AS V1_Flag_Negative_Modal,

                TRY_CAST(flag_zero_range_positive_modal AS BOOLEAN)
                    AS V1_Flag_Zero_Range_Positive_Modal,

                TRY_CAST(flag_modal_outside_range AS BOOLEAN)
                    AS V1_Flag_Modal_Outside_Range,

                to_json(
                    struct_pack(
                        missing_modal :=
                            TRY_CAST(flag_missing_modal AS BOOLEAN),

                        negative_modal :=
                            TRY_CAST(flag_negative_modal AS BOOLEAN),

                        zero_range_positive_modal :=
                            TRY_CAST(
                                flag_zero_range_positive_modal AS BOOLEAN
                            ),

                        zero_max_positive_min :=
                            TRY_CAST(
                                flag_zero_max_positive_min AS BOOLEAN
                            ),

                        zero_min_positive_max :=
                            TRY_CAST(
                                flag_zero_min_positive_max AS BOOLEAN
                            ),

                        incomplete_range :=
                            TRY_CAST(flag_incomplete_range AS BOOLEAN),

                        any_price_zero :=
                            TRY_CAST(flag_any_price_zero AS BOOLEAN),

                        min_gt_max :=
                            TRY_CAST(flag_min_gt_max AS BOOLEAN),

                        modal_outside_range :=
                            TRY_CAST(
                                flag_modal_outside_range AS BOOLEAN
                            ),

                        is_forecast_eligible :=
                            TRY_CAST(is_forecast_eligible AS BOOLEAN)
                    )
                ) AS V1_Quality_Flags_JSON,

                {v1_source_hash} AS Source_Record_Hash

            FROM v1_target

            WHERE Parsed_Arrival_Date
                  BETWEEN DATE '{V1_START}'
                      AND DATE '{V1_END}'
            """
        )

        conn.execute(
            f"""
            CREATE TEMP VIEW api_daily_source AS

            SELECT
                'HISTORICAL_API' AS Source_System,

                'DATA_GOV_IN_HISTORICAL_VARIETY_WISE'
                    AS Source_Name,

                CAST(Mapped_Canonical_Commodity AS VARCHAR)
                    AS Canonical_Commodity,

                CAST(Source_Commodity AS VARCHAR)
                    AS Source_Commodity,

                CAST(State AS VARCHAR) AS State,
                CAST(District AS VARCHAR) AS District,
                CAST(Market AS VARCHAR) AS Market,
                CAST(Variety AS VARCHAR) AS Variety,
                CAST(Grade AS VARCHAR) AS Grade,

                Parsed_Arrival_Date AS Arrival_Date,

                TRY_CAST(Min_Price AS DOUBLE) AS Min_Price,
                TRY_CAST(Max_Price AS DOUBLE) AS Max_Price,
                TRY_CAST(Modal_Price AS DOUBLE) AS Modal_Price,

                CAST(Commodity_Code AS VARCHAR)
                    AS Commodity_Code,

                CAST(Source_API AS VARCHAR) AS Source_API,

                CAST(Source_Resource_ID AS VARCHAR)
                    AS Source_Resource_ID,

                CAST(Retrieved_At_UTC AS VARCHAR)
                    AS Retrieved_At_UTC,

                CAST(filename AS VARCHAR) AS Source_File,

                CAST(NULL AS VARCHAR) AS Source_Run_ID,

                TRY_CAST(file_row_number AS BIGINT)
                    AS Source_File_Row_Number,

                CAST(NULL AS BOOLEAN) AS V1_Is_Forecast_Eligible,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Missing_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Negative_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Zero_Range_Positive_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Modal_Outside_Range,
                CAST(NULL AS VARCHAR) AS V1_Quality_Flags_JSON,

                COALESCE(
                    NULLIF(
                        trim(CAST(Source_Record_Hash AS VARCHAR)),
                        ''
                    ),
                    {api_fallback_hash}
                ) AS Source_Record_Hash

            FROM api_daily_parsed
            """
        )

        conn.execute(
            f"""
            CREATE TEMP VIEW onion_source AS

            SELECT
                'HISTORICAL_API' AS Source_System,

                'DATA_GOV_IN_HISTORICAL_VARIETY_WISE_ONION_PILOT'
                    AS Source_Name,

                'Onion' AS Canonical_Commodity,

                CAST(Commodity AS VARCHAR)
                    AS Source_Commodity,

                CAST(State AS VARCHAR) AS State,
                CAST(District AS VARCHAR) AS District,
                CAST(Market AS VARCHAR) AS Market,
                CAST(Variety AS VARCHAR) AS Variety,
                CAST(Grade AS VARCHAR) AS Grade,

                Parsed_Arrival_Date AS Arrival_Date,

                TRY_CAST(Min_Price AS DOUBLE) AS Min_Price,
                TRY_CAST(Max_Price AS DOUBLE) AS Max_Price,
                TRY_CAST(Modal_Price AS DOUBLE) AS Modal_Price,

                CAST(Commodity_Code AS VARCHAR)
                    AS Commodity_Code,

                'DATA_GOV_IN_HISTORICAL_VARIETY_WISE'
                    AS Source_API,

                CAST(Source_Resource_ID AS VARCHAR)
                    AS Source_Resource_ID,

                CAST(NULL AS VARCHAR) AS Retrieved_At_UTC,

                CAST(filename AS VARCHAR) AS Source_File,

                CAST(Backfill_Run_ID AS VARCHAR) AS Source_Run_ID,

                TRY_CAST(file_row_number AS BIGINT)
                    AS Source_File_Row_Number,

                CAST(NULL AS BOOLEAN) AS V1_Is_Forecast_Eligible,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Missing_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Negative_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Zero_Range_Positive_Modal,
                CAST(NULL AS BOOLEAN) AS V1_Flag_Modal_Outside_Range,
                CAST(NULL AS VARCHAR) AS V1_Quality_Flags_JSON,

                {onion_source_hash} AS Source_Record_Hash

            FROM onion_pilot_parsed
            """
        )

        conn.execute(
            """
            CREATE TEMP VIEW api_source AS

            SELECT * FROM api_daily_source

            UNION ALL

            SELECT * FROM onion_source
            """
        )

        conn.execute(
            """
            CREATE TEMP VIEW source_union AS

            SELECT * FROM v1_source

            UNION ALL

            SELECT * FROM api_source
            """
        )

        # ----------------------------------------------------
        # 3K. Reconcile API overlap and extension counts
        # ----------------------------------------------------

        print("\nChecking source period counts...")

        api_period_counts = conn.execute(
            f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE Arrival_Date
                          BETWEEN DATE '{API_START}'
                              AND DATE '{V1_END}'
                ),

                COUNT(*) FILTER (
                    WHERE Arrival_Date
                          BETWEEN DATE '{API_EXTENSION_START}'
                              AND DATE '{API_END}'
                )

            FROM api_source
            """
        ).fetchone()

        api_overlap_rows, api_extension_rows = api_period_counts

        expected_api_rows = api_daily_rows + onion_rows

        if api_overlap_rows + api_extension_rows != expected_api_rows:
            raise AssertionError(
                "API overlap and extension counts do not reconcile."
            )

        expected_full_source_rows = v1_rows + expected_api_rows

        print(f"API overlap observations: {api_overlap_rows:,}")
        print(f"API extension observations: {api_extension_rows:,}")
        print(f"Expected full source observations: {expected_full_source_rows:,}")

        # ----------------------------------------------------
        # 3L. Select optional representative test month
        # ----------------------------------------------------

        if test_mode:

            if args.test_month.lower() == "auto":

                selected_month_row = conn.execute(
                    f"""
                    SELECT
                        strftime(Arrival_Date, '%Y-%m') AS Month,

                        COUNT(*) AS Observation_Count

                    FROM source_union

                    WHERE Arrival_Date
                          BETWEEN DATE '{API_START}'
                              AND DATE '{V1_END}'

                    GROUP BY Month

                    ORDER BY Observation_Count DESC, Month

                    LIMIT 1
                    """
                ).fetchone()

                if selected_month_row is None:
                    raise RuntimeError(
                        "Could not identify a test month in the overlap."
                    )

                selected_test_month = selected_month_row[0]

                print(
                    "\nAutomatically selected highest-volume overlap month: "
                    f"{selected_test_month} "
                    f"({selected_month_row[1]:,} source observations)"
                )

            else:

                if not re.fullmatch(r"\d{4}-\d{2}", args.test_month):
                    raise ValueError(
                        "--test-month must be 'auto' or YYYY-MM."
                    )

                year_value, month_value = map(
                    int,
                    args.test_month.split("-"),
                )

                if not 1 <= month_value <= 12:
                    raise ValueError("Invalid test month.")

                selected_test_month = args.test_month

                print(
                    f"\nSelected test month: {selected_test_month}"
                )

            selected_year, selected_month = map(
                int,
                selected_test_month.split("-"),
            )

            test_month_start, test_month_end = month_bounds(
                selected_year,
                selected_month,
            )

            if (
                test_month_end < V1_START
                or test_month_start > API_END
            ):
                raise ValueError(
                    "The selected test month is outside the "
                    "historical source date range."
                )

            test_month_source_rows = scalar(
                conn,
                f"""
                SELECT COUNT(*)

                FROM source_union

                WHERE Arrival_Date
                      BETWEEN DATE '{test_month_start}'
                          AND DATE '{test_month_end}'
                """,
            )

            if test_month_source_rows == 0:
                raise ValueError(
                    f"No source observations exist in {selected_test_month}."
                )

            source_scope_filter = (
                f"WHERE Arrival_Date BETWEEN DATE '{test_month_start}' "
                f"AND DATE '{test_month_end}'"
            )

            selected_source_rows_expected = test_month_source_rows

            months_to_process = [
                (selected_year, selected_month)
            ]

            build_mode = "TEST_ONLY"

        else:

            source_scope_filter = ""

            selected_source_rows_expected = expected_full_source_rows

            months_to_process = get_months(
                V1_START,
                API_END,
            )

            build_mode = "FULL_BUILD"

        # ----------------------------------------------------
        # 3M. Identity reconciliation ONLY in the overlap
        #
        # The baseline and API extension do not participate.
        # ----------------------------------------------------

        print("\nReconciling overlap identities only...")

        strict_identity_hash = make_identity_hash(
            remove_punctuation=False
        )

        punctuation_identity_hash = make_identity_hash(
            remove_punctuation=True
        )

        complete_identity_sql = """
            (
                Canonical_Commodity IS NOT NULL
                AND trim(Canonical_Commodity) <> ''

                AND State IS NOT NULL
                AND trim(State) <> ''

                AND District IS NOT NULL
                AND trim(District) <> ''

                AND Market IS NOT NULL
                AND trim(Market) <> ''

                AND Variety IS NOT NULL
                AND trim(Variety) <> ''

                AND Grade IS NOT NULL
                AND trim(Grade) <> ''

                AND Arrival_Date IS NOT NULL
            )
        """

        price_tuple_hash = structured_hash_expression([
            ("min_price", "round(Min_Price, 6)"),
            ("max_price", "round(Max_Price, 6)"),
            ("modal_price", "round(Modal_Price, 6)"),
        ])

        conn.execute(
            f"""
            CREATE TEMP TABLE overlap_keys AS

            WITH overlap AS (

                SELECT
                    Source_System,

                    Canonical_Commodity,

                    State,
                    District,
                    Market,
                    Variety,
                    Grade,

                    Arrival_Date,

                    Min_Price,
                    Max_Price,
                    Modal_Price

                FROM source_union

                WHERE Arrival_Date
                      BETWEEN DATE '{API_START}'
                          AND DATE '{V1_END}'
            ),

            keyed AS (

                SELECT
                    *,

                    {strict_identity_hash}
                        AS Strict_Identity_Key,

                    {punctuation_identity_hash}
                        AS Punctuation_Identity_Key,

                    {complete_identity_sql}
                        AS Identity_Complete,

                    COALESCE(

                        Min_Price IS NOT NULL
                        AND Max_Price IS NOT NULL
                        AND Modal_Price IS NOT NULL

                        AND isfinite(Min_Price)
                        AND isfinite(Max_Price)
                        AND isfinite(Modal_Price)

                        AND Min_Price > 0
                        AND Max_Price > 0
                        AND Modal_Price > 0

                        AND Min_Price <= Max_Price

                        AND Modal_Price >= Min_Price
                        AND Modal_Price <= Max_Price,

                        FALSE

                    ) AS Price_Evidence_Eligible

                FROM overlap
            )

            SELECT
                *,

                CASE
                    WHEN Price_Evidence_Eligible
                    THEN {price_tuple_hash}
                    ELSE NULL
                END AS Price_Tuple_Key

            FROM keyed
            """
        )

        overlap_rows = scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM overlap_keys
            """,
        )

        expected_overlap_rows = v1_overlap_rows + api_overlap_rows

        if overlap_rows != expected_overlap_rows:
            raise AssertionError(
                "Overlap identity input row count does not reconcile."
            )

        conn.execute(
            """
            CREATE TEMP TABLE identity_profile AS

            SELECT
                Punctuation_Identity_Key,

                COUNT(
                    DISTINCT CASE
                        WHEN Source_System = 'V1'
                        THEN Strict_Identity_Key
                    END
                ) AS V1_Identity_Count,

                COUNT(
                    DISTINCT CASE
                        WHEN Source_System = 'HISTORICAL_API'
                        THEN Strict_Identity_Key
                    END
                ) AS API_Identity_Count

            FROM overlap_keys

            WHERE Identity_Complete

            GROUP BY Punctuation_Identity_Key
            """
        )

        conn.execute(
            """
            CREATE TEMP TABLE identity_prices AS

            SELECT DISTINCT
                Source_System,
                Punctuation_Identity_Key,
                Strict_Identity_Key,
                Price_Tuple_Key

            FROM overlap_keys

            WHERE Identity_Complete
              AND Price_Evidence_Eligible
              AND Price_Tuple_Key IS NOT NULL
            """
        )

        conn.execute(
            """
            CREATE TEMP TABLE shared_price_tuples AS

            SELECT
                v.Punctuation_Identity_Key,

                COUNT(
                    DISTINCT v.Price_Tuple_Key
                ) AS Shared_Price_Tuple_Count

            FROM identity_prices v

            INNER JOIN identity_prices a

                ON a.Punctuation_Identity_Key =
                   v.Punctuation_Identity_Key

               AND a.Price_Tuple_Key =
                   v.Price_Tuple_Key

               AND a.Source_System = 'HISTORICAL_API'

            WHERE v.Source_System = 'V1'

            GROUP BY v.Punctuation_Identity_Key
            """
        )

        # ----------------------------------------------------
        # 3N. Build conservative rule-matched crosswalk
        # ----------------------------------------------------

        conn.execute(
            f"""
            CREATE TEMP TABLE rule_matched_crosswalk AS

            SELECT
                p.Punctuation_Identity_Key,

                p.V1_Identity_Count,
                p.API_Identity_Count,

                MAX(
                    CASE
                        WHEN i.Source_System = 'V1'
                        THEN i.Strict_Identity_Key
                    END
                ) AS V1_Strict_Identity_Key,

                MAX(
                    CASE
                        WHEN i.Source_System = 'HISTORICAL_API'
                        THEN i.Strict_Identity_Key
                    END
                ) AS API_Strict_Identity_Key,

                s.Shared_Price_Tuple_Count

            FROM identity_profile p

            INNER JOIN identity_prices i

                ON i.Punctuation_Identity_Key =
                   p.Punctuation_Identity_Key

            INNER JOIN shared_price_tuples s

                ON s.Punctuation_Identity_Key =
                   p.Punctuation_Identity_Key

            WHERE p.V1_Identity_Count = 1
              AND p.API_Identity_Count = 1

              AND s.Shared_Price_Tuple_Count
                  >= {MIN_SHARED_PRICE_TUPLES_FOR_LINK}

            GROUP BY
                p.Punctuation_Identity_Key,
                p.V1_Identity_Count,
                p.API_Identity_Count,
                s.Shared_Price_Tuple_Count
            """
        )

        rule_matched_link_count = scalar(
            conn,
            """
            SELECT COUNT(*)
            FROM rule_matched_crosswalk
            """,
        )

        duplicate_crosswalk_keys = scalar(
            conn,
            """
            SELECT COUNT(*)

            FROM (
                SELECT Punctuation_Identity_Key

                FROM rule_matched_crosswalk

                GROUP BY Punctuation_Identity_Key

                HAVING COUNT(*) > 1
            )
            """,
        )

        if duplicate_crosswalk_keys:
            raise AssertionError(
                "Duplicate identity keys found in rule-matched crosswalk."
            )

        print(f"Overlap observations examined: {overlap_rows:,}")

        print(
            "Rule-matched one-to-one identities: "
            f"{rule_matched_link_count:,}"
        )

        # ----------------------------------------------------
        # 3O. Build ID expressions
        # ----------------------------------------------------

        observation_id_hash = structured_hash_expression([
            ("source_system", "u.Source_System"),
            ("source_name", "u.Source_Name"),
            ("source_file", "u.Source_File"),
            (
                "source_file_row_number",
                "u.Source_File_Row_Number",
            ),
        ])

        canonical_cross_source_identity_hash = structured_hash_expression([
            ("link_type", "'CROSS_SOURCE_RULE_MATCH'"),
            (
                "punctuation_identity_key",
                "k.Punctuation_Identity_Key",
            ),
        ])

        canonical_source_local_identity_hash = structured_hash_expression([
            ("link_type", "'SOURCE_LOCAL'"),
            ("source_system", "k.Source_System"),
            ("source_name", "k.Source_Name"),
            ("strict_identity_key", "k.Strict_Identity_Key"),
        ])

        canonical_incomplete_identity_hash = structured_hash_expression([
            ("link_type", "'OBSERVATION_LOCAL'"),
            ("observation_id", "k.Observation_ID"),
        ])

        canonical_record_hash = structured_hash_expression([
            ("canonical_identity_id", "Canonical_Identity_ID"),
            ("price_tuple_key", "Price_Tuple_Key"),
        ])

        individual_record_hash = structured_hash_expression([
            ("observation_id", "Observation_ID"),
        ])

        # CRITICAL:
        # Only Price_Evidence_Eligible tuples receive a shared price key.
        # Complete but invalid tuples remain individual observations.

        # ----------------------------------------------------
        # 3P. Write full or test source-observation dataset
        #     partitioned by year and month
        # ----------------------------------------------------

        print("\nWriting partitioned source-observation dataset...")

        conn.execute(
            f"""
            COPY (

                WITH scoped AS (

                    SELECT *

                    FROM source_union

                    {source_scope_filter}
                ),

                keyed AS (

                    SELECT
                        u.*,

                        {strict_identity_hash}
                            AS Strict_Identity_Key,

                        {punctuation_identity_hash}
                            AS Punctuation_Identity_Key,

                        {complete_identity_sql}
                            AS Identity_Complete,

                        COALESCE(

                            Min_Price IS NOT NULL
                            AND Max_Price IS NOT NULL
                            AND Modal_Price IS NOT NULL

                            AND isfinite(Min_Price)
                            AND isfinite(Max_Price)
                            AND isfinite(Modal_Price),

                            FALSE

                        ) AS Has_Complete_Price_Tuple,

                        COALESCE(

                            Min_Price IS NOT NULL
                            AND Max_Price IS NOT NULL
                            AND Modal_Price IS NOT NULL

                            AND isfinite(Min_Price)
                            AND isfinite(Max_Price)
                            AND isfinite(Modal_Price)

                            AND Min_Price > 0
                            AND Max_Price > 0
                            AND Modal_Price > 0

                            AND Min_Price <= Max_Price

                            AND Modal_Price >= Min_Price
                            AND Modal_Price <= Max_Price,

                            FALSE

                        ) AS Price_Evidence_Eligible,

                        {observation_id_hash}
                            AS Observation_ID

                    FROM scoped u
                ),

                with_price_key AS (

                    SELECT
                        *,

                        CASE

                            WHEN Price_Evidence_Eligible
                            THEN {price_tuple_hash}

                            ELSE NULL

                        END AS Price_Tuple_Key

                    FROM keyed
                ),

                linked AS (

                    SELECT
                        k.*,

                        CASE

                            WHEN NOT k.Identity_Complete

                                THEN 'INCOMPLETE_IDENTITY'

                            WHEN r.Punctuation_Identity_Key IS NOT NULL

                                THEN 'RULE_MATCHED_ONE_TO_ONE_SHARED_PRICE'

                            WHEN
                                COALESCE(p.V1_Identity_Count, 0) > 0
                                AND COALESCE(p.API_Identity_Count, 0) > 0
                                AND (
                                    p.V1_Identity_Count > 1
                                    OR p.API_Identity_Count > 1
                                )

                                THEN 'AMBIGUOUS_PUNCTUATION_KEY'

                            WHEN p.V1_Identity_Count = 1
                             AND p.API_Identity_Count = 1

                                THEN 'ONE_TO_ONE_NO_SHARED_VALID_PRICE_TUPLE'

                            ELSE 'SOURCE_ONLY_IDENTITY'

                        END AS Cross_Source_Link_Status,

                        CASE

                            WHEN NOT k.Identity_Complete

                                THEN {canonical_incomplete_identity_hash}

                            WHEN r.Punctuation_Identity_Key IS NOT NULL

                                THEN {canonical_cross_source_identity_hash}

                            ELSE {canonical_source_local_identity_hash}

                        END AS Canonical_Identity_ID

                    FROM with_price_key k

                    LEFT JOIN identity_profile p

                        ON p.Punctuation_Identity_Key =
                           k.Punctuation_Identity_Key

                       AND k.Arrival_Date
                           BETWEEN DATE '{API_START}'
                               AND DATE '{V1_END}'

                    LEFT JOIN rule_matched_crosswalk r

                        ON r.Punctuation_Identity_Key =
                           k.Punctuation_Identity_Key

                       AND k.Arrival_Date
                           BETWEEN DATE '{API_START}'
                               AND DATE '{V1_END}'
                ),

                final_rows AS (

                    SELECT
                        *,

                        CASE

                            WHEN Identity_Complete
                             AND Price_Evidence_Eligible

                                THEN {canonical_record_hash}

                            ELSE {individual_record_hash}

                        END AS Canonical_Record_ID

                    FROM linked
                )

                SELECT
                    *,

                    CAST(year(Arrival_Date) AS INTEGER)
                        AS partition_year,

                    CAST(month(Arrival_Date) AS INTEGER)
                        AS partition_month

                FROM final_rows

            )

            TO {sql_string(staged_source_dir)}

            (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 250000,
                PARTITION_BY (partition_year, partition_month)
            )
            """
        )

        source_files = get_parquet_files(staged_source_dir)

        if not source_files:
            raise RuntimeError(
                "The source-observation Parquet dataset was not created."
            )

        print(
            f"Source Parquet files created: {len(source_files):,}"
        )

        # ----------------------------------------------------
        # 3Q. Group source files by year/month partition
        # ----------------------------------------------------

        month_to_source_files: dict[
            tuple[int, int],
            list[Path]
        ] = {}

        for path in source_files:

            year_value = get_partition_value(
                path,
                "partition_year",
            )

            month_value = get_partition_value(
                path,
                "partition_month",
            )

            if year_value is None or month_value is None:
                raise ValueError(
                    "Unable to identify source partition year/month "
                    f"from path: {path}"
                )

            month_to_source_files.setdefault(
                (year_value, month_value),
                [],
            ).append(path)

        # ----------------------------------------------------
        # 3R. Monthly source validation and ID uniqueness
        #
        # Check:
        #   COUNT(*) = COUNT(DISTINCT Observation_ID)
        #
        # The ID contains source system, source name, source file
        # and physical row number. Each source file is included
        # only once, and each physical row has one arrival date.
        # Therefore a source row belongs to one and only one
        # year/month partition. Monthly uniqueness plus these
        # locator constraints establishes practical global
        # uniqueness, subject to cryptographic hash collision risk.
        # ----------------------------------------------------

        print("\nChecking monthly Observation_ID uniqueness...")

        monthly_id_audit = []

        source_output_rows = 0
        source_first_date = None
        source_last_date = None

        for (year_value, month_value), month_files in sorted(
            month_to_source_files.items()
        ):

            month_name = f"{year_value}-{month_value:02d}"

            stats = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS Row_Count,

                    COUNT(DISTINCT Observation_ID)
                        AS Distinct_Observation_ID_Count,

                    COUNT(*) FILTER (
                        WHERE Observation_ID IS NULL
                    ) AS Null_Observation_ID_Count,

                    COUNT(*) FILTER (
                        WHERE Canonical_Identity_ID IS NULL
                    ) AS Null_Canonical_Identity_ID_Count,

                    COUNT(*) FILTER (
                        WHERE Canonical_Record_ID IS NULL
                    ) AS Null_Canonical_Record_ID_Count,

                    MIN(Arrival_Date) AS First_Date,
                    MAX(Arrival_Date) AS Last_Date

                FROM read_parquet(
                    {sql_file_list(month_files)},
                    union_by_name = true
                )
                """
            ).fetchone()

            (
                row_count,
                distinct_id_count,
                null_observation_ids,
                null_identity_ids,
                null_record_ids,
                month_first_date,
                month_last_date,
            ) = stats

            duplicate_id_count = row_count - distinct_id_count

            if null_observation_ids or null_identity_ids or null_record_ids:
                raise AssertionError(
                    f"NULL generated identifiers found in {month_name}."
                )

            if duplicate_id_count != 0:
                raise AssertionError(
                    f"Observation_ID duplicates found in {month_name}: "
                    f"{duplicate_id_count:,}"
                )

            # Verify that every observation in this partition
            # actually belongs to the partition month.
            wrong_month_rows = scalar(
                conn,
                f"""
                SELECT COUNT(*)

                FROM read_parquet(
                    {sql_file_list(month_files)},
                    union_by_name = true
                )

                WHERE year(Arrival_Date) <> {year_value}
                   OR month(Arrival_Date) <> {month_value}
                """,
            )

            if wrong_month_rows:
                raise AssertionError(
                    f"{wrong_month_rows:,} observations are stored "
                    f"under the wrong partition: {month_name}."
                )

            monthly_id_audit.append(
                {
                    "Year": year_value,
                    "Month": month_value,
                    "Month_Label": month_name,
                    "Source_Observation_Count": row_count,
                    "Distinct_Observation_ID_Count": distinct_id_count,
                    "Duplicate_Observation_ID_Count": duplicate_id_count,
                    "Null_Observation_ID_Count": null_observation_ids,
                    "Uniqueness_Status": "PASS",
                }
            )

            source_output_rows += row_count

            if (
                source_first_date is None
                or month_first_date < source_first_date
            ):
                source_first_date = month_first_date

            if (
                source_last_date is None
                or month_last_date > source_last_date
            ):
                source_last_date = month_last_date

            print(
                f"  {month_name}: {row_count:,} rows, "
                f"{distinct_id_count:,} unique IDs"
            )

        if source_output_rows != selected_source_rows_expected:
            raise AssertionError(
                "Partitioned source dataset row count does not match "
                "the selected source inputs.\n"
                f"Expected: {selected_source_rows_expected:,}\n"
                f"Actual:   {source_output_rows:,}"
            )

        # Save monthly uniqueness audit in staging.
        write_csv(
            staged_reports[7],
            [
                "Year",
                "Month",
                "Month_Label",
                "Source_Observation_Count",
                "Distinct_Observation_ID_Count",
                "Duplicate_Observation_ID_Count",
                "Null_Observation_ID_Count",
                "Uniqueness_Status",
            ],
            monthly_id_audit,
        )

        print(
            f"Source observations written: {source_output_rows:,}"
        )

        print(
            f"Source date range in this build: "
            f"{source_first_date} to {source_last_date}"
        )

        # ----------------------------------------------------
        # 3S. Build canonical dataset month by month
        #
        # Same-source and cross-source exact eligible tuples
        # are grouped together.
        #
        # The provenance dataset retains every original row.
        # ----------------------------------------------------

        print("\nBuilding canonical price dataset month by month...")

        canonical_files = []

        canonical_record_count = 0
        canonical_source_observation_sum = 0

        canonical_first_date = None
        canonical_last_date = None

        multi_source_outside_overlap = 0

        for index, (year_value, month_value) in enumerate(
            months_to_process,
            start=1,
        ):

            month_files = month_to_source_files.get(
                (year_value, month_value),
                [],
            )

            if not month_files:
                continue

            month_name = f"{year_value}-{month_value:02d}"

            month_output = (
                staged_canonical_dir
                / f"{month_name}.parquet"
            )

            print(
                f"[{index:03d}/{len(months_to_process):03d}] "
                f"Canonical aggregation: {month_name}"
            )

            monthly_query = f"""
                WITH aggregated AS (

                    SELECT
                        Canonical_Record_ID,
                        Canonical_Identity_ID,
                        Arrival_Date,

                        MIN(Canonical_Commodity)
                            AS Canonical_Commodity,

                        -- Use the same rounded values as the
                        -- Price_Tuple_Key construction.

                        CAST(
                            MIN(round(Min_Price, 6))
                            AS DOUBLE
                        ) AS Min_Price,

                        CAST(
                            MIN(round(Max_Price, 6))
                            AS DOUBLE
                        ) AS Max_Price,

                        CAST(
                            MIN(round(Modal_Price, 6))
                            AS DOUBLE
                        ) AS Modal_Price,

                        MIN(Price_Tuple_Key)
                            AS Price_Tuple_Key,

                        -- Representative display labels.
                        MIN(State) AS State,
                        MIN(District) AS District,
                        MIN(Market) AS Market,
                        MIN(Variety) AS Variety,
                        MIN(Grade) AS Grade,

                        -- Preserve every distinct label variant.

                        string_agg(
                            DISTINCT State,
                            ' || ' ORDER BY State
                        ) AS State_Label_Variants,

                        string_agg(
                            DISTINCT District,
                            ' || ' ORDER BY District
                        ) AS District_Label_Variants,

                        string_agg(
                            DISTINCT Market,
                            ' || ' ORDER BY Market
                        ) AS Market_Label_Variants,

                        string_agg(
                            DISTINCT Variety,
                            ' || ' ORDER BY Variety
                        ) AS Variety_Label_Variants,

                        string_agg(
                            DISTINCT Grade,
                            ' || ' ORDER BY Grade
                        ) AS Grade_Label_Variants,

                        string_agg(
                            DISTINCT Cross_Source_Link_Status,
                            '; ' ORDER BY Cross_Source_Link_Status
                        ) AS Cross_Source_Link_Status,

                        COUNT(*) AS Source_Observation_Count,

                        SUM(
                            CASE
                                WHEN Source_System = 'V1' THEN 1
                                ELSE 0
                            END
                        ) AS V1_Observation_Count,

                        SUM(
                            CASE
                                WHEN Source_System = 'HISTORICAL_API'
                                THEN 1
                                ELSE 0
                            END
                        ) AS Historical_API_Observation_Count,

                        SUM(
                            CASE
                                WHEN V1_Is_Forecast_Eligible IS TRUE
                                THEN 1
                                ELSE 0
                            END
                        ) AS V1_Forecast_Eligible_Observation_Count,

                        CAST(
                            MAX(
                                CASE
                                    WHEN Source_System = 'V1' THEN 1
                                    ELSE 0
                                END
                            ) AS BOOLEAN
                        ) AS Has_V1_Source,

                        CAST(
                            MAX(
                                CASE
                                    WHEN Source_System = 'HISTORICAL_API'
                                    THEN 1
                                    ELSE 0
                                END
                            ) AS BOOLEAN
                        ) AS Has_Historical_API_Source,

                        CAST(
                            MAX(
                                CASE
                                    WHEN Source_Name =
                                      'DATA_GOV_IN_HISTORICAL_VARIETY_WISE_ONION_PILOT'
                                    THEN 1
                                    ELSE 0
                                END
                            ) AS BOOLEAN
                        ) AS Has_Onion_Pilot_Source,

                        CAST(
                            MAX(
                                CASE
                                    WHEN Source_Name =
                                      'DATA_GOV_IN_HISTORICAL_VARIETY_WISE'
                                    THEN 1
                                    ELSE 0
                                END
                            ) AS BOOLEAN
                        ) AS Has_Regular_Historical_API_Source,

                        bool_and(Identity_Complete)
                            AS Identity_Complete,

                        bool_and(Has_Complete_Price_Tuple)
                            AS Has_Complete_Price_Tuple,

                        bool_and(Price_Evidence_Eligible)
                            AS Price_Evidence_Eligible

                    FROM read_parquet(
                        {sql_file_list(month_files)},
                        union_by_name = true
                    )

                    GROUP BY
                        Canonical_Record_ID,
                        Canonical_Identity_ID,
                        Arrival_Date
                )

                SELECT
                    *,

                    (
                        CAST(Has_V1_Source AS INTEGER)
                        +
                        CAST(Has_Historical_API_Source AS INTEGER)
                    ) AS Source_System_Count,

                    (
                        CAST(Has_V1_Source AS INTEGER)
                        +
                        CAST(Has_Onion_Pilot_Source AS INTEGER)
                        +
                        CAST(
                            Has_Regular_Historical_API_Source AS INTEGER
                        )
                    ) AS Source_Dataset_Count,

                    concat_ws(
                        '; ',

                        CASE
                            WHEN Has_V1_Source THEN 'V1'
                        END,

                        CASE
                            WHEN Has_Historical_API_Source
                            THEN 'HISTORICAL_API'
                        END

                    ) AS Source_Systems,

                    concat_ws(
                        '; ',

                        CASE
                            WHEN Has_V1_Source
                            THEN 'V1_CLEANED_KAGGLE_AGMARKNET'
                        END,

                        CASE
                            WHEN Has_Onion_Pilot_Source
                            THEN 'HISTORICAL_API_ONION_PILOT'
                        END,

                        CASE
                            WHEN Has_Regular_Historical_API_Source
                            THEN 'HISTORICAL_API_DAILY_FILES'
                        END

                    ) AS Source_Datasets

                FROM aggregated
            """

            copy_query(
                conn,
                monthly_query,
                month_output,
            )

            if (
                not month_output.exists()
                or month_output.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Canonical output missing or empty: {month_name}"
                )

            month_stats = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS Canonical_Record_Count,

                    COUNT(DISTINCT Canonical_Record_ID)
                        AS Distinct_Canonical_Record_ID_Count,

                    SUM(Source_Observation_Count)
                        AS Source_Observation_Count,

                    MIN(Arrival_Date) AS First_Date,
                    MAX(Arrival_Date) AS Last_Date,

                    COUNT(*) FILTER (
                        WHERE Has_V1_Source
                          AND Has_Historical_API_Source
                          AND Arrival_Date
                              NOT BETWEEN DATE '{API_START}'
                                  AND DATE '{V1_END}'
                    ) AS Multi_Source_Outside_Overlap

                FROM read_parquet(
                    {sql_string(month_output)}
                )
                """
            ).fetchone()

            (
                month_canonical_rows,
                month_distinct_canonical_ids,
                month_source_sum,
                month_first_date,
                month_last_date,
                month_multi_source_outside_overlap,
            ) = month_stats

            if month_source_sum is None:
                raise AssertionError(
                    f"Canonical source count is NULL for {month_name}."
                )

            if month_canonical_rows != month_distinct_canonical_ids:
                raise AssertionError(
                    f"Canonical_Record_ID is not unique in {month_name}."
                )

            canonical_record_count += month_canonical_rows

            canonical_source_observation_sum += month_source_sum

            multi_source_outside_overlap += (
                month_multi_source_outside_overlap
            )

            if (
                canonical_first_date is None
                or month_first_date < canonical_first_date
            ):
                canonical_first_date = month_first_date

            if (
                canonical_last_date is None
                or month_last_date > canonical_last_date
            ):
                canonical_last_date = month_last_date

            canonical_files.append(month_output)

        if not canonical_files:
            raise RuntimeError(
                "No canonical monthly Parquet files were created."
            )

        # ----------------------------------------------------
        # 3T. Validate canonical conservation
        # ----------------------------------------------------

        print("\nValidating canonical dataset...")

        if canonical_source_observation_sum != source_output_rows:
            raise AssertionError(
                "Canonical dataset does not account for every "
                "source observation.\n"
                f"Source rows: {source_output_rows:,}\n"
                f"Canonical source-count sum: "
                f"{canonical_source_observation_sum:,}"
            )

        if multi_source_outside_overlap:
            raise AssertionError(
                f"{multi_source_outside_overlap:,} multi-source canonical "
                "records were found outside the V1/API overlap."
            )

        if canonical_first_date != source_first_date:
            raise AssertionError(
                "Canonical first date does not match source first date."
            )

        if canonical_last_date != source_last_date:
            raise AssertionError(
                "Canonical last date does not match source last date."
            )

        print(f"Canonical records: {canonical_record_count:,}")

        print(
            "Source observations represented in canonical dataset: "
            f"{canonical_source_observation_sum:,}"
        )

        # ----------------------------------------------------
        # 3U. Write rule-matched crosswalk
        # ----------------------------------------------------

        print("\nWriting rule-matched identity crosswalk...")

        copy_query(
            conn,
            """
            SELECT *
            FROM rule_matched_crosswalk
            """,
            staged_crosswalk,
        )

        staged_crosswalk_count = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {sql_string(staged_crosswalk)}
            )
            """,
        )

        if staged_crosswalk_count != rule_matched_link_count:
            raise AssertionError(
                "Crosswalk output count does not reconcile."
            )

        # ----------------------------------------------------
        # 3V. Prepare Parquet file lists for reports
        # ----------------------------------------------------

        source_files = get_parquet_files(staged_source_dir)
        canonical_files = get_parquet_files(staged_canonical_dir)

        if not source_files or not canonical_files:
            raise RuntimeError(
                "Source or canonical output directory has no Parquet files."
            )

        source_file_list = sql_file_list(source_files)
        canonical_file_list = sql_file_list(canonical_files)

        # ----------------------------------------------------
        # 3W. Source summary report
        # ----------------------------------------------------

        print("\nWriting audit reports...")

        copy_query(
            conn,
            f"""
            SELECT
                Source_System,
                Source_Name,
                Canonical_Commodity,

                COUNT(*) AS Observation_Count,

                MIN(Arrival_Date) AS First_Observation_Date,
                MAX(Arrival_Date) AS Last_Observation_Date,

                COUNT(DISTINCT State) AS State_Count,
                COUNT(DISTINCT District) AS District_Count,
                COUNT(DISTINCT Market) AS Market_Count

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            GROUP BY
                Source_System,
                Source_Name,
                Canonical_Commodity

            ORDER BY
                Source_System,
                Source_Name,
                Canonical_Commodity
            """,
            staged_reports[0],
            file_format="CSV",
        )

        # ----------------------------------------------------
        # 3W-1. Identity link status report
        # ----------------------------------------------------

        copy_query(
            conn,
            f"""
            SELECT
                Cross_Source_Link_Status,

                Source_System,
                Source_Name,

                COUNT(*) AS Observation_Count,

                SUM(
                    CASE
                        WHEN Identity_Complete THEN 1
                        ELSE 0
                    END
                ) AS Complete_Identity_Count,

                SUM(
                    CASE
                        WHEN Price_Evidence_Eligible THEN 1
                        ELSE 0
                    END
                ) AS Price_Evidence_Eligible_Count

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            GROUP BY
                Cross_Source_Link_Status,
                Source_System,
                Source_Name

            ORDER BY
                Cross_Source_Link_Status,
                Source_System,
                Source_Name
            """,
            staged_reports[1],
            file_format="CSV",
        )

        # ----------------------------------------------------
        # 3W-2. Canonical source summary
        # ----------------------------------------------------

        copy_query(
            conn,
            f"""
            SELECT
                Has_V1_Source,
                Has_Historical_API_Source,
                Has_Onion_Pilot_Source,
                Has_Regular_Historical_API_Source,

                COUNT(*) AS Canonical_Record_Count,

                SUM(Source_Observation_Count)
                    AS Source_Observation_Count

            FROM read_parquet(
                {canonical_file_list},
                union_by_name = true
            )

            GROUP BY
                Has_V1_Source,
                Has_Historical_API_Source,
                Has_Onion_Pilot_Source,
                Has_Regular_Historical_API_Source

            ORDER BY
                Has_V1_Source DESC,
                Has_Historical_API_Source DESC
            """,
            staged_reports[2],
            file_format="CSV",
        )

        # ----------------------------------------------------
        # 3W-3. Commodity coverage for all 45 commodities
        # ----------------------------------------------------

        conn.execute(
            f"""
            CREATE TEMP VIEW source_commodity_counts AS

            SELECT
                Canonical_Commodity,

                COUNT(*) FILTER (
                    WHERE Source_System = 'V1'
                ) AS V1_Observation_Count,

                COUNT(*) FILTER (
                    WHERE Source_System = 'HISTORICAL_API'
                ) AS Historical_API_Observation_Count

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            GROUP BY Canonical_Commodity
            """
        )

        conn.execute(
            """
            CREATE TEMP VIEW commodity_coverage AS

            SELECT
                m.Canonical_Commodity,

                COALESCE(
                    s.V1_Observation_Count,
                    0
                ) AS V1_Observation_Count,

                COALESCE(
                    s.Historical_API_Observation_Count,
                    0
                ) AS Historical_API_Observation_Count,

                (
                    COALESCE(s.V1_Observation_Count, 0)
                    +
                    COALESCE(s.Historical_API_Observation_Count, 0)
                ) AS Total_Source_Observations,

                CASE

                    WHEN
                        COALESCE(s.V1_Observation_Count, 0) = 0
                        AND
                        COALESCE(
                            s.Historical_API_Observation_Count,
                            0
                        ) = 0

                        THEN 'NO_OBSERVATIONS'

                    WHEN COALESCE(s.V1_Observation_Count, 0) = 0
                        THEN 'API_ONLY'

                    WHEN
                        COALESCE(
                            s.Historical_API_Observation_Count,
                            0
                        ) = 0

                        THEN 'V1_ONLY'

                    ELSE 'V1_AND_API'

                END AS Coverage_Status

            FROM commodity_mapping m

            LEFT JOIN source_commodity_counts s

                ON s.Canonical_Commodity =
                   m.Canonical_Commodity
            """
        )

        copy_query(
            conn,
            """
            SELECT *

            FROM commodity_coverage

            ORDER BY Canonical_Commodity
            """,
            staged_reports[3],
            file_format="CSV",
        )

        coverage_rows = conn.execute(
            """
            SELECT
                Canonical_Commodity,
                V1_Observation_Count,
                Historical_API_Observation_Count,
                Total_Source_Observations,
                Coverage_Status

            FROM commodity_coverage

            ORDER BY Canonical_Commodity
            """
        ).fetchall()

        observed_commodities = sum(
            1
            for row in coverage_rows
            if row[4] != "NO_OBSERVATIONS"
        )

        commodities_without_observations = [
            row[0]
            for row in coverage_rows
            if row[4] == "NO_OBSERVATIONS"
        ]

        # ----------------------------------------------------
        # 3W-4. V1 commodity labels outside selected scope
        # ----------------------------------------------------

        copy_query(
            conn,
            """
            SELECT DISTINCT
                CAST(Project_Commodity AS VARCHAR)
                    AS V1_Project_Commodity

            FROM v1_parsed v

            LEFT JOIN commodity_mapping m

                ON m.Commodity_Key =
                   regexp_replace(
                       lower(
                           trim(
                               CAST(v.Project_Commodity AS VARCHAR)
                           )
                       ),
                       '[[:space:]]+',
                       ' ',
                       'g'
                   )

            WHERE m.Canonical_Commodity IS NULL

            ORDER BY V1_Project_Commodity
            """,
            staged_reports[4],
            file_format="CSV",
        )

        # ----------------------------------------------------
        # 3W-5. API file inventory report
        # ----------------------------------------------------

        copy_query(
            conn,
            """
            SELECT
                File_Date,
                File_Name,
                File_Path,
                Row_Count,
                File_Status

            FROM api_file_inventory

            ORDER BY File_Date
            """,
            staged_reports[5],
            file_format="CSV",
        )

        # ----------------------------------------------------
        # 3W-6. Onion daily count calendar
        #
        # Includes all 380 dates, even if a date has zero rows.
        # ----------------------------------------------------

        copy_query(
            conn,
            f"""
            WITH expected_dates AS (

                SELECT
                    CAST(day_value AS DATE) AS Arrival_Date

                FROM generate_series(
                    DATE '{API_START}',
                    DATE '{API_END}',
                    INTERVAL 1 DAY
                ) AS dates(day_value)
            ),

            observed_counts AS (

                SELECT
                    Parsed_Arrival_Date AS Arrival_Date,

                    COUNT(*) AS Pilot_Observation_Count,

                    COUNT(DISTINCT Market) AS Market_Count,
                    COUNT(DISTINCT State) AS State_Count,
                    COUNT(DISTINCT District) AS District_Count

                FROM onion_pilot_parsed

                GROUP BY Parsed_Arrival_Date
            )

            SELECT
                d.Arrival_Date,

                COALESCE(
                    o.Pilot_Observation_Count,
                    0
                ) AS Pilot_Observation_Count,

                COALESCE(
                    o.Market_Count,
                    0
                ) AS Market_Count,

                COALESCE(
                    o.State_Count,
                    0
                ) AS State_Count,

                COALESCE(
                    o.District_Count,
                    0
                ) AS District_Count,

                CASE
                    WHEN o.Arrival_Date IS NULL THEN FALSE
                    ELSE TRUE
                END AS Has_Pilot_Observations

            FROM expected_dates d

            LEFT JOIN observed_counts o
                ON o.Arrival_Date = d.Arrival_Date

            ORDER BY d.Arrival_Date
            """,
            staged_reports[6],
            file_format="CSV",
        )

        onion_calendar_count = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_csv(
                {sql_string(staged_reports[6])},
                header = true
            )
            """,
        )

        if onion_calendar_count != EXPECTED_DAILY_FILES:
            raise AssertionError(
                "Onion daily-count report does not contain 380 dates."
            )

        # ----------------------------------------------------
        # 3X. Summary data
        # ----------------------------------------------------

        source_summary = conn.execute(
            f"""
            SELECT
                Source_System,
                Source_Name,

                COUNT(*) AS Observation_Count,

                MIN(Arrival_Date) AS First_Date,
                MAX(Arrival_Date) AS Last_Date,

                COUNT(DISTINCT Canonical_Commodity)
                    AS Commodity_Count

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            GROUP BY
                Source_System,
                Source_Name

            ORDER BY
                Source_System,
                Source_Name
            """
        ).fetchall()

        canonical_source_summary = conn.execute(
            f"""
            SELECT
                Has_V1_Source,
                Has_Historical_API_Source,
                Has_Onion_Pilot_Source,
                Has_Regular_Historical_API_Source,

                COUNT(*) AS Canonical_Record_Count,

                SUM(Source_Observation_Count)
                    AS Source_Observation_Count

            FROM read_parquet(
                {canonical_file_list},
                union_by_name = true
            )

            GROUP BY
                Has_V1_Source,
                Has_Historical_API_Source,
                Has_Onion_Pilot_Source,
                Has_Regular_Historical_API_Source

            ORDER BY
                Has_V1_Source DESC,
                Has_Historical_API_Source DESC
            """
        ).fetchall()

        incomplete_identity_rows = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            WHERE NOT Identity_Complete
            """,
        )

        incomplete_price_tuple_rows = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            WHERE NOT Has_Complete_Price_Tuple
            """,
        )

        complete_but_ineligible_price_rows = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            WHERE Has_Complete_Price_Tuple
              AND NOT Price_Evidence_Eligible
            """,
        )

        price_evidence_eligible_rows = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {source_file_list},
                union_by_name = true
            )

            WHERE Price_Evidence_Eligible
            """,
        )

        source_summary_json = [
            {
                "source_system": row[0],
                "source_name": row[1],
                "observation_count": row[2],
                "first_date": str(row[3]),
                "last_date": str(row[4]),
                "commodity_count": row[5],
            }
            for row in source_summary
        ]

        canonical_source_summary_json = [
            {
                "has_v1_source": row[0],
                "has_historical_api_source": row[1],
                "has_onion_pilot_source": row[2],
                "has_regular_historical_api_source": row[3],
                "canonical_record_count": row[4],
                "source_observation_count": row[5],
            }
            for row in canonical_source_summary
        ]

        # ----------------------------------------------------
        # 3Y. API inventory statistics
        # ----------------------------------------------------

        api_empty_file_names = conn.execute(
            """
            SELECT File_Name

            FROM api_file_inventory

            WHERE File_Status = 'EMPTY'

            ORDER BY File_Date
            """
        ).fetchall()

        api_empty_file_names = [
            row[0]
            for row in api_empty_file_names
        ]

        # ----------------------------------------------------
        # 3Z. Build machine-readable summary
        # ----------------------------------------------------

        if test_mode:

            output_source_path = str(staged_source_dir)
            output_canonical_path = str(staged_canonical_dir)
            output_crosswalk_path = str(staged_crosswalk)
            output_report_path = str(staged_report_dir)

            build_scope = {
                "mode": "TEST_ONLY",
                "selected_month": selected_test_month,
                "note": (
                    "This is a representative monthly test. "
                    "It is not a full historical output and does not "
                    "replace production datasets."
                ),
            }

        else:

            output_source_path = str(source_final)
            output_canonical_path = str(canonical_final)
            output_crosswalk_path = str(crosswalk_final)
            output_report_path = str(REPORT_DIR)

            build_scope = {
                "mode": "FULL_BUILD",
                "selected_month": None,
                "note": (
                    "The complete selected historical period is included."
                ),
            }

        summary = {

            "project": "MandiMitra v2",

            "build_type": (
                "partitioned_historical_source_and_canonical_build"
            ),

            "build_date": date.today().isoformat(),

            "build_scope": build_scope,

            "duckdb_version": duckdb.__version__,

            "processing_design": {

                "identity_matching_period": (
                    "2025-11-01 through 2026-04-20 only"
                ),

                "source_dataset_layout": (
                    "Parquet partitioned by arrival year and month"
                ),

                "canonical_dataset_layout": (
                    "One monthly Parquet aggregation at a time"
                ),

                "canonical_tuple_policy": (
                    "Only complete, finite, positive and "
                    "range-consistent price tuples are eligible "
                    "for grouping."
                ),

                "same_source_duplicate_policy": (
                    "Identical eligible identity-and-price tuples "
                    "within the same source are grouped in the "
                    "canonical dataset. Their original observations "
                    "remain separately preserved in the provenance "
                    "dataset and are counted in Source_Observation_Count."
                ),

                "observation_id_uniqueness_policy": (
                    "Observation_ID uniqueness is checked per year/month "
                    "partition. IDs are derived from source system, "
                    "source name, physical source file and physical row "
                    "number. Each input file is included once, and each "
                    "physical row belongs to one arrival month. Under "
                    "these locator assumptions, an ID cannot occur in "
                    "two different monthly partitions except for a "
                    "cryptographic hash collision."
                ),

                "identity_match_interpretation": (
                    "RULE_MATCHED indicates a deterministic rule-based "
                    "match supported by shared valid price evidence. "
                    "It is not independent verification that two labels "
                    "refer to the same physical market."
                ),

                "threads": args.threads,

                "memory_limit": args.memory_limit,

                "max_temp_size": args.max_temp_size,

                "disk_preflight": disk_report,
            },

            "period_strategy": {

                "v1_baseline": {
                    "start": V1_START.isoformat(),
                    "end": V1_BASELINE_END.isoformat(),
                    "source": "V1",
                    "treatment": "retain_v1_observations",
                },

                "overlap": {
                    "start": API_START.isoformat(),
                    "end": V1_END.isoformat(),
                    "sources": ["V1", "HISTORICAL_API"],
                    "treatment": (
                        "retain_both_sources; rule-match only "
                        "one-to-one identities with shared valid "
                        "price tuples"
                    ),
                },

                "api_extension": {
                    "start": API_EXTENSION_START.isoformat(),
                    "end": API_END.isoformat(),
                    "source": "HISTORICAL_API",
                    "treatment": (
                        "retain_historical_api_observations"
                    ),
                },

                "current_daily_api": {
                    "start": CURRENT_DAILY_START.isoformat(),
                    "source": "CURRENT_DAILY_PRICE_API",
                    "treatment": (
                        "separate_live_ingestion_pipeline_not_included"
                    ),
                },
            },

            "inputs": {

                "v1_source": str(V1_SOURCE),

                "mapping_file": str(MAPPING_FILE),

                "historical_api_daily_directory": str(API_DAILY_DIR),

                "onion_pilot": str(ONION_PILOT),

                "historical_api_daily_file_count": len(api_files),

                "canonical_commodity_count": len(commodities),

                "canonical_commodities": commodities,
            },

            "counts": {

                "v1_observations": v1_rows,

                "v1_baseline_observations": v1_baseline_rows,

                "v1_overlap_observations": v1_overlap_rows,

                "v1_rows_before_start_excluded": v1_before_start,

                "v1_rows_after_end_excluded": v1_after_end,

                "historical_api_daily_observations": api_daily_rows,

                "onion_pilot_observations": onion_rows,

                "historical_api_overlap_observations": api_overlap_rows,

                "historical_api_extension_observations": api_extension_rows,

                "expected_full_source_observations": expected_full_source_rows,

                "source_observations_written_in_this_build":
                    source_output_rows,

                "canonical_price_records_written":
                    canonical_record_count,

                "canonical_source_observation_sum":
                    canonical_source_observation_sum,

                "rule_matched_identity_links":
                    rule_matched_link_count,

                "overlap_observations_examined":
                    overlap_rows,

                "observed_commodities_in_this_build":
                    observed_commodities,

                "commodities_without_observations_in_this_build":
                    commodities_without_observations,

                "incomplete_identity_observations_retained":
                    incomplete_identity_rows,

                "incomplete_price_tuple_observations_retained":
                    incomplete_price_tuple_rows,

                "complete_but_ineligible_price_tuples_retained_individually":
                    complete_but_ineligible_price_rows,

                "price_evidence_eligible_observations":
                    price_evidence_eligible_rows,

                "api_daily_files_in_inventory":
                    api_inventory_file_count,

                "api_daily_files_with_zero_rows":
                    api_empty_file_count,

                "api_daily_files_with_rows":
                    api_inventory_file_count - api_empty_file_count,

                "api_daily_file_inventory_row_sum":
                    api_inventory_row_sum,

                "api_empty_file_names":
                    api_empty_file_names,

                "onion_pilot_dates_with_observations":
                    onion_unique_dates,

                "onion_pilot_dates_without_observations":
                    EXPECTED_DAILY_FILES - onion_unique_dates,
            },

            "date_coverage": {

                "source_first_observation":
                    str(source_first_date),

                "source_last_observation":
                    str(source_last_date),

                "canonical_first_observation":
                    str(canonical_first_date),

                "canonical_last_observation":
                    str(canonical_last_date),
            },

            "date_validation": {

                "v1_invalid_dates":
                    v1_bad_dates,

                "api_invalid_dates":
                    api_bad_dates,

                "api_rows_outside_window":
                    api_outside_window,

                "api_filename_date_mismatches":
                    api_filename_mismatches,

                "onion_invalid_dates":
                    onion_bad_dates,

                "onion_rows_outside_window":
                    onion_outside_window,
            },

            "validation": {

                "v1_period_counts_reconcile": (
                    v1_rows == v1_baseline_rows + v1_overlap_rows
                ),

                "api_period_counts_reconcile": (
                    api_overlap_rows + api_extension_rows
                    == api_daily_rows + onion_rows
                ),

                "api_file_inventory_contains_380_files": (
                    api_inventory_file_count == EXPECTED_DAILY_FILES
                ),

                "api_file_inventory_counts_reconcile": (
                    api_inventory_row_sum == api_daily_rows
                ),

                "source_rows_written_match_expected_scope": (
                    source_output_rows == selected_source_rows_expected
                ),

                "monthly_observation_ids_unique": (
                    all(
                        row["Duplicate_Observation_ID_Count"] == 0
                        and row["Null_Observation_ID_Count"] == 0
                        for row in monthly_id_audit
                    )
                ),

                "canonical_source_count_sum_matches_source_rows": (
                    canonical_source_observation_sum == source_output_rows
                ),

                "canonical_first_date_matches_source": (
                    canonical_first_date == source_first_date
                ),

                "canonical_last_date_matches_source": (
                    canonical_last_date == source_last_date
                ),

                "crosswalk_has_no_duplicate_keys": (
                    duplicate_crosswalk_keys == 0
                ),

                "no_multi_source_records_outside_overlap": (
                    multi_source_outside_overlap == 0
                ),

                "onion_daily_calendar_contains_380_dates": (
                    onion_calendar_count == EXPECTED_DAILY_FILES
                ),
            },

            "source_summary": source_summary_json,

            "canonical_source_summary":
                canonical_source_summary_json,

            "onion_reconciliation": {

                "status": "NOT_PERFORMED",

                "comparison_performed": False,

                "known_checkpoint_difference_rows":
                    KNOWN_ONION_CHECKPOINT_DIFFERENCE_ROWS,

                "pilot_observation_count": onion_rows,

                "pilot_dates_with_observations": onion_unique_dates,

                "pilot_dates_without_observations":
                    EXPECTED_DAILY_FILES - onion_unique_dates,

                "full_run_checkpoint_input": None,

                "daily_counts_report": str(staged_reports[6]),

                "note": (
                    "The Onion pilot is used as the row-level historical "
                    "API input. Daily counts are exported for all 380 "
                    "dates, including zero-count dates. The full-run "
                    "checkpoint counts were not supplied to this build. "
                    "The previously identified 332-row difference "
                    "remains unresolved."
                ),
            },

            "output_layout": {

                "source_dataset": output_source_path,

                "canonical_dataset": output_canonical_path,

                "identity_crosswalk": output_crosswalk_path,

                "reports_directory": output_report_path,

                "parquet_layout": (
                    "Source and canonical outputs are Parquet dataset "
                    "directories, not individual Parquet files."
                ),
            },

            "important_notes": [

                (
                    "The full V1 cleaned source is used, not the "
                    "smaller V1 application dataset."
                ),

                (
                    "The provenance dataset retains every selected "
                    "source observation."
                ),

                (
                    "The canonical dataset represents unique eligible "
                    "identity-and-price tuples."
                ),

                (
                    "Repeated eligible tuples within the same source "
                    "are grouped in the canonical dataset."
                ),

                (
                    "Source_Observation_Count records how many source "
                    "observations contributed to each canonical record."
                ),

                (
                    "Canonical record counts are not raw source "
                    "observation counts."
                ),

                (
                    "Incomplete identities and incomplete or ineligible "
                    "price tuples remain individually represented."
                ),

                (
                    "Only Price_Evidence_Eligible tuples can be grouped."
                ),

                (
                    "A rule match is not independent physical-market "
                    "verification."
                ),

                (
                    "The source-observation dataset preserves all "
                    "original label spellings and source-level fields."
                ),

                (
                    "The canonical dataset retains representative labels "
                    "and distinct label variants."
                ),

                (
                    "The API file inventory records empty files rather "
                    "than silently dropping them."
                ),

                (
                    "The current Daily Price API from 16 November 2026 "
                    "onward is not included."
                ),

                (
                    "The Onion 332-row checkpoint discrepancy remains "
                    "unresolved."
                ),
            ],
        }

        # ----------------------------------------------------
        # 3AA. Validate critical conditions
        # ----------------------------------------------------

        critical_checks = [

            summary["validation"]["v1_period_counts_reconcile"],

            summary["validation"]["api_period_counts_reconcile"],

            summary["validation"]["api_file_inventory_contains_380_files"],

            summary["validation"]["api_file_inventory_counts_reconcile"],

            summary["validation"]["source_rows_written_match_expected_scope"],

            summary["validation"]["monthly_observation_ids_unique"],

            summary["validation"][
                "canonical_source_count_sum_matches_source_rows"
            ],

            summary["validation"]["canonical_first_date_matches_source"],

            summary["validation"]["canonical_last_date_matches_source"],

            summary["validation"]["crosswalk_has_no_duplicate_keys"],

            summary["validation"]["no_multi_source_records_outside_overlap"],

            summary["validation"]["onion_daily_calendar_contains_380_dates"],
        ]

        if not all(critical_checks):
            raise AssertionError(
                "At least one critical build validation failed."
            )

        # ----------------------------------------------------
        # 3AB. Write JSON summary
        # ----------------------------------------------------

        with staged_reports[8].open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=2,
                ensure_ascii=False,
            )

        # ----------------------------------------------------
        # 3AC. Validate staged outputs
        # ----------------------------------------------------

        print("\nValidating staged outputs...")

        if not get_parquet_files(staged_source_dir):
            raise RuntimeError(
                "Staged source dataset has no Parquet files."
            )

        if not get_parquet_files(staged_canonical_dir):
            raise RuntimeError(
                "Staged canonical dataset has no Parquet files."
            )

        for path in [staged_crosswalk, *staged_reports]:

            if not path.exists():
                raise FileNotFoundError(path)

            if path.stat().st_size == 0:
                raise ValueError(
                    f"Staged output is empty: {path}"
                )

        # Check that staged JSON is readable.
        with staged_reports[8].open(
            "r",
            encoding="utf-8",
        ) as file:
            staged_summary = json.load(file)

        if (
            staged_summary["counts"]["source_observations_written_in_this_build"]
            != source_output_rows
        ):
            raise AssertionError(
                "Staged JSON source count does not match the build."
            )

        # Check CSV headers.
        for path in staged_reports[:8]:

            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                header = next(csv.reader(file), None)

                if not header:
                    raise ValueError(
                        f"CSV output has no header: {path}"
                    )

        # Check crosswalk output row count.
        staged_crosswalk_rows = scalar(
            conn,
            f"""
            SELECT COUNT(*)

            FROM read_parquet(
                {sql_string(staged_crosswalk)}
            )
            """,
        )

        if staged_crosswalk_rows != rule_matched_link_count:
            raise AssertionError(
                "Staged crosswalk row count does not reconcile."
            )

        print("Staged Parquet, CSV and JSON checks passed.")

        # ----------------------------------------------------
        # 3AD. Close DuckDB before publishing
        # ----------------------------------------------------

        conn.close()
        conn = None

        # ----------------------------------------------------
        # 3AE. Test mode: keep test outputs, do not publish
        # ----------------------------------------------------

        if test_mode:

            build_succeeded = True

            # Temporary spill data is no longer needed.
            shutil.rmtree(
                build_root / "duckdb_temp",
                ignore_errors=True,
            )

            print("\n" + "=" * 68)
            print("MONTHLY TEST BUILD COMPLETED")
            print("=" * 68)

            print(f"Test month: {selected_test_month}")

            print(
                f"Source observations: {source_output_rows:,}"
            )

            print(
                f"Canonical price records: {canonical_record_count:,}"
            )

            print(
                f"Rule-matched overlap identities: "
                f"{rule_matched_link_count:,}"
            )

            print("\nTest outputs retained at:")
            print(f"  {build_root}")

            print("\nProduction outputs were not modified.")

        # ----------------------------------------------------
        # 3AF. Full mode: publish validated outputs
        # ----------------------------------------------------

        else:

            print("\nAll validations passed.")
            print("Publishing full historical outputs...")

            backup_root = (
                build_root / "previous_outputs_backup"
            )

            promote_outputs(
                staged_to_final,
                backup_root,
            )

            build_succeeded = True

            print("\n" + "=" * 68)
            print("FULL HISTORICAL BUILD COMPLETED")
            print("=" * 68)

            print(
                f"Source observations: {source_output_rows:,}"
            )

            print(
                f"Canonical price records: {canonical_record_count:,}"
            )

            print(
                f"Rule-matched identities: {rule_matched_link_count:,}"
            )

            print(
                f"Observed commodities: {observed_commodities}/45"
            )

            print(
                f"Date range: {source_first_date} to {source_last_date}"
            )

            print("\nFinal datasets:")
            print(f"  {source_final}")
            print(f"  {canonical_final}")
            print(f"  {crosswalk_final}")

            print("\nReports:")
            for path in report_finals:
                print(f"  {path}")

            print("\nOnion checkpoint reconciliation: NOT PERFORMED.")

            print(
                "Known unresolved Onion discrepancy: "
                f"{KNOWN_ONION_CHECKPOINT_DIFFERENCE_ROWS} rows."
            )

            print(
                "\nV1, raw API and historical API staging inputs "
                "were not modified."
            )

    except Exception:

        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

        print("\nBUILD FAILED.", file=sys.stderr)

        print(
            "Temporary build directory retained for inspection:",
            file=sys.stderr,
        )

        print(
            f"  {build_root}",
            file=sys.stderr,
        )

        print(
            "Existing production outputs were not intentionally "
            "published during the failed build.",
            file=sys.stderr,
        )

        raise

    finally:

        if build_succeeded and not test_mode:
            shutil.rmtree(
                build_root,
                ignore_errors=True,
            )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"\nBUILD FAILED: {exc}",
            file=sys.stderr,
        )

        raise