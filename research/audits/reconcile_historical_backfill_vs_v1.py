"""MandiMitra 2.0: reconcile historical API observations against the v1 cleaned source.

Read-only with respect to all source datasets. Outputs are written only beneath
`data/reports/historical_source_reconciliation/` (or --report-dir).

The script uses DuckDB to scan Parquet files efficiently and to spill larger
intermediate operations to a temporary directory instead of loading the full
v1 source into pandas memory.

Identity key:
    canonical commodity, state, district, market, variety, grade, arrival date

Text identity normalization is deliberately conservative: lowercase, trim,
and collapse whitespace. Punctuation is preserved. Price tuples are compared
at six decimal places to neutralize binary floating-point representation noise.
No rows are deduplicated or merged in the source datasets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

try:
    import duckdb
except ImportError:  # pragma: no cover - exercised on user machine if dependency absent
    print(
        "ERROR: DuckDB is required. Install it in the active v2 environment with:\n"
        "    python -m pip install duckdb",
        file=sys.stderr,
    )
    raise SystemExit(2)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAPPING = PROJECT_ROOT / "data" / "reference" / "commodity_mapping.csv"
DEFAULT_STAGED_DIR = PROJECT_ROOT / "data" / "staging" / "historical_backfill_45" / "daily"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "data" / "staging" / "historical_backfill_45" / "checkpoint.json"
DEFAULT_ONION = (
    PROJECT_ROOT
    / "data"
    / "staging"
    / "historical_backfill_pilot"
    / "onion_historical_api_2025-11-01_to_2026-11-15.parquet"
)
DEFAULT_V1 = (
    PROJECT_ROOT.parent
    / "MandiMitra"
    / "data"
    / "processed"
    / "vegetable_prices_cleaned.parquet"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "historical_source_reconciliation"

IDENTITY_KEYS = [
    "commodity_key",
    "state_key",
    "district_key",
    "market_key",
    "variety_key",
    "grade_key",
    "arrival_date",
]


def sql_literal(value: str | Path) -> str:
    """Quote a SQL string literal safely."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def normalize_alias(value: str) -> str:
    """Match the commodity mapping's punctuation-insensitive normalization."""
    import re

    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def normalize_identity(value: str) -> str:
    """Normalize canonical names using the same rule as SQL identity keys."""
    return " ".join(str(value).strip().casefold().split())


def load_mapping(path: Path) -> tuple[list[str], list[tuple[str, str]], str, dict[str, dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Commodity mapping not found: {path}")

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    canonical_names: list[str] = []
    aliases: list[tuple[str, str]] = []
    mapping_info: dict[str, dict[str, str]] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"Canonical_Commodity", "Historical_API_Commodity_Names"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Mapping file missing columns: {sorted(missing)}")

        for row in reader:
            canonical = (row.get("Canonical_Commodity") or "").strip()
            if not canonical:
                continue
            if canonical in mapping_info:
                raise ValueError(f"Duplicate canonical commodity: {canonical}")

            raw_aliases = (row.get("Historical_API_Commodity_Names") or "").strip()
            names = [part.strip() for part in raw_aliases.split(";") if part.strip()]
            mapping_info[canonical] = {
                "historical_names": "; ".join(names),
                "historical_status": (row.get("Historical_Name_Status") or "").strip(),
                "current_status": (row.get("Current_Name_Status") or "").strip(),
                "overall_status": (row.get("Overall_Status") or "").strip(),
            }
            canonical_names.append(canonical)
            for name in names:
                alias = normalize_alias(name)
                if not alias:
                    continue
                aliases.append((alias, canonical))

    if len(canonical_names) != 45:
        raise ValueError(
            f"Expected 45 canonical commodities in mapping, found {len(canonical_names)}."
        )

    seen: dict[str, str] = {}
    for alias, canonical in aliases:
        previous = seen.get(alias)
        if previous and previous != canonical:
            raise ValueError(
                f"Commodity alias collision: normalized alias '{alias}' maps to "
                f"both '{previous}' and '{canonical}'."
            )
        seen[alias] = canonical

    aliases = sorted(set(aliases))
    return canonical_names, aliases, digest, mapping_info


def describe_columns(conn: duckdb.DuckDBPyConnection, source_expr: str) -> dict[str, str]:
    rows = conn.execute(f"DESCRIBE SELECT * FROM {source_expr}").fetchall()
    return {str(row[0]).casefold(): str(row[0]) for row in rows}


def find_column(columns: dict[str, str], candidates: Iterable[str], required: bool = False) -> str | None:
    for candidate in candidates:
        actual = columns.get(candidate.casefold())
        if actual:
            return actual
    if required:
        raise ValueError(
            "Could not find a required column. Tried: " + ", ".join(candidates)
        )
    return None


def col_expr(alias: str, column: str | None, default: str = "NULL::VARCHAR") -> str:
    if column is None:
        return default
    return f"{alias}.{sql_identifier(column)}"


def text_expr(expression: str) -> str:
    return f"COALESCE(CAST({expression} AS VARCHAR), '')"


def identity_norm_expr(expression: str) -> str:
    # Punctuation is preserved intentionally; only whitespace/case are normalized.
    return (
        "lower(regexp_replace(trim(COALESCE(CAST("
        + expression
        + " AS VARCHAR), '')), '[[:space:]]+', ' ', 'g'))"
    )


def alias_norm_expr(expression: str) -> str:
    return (
        "lower(regexp_replace(COALESCE(CAST("
        + expression
        + " AS VARCHAR), ''), '[^a-zA-Z0-9]+', '', 'g'))"
    )


def date_expr(expression: str) -> str:
    value = f"CAST({expression} AS VARCHAR)"
    return (
        f"COALESCE(TRY_CAST({expression} AS DATE), "
        f"CAST(TRY_STRPTIME({value}, '%d/%m/%Y') AS DATE), "
        f"CAST(TRY_STRPTIME({value}, '%d-%m-%Y') AS DATE))"
    )


def price_expr(expression: str) -> str:
    cleaned = f"NULLIF(REPLACE(TRIM(CAST({expression} AS VARCHAR)), ',', ''), '')"
    return f"TRY_CAST({cleaned} AS DECIMAL(18,6))"


def build_source_projection(
    source_expr: str,
    columns: dict[str, str],
    source_name: str,
    input_name: str | None,
    start_date: date,
    end_date: date,
) -> str:
    """Create a standardized, mapped SELECT for one Parquet source."""
    canonical_col = find_column(
        columns, ["Canonical_Commodity", "Project_Commodity"]
    )
    source_commodity_col = find_column(
        columns, ["Source_Commodity", "Commodity", "Project_Commodity", "Canonical_Commodity"]
    )
    state_col = find_column(columns, ["State", "state"], required=True)
    district_col = find_column(columns, ["District", "district"], required=True)
    market_col = find_column(columns, ["Market", "market"], required=True)
    variety_col = find_column(columns, ["Variety", "variety"])
    grade_col = find_column(columns, ["Grade", "grade"])
    arrival_col = find_column(
        columns, ["Parsed_Date", "Arrival_Date", "arrival_date"], required=True
    )
    min_col = find_column(columns, ["Min_Price", "min_price"])
    max_col = find_column(columns, ["Max_Price", "max_price"])
    modal_col = find_column(columns, ["Modal_Price", "modal_price"], required=True)

    canonical_raw = col_expr("s", canonical_col)
    source_commodity_raw = col_expr("s", source_commodity_col)
    state_raw = col_expr("s", state_col)
    district_raw = col_expr("s", district_col)
    market_raw = col_expr("s", market_col)
    variety_raw = col_expr("s", variety_col)
    grade_raw = col_expr("s", grade_col)
    arrival_raw = col_expr("s", arrival_col)
    min_raw = col_expr("s", min_col)
    max_raw = col_expr("s", max_col)
    modal_raw = col_expr("s", modal_col)

    canonical_join = (
        f"LEFT JOIN canonical_names cn ON "
        f"{identity_norm_expr(canonical_raw)} = cn.canonical_norm"
        if canonical_col
        else "LEFT JOIN canonical_names cn ON FALSE"
    )
    alias_join = (
        f"LEFT JOIN commodity_aliases am ON "
        f"{alias_norm_expr(source_commodity_raw)} = am.alias_norm"
        if source_commodity_col
        else "LEFT JOIN commodity_aliases am ON FALSE"
    )

    selected_date = date_expr(arrival_raw)
    min_price = price_expr(min_raw)
    max_price = price_expr(max_raw)
    modal_price = price_expr(modal_raw)
    commodity = "COALESCE(cn.canonical, am.canonical)"
    input_value = "NULL::VARCHAR" if input_name is None else sql_literal(input_name)

    return f"""
        SELECT
            {sql_literal(source_name)} AS source_name,
            {input_value} AS input_name,
            {commodity} AS commodity,
            {identity_norm_expr(commodity)} AS commodity_key,
            {text_expr(state_raw)} AS state,
            {identity_norm_expr(state_raw)} AS state_key,
            {text_expr(district_raw)} AS district,
            {identity_norm_expr(district_raw)} AS district_key,
            {text_expr(market_raw)} AS market,
            {identity_norm_expr(market_raw)} AS market_key,
            {text_expr(variety_raw)} AS variety,
            {identity_norm_expr(variety_raw)} AS variety_key,
            {text_expr(grade_raw)} AS grade,
            {identity_norm_expr(grade_raw)} AS grade_key,
            {selected_date} AS arrival_date,
            {min_price} AS min_price,
            {max_price} AS max_price,
            {modal_price} AS modal_price,
            CONCAT(
                'min=', COALESCE(CAST({min_price} AS VARCHAR), '<NULL>'),
                ';max=', COALESCE(CAST({max_price} AS VARCHAR), '<NULL>'),
                ';modal=', COALESCE(CAST({modal_price} AS VARCHAR), '<NULL>')
            ) AS price_signature
        FROM {source_expr} s
        {canonical_join}
        {alias_join}
        WHERE {commodity} IS NOT NULL
          AND {selected_date} BETWEEN DATE {sql_literal(start_date.isoformat())}
                                  AND DATE {sql_literal(end_date.isoformat())}
    """


def create_identity_aggregates(
    conn: duckdb.DuckDBPyConnection,
    source_table: str,
    prefix: str,
) -> None:
    keys = ", ".join(IDENTITY_KEYS)
    conn.execute(f"""
        CREATE TEMP TABLE {prefix}_identity_counts AS
        SELECT
            {keys},
            MIN(commodity) AS commodity,
            MIN(state) AS state,
            MIN(district) AS district,
            MIN(market) AS market,
            MIN(variety) AS variety,
            MIN(grade) AS grade,
            COUNT(*)::BIGINT AS observation_rows,
            COUNT(DISTINCT price_signature)::BIGINT AS price_variant_count,
            (COUNT(*) - COUNT(DISTINCT price_signature))::BIGINT
                AS exact_duplicate_observation_rows
        FROM {source_table}
        GROUP BY {keys}
    """)

    conn.execute(f"""
        CREATE TEMP TABLE {prefix}_price_variants AS
        SELECT DISTINCT {keys}, price_signature
        FROM {source_table}
    """)

    conn.execute(f"""
        CREATE TEMP TABLE {prefix}_price_sets AS
        SELECT {keys},
               STRING_AGG(price_signature, ' || ' ORDER BY price_signature) AS price_set
        FROM {prefix}_price_variants
        GROUP BY {keys}
    """)


def export_csv(conn: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn.execute(
        f"COPY ({query}) TO {sql_literal(path)} (HEADER, DELIMITER ',')"
    )


def export_parquet(conn: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn.execute(
        f"COPY ({query}) TO {sql_literal(path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconcile MandiMitra 2.0 historical API records against v1 cleaned data."
    )
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--staged-dir", type=Path, default=DEFAULT_STAGED_DIR)
    parser.add_argument("--onion-parquet", type=Path, default=DEFAULT_ONION)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--v1-parquet", type=Path, default=DEFAULT_V1)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--start-date", default="2025-11-01")
    parser.add_argument("--end-date", default="2026-11-15")
    parser.add_argument("--overlap-end-date", default="2026-04-20")
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        start_date = date.fromisoformat(args.start_date)
        end_date = date.fromisoformat(args.end_date)
        overlap_end = date.fromisoformat(args.overlap_end_date)
    except ValueError:
        print("ERROR: Dates must use YYYY-MM-DD format.", file=sys.stderr)
        return 2

    if not (start_date <= overlap_end <= end_date):
        print("ERROR: Dates must satisfy start <= overlap-end <= end.", file=sys.stderr)
        return 2

    mapping_path = args.mapping.resolve()
    staged_dir = args.staged_dir.resolve()
    onion_path = args.onion_parquet.resolve()
    checkpoint_path = args.checkpoint.resolve()
    v1_path = args.v1_parquet.resolve()
    report_dir = args.report_dir.resolve()

    staged_files = sorted(staged_dir.glob("*.parquet")) if staged_dir.is_dir() else []
    missing = [
        str(path) for path in [mapping_path, onion_path, checkpoint_path, v1_path]
        if not path.is_file()
    ]
    if not staged_files:
        missing.append(f"No daily Parquet files found in {staged_dir}")
    if missing:
        print("ERROR: Required inputs are missing:", file=sys.stderr)
        for item in missing:
            print("  - " + item, file=sys.stderr)
        print("Use --help to supply non-default paths.", file=sys.stderr)
        return 2

    try:
        canonical_names, aliases, mapping_hash, mapping_info = load_mapping(mapping_path)
    except Exception as exc:
        print(f"ERROR loading mapping: {exc}", file=sys.stderr)
        return 2

    report_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="mandimitra_reconcile_"))
    conn = None

    try:
        conn = duckdb.connect(database=":memory:")
        conn.execute(f"SET memory_limit = {sql_literal(args.memory_limit)}")
        conn.execute(f"SET threads = {max(1, int(args.threads))}")
        conn.execute(f"SET temp_directory = {sql_literal(temp_dir)}")
        conn.execute("SET preserve_insertion_order = false")

        conn.execute("CREATE TEMP TABLE canonical_names(canonical_norm VARCHAR, canonical VARCHAR)")
        conn.executemany(
            "INSERT INTO canonical_names VALUES (?, ?)",
            [(normalize_identity(name), name) for name in canonical_names],
        )
        conn.execute("CREATE TEMP TABLE commodity_aliases(alias_norm VARCHAR, canonical VARCHAR)")
        conn.executemany(
            "INSERT INTO commodity_aliases VALUES (?, ?)", aliases
        )

        staged_expr = "read_parquet([" + ", ".join(sql_literal(p) for p in staged_files) + "], union_by_name=true)"
        onion_expr = f"read_parquet({sql_literal(onion_path)}, union_by_name=true)"
        v1_expr = f"read_parquet({sql_literal(v1_path)}, union_by_name=true)"

        staged_columns = describe_columns(conn, staged_expr)
        onion_columns = describe_columns(conn, onion_expr)
        v1_columns = describe_columns(conn, v1_expr)

        print("=" * 76)
        print("MANDIMITRA 2.0 - HISTORICAL SOURCE RECONCILIATION")
        print("=" * 76)
        print(f"Project root: {PROJECT_ROOT}")
        print(f"Staged daily Parquet files: {len(staged_files)}")
        print(f"Onion pilot: {onion_path}")
        print(f"Backfill checkpoint: {checkpoint_path}")
        print(f"v1 cleaned source: {v1_path}")
        print(f"Date window: {start_date} to {end_date}")
        print(f"Overlap comparison: {start_date} to {overlap_end}")
        print(f"Commodity mapping SHA-256: {mapping_hash}")
        print("Loading API observations (43 staged commodities + Onion pilot)...", flush=True)

        staged_select = build_source_projection(
            staged_expr, staged_columns, "historical_api", "new_45commodity_staging",
            start_date, end_date,
        )
        onion_select = build_source_projection(
            onion_expr, onion_columns, "historical_api", "separate_onion_pilot",
            start_date, end_date,
        )
        conn.execute(f"CREATE TEMP TABLE api_observations AS {staged_select} UNION ALL {onion_select}")

        # The full 45-commodity run counted Onion but intentionally did not retain
        # its second-pass Onion records. Compare its checkpoint counts with the
        # independently retained Onion pilot, without pretending this is a row match.
        with checkpoint_path.open("r", encoding="utf-8") as file:
            checkpoint_data = json.load(file)
        completed_dates = checkpoint_data.get("completed_dates", {})
        checkpoint_onion_rows = []
        current_day = start_date
        while current_day <= end_date:
            day_text = current_day.isoformat()
            if day_text not in completed_dates:
                raise ValueError(f"Checkpoint is missing requested date: {day_text}")
            count = int(
                completed_dates[day_text]
                .get("commodity_counts", {})
                .get("Onion", 0)
            )
            checkpoint_onion_rows.append((day_text, count))
            current_day += timedelta(days=1)

        conn.execute("CREATE TEMP TABLE onion_checkpoint_counts(arrival_date DATE, checkpoint_onion_rows BIGINT)")
        conn.executemany(
            "INSERT INTO onion_checkpoint_counts VALUES (CAST(? AS DATE), ?)",
            checkpoint_onion_rows,
        )
        conn.execute("""
            CREATE TEMP TABLE onion_pilot_counts AS
            SELECT arrival_date, COUNT(*)::BIGINT AS pilot_onion_rows
            FROM api_observations
            WHERE input_name = 'separate_onion_pilot' AND commodity = 'Onion'
            GROUP BY arrival_date
        """)
        onion_count_query = """
            SELECT
                COALESCE(c.arrival_date, p.arrival_date) AS arrival_date,
                COALESCE(c.checkpoint_onion_rows, 0)::BIGINT AS checkpoint_onion_rows,
                COALESCE(p.pilot_onion_rows, 0)::BIGINT AS pilot_onion_rows,
                (COALESCE(c.checkpoint_onion_rows, 0) - COALESCE(p.pilot_onion_rows, 0))::BIGINT AS row_difference,
                CASE
                    WHEN c.arrival_date IS NULL THEN 'MISSING_FROM_CHECKPOINT'
                    WHEN p.arrival_date IS NULL THEN 'MISSING_FROM_ONION_PILOT'
                    WHEN c.checkpoint_onion_rows = p.pilot_onion_rows THEN 'COUNTS_MATCH'
                    ELSE 'COUNTS_DIFFER'
                END AS count_status
            FROM onion_checkpoint_counts c
            FULL OUTER JOIN onion_pilot_counts p USING (arrival_date)
            ORDER BY arrival_date
        """
        export_csv(
            conn,
            onion_count_query,
            report_dir / "onion_retrieval_daily_count_comparison.csv",
        )

        print("Loading v1 cleaned observations for the same date window...", flush=True)
        v1_select = build_source_projection(
            v1_expr, v1_columns, "v1_cleaned_source", None,
            start_date, end_date,
        )
        conn.execute(f"CREATE TEMP TABLE v1_observations AS {v1_select}")

        conn.execute(f"""
            CREATE TEMP TABLE api_overlap AS
            SELECT * FROM api_observations
            WHERE arrival_date <= DATE {sql_literal(overlap_end.isoformat())}
        """)
        conn.execute(f"""
            CREATE TEMP TABLE v1_overlap AS
            SELECT * FROM v1_observations
            WHERE arrival_date <= DATE {sql_literal(overlap_end.isoformat())}
        """)

        print("Aggregating market identities and price sets...", flush=True)
        create_identity_aggregates(conn, "api_overlap", "api")
        create_identity_aggregates(conn, "v1_overlap", "v1")

        key_join = " AND ".join(f"a.{key} = v.{key}" for key in IDENTITY_KEYS)
        shared_join = " AND ".join(
            [f"ap.{key} = vp.{key}" for key in IDENTITY_KEYS]
            + ["ap.price_signature = vp.price_signature"]
        )
        coalesced_key_join = " AND ".join(
            f"sp.{key} = COALESCE(a.{key}, v.{key})" for key in IDENTITY_KEYS
        )
        key_projection = ",\n".join(
            f"COALESCE(a.{key}, v.{key}) AS {key}" for key in IDENTITY_KEYS
        )

        conn.execute(f"""
            CREATE TEMP TABLE shared_price_counts AS
            SELECT {', '.join('ap.' + key for key in IDENTITY_KEYS)},
                   COUNT(*)::BIGINT AS shared_price_variant_count
            FROM api_price_variants ap
            INNER JOIN v1_price_variants vp ON {shared_join}
            GROUP BY {', '.join('ap.' + key for key in IDENTITY_KEYS)}
        """)

        conn.execute(f"""
            CREATE TEMP TABLE identity_comparison AS
            SELECT
                {key_projection},
                COALESCE(a.commodity, v.commodity) AS commodity,
                a.state AS api_state,
                v.state AS v1_state,
                a.district AS api_district,
                v.district AS v1_district,
                a.market AS api_market,
                v.market AS v1_market,
                a.variety AS api_variety,
                v.variety AS v1_variety,
                a.grade AS api_grade,
                v.grade AS v1_grade,
                COALESCE(a.observation_rows, 0)::BIGINT AS api_observation_rows,
                COALESCE(v.observation_rows, 0)::BIGINT AS v1_observation_rows,
                COALESCE(a.price_variant_count, 0)::BIGINT AS api_price_variant_count,
                COALESCE(v.price_variant_count, 0)::BIGINT AS v1_price_variant_count,
                COALESCE(sp.shared_price_variant_count, 0)::BIGINT AS shared_price_variant_count,
                COALESCE(a.exact_duplicate_observation_rows, 0)::BIGINT AS api_exact_duplicate_observation_rows,
                COALESCE(v.exact_duplicate_observation_rows, 0)::BIGINT AS v1_exact_duplicate_observation_rows,
                aps.price_set AS api_price_set,
                vps.price_set AS v1_price_set,
                CASE
                    WHEN a.observation_rows IS NULL THEN 'V1_ONLY_IDENTITY'
                    WHEN v.observation_rows IS NULL THEN 'API_ONLY_IDENTITY'
                    WHEN COALESCE(sp.shared_price_variant_count, 0) = a.price_variant_count
                     AND COALESCE(sp.shared_price_variant_count, 0) = v.price_variant_count
                        THEN 'EXACT_PRICE_SET_MATCH'
                    WHEN COALESCE(sp.shared_price_variant_count, 0) > 0
                        THEN 'PARTIAL_PRICE_SET_OVERLAP'
                    ELSE 'DIFFERENT_PRICE_SETS'
                END AS reconciliation_status
            FROM api_identity_counts a
            FULL OUTER JOIN v1_identity_counts v ON {key_join}
            LEFT JOIN shared_price_counts sp ON {coalesced_key_join}
            LEFT JOIN api_price_sets aps ON {" AND ".join('aps.' + key + ' = COALESCE(a.' + key + ', v.' + key + ')' for key in IDENTITY_KEYS)}
            LEFT JOIN v1_price_sets vps ON {" AND ".join('vps.' + key + ' = COALESCE(a.' + key + ', v.' + key + ')' for key in IDENTITY_KEYS)}
        """)

        # Full-window source summaries preserve repeated observations.
        print("Building source and monthly summaries...", flush=True)
        conn.execute("""
            CREATE TEMP TABLE api_full_identity_groups AS
            SELECT input_name, commodity, """ + ", ".join(IDENTITY_KEYS) + """,
                   COUNT(*)::BIGINT AS observation_rows,
                   COUNT(DISTINCT price_signature)::BIGINT AS price_variant_count
            FROM api_observations
            GROUP BY input_name, commodity, """ + ", ".join(IDENTITY_KEYS)
        )
        conn.execute("""
            CREATE TEMP TABLE v1_full_identity_groups AS
            SELECT commodity, """ + ", ".join(IDENTITY_KEYS) + """,
                   COUNT(*)::BIGINT AS observation_rows,
                   COUNT(DISTINCT price_signature)::BIGINT AS price_variant_count
            FROM v1_observations
            GROUP BY commodity, """ + ", ".join(IDENTITY_KEYS)
        )

        source_totals_query = """
            SELECT
                'historical_api' AS source,
                COALESCE(input_name, '') AS input_name,
                commodity,
                SUM(observation_rows)::BIGINT AS observation_rows,
                COUNT(*)::BIGINT AS unique_market_day_identities,
                SUM(observation_rows - 1)::BIGINT AS observations_beyond_one_per_identity,
                SUM(observation_rows - price_variant_count)::BIGINT AS exact_duplicate_identity_price_observations
            FROM api_full_identity_groups
            GROUP BY input_name, commodity
            UNION ALL
            SELECT
                'v1_cleaned_source' AS source,
                '' AS input_name,
                commodity,
                SUM(observation_rows)::BIGINT AS observation_rows,
                COUNT(*)::BIGINT AS unique_market_day_identities,
                SUM(observation_rows - 1)::BIGINT AS observations_beyond_one_per_identity,
                SUM(observation_rows - price_variant_count)::BIGINT AS exact_duplicate_identity_price_observations
            FROM v1_full_identity_groups
            GROUP BY commodity
        """
        export_csv(conn, source_totals_query, report_dir / "source_totals_by_commodity.csv")

        duplicate_query = """
            SELECT
                'historical_api' AS source,
                COALESCE(input_name, '') AS input_name,
                commodity,
                SUM(observation_rows)::BIGINT AS observation_rows,
                COUNT(*)::BIGINT AS identity_count,
                COUNT(*) FILTER (WHERE observation_rows > 1)::BIGINT AS repeated_identity_groups,
                SUM(observation_rows - 1)::BIGINT AS extra_rows_on_repeated_identities,
                SUM(observation_rows - price_variant_count)::BIGINT AS repeated_identity_price_rows_beyond_first
            FROM api_full_identity_groups
            GROUP BY input_name, commodity
            UNION ALL
            SELECT
                'v1_cleaned_source' AS source,
                '' AS input_name,
                commodity,
                SUM(observation_rows)::BIGINT AS observation_rows,
                COUNT(*)::BIGINT AS identity_count,
                COUNT(*) FILTER (WHERE observation_rows > 1)::BIGINT AS repeated_identity_groups,
                SUM(observation_rows - 1)::BIGINT AS extra_rows_on_repeated_identities,
                SUM(observation_rows - price_variant_count)::BIGINT AS repeated_identity_price_rows_beyond_first
            FROM v1_full_identity_groups
            GROUP BY commodity
        """
        export_csv(conn, duplicate_query, report_dir / "duplicate_observation_summary.csv")

        monthly_query = """
            SELECT
                commodity,
                STRFTIME(arrival_date, '%Y-%m') AS month,
                SUM(api_observation_rows)::BIGINT AS api_observation_rows,
                SUM(v1_observation_rows)::BIGINT AS v1_observation_rows,
                COUNT(*) FILTER (WHERE api_observation_rows > 0)::BIGINT AS api_identities,
                COUNT(*) FILTER (WHERE v1_observation_rows > 0)::BIGINT AS v1_identities,
                COUNT(*) FILTER (WHERE reconciliation_status = 'EXACT_PRICE_SET_MATCH')::BIGINT AS exact_price_set_matches,
                COUNT(*) FILTER (WHERE reconciliation_status = 'PARTIAL_PRICE_SET_OVERLAP')::BIGINT AS partial_price_set_overlaps,
                COUNT(*) FILTER (WHERE reconciliation_status = 'DIFFERENT_PRICE_SETS')::BIGINT AS different_price_sets,
                COUNT(*) FILTER (WHERE reconciliation_status = 'API_ONLY_IDENTITY')::BIGINT AS api_only_identities,
                COUNT(*) FILTER (WHERE reconciliation_status = 'V1_ONLY_IDENTITY')::BIGINT AS v1_only_identities
            FROM identity_comparison
            GROUP BY commodity, month
            ORDER BY commodity, month
        """
        export_csv(conn, monthly_query, report_dir / "monthly_source_comparison.csv")

        extension_query = f"""
            SELECT
                commodity,
                SUM(observation_rows)::BIGINT AS api_observation_rows,
                COUNT(*)::BIGINT AS api_unique_identities,
                MIN(arrival_date) AS first_api_date,
                MAX(arrival_date) AS last_api_date
            FROM api_full_identity_groups
            WHERE arrival_date > DATE {sql_literal(overlap_end.isoformat())}
            GROUP BY commodity
            ORDER BY commodity
        """
        export_csv(conn, extension_query, report_dir / "api_extension_by_commodity.csv")

        v1_extension_query = f"""
            SELECT
                commodity,
                SUM(observation_rows)::BIGINT AS v1_observation_rows,
                COUNT(*)::BIGINT AS v1_unique_identities,
                MIN(arrival_date) AS first_v1_date,
                MAX(arrival_date) AS last_v1_date
            FROM v1_full_identity_groups
            WHERE arrival_date > DATE {sql_literal(overlap_end.isoformat())}
            GROUP BY commodity
            ORDER BY commodity
        """
        export_csv(conn, v1_extension_query, report_dir / "v1_rows_after_overlap_end.csv")

        # Coverage output always contains all 45 canonical commodities, including zeroes.
        conn.execute("""
            CREATE TEMP TABLE comparison_by_commodity AS
            SELECT commodity,
                   SUM(api_observation_rows)::BIGINT AS api_overlap_rows,
                   SUM(v1_observation_rows)::BIGINT AS v1_overlap_rows,
                   COUNT(*) FILTER (WHERE reconciliation_status = 'EXACT_PRICE_SET_MATCH')::BIGINT AS exact_matches,
                   COUNT(*) FILTER (WHERE reconciliation_status = 'PARTIAL_PRICE_SET_OVERLAP')::BIGINT AS partial_matches,
                   COUNT(*) FILTER (WHERE reconciliation_status = 'DIFFERENT_PRICE_SETS')::BIGINT AS different_price_sets,
                   COUNT(*) FILTER (WHERE reconciliation_status = 'API_ONLY_IDENTITY')::BIGINT AS api_only,
                   COUNT(*) FILTER (WHERE reconciliation_status = 'V1_ONLY_IDENTITY')::BIGINT AS v1_only
            FROM identity_comparison
            GROUP BY commodity
        """)
        coverage_query = """
            SELECT
                c.canonical AS commodity,
                COALESCE(x.api_overlap_rows, 0) AS api_overlap_rows,
                COALESCE(x.v1_overlap_rows, 0) AS v1_overlap_rows,
                COALESCE(x.exact_matches, 0) AS exact_price_set_matches,
                COALESCE(x.partial_matches, 0) AS partial_price_set_overlaps,
                COALESCE(x.different_price_sets, 0) AS different_price_sets,
                COALESCE(x.api_only, 0) AS api_only_identities,
                COALESCE(x.v1_only, 0) AS v1_only_identities,
                m.historical_names,
                m.historical_status,
                m.current_status,
                m.overall_status
            FROM canonical_names c
            LEFT JOIN comparison_by_commodity x ON x.commodity = c.canonical
            LEFT JOIN mapping_report m ON m.canonical = c.canonical
            ORDER BY c.canonical
        """
        conn.execute("CREATE TEMP TABLE mapping_report(canonical VARCHAR, historical_names VARCHAR, historical_status VARCHAR, current_status VARCHAR, overall_status VARCHAR)")
        conn.executemany(
            "INSERT INTO mapping_report VALUES (?, ?, ?, ?, ?)",
            [
                (
                    name,
                    mapping_info[name]["historical_names"],
                    mapping_info[name]["historical_status"],
                    mapping_info[name]["current_status"],
                    mapping_info[name]["overall_status"],
                )
                for name in canonical_names
            ],
        )
        export_csv(conn, coverage_query, report_dir / "commodity_reconciliation_coverage.csv")

        # Detailed machine-readable outputs; no source records are overwritten.
        comparison_columns = "*"
        export_parquet(
            conn,
            f"SELECT {comparison_columns} FROM identity_comparison",
            report_dir / "identity_reconciliation.parquet",
        )
        export_parquet(
            conn,
            "SELECT * FROM identity_comparison WHERE reconciliation_status IN ('PARTIAL_PRICE_SET_OVERLAP', 'DIFFERENT_PRICE_SETS')",
            report_dir / "price_set_discrepancies.parquet",
        )
        export_parquet(
            conn,
            "SELECT * FROM identity_comparison WHERE reconciliation_status = 'API_ONLY_IDENTITY'",
            report_dir / "api_only_identities.parquet",
        )
        export_parquet(
            conn,
            "SELECT * FROM identity_comparison WHERE reconciliation_status = 'V1_ONLY_IDENTITY'",
            report_dir / "v1_only_identities.parquet",
        )
        export_csv(
            conn,
            """
            SELECT
                commodity, arrival_date,
                api_state, v1_state,
                api_district, v1_district,
                api_market, v1_market,
                api_variety, v1_variety,
                api_grade, v1_grade,
                reconciliation_status,
                api_observation_rows, v1_observation_rows,
                api_price_variant_count, v1_price_variant_count,
                shared_price_variant_count,
                api_price_set, v1_price_set
            FROM identity_comparison
            WHERE reconciliation_status IN ('PARTIAL_PRICE_SET_OVERLAP', 'DIFFERENT_PRICE_SETS')
            ORDER BY commodity, arrival_date
            LIMIT 1000
            """,
            report_dir / "price_set_discrepancies_sample_1000.csv",
        )

        # Counts for the final human-readable run summary.
        api_full = conn.execute(
            "SELECT SUM(observation_rows), COUNT(*) FROM api_full_identity_groups"
        ).fetchone()
        v1_full = conn.execute(
            "SELECT SUM(observation_rows), COUNT(*) FROM v1_full_identity_groups"
        ).fetchone()
        api_overlap = conn.execute("SELECT COUNT(*) FROM api_overlap").fetchone()[0]
        v1_overlap = conn.execute("SELECT COUNT(*) FROM v1_overlap").fetchone()[0]
        class_counts = dict(
            conn.execute(
                "SELECT reconciliation_status, COUNT(*) FROM identity_comparison GROUP BY reconciliation_status"
            ).fetchall()
        )
        extension_stats = conn.execute(
            f"SELECT COUNT(*), MIN(arrival_date), MAX(arrival_date) FROM api_observations WHERE arrival_date > DATE {sql_literal(overlap_end.isoformat())}"
        ).fetchone()
        v1_after_overlap = conn.execute(
            f"SELECT COUNT(*), MIN(arrival_date), MAX(arrival_date) FROM v1_observations WHERE arrival_date > DATE {sql_literal(overlap_end.isoformat())}"
        ).fetchone()
        onion_count_stats = conn.execute("""
            SELECT
                SUM(checkpoint_onion_rows),
                SUM(pilot_onion_rows),
                SUM(row_difference),
                COUNT(*) FILTER (WHERE count_status != 'COUNTS_MATCH'),
                MAX(ABS(row_difference))
            FROM (
                SELECT
                    COALESCE(c.arrival_date, p.arrival_date) AS arrival_date,
                    COALESCE(c.checkpoint_onion_rows, 0)::BIGINT AS checkpoint_onion_rows,
                    COALESCE(p.pilot_onion_rows, 0)::BIGINT AS pilot_onion_rows,
                    COALESCE(c.checkpoint_onion_rows, 0) - COALESCE(p.pilot_onion_rows, 0) AS row_difference,
                    CASE
                        WHEN c.arrival_date IS NULL OR p.arrival_date IS NULL THEN 'MISSING'
                        WHEN c.checkpoint_onion_rows = p.pilot_onion_rows THEN 'COUNTS_MATCH'
                        ELSE 'COUNTS_DIFFER'
                    END AS count_status
                FROM onion_checkpoint_counts c
                FULL OUTER JOIN onion_pilot_counts p USING (arrival_date)
            ) q
        """).fetchone()
        onion_largest_differences = conn.execute("""
            SELECT arrival_date, checkpoint_onion_rows, pilot_onion_rows, row_difference
            FROM (
                SELECT
                    COALESCE(c.arrival_date, p.arrival_date) AS arrival_date,
                    COALESCE(c.checkpoint_onion_rows, 0)::BIGINT AS checkpoint_onion_rows,
                    COALESCE(p.pilot_onion_rows, 0)::BIGINT AS pilot_onion_rows,
                    (COALESCE(c.checkpoint_onion_rows, 0) - COALESCE(p.pilot_onion_rows, 0))::BIGINT AS row_difference
                FROM onion_checkpoint_counts c
                FULL OUTER JOIN onion_pilot_counts p USING (arrival_date)
            ) q
            WHERE row_difference != 0
            ORDER BY ABS(row_difference) DESC
            LIMIT 10
        """).fetchall()

        incomplete_identity = conn.execute("""
            SELECT source_name, COALESCE(input_name, ''), COUNT(*)
            FROM api_observations
            WHERE state_key = '' OR district_key = '' OR market_key = ''
            GROUP BY source_name, input_name
            UNION ALL
            SELECT source_name, COALESCE(input_name, ''), COUNT(*)
            FROM v1_observations
            WHERE state_key = '' OR district_key = '' OR market_key = ''
            GROUP BY source_name, input_name
        """).fetchall()

        summary_lines = [
            "MANDIMITRA 2.0 - HISTORICAL SOURCE RECONCILIATION",
            "=" * 72,
            f"Generated UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
            f"Mapping SHA-256: {mapping_hash}",
            f"Historical API window: {start_date} to {end_date}",
            f"Common-source comparison window: {start_date} to {overlap_end}",
            "",
            "FULL-WINDOW SOURCE COUNTS",
            "-" * 72,
            f"Historical API observations (43 daily staged + Onion pilot): {api_full[0]:,}",
            f"Historical API unique market-day identities: {api_full[1]:,}",
            f"v1 cleaned-source observations: {v1_full[0]:,}",
            f"v1 cleaned-source unique market-day identities: {v1_full[1]:,}",
            "",
            "OVERLAP WINDOW OBSERVATIONS",
            "-" * 72,
            f"Historical API observations: {api_overlap:,}",
            f"v1 cleaned-source observations: {v1_overlap:,}",
            "",
            "IDENTITY RECONCILIATION RESULTS",
            "-" * 72,
        ]
        for status in [
            "EXACT_PRICE_SET_MATCH",
            "PARTIAL_PRICE_SET_OVERLAP",
            "DIFFERENT_PRICE_SETS",
            "API_ONLY_IDENTITY",
            "V1_ONLY_IDENTITY",
        ]:
            summary_lines.append(f"{status}: {int(class_counts.get(status, 0)):,}")

        summary_lines.extend([
            "",
            "ONION RETRIEVAL COUNT COMPARISON (CHECKPOINT VS SEPARATE PILOT)",
            "-" * 72,
            f"Onion rows counted in full backfill: {int(onion_count_stats[0] or 0):,}",
            f"Onion rows retained in separate pilot: {int(onion_count_stats[1] or 0):,}",
            f"Net count difference (backfill minus pilot): {int(onion_count_stats[2] or 0):,}",
            f"Dates with different or missing counts: {int(onion_count_stats[3] or 0):,}",
            f"Largest absolute daily count difference: {int(onion_count_stats[4] or 0):,}",
        ])
        if onion_largest_differences:
            summary_lines.append("Largest daily differences:")
            for row in onion_largest_differences:
                summary_lines.append(
                    f"  {row[0]} | backfill={int(row[1]):,} | pilot={int(row[2]):,} | difference={int(row[3]):,}"
                )
        summary_lines.extend([
            "",
            "API EXTENSION AFTER THE COMMON-SOURCE WINDOW",
            "-" * 72,
            f"Historical API observations after {overlap_end}: {int(extension_stats[0]):,}",
            f"First API extension date: {extension_stats[1] or 'None'}",
            f"Last API extension date: {extension_stats[2] or 'None'}",
            f"v1 observations after {overlap_end}: {int(v1_after_overlap[0]):,}",
            f"First v1 date after overlap end: {v1_after_overlap[1] or 'None'}",
            f"Last v1 date after overlap end: {v1_after_overlap[2] or 'None'}",
            "",
            "INCOMPLETE CORE IDENTITIES (STATE / DISTRICT / MARKET MISSING)",
            "-" * 72,
        ])
        if incomplete_identity:
            for row in incomplete_identity:
                summary_lines.append(f"{row[0]} | {row[1]} | {int(row[2]):,}")
        else:
            summary_lines.append("None")

        summary_lines.extend([
            "",
            "INTERPRETATION NOTES",
            "-" * 72,
            "Identity text was normalized by lowercase, trim, and whitespace collapse; punctuation was preserved.",
            "Price tuples use Min_Price, Max_Price, and Modal_Price at six decimal places.",
            "Exact price-set match means both sources contain the same distinct price tuples for an identity.",
            "Partial overlap means at least one tuple is shared but the complete sets differ.",
            "Different price sets means an identity exists in both sources but no price tuple is shared.",
            "API-only and v1-only refer to identities, not necessarily missing market activity.",
            "Repeated observations were retained. Duplicate metrics count repeated identity-price tuples, not full raw-row equality.",
            "The full backfill checkpoint retained Onion counts but not the second-pass Onion records; its Onion comparison is count-only.",
            "This report does not merge, deduplicate, correct, or overwrite any source data.",
            "Yam has no verified historical API name in the supplied mapping; any v1-only Yam identities remain visible.",
            "",
            "OUTPUT FILES",
            "-" * 72,
            "source_totals_by_commodity.csv",
            "duplicate_observation_summary.csv",
            "monthly_source_comparison.csv",
            "api_extension_by_commodity.csv",
            "v1_rows_after_overlap_end.csv",
            "onion_retrieval_daily_count_comparison.csv",
            "commodity_reconciliation_coverage.csv",
            "identity_reconciliation.parquet",
            "price_set_discrepancies.parquet",
            "price_set_discrepancies_sample_1000.csv (first 1,000 discrepant identities)",
            "api_only_identities.parquet",
            "v1_only_identities.parquet",
        ])
        (report_dir / "reconciliation_summary.txt").write_text(
            "\n".join(summary_lines) + "\n", encoding="utf-8"
        )

        print("\n" + "=" * 76)
        print("RECONCILIATION COMPLETE")
        print("=" * 76)
        print(f"API observations in full window: {api_full[0]:,}")
        print(f"v1 observations in full window: {v1_full[0]:,}")
        for status in [
            "EXACT_PRICE_SET_MATCH",
            "PARTIAL_PRICE_SET_OVERLAP",
            "DIFFERENT_PRICE_SETS",
            "API_ONLY_IDENTITY",
            "V1_ONLY_IDENTITY",
        ]:
            print(f"{status}: {int(class_counts.get(status, 0)):,}")
        print(f"Reports: {report_dir}")
        print("Source datasets were not modified.")
        return 0

    except Exception as exc:
        print(f"ERROR during reconciliation: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    finally:
        if conn is not None:
            conn.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
