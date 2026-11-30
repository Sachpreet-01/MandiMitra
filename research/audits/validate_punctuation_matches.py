"""Validate punctuation-insensitive one-to-one identity candidates.

Reads only identity_reconciliation.parquet produced by the historical source
reconciliation. It does not read or modify source datasets and does not approve
or merge any identity pairs.

Outputs under data/reports/historical_source_reconciliation/
    punctuation_validation_summary.txt
    punctuation_match_by_commodity.csv
    punctuation_match_pairs.parquet
    punctuation_match_pairs_sample_2000.csv
    punctuation_ambiguous_groups.csv
    punctuation_label_differences.csv
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import duckdb
except ImportError:
    print(
        "ERROR: DuckDB is required. Install it with:\n"
        "  python -m pip install duckdb",
        file=sys.stderr,
    )
    raise SystemExit(2)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data/reports/historical_source_reconciliation/identity_reconciliation.parquet"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data/reports/historical_source_reconciliation"

KEYS = [
    "commodity_key",
    "norm_state_key",
    "norm_district_key",
    "norm_market_key",
    "norm_variety_key",
    "norm_grade_key",
    "arrival_date",
]

TEXT_FIELDS = [
    ("State", "api_state", "v1_state"),
    ("District", "api_district", "v1_district"),
    ("Market", "api_market", "v1_market"),
    ("Variety", "api_variety", "v1_variety"),
    ("Grade", "api_grade", "v1_grade"),
]


def sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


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
        description="Validate punctuation-insensitive one-to-one identity candidates."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--memory-limit", default="2GB")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()

    if not input_path.is_file():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="punctuation_validation_", dir=output_dir))
    conn = None

    try:
        conn = duckdb.connect(database=":memory:")
        conn.execute(f"SET memory_limit = {sql_literal(args.memory_limit)}")
        conn.execute(f"SET threads = {max(1, int(args.threads))}")
        conn.execute(f"SET temp_directory = {sql_literal(temp_dir)}")
        conn.execute("SET preserve_insertion_order = false")

        source = f"read_parquet({sql_literal(input_path)})"
        available = {
            str(row[0]).casefold()
            for row in conn.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        }
        required = {
            "commodity_key", "arrival_date", "reconciliation_status",
            "api_state", "v1_state", "api_district", "v1_district",
            "api_market", "v1_market", "api_variety", "v1_variety",
            "api_grade", "v1_grade", "api_price_set", "v1_price_set",
            "api_observation_rows", "v1_observation_rows",
        }
        missing = sorted(required - available)
        if missing:
            raise ValueError("Input Parquet is missing columns: " + ", ".join(missing))

        conn.execute(f"CREATE TEMP TABLE rec AS SELECT * FROM {source}")
        conn.execute("""
            CREATE TEMP TABLE api_gaps AS
            SELECT * FROM rec
            WHERE reconciliation_status = 'API_ONLY_IDENTITY'
        """)
        conn.execute("""
            CREATE TEMP TABLE v1_gaps AS
            SELECT * FROM rec
            WHERE reconciliation_status = 'V1_ONLY_IDENTITY'
        """)

        for table in ("api_gaps", "v1_gaps"):
            norm_exprs = []
            for field in ("state_key", "district_key", "market_key", "variety_key", "grade_key"):
                norm_exprs.append(
                    "regexp_replace(lower(coalesce(cast("
                    + field
                    + " AS VARCHAR), '')), '[^a-z0-9]+', '', 'g') AS norm_"
                    + field
                )
            conn.execute(
                f"CREATE TEMP TABLE {table}_norm AS SELECT *, "
                + ", ".join(norm_exprs)
                + f" FROM {table}"
            )

        key_sql = ", ".join(KEYS)
        join_sql = " AND ".join(f"a.{key} = v.{key}" for key in KEYS)

        conn.execute(f"""
            CREATE TEMP TABLE api_group_counts AS
            SELECT {key_sql}, count(*)::BIGINT AS api_identity_count
            FROM api_gaps_norm GROUP BY {key_sql}
        """)
        conn.execute(f"""
            CREATE TEMP TABLE v1_group_counts AS
            SELECT {key_sql}, count(*)::BIGINT AS v1_identity_count
            FROM v1_gaps_norm GROUP BY {key_sql}
        """)
        conn.execute(f"""
            CREATE TEMP TABLE paired_key_groups AS
            SELECT a.*, v.v1_identity_count
            FROM api_group_counts a
            INNER JOIN v1_group_counts v ON {join_sql}
        """)

        conn.execute(f"""
            CREATE TEMP TABLE one_to_one_keys AS
            SELECT {key_sql}
            FROM paired_key_groups
            WHERE api_identity_count = 1 AND v1_identity_count = 1
        """)

        # Pair every one-to-one candidate and compare the full distinct price sets.
        conn.execute(f"""
            CREATE TEMP TABLE punctuation_candidates AS
            SELECT
                a.commodity,
                a.arrival_date,
                a.api_state, v.v1_state,
                a.api_district, v.v1_district,
                a.api_market, v.v1_market,
                a.api_variety, v.v1_variety,
                a.api_grade, v.v1_grade,
                a.api_observation_rows,
                v.v1_observation_rows,
                a.api_price_variant_count,
                v.v1_price_variant_count,
                a.api_price_set,
                v.v1_price_set,
                CASE
                    WHEN a.api_price_set = v.v1_price_set THEN 'EXACT_PRICE_SET_MATCH'
                    WHEN EXISTS (
                        SELECT 1
                        FROM UNNEST(string_split(coalesce(a.api_price_set, ''), ' || ')) AS ap(price)
                        INNER JOIN UNNEST(string_split(coalesce(v.v1_price_set, ''), ' || ')) AS vp(price)
                            ON ap.price = vp.price
                    ) THEN 'PARTIAL_PRICE_SET_OVERLAP'
                    ELSE 'DIFFERENT_PRICE_SETS'
                END AS price_comparison_status,
                concat_ws(', ',
                    CASE WHEN a.api_state IS DISTINCT FROM v.v1_state THEN 'State' END,
                    CASE WHEN a.api_district IS DISTINCT FROM v.v1_district THEN 'District' END,
                    CASE WHEN a.api_market IS DISTINCT FROM v.v1_market THEN 'Market' END,
                    CASE WHEN a.api_variety IS DISTINCT FROM v.v1_variety THEN 'Variety' END,
                    CASE WHEN a.api_grade IS DISTINCT FROM v.v1_grade THEN 'Grade' END
                ) AS text_fields_with_different_labels
            FROM api_gaps_norm a
            INNER JOIN v1_gaps_norm v ON {join_sql}
            INNER JOIN one_to_one_keys k ON {" AND ".join('a.' + key + ' = k.' + key for key in KEYS)}
        """)

        # Ambiguous groups are retained as evidence, never force-paired.
        ambiguous_query = f"""
            WITH api_labels AS (
                SELECT {key_sql}, count(*)::BIGINT AS api_identity_count,
                       string_agg(
                           concat_ws(' | ', coalesce(api_state,''), coalesce(api_district,''),
                                     coalesce(api_market,''), coalesce(api_variety,''), coalesce(api_grade,'')),
                           ' || '
                       ) AS api_identity_labels
                FROM api_gaps_norm GROUP BY {key_sql}
            ),
            v1_labels AS (
                SELECT {key_sql}, count(*)::BIGINT AS v1_identity_count,
                       string_agg(
                           concat_ws(' | ', coalesce(v1_state,''), coalesce(v1_district,''),
                                     coalesce(v1_market,''), coalesce(v1_variety,''), coalesce(v1_grade,'')),
                           ' || '
                       ) AS v1_identity_labels
                FROM v1_gaps_norm GROUP BY {key_sql}
            )
            SELECT
                a.commodity_key, a.norm_state_key, a.norm_district_key,
                a.norm_market_key, a.norm_variety_key, a.norm_grade_key,
                a.arrival_date,
                a.api_identity_count, v.v1_identity_count,
                a.api_identity_labels, v.v1_identity_labels
            FROM api_labels a INNER JOIN v1_labels v ON {join_sql}
            WHERE a.api_identity_count <> 1 OR v.v1_identity_count <> 1
            ORDER BY a.arrival_date, a.commodity_key
        """
        export_csv(conn, ambiguous_query, output_dir / "punctuation_ambiguous_groups.csv")

        # Show exact original-label pairs and how often each pair occurs.
        label_queries = []
        for field_label, api_field, v1_field in TEXT_FIELDS:
            label_queries.append(f"""
                SELECT
                    {sql_literal(field_label)} AS field,
                    coalesce({api_field}, '') AS historical_api_label,
                    coalesce({v1_field}, '') AS v1_label,
                    count(*)::BIGINT AS matched_identity_pairs,
                    count(*) FILTER (WHERE price_comparison_status = 'EXACT_PRICE_SET_MATCH')::BIGINT AS exact_price_set_pairs,
                    count(*) FILTER (WHERE price_comparison_status = 'PARTIAL_PRICE_SET_OVERLAP')::BIGINT AS partial_price_set_pairs,
                    count(*) FILTER (WHERE price_comparison_status = 'DIFFERENT_PRICE_SETS')::BIGINT AS different_price_set_pairs
                FROM punctuation_candidates
                WHERE coalesce({api_field}, '') <> coalesce({v1_field}, '')
                GROUP BY historical_api_label, v1_label
            """)
        export_csv(
            conn,
            " UNION ALL ".join(label_queries) + " ORDER BY field, matched_identity_pairs DESC",
            output_dir / "punctuation_label_differences.csv",
        )

        export_parquet(
            conn,
            "SELECT * FROM punctuation_candidates",
            output_dir / "punctuation_match_pairs.parquet",
        )
        export_csv(
            conn,
            "SELECT * FROM punctuation_candidates ORDER BY commodity, arrival_date LIMIT 2000",
            output_dir / "punctuation_match_pairs_sample_2000.csv",
        )

        by_commodity_query = """
            SELECT
                commodity,
                count(*)::BIGINT AS punctuation_one_to_one_candidate_pairs,
                count(*) FILTER (WHERE price_comparison_status = 'EXACT_PRICE_SET_MATCH')::BIGINT AS exact_price_set_matches,
                count(*) FILTER (WHERE price_comparison_status = 'PARTIAL_PRICE_SET_OVERLAP')::BIGINT AS partial_price_set_overlaps,
                count(*) FILTER (WHERE price_comparison_status = 'DIFFERENT_PRICE_SETS')::BIGINT AS different_price_sets,
                sum(api_observation_rows)::BIGINT AS api_observations_in_pairs,
                sum(v1_observation_rows)::BIGINT AS v1_observations_in_pairs
            FROM punctuation_candidates
            GROUP BY commodity
            ORDER BY commodity
        """
        export_csv(conn, by_commodity_query, output_dir / "punctuation_match_by_commodity.csv")

        # Totals and diagnostic facts for the human-readable summary.
        api_only = int(conn.execute("SELECT count(*) FROM api_gaps").fetchone()[0])
        v1_only = int(conn.execute("SELECT count(*) FROM v1_gaps").fetchone()[0])
        paired_groups, one_to_one_groups, ambiguous_groups = conn.execute("""
            SELECT
                count(*)::BIGINT,
                count(*) FILTER (WHERE api_identity_count = 1 AND v1_identity_count = 1)::BIGINT,
                count(*) FILTER (WHERE api_identity_count <> 1 OR v1_identity_count <> 1)::BIGINT
            FROM paired_key_groups
        """).fetchone()
        price_counts = dict(conn.execute("""
            SELECT price_comparison_status, count(*)::BIGINT
            FROM punctuation_candidates GROUP BY price_comparison_status
        """).fetchall())
        changed_field_counts = {}
        for field_label, _, _ in TEXT_FIELDS:
            changed_field_counts[field_label] = int(conn.execute(
                "SELECT count(*) FROM punctuation_candidates "
                "WHERE list_contains(string_split(text_fields_with_different_labels, ', '), ?)",
                [field_label],
            ).fetchone()[0])

        ambiguous_details = conn.execute("""
            SELECT
                count(*)::BIGINT,
                coalesce(sum(api_identity_count - 1), 0)::BIGINT,
                coalesce(sum(v1_identity_count - 1), 0)::BIGINT
            FROM paired_key_groups
            WHERE api_identity_count <> 1 OR v1_identity_count <> 1
        """).fetchone()

        lines = [
            "MANDIMITRA 2.0 - PUNCTUATION-INSENSITIVE MATCH VALIDATION",
            "=" * 72,
            f"Input: {input_path}",
            "", "STRICT UNMATCHED BASELINE", "-" * 72,
            f"API-only identities: {api_only:,}",
            f"v1-only identities: {v1_only:,}",
            "", "PUNCTUATION-INSENSITIVE CANDIDATES", "-" * 72,
            f"Candidate normalized key groups: {int(paired_groups):,}",
            f"One-to-one candidate pairs: {int(one_to_one_groups):,}",
            f"Ambiguous groups: {int(ambiguous_groups):,}",
            f"Extra API identities inside ambiguous groups: {int(ambiguous_details[1]):,}",
            f"Extra v1 identities inside ambiguous groups: {int(ambiguous_details[2]):,}",
            "", "PRICE-SET VALIDATION FOR ONE-TO-ONE PAIRS", "-" * 72,
            f"Exact complete price-set matches: {int(price_counts.get('EXACT_PRICE_SET_MATCH', 0)):,}",
            f"Partial price-set overlaps: {int(price_counts.get('PARTIAL_PRICE_SET_OVERLAP', 0)):,}",
            f"Completely different price sets: {int(price_counts.get('DIFFERENT_PRICE_SETS', 0)):,}",
            "", "ORIGINAL LABELS THAT DIFFER", "-" * 72,
        ]
        for field_label in ("State", "District", "Market", "Variety", "Grade"):
            lines.append(f"{field_label}: {changed_field_counts[field_label]:,} candidate pairs")
        lines.extend([
            "", "INTERPRETATION", "-" * 72,
            "These results validate candidate identities only. They do not approve automatic merging.",
            "A one-to-one punctuation-insensitive key can still be a false semantic match.",
            "Review label-pair frequencies and price-set agreement before approving field-specific normalization.",
            "Ambiguous groups are excluded from one-to-one price comparisons.",
            "No source data was modified, merged, deduplicated, or overwritten.",
            "", "OUTPUTS", "-" * 72,
            "punctuation_match_by_commodity.csv",
            "punctuation_match_pairs.parquet",
            "punctuation_match_pairs_sample_2000.csv",
            "punctuation_ambiguous_groups.csv",
            "punctuation_label_differences.csv",
        ])
        (output_dir / "punctuation_validation_summary.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

        print("\n" + "=" * 72)
        print("PUNCTUATION-INSENSITIVE MATCH VALIDATION COMPLETE")
        print("=" * 72)
        print(f"Strict API-only identities: {api_only:,}")
        print(f"Strict v1-only identities: {v1_only:,}")
        print(f"One-to-one punctuation candidates: {int(one_to_one_groups):,}")
        print(f"Ambiguous candidate groups: {int(ambiguous_groups):,}")
        print("Price-set comparison:")
        for status in ("EXACT_PRICE_SET_MATCH", "PARTIAL_PRICE_SET_OVERLAP", "DIFFERENT_PRICE_SETS"):
            print(f"  {status}: {int(price_counts.get(status, 0)):,}")
        print(f"Reports: {output_dir}")
        print("No source data was modified.")
        return 0

    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    finally:
        if conn is not None:
            conn.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
