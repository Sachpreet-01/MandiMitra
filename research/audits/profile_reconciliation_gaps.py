"""Profile unmatched historical API and v1 identities without merging sources.

Reads only the identity reconciliation Parquet produced by
reconcile_historical_backfill_vs_v1.py. It tests progressively relaxed identity
keys to estimate how many apparent API-only/v1-only identities may be naming or
variety/grade alignment issues. It never changes the underlying source data.

Outputs are written beneath data/reports/historical_source_reconciliation/gap_diagnostics.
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
        "    python -m pip install duckdb",
        file=sys.stderr,
    )
    raise SystemExit(2)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "historical_source_reconciliation"
    / "identity_reconciliation.parquet"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "historical_source_reconciliation"
    / "gap_diagnostics"
)


def sql_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile API-only and v1-only historical identity gaps."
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
        print(f"ERROR: Reconciliation output not found: {input_path}", file=sys.stderr)
        print(
            "Run reconcile_historical_backfill_vs_v1.py first.",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="mandimitra_gap_profile_"))
    conn = None

    # Each profile compares only identities classified as API_ONLY or V1_ONLY
    # by the strict, original seven-field identity key.
    profiles: list[tuple[str, list[str], str]] = [
        (
            "ignore_grade",
            [
                "commodity_key", "state_key", "district_key", "market_key",
                "variety_key", "arrival_date",
            ],
            "Same commodity, state, district, market, variety and date; grade differs or is missing.",
        ),
        (
            "ignore_variety",
            [
                "commodity_key", "state_key", "district_key", "market_key",
                "grade_key", "arrival_date",
            ],
            "Same commodity, state, district, market, grade and date; variety differs or is missing.",
        ),
        (
            "ignore_variety_and_grade",
            [
                "commodity_key", "state_key", "district_key", "market_key",
                "arrival_date",
            ],
            "Same commodity, state, district, market and date; variety and/or grade differs.",
        ),
        (
            "ignore_market_name",
            [
                "commodity_key", "state_key", "district_key", "variety_key",
                "grade_key", "arrival_date",
            ],
            "Same commodity, state, district, variety, grade and date; market differs.",
        ),
        (
            "ignore_market_variety_grade",
            [
                "commodity_key", "state_key", "district_key", "arrival_date",
            ],
            "Same commodity, state, district and date; market, variety and grade differ.",
        ),
        (
            "punctuation_insensitive_full_identity",
            [
                "commodity_key", "norm_state_key", "norm_district_key",
                "norm_market_key", "norm_variety_key", "norm_grade_key",
                "arrival_date",
            ],
            "Same full identity after removing punctuation from state, district, market, variety and grade.",
        ),
    ]

    try:
        conn = duckdb.connect(database=":memory:")
        conn.execute(f"SET memory_limit = {sql_literal(args.memory_limit)}")
        conn.execute(f"SET threads = {max(1, int(args.threads))}")
        conn.execute(f"SET temp_directory = {sql_literal(temp_dir)}")
        conn.execute("SET preserve_insertion_order = false")

        source = f"read_parquet({sql_literal(input_path)})"
        columns = {
            str(row[0]).casefold()
            for row in conn.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        }
        required = {
            "commodity_key", "state_key", "district_key", "market_key",
            "variety_key", "grade_key", "arrival_date", "commodity",
            "api_state", "v1_state", "api_district", "v1_district",
            "api_market", "v1_market", "api_variety", "v1_variety",
            "api_grade", "v1_grade", "api_observation_rows",
            "v1_observation_rows", "api_price_set", "v1_price_set",
            "reconciliation_status",
        }
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "Identity reconciliation Parquet is missing expected columns: "
                + ", ".join(missing)
            )

        conn.execute(f"CREATE TEMP TABLE rec AS SELECT * FROM {source}")
        conn.execute(
            "CREATE TEMP TABLE api_gaps AS "
            "SELECT * FROM rec WHERE reconciliation_status = 'API_ONLY_IDENTITY'"
        )
        conn.execute(
            "CREATE TEMP TABLE v1_gaps AS "
            "SELECT * FROM rec WHERE reconciliation_status = 'V1_ONLY_IDENTITY'"
        )

        # Add punctuation-insensitive diagnostic keys without changing the
        # original identity fields or the source reconciliation results.
        for source_table in ["api_gaps", "v1_gaps"]:
            norm_columns = []
            for field in [
                "state_key", "district_key", "market_key",
                "variety_key", "grade_key",
            ]:
                norm_columns.append(
                    f"regexp_replace(lower(COALESCE(CAST({field} AS VARCHAR), '')), "
                    f"'[^a-z0-9]+', '', 'g') AS norm_{field}"
                )
            conn.execute(
                f"CREATE TEMP TABLE {source_table}_norm AS "
                f"SELECT *, {', '.join(norm_columns)} FROM {source_table}"
            )

        base_counts = conn.execute(
            "SELECT "
            "(SELECT COUNT(*) FROM api_gaps), "
            "(SELECT COUNT(*) FROM v1_gaps)"
        ).fetchone()

        summary_rows: list[tuple] = []
        example_queries: list[str] = []

        for profile_name, key_fields, explanation in profiles:
            keys = ", ".join(key_fields)
            join_condition = " AND ".join(
                f"a.{field} = v.{field}" for field in key_fields
            )

            # A match group can be one-to-one or ambiguous. Only one-to-one
            # examples are exported as plausible candidates for manual review.
            query = f"""
                WITH a AS (
                    SELECT {keys}, COUNT(*)::BIGINT AS api_identity_count
                    FROM api_gaps_norm
                    GROUP BY {keys}
                ),
                v AS (
                    SELECT {keys}, COUNT(*)::BIGINT AS v1_identity_count
                    FROM v1_gaps_norm
                    GROUP BY {keys}
                ),
                paired AS (
                    SELECT a.api_identity_count, v.v1_identity_count
                    FROM a INNER JOIN v ON {join_condition}
                )
                SELECT
                    COUNT(*)::BIGINT AS candidate_key_groups,
                    COALESCE(SUM(api_identity_count), 0)::BIGINT AS api_identities_in_candidate_groups,
                    COALESCE(SUM(v1_identity_count), 0)::BIGINT AS v1_identities_in_candidate_groups,
                    COUNT(*) FILTER (
                        WHERE api_identity_count = 1 AND v1_identity_count = 1
                    )::BIGINT AS one_to_one_groups,
                    COUNT(*) FILTER (
                        WHERE api_identity_count != 1 OR v1_identity_count != 1
                    )::BIGINT AS ambiguous_groups,
                    COALESCE(SUM(api_identity_count) FILTER (
                        WHERE api_identity_count = 1 AND v1_identity_count = 1
                    ), 0)::BIGINT AS api_identities_in_one_to_one_groups,
                    COALESCE(SUM(v1_identity_count) FILTER (
                        WHERE api_identity_count = 1 AND v1_identity_count = 1
                    ), 0)::BIGINT AS v1_identities_in_one_to_one_groups,
                    COALESCE(MAX(api_identity_count), 0)::BIGINT AS max_api_identities_per_group,
                    COALESCE(MAX(v1_identity_count), 0)::BIGINT AS max_v1_identities_per_group
                FROM paired
            """
            stats = conn.execute(query).fetchone()
            summary_rows.append((profile_name, explanation, *stats))

            example_queries.append(
                f"""
                SELECT
                    {sql_literal(profile_name)} AS profile,
                    a.commodity AS commodity,
                    a.arrival_date AS arrival_date,
                    a.api_state AS api_state,
                    v.v1_state AS v1_state,
                    a.api_district AS api_district,
                    v.v1_district AS v1_district,
                    a.api_market AS api_market,
                    v.v1_market AS v1_market,
                    a.api_variety AS api_variety,
                    v.v1_variety AS v1_variety,
                    a.api_grade AS api_grade,
                    v.v1_grade AS v1_grade,
                    a.api_observation_rows AS api_observation_rows,
                    v.v1_observation_rows AS v1_observation_rows,
                    a.api_price_set AS api_price_set,
                    v.v1_price_set AS v1_price_set,
                    CASE WHEN a.api_price_set = v.v1_price_set
                         THEN TRUE ELSE FALSE END AS price_sets_identical
                FROM api_gaps_norm a
                INNER JOIN v1_gaps_norm v ON {join_condition}
                WHERE (
                    SELECT COUNT(*) FROM api_gaps_norm a2
                    WHERE """ + " AND ".join(f"a2.{field} = a.{field}" for field in key_fields) + f"""
                ) = 1
                  AND (
                    SELECT COUNT(*) FROM v1_gaps_norm v2
                    WHERE """ + " AND ".join(f"v2.{field} = v.{field}" for field in key_fields) + f"""
                ) = 1
                """
            )

        # Export summary as CSV with explicit integer metrics.
        summary_path = output_dir / "relaxed_identity_match_summary.csv"
        with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow([
                "Profile", "Interpretation", "Candidate_Key_Groups",
                "API_Identities_In_Candidate_Groups", "V1_Identities_In_Candidate_Groups",
                "One_To_One_Groups", "Ambiguous_Groups",
                "API_Identities_In_One_To_One_Groups",
                "V1_Identities_In_One_To_One_Groups",
                "Max_API_Identities_Per_Group", "Max_V1_Identities_Per_Group",
            ])
            for row in summary_rows:
                writer.writerow(row)

        # Export one-to-one candidate examples for the five field-drop tests.
        # Keep sample bounded so the CSV stays usable.
        examples_path = output_dir / "relaxed_identity_one_to_one_examples.csv"
        examples_union = " UNION ALL ".join(example_queries)
        conn.execute(f"CREATE TEMP TABLE examples AS {examples_union}")
        conn.execute(f"""
            COPY (
                SELECT * FROM examples
                ORDER BY profile, commodity, arrival_date
                LIMIT 2000
            ) TO {sql_literal(examples_path)} (HEADER, DELIMITER ',')
        """)

        # Also show the most common unmatched state/district/market/variety/grade labels by source.
        label_queries = []
        for source_label, table, prefix in [
            ("historical_api", "api_gaps", "api"),
            ("v1_cleaned_source", "v1_gaps", "v1"),
        ]:
            fields = [
                f"{prefix}_state", f"{prefix}_district", f"{prefix}_market",
                f"{prefix}_variety", f"{prefix}_grade",
            ]
            for field in fields:
                field_label = field.replace(prefix + "_", "")
                label_queries.append(f"""
                    SELECT source, field, value, unmatched_identity_count
                    FROM (
                        SELECT
                            {sql_literal(source_label)} AS source,
                            {sql_literal(field_label)} AS field,
                            COALESCE(CAST({field} AS VARCHAR), '') AS value,
                            COUNT(*)::BIGINT AS unmatched_identity_count
                        FROM {table}
                        WHERE COALESCE(CAST({field} AS VARCHAR), '') <> ''
                        GROUP BY value
                        ORDER BY unmatched_identity_count DESC, value
                        LIMIT 100
                    ) ranked_labels
                """)
        labels_path = output_dir / "top_unmatched_location_labels.csv"
        conn.execute(f"""
            COPY ({" UNION ALL ".join(label_queries)})
            TO {sql_literal(labels_path)} (HEADER, DELIMITER ',')
        """)

        summary_txt = output_dir / "gap_profile_summary.txt"
        lines = [
            "MANDIMITRA 2.0 - UNMATCHED IDENTITY GAP PROFILE",
            "=" * 68,
            f"Input: {input_path}",
            f"API-only identities under strict key: {int(base_counts[0]):,}",
            f"v1-only identities under strict key: {int(base_counts[1]):,}",
            "",
            "RELAXED KEY RESULTS",
            "-" * 68,
            "These are diagnostic candidate matches only. They are not approved merges.",
            "One-to-one groups are more interpretable; many-to-many groups are ambiguous.",
            "",
        ]
        for row in summary_rows:
            lines.extend([
                f"{row[0]}",
                f"  {row[1]}",
                f"  Candidate groups: {int(row[2]):,}",
                f"  API identities in candidate groups: {int(row[3]):,}",
                f"  v1 identities in candidate groups: {int(row[4]):,}",
                f"  One-to-one groups: {int(row[5]):,}",
                f"  Ambiguous groups: {int(row[6]):,}",
                f"  API identities in one-to-one groups: {int(row[7]):,}",
                f"  v1 identities in one-to-one groups: {int(row[8]):,}",
                "",
            ])
        lines.extend([
            "OUTPUTS",
            "- relaxed_identity_match_summary.csv",
            "- relaxed_identity_one_to_one_examples.csv",
            "- top_unmatched_location_labels.csv",
            "",
            "No source data was modified. No records were merged or deduplicated.",
        ])
        summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print("\n" + "=" * 72)
        print("UNMATCHED IDENTITY GAP PROFILE COMPLETE")
        print("=" * 72)
        print(f"API-only identities: {int(base_counts[0]):,}")
        print(f"v1-only identities: {int(base_counts[1]):,}")
        for row in summary_rows:
            print(
                f"{row[0]}: one-to-one groups={int(row[5]):,}; "
                f"ambiguous groups={int(row[6]):,}"
            )
        print(f"Reports: {output_dir}")
        print("Source data was not modified.")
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
