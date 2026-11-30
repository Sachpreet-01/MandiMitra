# Historical Data Audits and Reconciliation

These scripts document MandiMitra's historical data investigations.

They are preserved for reproducibility and are not part of the routine
production ingestion or processing pipeline.

## Commodity and API coverage

- audit_45_commodity_api_coverage.py
- audit_commodity_date_coverage.py
- audit_cleaned_source_monthly_coverage.py

## Historical source reconciliation

- compare_historical_source_overlap.py
- reconcile_historical_backfill_vs_v1.py
- profile_reconciliation_gaps.py
- validate_punctuation_matches.py

## Onion identity reconciliation

- diagnose_onion_identity_mismatches.py
- inspect_onion_reconciliation_cases.py
- reconcile_onion_backfill_vs_v1.py

## Important research areas

These investigations examined:
- Historical API and V1 source overlap.
- Commodity naming and mapping differences.
- Market identity mismatches.
- Onion-specific reconciliation cases.
- Punctuation-insensitive matching candidates.
- Differences in reporting coverage.

These scripts do not automatically approve or merge ambiguous source
identities. Their findings should be interpreted alongside the relevant
audit outputs and documented research decisions.

## Execution

Run individual scripts from the MandiMitra project root:

    python research/audits/script_name.py

Some scripts require local historical datasets or previously generated
reconciliation outputs. Those data files are not included in Git.
