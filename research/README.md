# MandiMitra Research Archive

This directory preserves historical API diagnostics and data-quality
investigations conducted during MandiMitra development.

These scripts are retained for transparency and reproducibility.
They are not part of the automated daily production pipeline.

## API diagnostics

See `api_diagnostics/README.md`.

Contains six exploratory scripts covering API connectivity,
pagination, offset timeouts, API scope and historical source overlap.

## Historical audits

See `audits/README.md`.

Contains ten scripts covering:

- Commodity and API coverage.
- Historical source overlap.
- Market identity reconciliation.
- Onion-specific identity discrepancies.
- Punctuation-insensitive identity candidates.
- Reconciliation gap profiling.

## Important distinction

Audit scripts investigate and document source discrepancies.
They do not automatically approve ambiguous market identities
or merge conflicting source observations.

Some scripts depend on local datasets or previously generated
audit outputs. Those files are excluded from the Git repository.

## Historical tooling retained elsewhere

The following tools remain outside this research archive:

- `src/ingestion/pilot_backfill_onion.py`
- `src/processing/build_historical_dataset.py`

They are retained as historical backfill and dataset-construction
tooling, not as routine daily jobs.


## Current production pipeline

Routine daily ingestion and incremental processing are
orchestrated through:

- `scripts/run_daily_update.py`

The wrapper runs the following stages in sequence:

1. `src/ingestion/sync_current_prices.py`
2. `src/processing/build_incremental_modeling_data.py`

It identifies the newly created ingestion run and passes that
exact run ID to the processing stage.

The daily pipeline is operator-run. It is not a scheduled or
fully automated cloud process.

Historical backfills and research audits are separate from
routine daily updates.
