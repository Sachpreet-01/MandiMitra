# Historical API Diagnostics

These scripts document exploratory API investigations conducted during
MandiMitra development.

They are preserved for research reproducibility. They are not part of
the production daily ingestion pipeline and must not run automatically.

## Historical overlap investigation

historical_api_all_commodities_overlap.py

Uses the historical variety-wise API resource:
35985678-0d79-46b4-9ed6-6f13308a1d24

Investigates source overlap for 31 October 2025.

## Legacy Daily Price API investigations

The remaining scripts use the earlier Daily Price API resource:
9ef84268-d588-465a-a308-a864a43d0070

They investigate:
- API connectivity
- India-wide API scope
- Response schema
- Pagination
- Offset behaviour and timeout workarounds

## Current production implementation

Finalised daily price ingestion uses:

- src/ingestion/api_client.py
- src/ingestion/historical_backfill.py
- src/ingestion/sync_current_prices.py

The archived scripts are retained as historical evidence, not as
recommendations for the current production API architecture.

They may require a valid DATA_GOV_API_KEY in the local .env file
when deliberately executed. Do not configure them as scheduled jobs.
