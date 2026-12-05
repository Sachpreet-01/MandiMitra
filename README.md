# 🌾 MandiMitra

**India-wide agricultural market intelligence and decision support**

MandiMitra helps users explore historical mandi prices, compare a selected market with other reporting mandis, review short-term same-market price estimates, and estimate net realisation after selling costs.

> **Important:** MandiMitra uses finalized daily market reports and saved forecast snapshots. It is not an intraday live-price feed, and its estimates are not guaranteed selling prices or a substitute for checking current local market conditions and actual buyer terms.

## What MandiMitra does

### 1. Historical Market Explorer

- Explore reported modal prices by commodity, state, district, market, variety, grade and date range.
- Review daily median price trends and recent market observations.
- Compare an individual mandi with same-state and all-India peer medians.
- Peer comparisons match the same commodity, variety, grade and arrival date, exclude the selected physical mandi, and require at least three distinct other eligible markets.
- Retain conflict and price-range disagreement flags so data-quality issues are visible rather than silently discarded.

### 2. Forecast Explorer

- Review saved 1-day, 3-day and 7-day modal-price estimates.
- Forecast the same exact market series: commodity, state, district, market, variety and grade.
- Compare the model estimate with the persistence baseline, which carries the origin price forward unchanged.
- Inspect origin dates, target dates, reporting-coverage tiers and unseen-category flags.
- Filter and download forecast results as CSV.

Forecasts are produced in a separate batch pipeline and saved to dated Parquet archives. Opening the application does not train models or recalculate predictions. Outputs are point estimates, not prediction intervals.

### 3. Net Realisation Calculator

- Compare two to five selected markets.
- Enter quantity in quintals or kilograms.
- Edit expected selling prices and enter commission, wastage, transport and other costs.
- Compare estimated net realisation, net per original unit and break-even price.

Historical modal prices are only starting references. All selling prices and costs are user-controlled assumptions.

### 4. Methodology & Limitations

Documents data provenance, peer-comparison rules, forecasting design, held-out evaluation, calculator equations and known limitations.

## Data and methodology

MandiMitra uses daily agricultural market-price observations published through India's data.gov.in / AGMARKNET reporting system. The processing pipeline normalizes source records and builds a conflict-aware daily market view.

The application reads the active DuckDB database in read-only mode. The active view is backed by historical and incremental Parquet data files. The database file alone is not a self-contained copy of the market data.

### Forecasting approach

Separate LightGBM models are used for 1-, 3- and 7-calendar-day horizons. Models estimate log relative movement from the origin modal price; the predicted price is reconstructed as:

```text
origin modal price × exp(predicted relative movement)
```

Forecasting candidates are screened using reporting recency and gap criteria. Reporting tiers describe historical coverage, not model confidence:

- **Limited:** 30–89 eligible observations in the previous 365 days
- **Standard:** 90–179 eligible observations
- **Strong:** 180 or more eligible observations

Categories unseen during model training are flagged because estimates for those rows may be less reliable.

### Held-out model evaluation

Weighted absolute percentage error (WAPE, %) compared with the persistence baseline:

| Horizon | Persistence WAPE | LightGBM WAPE | Relative WAPE improvement |
|---|---:|---:|---:|
| 1 day | 5.0866% | 5.0579% | +0.565% |
| 3 days | 7.4264% | 7.3795% | +0.631% |
| 7 days | 9.7987% | 9.8246% | -0.264% |

The improvement is modest at 1 and 3 days; the 7-day model was slightly worse than persistence in this held-out evaluation. MandiMitra does not claim that every horizon or market is more accurate than the baseline.

## Technology

- Python 3.11
- Streamlit
- DuckDB
- pandas and PyArrow
- Parquet for prepared market data, feature and forecast artifacts
- LightGBM for forecasting

## Run the application locally

The repository intentionally excludes `.env`, databases, Parquet datasets and model artifacts. Obtain the prepared data bundle separately and place/extract the prepared data into the expected project data directories before launching the app.

1. Clone the repository and switch to the active branch (until the default branch is updated, use `feature/live-data-v2`).
2. Create and activate a Python 3.11 virtual environment.
3. Install the application dependencies:

   ```bash
   python -m pip install -r app/requirements.txt
   ```

4. Ensure the prepared market-data bundle has been installed and the active DuckDB view can resolve its Parquet files.
5. Start Streamlit:

   ```bash
   python -m streamlit run app/mandimitra_app.py
   ```



## Data refresh and forecast pipeline

Daily ingestion and forecast generation are operator-run batch processes. They are not executed when a user opens the hosted application.

Use the latest successfully processed market arrival date as the forecasting snapshot date. Do not assume that the current calendar date has finalized market observations available.

### 1. Retrieve updated mandi prices

First inspect the ingestion plan:

```bash
python -m src.ingestion.sync_current_prices --dry-run
```

After reviewing the selected dates, retrieve the data:

```bash
python -m src.ingestion.sync_current_prices
```

This retrieves missing and recently updated dates from the official historical API. Successful records are validated and written to staging. It does not directly modify the active modelling database.

### 2. Build incremental modelling data

Find the successful `Source_Run_ID` in:

`data/staging/current_price_sync/ingestion_manifest.csv`

First validate the selected ingestion batch:

```bash
python -m src.processing.build_incremental_modeling_data --ingestion-run-id <INGESTION_RUN_ID> --dry-run
```

Then process that batch:

```bash
python -m src.processing.build_incremental_modeling_data --ingestion-run-id <INGESTION_RUN_ID>
```

This builds source, canonical and conflict-aware modelling data, updates the processing manifest and rebuilds the active DuckDB database while preserving historical Parquet files.

### 3. Build the forecasting candidate profile

Run without `--write` first to inspect the candidate population and forecasting tiers:

```bash
python scripts/build_forecasting_candidate_profile.py --as-of-date YYYY-MM-DD
```

After validation, save the dated profile:

```bash
python scripts/build_forecasting_candidate_profile.py --as-of-date YYYY-MM-DD --write
```

### 4. Generate forecasting features

Run the feature builder without `--write` to validate the feature rows and model schema:

```bash
python scripts/build_latest_forecasting_features.py --as-of-date YYYY-MM-DD
```

After validation, save the features:

```bash
python scripts/build_latest_forecasting_features.py --as-of-date YYYY-MM-DD --write
```

### 5. Generate forecasts

Run inference without `--write` to inspect predictions and price-movement diagnostics:

```bash
python scripts/run_forecasting_inference.py --as-of-date YYYY-MM-DD
```

After reviewing the results, save the forecasts:

```bash
python scripts/run_forecasting_inference.py --as-of-date YYYY-MM-DD --write
```

Separate LightGBM models generate 1-day, 3-day and 7-day forecasts. Existing forecast archives are preserved. Inference does not retrain the models.

### 6. Monitor forecast outcomes

After finalized actual prices for forecast target dates become available, run the monitoring script without `--write`:

```bash
python scripts/monitor_forecast_outcomes.py --forecast-date YYYY-MM-DD
```

After reviewing the outcome coverage and metrics, preserve the monitoring snapshot:

```bash
python scripts/monitor_forecast_outcomes.py --forecast-date YYYY-MM-DD --write
```

The monitoring process matches forecasts with exact-date actual prices and evaluates MAE, RMSE and WAPE against the persistence baseline. Unavailable or ineligible actual observations are not treated as zero prices.

### 7. Publish updated application data

When a new snapshot is ready for deployment:

```bash
python scripts/build_streamlit_data_bundle.py --output PATH_TO_NEW_BUNDLE.zip
```

Verify the ZIP contents and integrity, upload it to a new GitHub Release, and update `DATA_BUNDLE_URL` in Streamlit Community Cloud Secrets.

Always inspect each stage's validation output before proceeding. Use a new dated output filename for each release to avoid overwriting previous artifacts.


## Deployment

The application is designed for Streamlit Community Cloud. Its source code is kept in Git; prepared public market data and forecast archives are distributed separately as a data bundle. The hosted application downloads the configured bundle and reconstructs the DuckDB view using hosted Linux paths.

- Streamlit entry point: `app/mandimitra_app.py`
- Application dependencies: `app/requirements.txt`
- Cloud data bootstrap: `app/cloud_data_bootstrap.py`
- Data bundle builder: `scripts/build_streamlit_data_bundle.py`

Configure the public data-bundle URL in Streamlit Community Cloud Secrets as `DATA_BUNDLE_URL`. Do not put the data.gov.in API key in the hosted app: the hosted application reads prepared data and does not run ingestion.

## Repository layout

```text
MandiMitra/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── mandimitra_app.py
│   ├── calculator_logic.py
│   ├── cloud_data_bootstrap.py
│   └── requirements.txt
├── scripts/
│   ├── build_forecasting_candidate_profile.py
│   ├── build_latest_forecasting_features.py
│   ├── build_streamlit_data_bundle.py
│   ├── monitor_forecast_outcomes.py
│   └── run_forecasting_inference.py
├── src/
│   ├── ingestion/
│   └── processing/
├── tests/
└── docs/
```

## Security and data handling

The following are intentionally excluded from Git:

- `.env` files and API credentials
- Local datasets and generated DuckDB databases
- Forecast/training model artifacts and generated reports
- Virtual environments and temporary files

Never commit API keys, raw ingestion snapshots or private credentials. The public data bundle contains prepared market observations and saved forecast outputs only.

## Responsible use

Historical modal prices are reported observations, not guaranteed prices available to an individual farmer. Markets may report on different dates, and a market's latest observation may be older than the overall database's latest date. Forecasts can be less reliable for sparse series, unseen categories, unusual market shocks or changes in reporting behaviour. The calculator cannot verify actual crop quality, buyer offers, market access or realized selling costs.

MandiMitra is an agricultural market-information and decision-support project. Users should confirm current local market conditions and actual buyer terms before making selling decisions.
