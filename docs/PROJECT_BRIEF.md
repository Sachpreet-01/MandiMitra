# MandiMitra - Project Brief

## 1. Project Overview

MandiMitra is an India-wide agricultural market intelligence and decision-support application. It uses historical mandi price observations and short-term same-market forecasts to help users understand market behaviour and compare potential selling options.

The project combines a national market-data pipeline, analytical data storage, machine-learning inference and an interactive Streamlit application.

## 2. Problem Statement

Agricultural market prices vary across commodities, locations, varieties and grades. Users need a practical way to examine historical price behaviour, compare reporting markets and understand how prices may change over short periods.

MandiMitra brings these capabilities together using finalized market reports, comparable market observations and saved forecasting results.

## 3. Target Users

- Farmers and Farmer Producer Organisations (FPOs).
- Agricultural market analysts.
- Researchers studying agricultural market behaviour.

The application provides analytical information. It does not replace local market knowledge, buyer discussions or verification of actual selling terms.

## 4. Geographical and Commodity Scope

**Geographical scope:** India.

**Data-pipeline commodity mapping:** 45 canonical commodities.

The presence of a commodity in the national data mapping does not mean that every market series is suitable for forecasting. Forecast eligibility is assessed separately using reporting history, recency, continuity and data-quality criteria.

The initial forecasting research population covered 42 commodities. The eligible population can change as new market observations become available.

## 5. Application Features

### 5.1 Historical Market Explorer

- Explore reported modal prices by commodity, state, district, market, variety, grade and date.
- Examine historical price trends and recent market observations.
- Compare an individual mandi with same-state and all-India peer medians.
- Match peer observations by commodity, variety, grade and arrival date.
- Exclude the selected physical market from its peer comparison.
- Retain data-conflict and price-range quality indicators.

### 5.2 Forecast Explorer

- Review saved 1-day, 3-day and 7-day modal-price forecasts.
- Forecast the same market series, identified by commodity, state, district, market, variety and grade.
- Compare forecasts with a persistence baseline.
- Inspect forecast dates, reporting-coverage tiers and unseen-category flags.
- Filter and download forecast results.

Forecasts are produced separately by a batch inference pipeline. Opening the application does not train models or recalculate forecasts.

### 5.3 Net Realisation Calculator

- Compare two to five selected markets.
- Enter a quantity in quintals or kilograms.
- Adjust expected selling prices and relevant selling costs.
- Estimate net realisation, net amount per original unit and break-even price.

The calculator uses historical prices as references and user-entered values as assumptions. It does not verify buyer offers or actual selling expenses.

### 5.4 Methodology and Limitations

The application explains data sources, market-comparison rules, forecasting methodology, model evaluation, calculator calculations and known limitations.

## 6. Data and Processing Methodology

MandiMitra uses agricultural market-price observations published through India's data.gov.in and AGMARKNET reporting system.

The data pipeline:

1. Retrieves available market-price records through the official data source.
2. Retains ingestion and processing information for traceability.
3. Normalizes source observations and applies market-identity and quality rules.
4. Maintains historical and incremental Parquet datasets.
5. Publishes a conflict-aware daily market-price view through DuckDB.

The active DuckDB view is backed by historical and incremental Parquet files. The database file alone is not a self-contained copy of the market data.

Prepared data and generated production artifacts are distributed separately from the application source repository.

## 7. Forecasting Methodology and Evaluation

MandiMitra uses separate LightGBM regression models for 1-, 3- and 7-calendar-day forecasts.

The models predict logarithmic relative price movement:

`Target = log(Target Price / Origin Price)`

The predicted modal price is reconstructed as:

`Predicted Price = Origin Price * exp(Predicted Relative Movement)`

The forecasting feature set contains 29 predictors:

- Six categorical features.
- Twenty-three numeric features.

Each forecast refers to the same six-column market-series identity. Target prices are matched on the exact requested future date. A later report is not substituted when the requested target date is unavailable.

The final chronological test evaluation contained 1,303,157 examples.

| Horizon | Persistence WAPE | LightGBM WAPE | Relative WAPE improvement |
|---|---:|---:|---:|
| 1 day | 5.0866% | 5.0579% | +0.565% |
| 3 days | 7.4264% | 7.3795% | +0.631% |
| 7 days | 9.7987% | 9.8246% | -0.264% |

The 1-day and 3-day models modestly improved WAPE over persistence. The 7-day model was slightly worse on WAPE, although it improved RMSE.

Reporting tiers describe historical data coverage. They are not model-confidence scores or guarantees of forecast accuracy.

## 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application, ingestion, processing and forecasting workflows |
| Streamlit | Interactive application |
| DuckDB | Analytical database and active market-price views |
| pandas and NumPy | Data processing and numerical analysis |
| PyArrow and Parquet | Columnar data storage and exchange |
| LightGBM | Same-market price forecasting |
| Git and GitHub | Source control and project hosting |

## 9. Limitations and Responsible Use

- The application uses finalized daily market reports and saved forecast snapshots. It is not an intraday live-price feed.
- Market reporting is incomplete and uneven across locations, commodities and dates.
- Not every mapped commodity or market series is eligible for forecasting.
- Forecasts are point estimates, not guaranteed selling prices or prediction intervals.
- The 7-day model did not improve WAPE over persistence in the held-out test.
- Reporting tiers describe data coverage, not forecast confidence.
- Historical modal prices and user-entered costs may differ from actual buyer offers and realized expenses.

MandiMitra is an analytical and decision-support project. Its outputs should be considered alongside current local market conditions and actual selling terms.

## 10. Repository and Application

The repository contains the active Streamlit application, data-ingestion and processing code, forecasting scripts, research notebooks, tests and supporting documentation.

Prepared production data, local databases and generated artifacts are maintained separately.

**Live application:** https://mandimitra-p9yunvabtc39o6vutveoer.streamlit.app/

**GitHub repository:** https://github.com/Sachpreet-01/MandiMitra
