# MandiMitra

**Agricultural market price intelligence and short-term forecasting for India.**

MandiMitra is a data engineering and machine learning project built around daily agricultural mandi prices published through India's AGMARKNET and Open Government Data ecosystem.

Its goal is to make historical market prices easier to explore and develop short-term price forecasts for individual commodity-market combinations.

> **Project status:** The historical data pipeline and forecasting model evaluation are implemented. Production inference, the user-facing application, and automated cloud updates are still under development. MandiMitra is not yet a live forecasting service.

---

## 1. What MandiMitra does

MandiMitra has two main analytical objectives:

1. **Market price intelligence:** Organise historical mandi observations into a conflict-aware daily dataset for exploring prices across commodities, varieties, grades, and markets.
2. **Same-market price forecasting:** Predict prices 1, 3, and 7 calendar days ahead for an individual market series.

The forecasting task estimates the future price of the same market series. It does not rank markets by their expected performance relative to other markets.

## 2. Data coverage

The current processed dataset snapshot contains:

| Measure | Value |
|---|---:|
| Daily market-series records | 32,757,926 |
| Canonical commodities | 45 |
| States | 34 |
| Physical market combinations | 6,152 |
| Dataset start | 10 January 2001 |
| Dataset end | 25 November 2026 |
| Records flagged for price conflicts | 8,296 |

The forecasting candidate-selection process currently covers **42 commodities**, not all 45. Forecast eligibility depends on the reporting history and quality of each individual market series.

The data pipeline preserves source observations and tracks price disagreements rather than silently treating conflicting values as reliable targets.

Data files are not included in this Git repository. They are maintained locally and excluded through `.gitignore`.

## 3. Forecasting approach

The forecasting task uses three fixed calendar-day horizons:

- 1 day ahead
- 3 days ahead
- 7 days ahead

A market series is identified using six fields:

`Canonical_Commodity`, `State`, `District`, `Market`, `Variety`, and `Grade`.

Training examples use exact target-date matching. The pipeline does not substitute a later market report when the target date is missing.

The selected models are LightGBM models trained to predict relative price movement:

`log(Target_Price / Origin_Price)`

The predicted movement is converted back into a price using the origin price.

The models are compared against a persistence baseline, which assumes the price remains unchanged.

### Final chronological test results

| Horizon | Persistence WAPE | LightGBM WAPE | Relative WAPE improvement |
|---|---:|---:|---:|
| 1 day | 5.0866% | 5.0579% | +0.565% |
| 3 days | 7.4264% | 7.3795% | +0.631% |
| 7 days | 9.7987% | 9.8246% | -0.264% |

The 1-day and 3-day models modestly outperform persistence on WAPE. The 7-day model does not. These results are reported as measured rather than presenting every horizon as a model improvement.

The final test evaluation contains 1,303,157 predictions across the three horizons. Model selection was completed before final test evaluation.

## 4. Data pipeline

The local daily update workflow has two stages:

1. Retrieve and validate finalized daily market-price observations from the historical API.
2. Process new observations into canonical, conflict-aware incremental data and refresh the active DuckDB dataset view.

The pipeline preserves historical Parquet files and writes new incremental outputs separately.

### Run the local update

On Windows, with the project virtual environment configured and API credentials stored locally:

```powershell
.\scripts\run_daily_update.ps1
```

The API key is read from the local `.env` file using the variable:

`DATA_GOV_API_KEY`

**Never commit `.env` or publish API credentials.** The `.gitignore` file excludes the local environment file and generated data directories.

The script currently requires a local Windows environment. It is not an automated cloud schedule.

## 5. Repository structure

```text
MandiMitra/
│
├── notebooks/
│   ├── 01_time_series_analysis.ipynb
│   ├── 02_modeling_dataset_construction.ipynb
│   ├── 03_forecasting_problem_design.ipynb
│   ├── 04_forecasting_dataset_construction.ipynb
│   ├── 05_persistence_baseline_evaluation.ipynb
│   ├── 06_forecasting_model_training_and_selection.ipynb
│   ├── 07_final_test_evaluation.ipynb
│   └── README.md
│
├── src/
│   ├── ingestion/
│   └── processing/
│
├── scripts/
│   └── run_daily_update.ps1
│
├── research/
│   ├── audits/
│   ├── api_diagnostics/
│   └── README.md
│
├── requirements-pipeline.txt
└── README.md
```

Local `data/` and generated `reports/` directories are excluded from Git.

## 6. Notebooks and research

The seven notebooks document the analytical workflow, from time-series exploration and dataset construction through forecasting design, baseline evaluation, model selection, and final test evaluation.

The `research/` directory preserves historical data-source audits and API diagnostic experiments. These files provide research context and are not part of the scheduled daily update workflow.

See:

- [Notebook guide](notebooks/README.md)
- [Research guide](research/README.md)
- [Data audits](research/audits/README.md)
- [API diagnostics](research/api_diagnostics/README.md)

## 7. Local setup

The project uses Python 3.11.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the ingestion and processing dependencies:

```powershell
python -m pip install -r requirements-pipeline.txt
```

Create a local `.env` file containing your API key:

```text
DATA_GOV_API_KEY=your_api_key_here
```

Do not upload this file to GitHub.

The pipeline dependency file covers ingestion and processing. It is not a complete environment specification for every notebook or a future application.

## 8. Current development priorities

The remaining work is to:

1. Extract the notebook's exact forecasting feature logic into reusable production Python modules.
2. Build the daily inference workflow using the saved LightGBM models.
3. Generate and validate current forecast outputs.
4. Build the user-facing historical explorer, forecasting interface, and price realisation calculator.
5. Configure reliable automated updates and deployment within a zero-cost budget.

Forecast availability must remain conditional on the reporting quality and eligibility of each market series.

---

MandiMitra is being developed as a practical agricultural market intelligence project, with an emphasis on traceable data processing, honest model evaluation, and useful forecasts rather than inflated performance claims.


## Existing Application

The MandiMitra Streamlit application is preserved in
[app/](app/), with its interface screenshots in
[screenshots/](screenshots/).

Its original architecture, features, and model evaluation
findings are documented in
[Original Application Documentation](docs/ORIGINAL_APPLICATION_README.md).