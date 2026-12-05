# MandiMitra Research Notebooks

These seven notebooks document the research and modelling workflow
behind MandiMitra.

They are retained as the project's reproducible research record.
They are not executed as part of the daily production pipeline.

## Notebook sequence

### 01 - Time Series Analysis
`01_time_series_analysis.ipynb`

Exploratory analysis of historical mandi price behaviour, reporting
patterns, temporal coverage and time-series characteristics.

### 02 - Modelling Dataset Construction
`02_modeling_dataset_construction.ipynb`

Construction and validation of the modelling dataset used for
forecasting research.

### 03 - Forecasting Problem Design
`03_forecasting_problem_design.ipynb`

Defines the forecasting problem:

- Forecast horizons: 1, 3 and 7 calendar days.
- Series identity: commodity, state, district, market, variety and grade.
- Exact target-date matching.
- Forecast eligibility tiers: Strong, Standard, Limited and
  Not Currently Eligible.
- Chronological train, validation and test splits.

The candidate population contains 11,449 selected series across
42 commodities. The broader profile contains 15,651 series.

### 04 - Forecasting Dataset Construction
`04_forecasting_dataset_construction.ipynb`

Builds leakage-safe forecasting examples and the 29 model predictors:

- Six categorical predictors.
- Twenty-three numeric predictors.
- Observation-based lags and rolling statistics.
- Calendar-based reporting-frequency features.
- Historical observations restricted to dates on or before
  the forecast origin.

Target prices are matched to the same series on the exact future
target date. Missing targets are not interpolated.

### 05 - Persistence Baseline Evaluation
`05_persistence_baseline_evaluation.ipynb`

Evaluates the persistence baseline, where the future price is
estimated as the origin price. Establishes the benchmark against
which more complex models are evaluated.

### 06 - Forecasting Model Training and Selection
`06_forecasting_model_training_and_selection.ipynb`

Documents model experiments, LightGBM training, validation-based
model selection and export of the three relative-movement models.

Selected formulation:

log(Target_Price / Origin_Price)

Predicted prices are reconstructed using:

Origin_Price * exp(Predicted_Relative_Movement)

### 07 - Final Test Evaluation
`07_final_test_evaluation.ipynb`

Documents the frozen models' final chronological test evaluation,
including:

- Persistence comparisons.
- Commodity and forecasting-tier diagnostics.
- Familiar versus unseen market-series analysis.
- Cluster bootstrap analysis.
- Final model and evaluation artifact exports.

The final test contains 1,303,157 examples.

## Important modelling findings

| Horizon | Persistence WAPE | LightGBM WAPE | WAPE improvement |
|---|---:|---:|---:|
| 1 day | 5.0866% | 5.0579% | +0.565% |
| 3 days | 7.4264% | 7.3795% | +0.631% |
| 7 days | 9.7987% | 9.8246% | -0.264% |

### Production profile updates

The candidate population figures reported in Notebook 03 represent the original research snapshot.
Production candidate populations are recalculated as new market
observations become available and may differ over time.

For the production snapshot dated 4 December 2026:

- Broad candidate profile: 15,077 market series across 43 commodities.
- Selected for forecasting: 11,457 market series.
- Forecasting tiers: 4,958 Strong, 3,509 Standard and 2,990 Limited.

These counts are dynamic and should not be interpreted as model-confidence
scores. Forecasting tiers describe historical reporting coverage.

The seven-day model improves RMSE but does not improve WAPE.
This limitation must be reflected honestly in the application.

## Research versus production

The notebooks establish the research decisions and model methodology.

Production code must reproduce the selected feature definitions,
eligibility rules and model inference behaviour. It must not depend
on executing the entire notebook sequence every day.

The trained model artifacts are stored separately from these notebooks.
