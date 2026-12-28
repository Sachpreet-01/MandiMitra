# MandiMitra: Project Evolution

This document records how MandiMitra grew from an initial working market-intelligence application into a broader agricultural data and forecasting system. The public project is presented under one name: **MandiMitra**.

The development story has two major stages. The first established a useful market-exploration product. The second strengthened the data foundation, expanded the analytical scope, and redesigned the forecasting problem. These stages now form the current MandiMitra V2 application: the earlier product experience is supported by a broader data foundation, production processing and same-market forecasting. This document distinguishes the original research and application from the capabilities implemented in V2.

## 1. The first working application: market intelligence

The project began with a practical question: can historical mandi data help users understand how agricultural prices differ across markets and where a commodity may be performing relatively better?

The first application introduced three user-facing capabilities:

- **Historical Market Explorer:** browse historical prices by commodity, market, variety, grade, and date.
- **Market Performance Outlook:** compare a market's expected performance with its peer markets.
- **Net Realisation Calculator:** estimate the amount a farmer may retain after accounting for relevant costs.

The application used a historical AGMARKNET-derived dataset covering 45 vegetables, more than 11 million observations, and data through 31 October 2025. It was built with Streamlit and deployed as a working application. That deployment was later updated to serve MandiMitra V2. The current live application is linked in the root README. The original V1 source and documentation are retained in this repository for historical reference.

### An important modelling lesson

The initial attempt to predict raw market prices did not outperform a simple persistence baseline on the evaluated series. That result led to a more useful and better-defined question: instead of predicting an absolute price, estimate a market's expected price premium or discount relative to comparable markets.

The first raw-price experiment did not beat persistence: the persistence baseline achieved 7.83% sMAPE, compared with 8.18% for XGBoost. The project then reframed the task around relative market performance. In the evaluated peer-relative formulation, the current-ratio baseline had an MAE of 0.103698, while the LightGBM quantile median model achieved 0.090914, a 12.33% reduction (paired moving-block bootstrap interval: 11.90% to 12.73%). Its nominal 80% prediction intervals achieved 82.56% empirical coverage. These are results for the earlier peer-relative task only. This was a different forecasting objective from direct same-market price prediction. Its purpose was to estimate relative market performance, not to tell a user the exact future price at one market.

The first application therefore established the product experience and demonstrated that the market-comparison problem could be modelled meaningfully. It also exposed the need for a stronger, more traceable data foundation and clearer separation between different forecasting questions.

## 2. The data and forecasting rebuild

The next stage expanded the work from an application built around a prepared historical dataset into a more systematic data-engineering and machine-learning workflow.

### Broader data coverage and quality controls

The newer data foundation brought together historical market observations from the AGMARKNET and Open Government Data ecosystem. It introduced:

- National, multi-commodity coverage and canonical commodity mapping.
- Source-level audits, overlap checks, and reconciliation investigations.
- A conflict-aware daily market-price dataset rather than silently treating disagreeing observations as identical.
- Separate storage for historical data and incremental updates.
- A DuckDB-backed active dataset view for analytical and modelling workflows.
- An API ingestion and processing pipeline that can retrieve, validate, and incorporate recent finalized observations.

The local processed snapshot used during this stage contained 32.76 million daily market-series records across 45 canonical commodities, 34 states, and 6,152 physical market combinations, with observations from 10 January 2001 through 25 November 2026. These are snapshot-specific figures, not a promise that every commodity or market is eligible for forecasting.

### A second, distinct forecasting problem

The forecasting work was redesigned around a different user question:

**What price might this same commodity-market-variety-grade series report after 1, 3, or 7 calendar days?**

A series is identified by six fields: canonical commodity, state, district, market, variety, and grade. Training targets use exact calendar-date matching. A later report is not substituted when the requested target date is missing.

The selected LightGBM models predict relative movement from the origin price, which is then converted back into a price forecast. They are evaluated against a persistence baseline, which assumes the price remains unchanged.

The final chronological test produced the following results:

| Forecast horizon | Persistence WAPE | LightGBM WAPE | Relative WAPE improvement |
|---|---:|---:|---:|
| 1 calendar day | 5.0866% | 5.0579% | +0.565% |
| 3 calendar days | 7.4264% | 7.3795% | +0.631% |
| 7 calendar days | 9.7987% | 9.8246% | -0.264% |

The 1-day and 3-day models modestly improved WAPE over persistence. The 7-day model did not. This result is important: the project reports where the model helps and where it does not, rather than describing every forecast horizon as an improvement.

The evaluated forecasting population currently covers 42 commodities. The presence of a commodity in the 45-commodity canonical data map does not automatically make its individual market series eligible for a forecast. Eligibility depends on recent reporting history and data quality.

## 3. How the two stages fit into one MandiMitra

The two stages contribute different parts of the current MandiMitra application. The earlier application established the user-facing market-exploration and calculator experience. The V2 work strengthened the data foundation, introduced a maintained ingestion and processing pipeline, and developed a separately evaluated same-market forecasting system.

The current Streamlit application brings the active capabilities together.

| Capability | Earlier work | Current V2 implementation |
|---|---|---|
| Historical price exploration | Established the historical market explorer and filters | Uses the expanded conflict-aware daily market-price data layer |
| Market comparison | Developed peer-relative market analysis | Compares like-for-like observations using commodity, variety, grade and arrival date |
| Short-term forecasting | Experimented with peer-relative quantile forecasting | Provides saved 1-, 3- and 7-day same-market price estimates |
| Net realisation | Established the calculator experience | Provides the calculator with selectable market references and user-controlled price and cost assumptions |
| Data updates | Relied primarily on prepared historical data | Uses official-source ingestion, validation, reconciliation and incremental processing |
| Application publication | Used prepared application datasets | Uses a validated, versioned data bundle for the hosted application |

### Keep the forecasting objectives separate

The earlier peer-relative forecasting experiment and the current same-market forecasting system answer different questions:

- **Peer-relative outlook:** how might one market's price compare with comparable markets?
- **Same-market forecast:** what price might this exact market series report on a future calendar date?

Their targets, baselines, evaluation metrics and interpretations differ. The earlier peer-relative quantile model is part of the project's research history; it should not be combined with the V2 same-market model results.

The current Historical Market Explorer retains historical peer-market comparison as an analytical feature. That comparison is distinct from predicting future relative market performance.

## 4. Current implementation status

### Established work

- The active V2 Streamlit application integrates the Historical Market Explorer, Forecast Explorer, Net Realisation Calculator, and Methodology and Limitations pages.
- The data foundation includes national commodity mapping, source audits, reconciliation and conflict-aware daily market-price records.
- An official-source ingestion and incremental processing workflow is implemented.
- The active market-price view is provided through DuckDB and backed by Parquet data.
- Forecast candidate profiles and leakage-safe feature-generation workflows are available as separate production scripts.
- The selected same-market LightGBM models support 1-, 3- and 7-calendar-day inference.
- Forecast generation uses saved model artifacts and produces dated forecast outputs.
- Forecast outcome monitoring matches saved forecasts to eligible actual prices using exact target-date matching.
- The application has a cloud data-bootstrap process that validates and activates versioned data bundles.
- Seven research notebooks document the development, dataset construction, baseline evaluation, model selection and final test evaluation.
- The final chronological test evaluation covers 1,303,157 examples and reports both improvements and limitations relative to persistence.

### Operational considerations and remaining improvements

The application and production data workflows are integrated, but routine updates are operator-run.

A normal publication cycle requires the operator to:

1. Run the daily ingestion and incremental processing workflow.
2. Rebuild the forecasting candidate profile for the latest successfully processed snapshot.
3. Build the latest forecasting features.
4. Generate saved forecasts using the selected models.
5. Publish a validated application data bundle.
6. Update the hosted application's bundle reference when a new release is ready.

Forecast outcome monitoring is run when the required actual target-date observations become available.

A fully unattended scheduler or hosted orchestration service has not been established as part of the current workflow. Automating the operator-run publication cycle is a possible future improvement; it should not be confused with the functioning application and data pipeline that already exist.

Future work can also examine broader forecast coverage, additional evaluation periods and model improvements. Any changes to model selection must continue to use training and validation data rather than tuning against the held-out test results.

## 5. Portfolio summary

**MandiMitra is an India-wide agricultural market-intelligence and decision-support project. It combines historical mandi price exploration, like-for-like market comparison, a net realisation calculator and saved same-market price forecasts. Its data foundation includes official-source ingestion, reconciliation, conflict-aware daily prices and incremental processing. The integrated Streamlit application is supplied through validated data bundles. The project also documents the limits of its forecasting results, including the fact that the 7-day model did not improve WAPE over persistence in the final test evaluation.**
