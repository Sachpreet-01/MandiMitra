# MandiMitra: Project Evolution

This document records how MandiMitra grew from an initial working market-intelligence application into a broader agricultural data and forecasting system. The public project is presented under one name: **MandiMitra**.

The development story has two major stages. The first established a useful market-exploration product. The second strengthened the data foundation, expanded the analytical scope, and redesigned the forecasting problem. The intended outcome is one integrated application that brings the strongest parts of both stages together.

## 1. The first working application: market intelligence

The project began with a practical question: can historical mandi data help users understand how agricultural prices differ across markets and where a commodity may be performing relatively better?

The first application introduced three user-facing capabilities:

- **Historical Market Explorer:** browse historical prices by commodity, market, variety, grade, and date.
- **Market Performance Outlook:** compare a market's expected performance with its peer markets.
- **Net Realisation Calculator:** estimate the amount a farmer may retain after accounting for relevant costs.

The application used a historical AGMARKNET-derived dataset covering 45 vegetables, more than 11 million observations, and data through 31 October 2025. It was built with Streamlit and deployed as a working application:

[Open the earlier MandiMitra application](https://mandimitra-p9yunvabtc39o6vutveoer.streamlit.app/)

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

The stages are not two unrelated projects, and they should not be presented as two competing products. They contribute different parts of one product direction:

| Capability | Contribution from the earlier application | Contribution from the expanded data and modelling work | Intended unified experience |
|---|---|---|---|
| Historical price exploration | Established the user-facing explorer and market filters | Provides broader coverage and a conflict-aware active data layer | Explore historical prices using the improved data foundation |
| Market comparison | Established peer-relative market analysis | Provides a more systematic source and quality layer; peer calculations still require integration and validation | Compare markets using clearly defined comparable observations |
| Short-term forecasting | Established the idea of actionable market outlooks through peer-relative forecasts | Adds a separately evaluated 1-, 3-, and 7-day same-market price forecasting system | Present same-market price forecasts as a distinct feature, with eligibility and uncertainty/limitations explained |
| Net realisation | Established the farmer-oriented calculator experience | Enables future connection to the newer price data, subject to integration and staleness checks | Estimate net realisation using clearly labelled market-price inputs and cost assumptions |
| Data updates | Relied primarily on a prepared historical dataset | Adds API ingestion, validation, reconciliation, and incremental processing | Keep the unified application supplied by a reproducible and maintainable data pipeline |

### Keep the forecasting objectives separate

The peer-relative model and the same-market price model answer different questions:

- **Peer-relative outlook:** how might one market's price compare with comparable markets?
- **Same-market forecast:** what price might this exact market series report on a future calendar date?

Their targets, baselines, evaluation metrics, and interpretations differ. Their scores must not be combined into one leaderboard or presented as though one model replaced the other on an identical task. The unified application may retain both insights, but each must be labelled and evaluated separately. Any peer-relative feature brought into the integrated application must first be rebuilt or verified against the active data layer.

## 4. Current implementation status

### Established work

- A working historical market-intelligence application was built and deployed.
- The historical explorer, peer-relative outlook, and net-realisation calculator were implemented in the earlier application.
- The broader historical data foundation, commodity mapping, audits, and reconciliation work were developed.
- The conflict-aware daily dataset and incremental ingestion/processing workflow were implemented.
- Seven notebooks document time-series analysis, dataset construction, forecasting design, baseline evaluation, model training, and final test evaluation.
- The same-market forecasting models were trained and evaluated on a held-out chronological test period.

### Integration still required

The current repository is not yet the finished unified application. The remaining work includes:

1. Extract the exact notebook feature-generation and series-eligibility logic into reusable production modules.
2. Build and validate production inference using the saved forecasting models.
3. Connect the historical explorer and calculator to the newer active data layer.
4. Decide whether and how to reintroduce the peer-relative outlook after validating its inputs and calculations against the newer data.
5. Bring the capabilities into one application with consistent navigation, explanations, freshness indicators, and limitations.
6. Configure reliable automated data updates and deploy the integrated application within the project's zero-cost constraint.

Until those steps are complete, the earlier deployed application and the newer data/forecasting pipeline should be described as completed stages of MandiMitra's development, not as a single fully integrated live service.

## 5. Portfolio summary

**MandiMitra is an agricultural market-intelligence and price-forecasting project built around India's mandi data. It began as a deployed application for historical price exploration, peer-market comparison, and net-realisation analysis. It then expanded into a national data-engineering pipeline with source reconciliation, conflict-aware daily prices, incremental API ingestion, and same-market short-term forecasting. The ongoing integration brings these capabilities toward one coherent platform, with separate and clearly evaluated approaches for peer-relative market insights and direct price forecasts.**
