<div align="center">

# 🌦️ AgentWeather — Karachi

**A serverless weather and air-quality forecasting system with an agentic layer, built for the 10Pearls Shine programme.**

![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![Hopsworks](https://img.shields.io/badge/feature%20store-Hopsworks%205.2-1EB182)
![LangGraph](https://img.shields.io/badge/agents-LangGraph-1C3C3C)
![Groq](https://img.shields.io/badge/LLM-Groq%20via%20LangChain-F55036)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![CI](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)

[Quick start](#-quick-start) ·
[Data sources](#-1-data-sources) ·
[Imputation](#-2-cleaning-and-imputation) ·
[Models](#-4-model-choices-and-results) ·
[Agents](#-5-the-agent-layer) ·
[Agent performance](#-6-agent-performance) ·
[Issues and fixes](#-7-issues-and-how-we-fixed-them) ·
[Limitations](#-9-honest-limitations)

</div>

> **Dashboard:** deployed on Streamlit Community Cloud (see the repository "About" link for the live URL).
> **Evidence date:** every measured number in this report comes from real runs on **27 December 2026** (GitHub Actions logs, Hopsworks tables, `data/eda/reports`). Where something has not been measured yet, the report says so instead of guessing.

---

## 📌 At a glance

| | |
|---|---|
| **City** | Karachi, Pakistan (timezone `Asia/Karachi`, UTC+5) |
| **Forecast horizon** | 24 hours ahead, hourly resolution |
| **Metrics forecast** | AQI · temperature · precipitation (mm) and rain probability (%) · humidity · UV index · wind speed and direction |
| **History** | about 35,500 hourly rows, 23 Nov 2022 → Dec 2026 (4+ years) |
| **Model families** | Ridge, Random Forest (classical ML) · SARIMAX (statistical) · LSTM (deep learning), all compared with a 24 h persistence baseline |
| **Agents** | Forecast · Alert · Weather Report · Drift, orchestrated by LangGraph with shared state in a Forecast Ledger |
| **Automation** | hourly ingestion + agents, daily training at 02:20 Karachi time, drift-triggered retraining |
| **Storage** | Hopsworks Feature Store (Delta Feature Groups) and Model Registry |

### Headline results (validation split, RMSE, lower is better)

| Target | Champion | Persistence baseline | Improvement |
|---|---|---:|---:|
| Temperature (°C) | Ridge | 1.445 | **5.5 %** |
| Precipitation (mm) | SARIMAX | 0.285 | **29.1 %** |
| Rain probability (%) | LSTM | 12.457 | **23.9 %** |
| Humidity (%) | LSTM | 14.245 | **7.9 %** |
| UV index | LSTM | 0.301 | **8.2 %** |
| Wind speed (km/h) | Ridge | 3.842 | **12.1 %** |
| Wind direction (° circular) | Ridge | 50.99 | **4.4 %** |
| AQI | *persistence fallback* | n/a | not trained yet, see [why](#aqi-is-the-one-target-without-a-trained-model) |

> 💡 The gains on a 24 h horizon are modest by design: yesterday's weather at the same hour is a strong baseline for a city with such a regular daily cycle. [Section 4.5](#45-reading-the-results-honestly) explains where the models do and do not beat it on the held-out test split.

---

## 🗺️ Table of contents

- [Quick start](#-quick-start)
- [Architecture](#-architecture)
- [1. Data sources](#-1-data-sources)
- [2. Cleaning and imputation](#-2-cleaning-and-imputation)
- [3. Features, targets and EDA](#-3-features-targets-and-eda)
- [4. Model choices and results](#-4-model-choices-and-results)
- [5. The agent layer](#-5-the-agent-layer)
- [6. Agent performance](#-6-agent-performance) (alert quality · drift detection · LLM call failures)
- [7. Issues and how we fixed them](#-7-issues-and-how-we-fixed-them)
- [8. CI/CD, Docker and the dashboard](#-8-cicd-docker-and-the-dashboard)
- [9. Honest limitations](#-9-honest-limitations)
- [Project structure](#-project-structure)
- [Known infrastructure issue: HopsFS](#-known-infrastructure-issue-hopsfs--datanode-connectivity)
- [Evidence and reproducibility](#-evidence-and-reproducibility)

---

## 🚀 Quick start

<details open>
<summary><b>Run the dashboard locally</b></summary>

```bash
git clone https://github.com/CodeByZaigham/AgentWeather-10pshine.git
cd AgentWeather-10pshine
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r dashboard/requirements.txt
# create a .env file with the variables from the table below
streamlit run dashboard/app.py
```

The dashboard reads the same Hopsworks tables the agents write. If `HOPSWORKS_API_KEY` is missing it silently falls back to the local store and shows nothing, so check your `.env` first.

</details>

<details>
<summary><b>Environment variables</b></summary>

| Variable | Needed by | Purpose |
|---|---|---|
| `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT` | everything | Feature Store and Model Registry |
| `AQICN_API_TOKEN` | ingestion | live AQI from AQICN |
| `GROQ_API_KEY` | agents | wording of alerts and reports (optional: templates are used without it) |
| `GROQ_MODELS` | agents | comma-separated model order, overrides the default chain |
| `TEAM_WEBHOOK_URL` | drift agent | Slack/Teams-style webhook for drift alerts (optional, a GitHub issue is opened otherwise) |
| `GITHUB_TOKEN`, `GITHUB_REPOSITORY` | drift agent | dispatch the retraining workflow (provided automatically in Actions) |

`.env` is git-ignored and docker-ignored; secrets are never baked into an image.

</details>

<details>
<summary><b>Run the pipelines by hand</b></summary>

```bash
# hourly: fetch live weather + AQI, rebuild features
python -m src.ingestion.ingestion
python -m src.preprocessing.dataset_builder

# training: prepare targets -> baseline -> 4 model families -> registry
python -m src.training.prepare_training_data
python -m src.training.baseline
python -m src.training.evaluate_models

# explainability (SHAP + LIME) for the dashboard
python -m src.explainability.explain_models

# agents (one pass of the LangGraph graph)
python -m src.agents.run_agents                       # real Hopsworks store
python -m src.agents.run_agents --store local --no-llm --no-models   # offline smoke test

# tests
pytest -q
```

Useful flags for `run_agents`: `--force-report`, `--force-drift`, `--no-llm`, `--no-models`.

</details>

<details>
<summary><b>Run with Docker</b></summary>

```bash
docker compose up                      # dashboard on http://localhost:8501
docker compose --profile agents up     # + agents looped every AGENT_INTERVAL_SECONDS (default 3600)
docker compose --profile training up   # one training pass, then stops
```

The `Dockerfile` is multi-stage with two targets: `dashboard` (light: Streamlit, pandas, Plotly) and `pipeline` (agents, training, SHAP/LIME, CPU-only PyTorch). Both run as a non-root user and the dashboard has a health check. A named volume keeps log rows that could not be written to Hopsworks.

</details>

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph SRC["Data sources"]
        OM["Open-Meteo<br/>live + 4-year archive"]
        AQ["AQICN<br/>Karachi stations"]
    end

    ING["Ingestion + backfill<br/>hourly GitHub Action"]
    CLN["Cleaning · AQI city aggregation<br/>feature engineering (58 columns)"]

    subgraph HW["Hopsworks"]
        RAW[("Raw feature groups")]
        FEAT[("karachi_weather_observations<br/>karachi_city_features")]
        TGT[("targets · training runs<br/>baseline metrics")]
        REG[("Model Registry<br/>champions + evaluations")]
        LEDGER[("Forecast Ledger · calls · failures<br/>alerts · reports · drift log")]
    end

    TRAIN["Daily training (02:20 PKT)<br/>Ridge · RF · SARIMAX · LSTM<br/>vs persistence baseline"]

    subgraph LG["LangGraph agents (hourly)"]
        direction LR
        F["Forecast"] --> A["Alert"] --> R["Weather Report"] --> D["Drift"]
    end

    GROQ["Groq LLMs via LangChain<br/>3-model fallback chain"]
    DASH["Streamlit dashboard"]

    OM --> ING
    AQ --> ING
    ING --> RAW --> CLN --> FEAT --> TGT --> TRAIN --> REG
    REG --> F
    FEAT --> F
    F --> LEDGER
    A --> LEDGER
    R --> LEDGER
    D --> LEDGER
    GROQ -.wording only.-> A
    GROQ -.wording only.-> R
    D -- "drift: workflow_dispatch" --> TRAIN
    LEDGER --> DASH
    REG --> DASH
    FEAT --> DASH
```

**Design principles that shaped every decision**

1. **No fabricated data.** Missing values stay missing until a model-specific imputer fits on the *training split only*.
2. **Rules decide, the LLM words.** Whether a hazard exists is decided by fixed, testable thresholds. The LLM only phrases messages, and every LLM call has a deterministic template fallback.
3. **Everything is logged.** Each forecast, LLM attempt, failure, alert, report and drift check is a row in a Feature Group, which is what the dashboard shows.
4. **Never crash the pipeline for a log.** If Hopsworks writes fail, rows spill to `data/logs_fallback/` and replay on the next run.

---

## 📡 1. Data sources

| Source | What we take | How | Used for |
|---|---|---|---|
| **Open-Meteo forecast API** | temperature, humidity, precipitation, precipitation probability, UV index, wind speed, wind direction (hourly) | `src/ingestion/openmeteo_client.py`, every hour | live weather features |
| **Open-Meteo historical archive** | same 7 variables, Nov 2022 → present | `src/ingestion/historical_weather_backfill.py`, requested with `timezone=Asia/Karachi` then converted to UTC | 4+ years of training history |
| **AQICN (World Air Quality Index)** | per-station AQI, PM2.5, PM10 | `src/ingestion/aqicn_client.py`, every hour | the only AQI source |

<details>
<summary><b>Why these sources (and what we rejected)</b></summary>

- **OpenWeather One Call 4.0 was the first choice and was dropped.** The first client was written for it, then replaced by Open-Meteo because One Call 4.0 is a paid product. Open-Meteo is free, needs no key and also offers a historical endpoint, so live and backfill data share one schema.
- **Open-Meteo history is not station ground truth.** It is archived model forecasts for Karachi's coordinates (Open-Meteo's historical-forecast data). That is good enough for a learning task and gives complete hourly coverage, but it means the weather targets are "what the model archive says", not a physical weather-station record.
- **Precipitation probability is a forecast product**, so it is only available for part of the history (about 64 % of hours, see [EDA](#3-features-targets-and-eda)).
- **AQICN has no historical endpoint.** That single fact shapes the whole AQI story, see [below](#aqi-is-the-one-target-without-a-trained-model).

</details>

<details>
<summary><b>How AQI stations are found (three iterations)</b></summary>

1. **Map-bounds query** around Karachi with a 6-hour freshness filter. It returned only one station.
2. **Hybrid approach** (4 Dec): a hard-coded list of Karachi station IDs collected from the AQICN website, unioned with whatever the bounds query discovers.
3. **Negative IDs.** The website URL drops the minus sign, but the API needs it for most Karachi citizen-network sensors. All IDs were converted to negative, which is why the one working station (`-401143`) had been negative all along.

The list now holds 15 unique stations. Stale readings (older than the freshness window) are discarded, and a station that did not report in an hour does not contribute a value to that hour.

</details>

---

## 🧹 2. Cleaning and imputation

The principle, written in the first cleaning commit: **preserve missingness, do not invent data**. Imputation happens in two clearly separated places.

```mermaid
flowchart LR
    A["Raw rows"] --> B["UTC + floor to hour<br/>drop duplicates"]
    B --> C["Reindex to a complete<br/>hourly timeline"]
    C --> D["Interpolate only gaps ≤ 2 h<br/>(continuous variables, inside the series)"]
    D --> E["AQI: aggregate stations<br/>into one city value per hour"]
    E --> F["Feature Store<br/>(missing values preserved)"]
    F --> G["Model-specific imputer<br/>fitted on TRAIN split only"]
```

### 2.1 Pipeline-level handling (`src/preprocessing/data_cleaning.py`)

| Step | Rule | Why |
|---|---|---|
| Timestamps | normalised to UTC, floored to the hour | live and backfill sources use different clocks (Open-Meteo returns Karachi time) |
| Duplicates | one row per `(city, hour)`; the latest wins | repeated ingestion runs overlap |
| Types | non-numeric strings become `NaN` | AQICN returns `'-'` where Hopsworks expects an integer, which broke an upload |
| Timeline | reindexed to a complete hourly range | target creation assumes *one row = one hour* |
| **Short gaps** | **linear time interpolation, at most 2 hours, interior gaps only** for temperature, humidity, UV, wind speed, wind sin/cos | tiny gaps are physically smooth; long gaps are left alone |
| Wind direction | interpolated as sin/cos, clipped to [-1, 1] and re-normalised to unit length | interpolating raw degrees across 359°→1° would invent a south-pointing wind |
| **Precipitation, rain probability** | **never interpolated** | rain is intermittent; interpolation would create drizzle that never happened |
| **Outliers** | **kept** | AQI of 280 or a 41.6 °C day are real events, exactly what alerts must catch |
| AQI | not interpolated; stations aggregated per UTC hour (mean, median, max, min, std, count, PM2.5/PM10) | a station that stayed silent contributes nothing instead of a made-up number |

### 2.2 Model-level imputation (fitted on the training split only)

| Model | Imputer | Extra |
|---|---|---|
| Ridge | `SimpleImputer(median, add_indicator=True)` + `StandardScaler` | missing-value indicator columns tell the model *which* values were imputed |
| Random Forest | `SimpleImputer(median, add_indicator=True)` | same |
| LSTM | `SimpleImputer(median)` + scaler on the 24-hour windows | features that are entirely missing in training are dropped |
| SARIMAX | none; works on the target series itself | needs ≥ 100 finite training observations, checks convergence |

Because the imputer is fitted on training rows only, no validation or test statistic leaks into the inputs.

### 2.3 How much is actually missing

From `data/eda/reports/dataset_overview.csv`:

| Column group | Missing | Comment |
|---|---:|---|
| temperature, humidity, UV, wind | 0.48 % (170 h) | short archive gaps that survived the 2 h rule |
| precipitation | 0.59 % | never interpolated |
| precipitation probability | **35.83 %** | not provided for part of the archive |
| AQI columns | **99.8 %** | live-only, no backfill |

---

## 🔬 3. Features, targets and EDA

<details open>
<summary><b>Feature engineering (<code>feature_engineering.py</code>)</b></summary>

About 58 engineered columns (30 kept as the final feature set):

- **9 calendar features** from **Karachi local time**, not UTC. UTC+5 shifts the hour of day, weekend flags and month boundaries, so this was fixed on 12 Dec and the EDA re-run.
- **1-hour differences** and **3 / 6 / 24-hour rolling means** for each continuous metric, with the current hour included.
- **Cyclical encodings** (`hour_sin/cos`, `month_sin/cos`, `wind_sine/cosine`).
- AQI bookkeeping: `aqi_available`, `station_count`.

</details>

<details open>
<summary><b>Targets (<code>target_engineering.py</code>)</b></summary>

Every model is a **direct 24 h-ahead model**: the features at hour *t* predict the value at *t + 24*, a fixed 24-row shift on a complete hourly timeline. The newest 24 rows have no label yet, and they are exactly the rows the Forecast Agent predicts from, which yields a full hourly forecast for tomorrow.

**Wind direction is circular.** 359° and 1° are 2° apart, not 358°. It is modelled as two targets (`sin`, `cos`), converted back with `atan2`, and scored with **circular** MAE/RMSE in degrees.

| Target | Labelled rows (training run of 27 Dec) | Eligible |
|---|---:|:--:|
| temperature, humidity, UV, wind speed, wind direction | 35,577 | ✅ |
| precipitation | 35,403 | ✅ |
| rain probability | 22,913 | ✅ |
| **AQI** | **207** | ❌ |

</details>

<details>
<summary><b>Splits without leakage</b></summary>

- Chronological **70 / 15 / 15** split.
- A **24-hour embargo** between splits. A sample at *t* uses a label at *t + 24*, so rows just before a boundary would otherwise have labels inside the next split.
- Imputers and scalers fit on train only.
- Promotion uses the **validation** split only; the test split is reported but never influences a decision.
- Every training run stores a SHA-256 fingerprint of features and labels in `karachi_training_runs`, because `FeatureGroup.read(wallclock_time=...)` is not supported by the deployed Hopsworks environment.

| Target | Train | Validation | Test |
|---|---:|---:|---:|
| temperature / humidity / UV / wind | 24,903 | 5,313 | 5,313 |
| precipitation | 24,782 | 5,286 | 5,287 |
| rain probability | 16,039 | 3,413 | 3,413 |
| AQI | 144 | 27 | 16 |

</details>

### EDA highlights

35 plots and 4 CSV reports live in [`data/eda`](data/eda) and are shown in the dashboard's EDA tab. Key descriptive statistics (35,340 hourly observations):

| Metric | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| Temperature (°C) | 26.5 | 4.8 | 8.9 | 27.4 | **41.6** |
| Humidity (%) | 65.8 | 21.2 | 5 | 70 | 100 |
| Wind speed (km/h) | 13.9 | 6.8 | 0 | 12.8 | 46.6 |
| Wind direction (°) | 216.9 | 92.5 | 0 | 248 | 359 |
| UV index | 1.71 | 2.37 | 0 | 0.05 | 7.85 |
| Precipitation (mm/h) | 0.024 | 0.295 | 0 | 0 | 16.5 |
| Rain probability (%) | 3.5 | 13.2 | 0 | 0 | 100 |

What the EDA told us:

- **Rain is rare and zero-inflated.** The 75th percentile of precipitation is exactly 0 and the mean probability is 3.5 %, so squared-error metrics are dominated by a handful of events. Precipitation R² against persistence is negative, which is a property of the target, not of a model bug.
- **Temperature, humidity and UV have a strong daily cycle.** That is why persistence is hard to beat for them.
- **Winds are mostly westerly/south-westerly** (median 248°), a sea-breeze signature, and speed is 0–47 km/h.
- **Peak temperature in four years is 41.6 °C**, so the *Warning* heat level (42 °C) has never been reached in the historical data. Only the *Advisory* level (38 °C) can fire from past-like weather.
- **AQI is high when measured.** 61 hourly city values had a mean of 168.7 (range 76.5–280), which sits in the US "Unhealthy" band (151–200).

---

## 🤖 4. Model choices and results

### 4.1 Why these four families

| Family | Model | Why it is here | Configuration |
|---|---|---|---|
| Baseline | **24 h persistence** | the project's required naive benchmark: "same hour yesterday" | none |
| Classical ML | **Ridge** | fast, strong when targets are near-linear in lag/rolling features | α = 10, median impute + indicators, standardised |
| Classical ML | **Random Forest** | non-linear, handles interactions and missing indicators | 250 trees, max depth 18, min leaf 2 |
| Statistical | **SARIMAX** | a proper time-series model with explicit daily seasonality | order (1,0,1), seasonal (1,0,0,24), maxiter 100, rolling 24 h-ahead origins |
| Deep learning | **LSTM (PyTorch, CPU)** | learns from the last 24 hours as a sequence | 24 h look-back, hidden size 64, dropout 0.15, Adam 1e-3, batch 128, up to 40 epochs, early stopping patience 7 |

### 4.2 Promotion rule

A candidate is registered in the Model Registry, and promoted to **champion** only if on the **validation** split it:

1. beats the 24 h persistence baseline, **and**
2. beats the current champion's validation score (re-evaluated in the same run).

This is why some targets keep an old champion even when a new candidate is a hair better (see temperature below). The champion pointer lives in `karachi_model_champions`; every candidate's metrics are kept in `karachi_model_evaluations`.

### 4.3 Validation comparison (RMSE; wind direction is circular RMSE in degrees)

| Target | Persistence | Ridge | Random Forest | SARIMAX | LSTM | **Winner** |
|---|---:|---:|---:|---:|---:|---|
| Temperature | 1.445 | **1.366** | 1.390 | 1.570 | 1.385 | Ridge |
| Precipitation | 0.285 | 0.213 | 0.285 | **0.202** | 0.202 | SARIMAX / LSTM (tie) |
| Rain probability | 12.457 | 10.428 | 9.783 | 10.349 | **9.476** | LSTM |
| Humidity | 14.245 | 13.296 | 13.674 | 14.529 | **13.116** | LSTM |
| UV index | 0.301 | 0.305 | 0.288 | 0.346 | **0.276** | LSTM |
| Wind speed | 3.842 | **3.378** | 3.442 | 5.319 | 3.485 | Ridge |
| Wind direction | 50.99 | **48.77** | 50.39 | 68.92 | 49.42 | Ridge |

*Source: training run `20261227T113701232206Z`, GitHub Actions run 52102348901 (26 min 20 s).*

### 4.4 Which champions are live

| Target | Champion in production | Version | Note |
|---|---|---:|---|
| Temperature | Ridge | v1 | a new Ridge scored 1.36577 against the champion's 1.36573, so no promotion |
| Precipitation | LSTM | v4 | SARIMAX 0.20206 vs 0.20203, no promotion |
| Rain probability | LSTM | v8 | promoted in this run (9.476 vs 9.490) |
| Humidity | LSTM | v8 | promoted (13.116 vs 13.296) |
| UV index | LSTM | v8 | promoted (0.276 vs 0.283) |
| Wind speed | Ridge | v5 | promoted (3.378 vs 3.379) |
| Wind direction | Ridge | v1 | Ridge candidate 48.765 vs 48.763, no promotion |
| AQI | none | — | persistence fallback |

Four of the seven targets were re-promoted in a single run, and that run was the one the drift agent triggered (see [6.2](#62-drift-detection)).

### 4.5 Reading the results honestly

Held-out **test** RMSE of the active champion against persistence on the same split:

| Target | Champion | Persistence | Change |
|---|---:|---:|---:|
| Temperature | 0.8933 | 0.8934 | ≈ 0 % |
| Precipitation | 0.0610 | 0.0658 | −7.3 % |
| Rain probability | **10.392** | **7.106** | **+46 % worse** |
| Humidity | 9.077 | 9.926 | −8.5 % |
| UV index | 0.440 | 0.526 | −16.3 % |
| Wind speed | 2.932 | 2.985 | −1.8 % |
| Wind direction (°) | 28.69 | 31.03 | −7.6 % |

What this says:

- ✅ **Humidity, UV, wind direction and precipitation** beat persistence on both validation and test.
- 🟡 **Temperature and wind speed** are *at parity* with persistence on the test split. The models are not harmful, but the 24 h horizon leaves little room over "same hour yesterday".
- 🔴 **Rain probability is worse than persistence on the test split** (MAE 4.14 vs 2.07). The target is zero-inflated, so a baseline that repeats a mostly-zero value is very hard to beat; the LSTM likely spreads probability mass over hours that stay dry (not diagnosed in detail). Validation showed a 24 % gain, test showed a loss: the target is simply too sparse for a reliable ranking. This is the clearest model-quality finding of the project.
- 📉 Test errors are generally *lower* than validation errors. The test window is calmer; that is a period effect, not a sign the model improved.
- R² is only informative for temperature, UV and humidity (persistence validation R² of 0.91, 0.98 and 0.59). For precipitation and rain probability it is negative for persistence itself.

### AQI is the one target without a trained model

AQICN offers no historical endpoint, so AQI exists only from the day hourly ingestion started. In the 27 Dec run only **207 labelled rows** existed (144 train, 27 validation, 16 test) against a gate of **500 / 100 / 100**. The decision recorded on 12 Dec stands: *"We won't pretend 47 samples are enough."* An optional importer for an external historical dataset exists (`historical_AQI_backfill.py`) but was left unused, because station-level data would have to be re-aggregated to city level and modelled data is not the same signal.

Until the gate opens, the Forecast Agent uses the persistence forecast and **labels it as such** in the ledger (`source = persistence_fallback`) and on the dashboard. The AQI persistence baseline itself scores RMSE 24.1 (validation, n = 7) and 34.1 (test, n = 10), on far too few points to mean anything.

---

## 🧠 5. The agent layer

```mermaid
flowchart LR
    S(["load_state"]) --> F["forecast"]
    F --> A["alert"]
    A -->|"report due?"| R["report"]
    A -->|"not due"| D["drift"]
    R --> D
    D --> Z(["finalize"])
```

Each node is wrapped in a guard (`_guard`): one agent failing is logged to the failure table, the other agents still run, and the workflow stays green. State persists between runs in `karachi_agent_state`.

| Agent | Responsibility | Where the decision comes from |
|---|---|---|
| **Forecast** | loads each champion once from the registry, predicts from the newest 24 feature rows, converts wind to degrees, clips to physical limits, fills AQI gaps (≤ 72 h) and writes 192 ledger rows per run (8 metrics × 24 h) | models; persistence when a champion is missing or errors |
| **Alert** | evaluates the 24 h forecast against fixed rules, writes messages for **public**, **sensitive groups**, **outdoor workers** | **rules**; LLM only for wording |
| **Weather Report** | daily news-style report after 06:00 Karachi time and again after a *new* alert (min. gap 3 h) | LLM with template fallback |
| **Drift** | data and model drift every 6 h, notifies the team and requests retraining | statistics (PSI, KS, RMSE ratio) |

<details>
<summary><b>Alert rules (all in <code>alert_rules.py</code>, tunable in one table)</b></summary>

| Rule | Metric | Level 1 Advisory | Level 2 Warning | Level 3 Danger |
|---|---|---:|---:|---:|
| `aqi_high` | AQI | 101 | 151 | 201 |
| `heat_high` | temperature °C | 38 | 42 | 45 |
| `heat_index_high` | NWS heat index °C | 38 | 41 | 54 |
| `cold_low` | temperature °C (low) | 8 | 4 | — |
| `rain_rate_high` | mm/h | 7.6 | 15 | 30 |
| `rain_total_24h` | mm per 24 h | 25 | 50 | 100 |
| `rain_likely` | probability % | 70 | — | — |
| `humidity_high` / `humidity_low` | % | 90 / 20 | — | — |
| `uv_high` | UV index | 6 | 8 | 11 |
| `wind_high` | km/h | 40 | 62 | 89 |
| `wind_shift` | ≥ 90° change while wind ≥ 30 km/h | ✔ | | |

The heat index matters: 35 °C at 80 % humidity is far more dangerous than the temperature suggests. Each rule reports the highest level reached in the 24 h forecast, with its peak and time window.

</details>

<details>
<summary><b>How the LLM layer is built (LangChain + Groq)</b></summary>

Per model, one chain: `budget guard | ChatPromptTemplate | ChatGroq | output parser | validator`, wrapped with `.with_retry(...)` and chained to the next model with `.with_fallbacks(...)`.

| Failure type | Behaviour |
|---|---|
| connection error, 5xx, invalid output | retry the same model once (2 attempts, exponential back-off 1 → 6 s with jitter) |
| 429 rate limit, 404 model unavailable | skip straight to the next model |
| 401 / 403 authentication | stop: another model cannot fix a wrong key |
| everything fails, or the 90 s budget is used | return `ok = False`; the agent uses its deterministic template |

Default order: `llama-3.3-70b-versatile` → `openai/gpt-oss-20b` → `llama-3.1-8b-instant` (override with `GROQ_MODELS`). `invoke()` never raises. A callback logs **one row per attempt** (prompt, response, latency, status, error) to `karachi_agent_calls`, and every non-success also goes to `karachi_agent_failures`.

Output validation: reports must start with `HEADLINE:` and have a 400–3000-character body; alert messages must be 10–700 characters, for every hazard and every audience. The prompts also tell the model *not* to quote exact numbers or clock times, which prevents stale wording (see [issues](#-7-issues-and-how-we-fixed-them)).

</details>

---

## 📊 6. Agent performance

> All figures are from hourly workflow runs on **27 Dec 2026** (the first day the `agents` job ran against the real store). A single day is a small sample, so the numbers below describe the pipeline's behaviour, not long-run statistics. A longer study needs the ledger to accumulate, and the dashboard's *Agent activity* and *Drift & models* tabs keep updating it.

### 6.1 Alert quality

**Design properties (by construction)**

| Property | How it is achieved |
|---|---|
| Deterministic | the same forecast always gives the same hazards; 28 unit tests cover the rules, signatures and fallbacks |
| No LLM can invent or hide a hazard | detection never touches the model; an LLM answer missing a hazard or audience is rejected and replaced by the template |
| No alert spam | an alert is *new* only when its `(rule, level)` pair was not active last run; unchanged hazards reuse stored wording, so a week-long heatwave costs one LLM call |
| Fresh content | wording is regenerated whenever the hazard signature changes; template text is rebuilt every run so it never quotes an outdated peak time |
| Three audiences | public, sensitive groups, outdoor workers, as the specification demands |

**Observed behaviour**

- The live forecast produced an active **`aqi_high` Level 2 (Warning)** alert in the 27 Dec runs, which is consistent with the historical mean AQI of 168.7.
- The alert table received **2 rows** in the first run and **1 row** in the latest, and the Alert Agent logged `1 active hazard(s), 1 new, 0 cleared`, so the de-duplication path works.
- Heat alerts above Advisory level have never been triggered by history (peak 41.6 °C), so Warning/Danger heat has not been exercised on live data.

**What has *not* been measured yet (no fabricated score)**

- **Precision / recall against what actually happened.** That needs the AQI model to leave persistence and several weeks of ledger rows to compare a forecast hazard with the observed one. Until then, alert quality means *correct rules + correct de-duplication*, not a hit rate.
- Because AQI currently comes from persistence, an AQI alert is "air quality was bad yesterday at this hour", which is a reasonable but not a predictive signal.

### 6.2 Drift detection

**Method**

| Check | Statistic | Threshold | Reference |
|---|---|---|---|
| Data drift | **PSI** (+ KS statistic logged) per metric over the last 7 days | PSI > 0.25 | history older than 30 days, **seasonally matched** (± 21 days of the same day of year) |
| Model drift | recent 7-day RMSE ÷ champion validation RMSE (circular for wind direction) | ratio > 1.5 | forecasts in the ledger matched with the actuals that followed |

The seasonal reference is deliberate: against a plain history, every December would look "drifted" and the system would retrain forever for no reason.

**Observed events (first day of operation)**

| Run | Checks | Drifted | Detail | Action |
|---|---:|---:|---|---|
| 52098595435 (11:34 UTC) | 7 | **3** | humidity PSI **0.83**, wind speed PSI **0.94**, wind direction PSI **1.98** (threshold 0.25) | team notified via **GitHub issue**; `daily-training.yml` dispatched with reason *"drift: humidity/data, wind_speed/data, wind_direction/data"* |
| 52151022215 (18:40 UTC) | 7 | **4** | temperature, humidity, wind speed, wind direction | `cooldown_active_no_new_retrain` |
| other hourly runs | 0 | n/a | `last check was less than 6h ago; skipping` | none |

**The loop closed end to end.** The drift run at 11:34 UTC started a Daily Training run (52102348901) within a second, which finished in 26 minutes and **promoted four champions** (rain probability, humidity, UV, wind speed). The cooldown (24 h) then correctly blocked the next trigger instead of launching a second retrain.

**Caveats we are not hiding**

- No *model* drift has fired yet: only data drift. Model drift needs a week of forecast-versus-actual pairs.
- PSI 1.98 on wind direction is very large. It may be a real wintertime regime change (Karachi's winter winds differ from the monsoon pattern that dominates the history), or an artefact of how raw degrees are binned (a circular variable on a linear PSI). We have not separated the two, and we did not verify whether the retrain improved live accuracy. This is the first thing to examine with more ledger data.
- The fact that **4 of 7 metrics drift at once in late December** also suggests the seasonal reference window (± 21 days across only four prior Decembers) is thin. Widening it or comparing against a per-month distribution is a candidate fix.

### 6.3 LLM call failures

The failure path was exercised for real on 27 Dec, and the logging is what made it visible.

| Run | Situation | Outcome |
|---|---|---|
| 52098595435 | `GROQ_API_KEY` secret was empty | alert and report logged `missing_api_key` (2 failure rows), **template text used, run green** |
| 52110569881 | key present; first model returned `404 Not Found` | fallback model answered `200 OK`; 1 failure row |
| 52151022215 | key present; 3 model chain | alert: `404` then `200` (success). Report: `404`, `200`, `200`, `404`, so after 4 attempts the report fell back to the **template** with status `model_unavailable` |

Counts for the busiest run (52151022215): **6 attempts logged, 5 failure rows**, and every user-facing artefact (alert wording, report) was still produced.

How to read that:

- **The fallbacks work.** No agent run crashed on an LLM failure and no alert or report was left empty.
- **A model-availability problem exists.** Judging by where the `404`s fall in the default order (the log does not print model names), the first and last models in the chain answer `404`, i.e. their ids are not available to this Groq account or have been retired, so the chain has effectively been running on the middle model. Check the exact ids in the `karachi_agent_failures` table. Run `GROQ_MODELS` with ids from the Groq console to remove the wasted attempts.
- The two `200 OK` answers in the report call were most likely rejected by the output validator (the attempt count shows two tries on the same model before the next one). That is the validator doing its job: a badly shaped answer is cheaper to reject than to publish.
- Because one call is made per *change* in hazards and one per report, call volume is low: **6 attempts in the busiest run observed**.

---

## 🛠️ 7. Issues and how we fixed them

A condensed engineering log, reconstructed from the commit history (208 commits, 16 Nov 2026 → 10 Jan 2027). Expand a phase for the detail.

<details open>
<summary><b>Data ingestion and storage (Nov–Dec)</b></summary>

| # | Problem | Root cause | Fix |
|---|---|---|---|
| 1 | `imp` module crash with Hopsworks | the module was removed in newer Python | pinned `hopsworks ≥ 5.2` |
| 2 | OpenWeather One Call 4.0 unusable | paid product | switched to **Open-Meteo**, wind direction stored as sin/cos |
| 3 | AQICN returned one station | bounds query too narrow | hybrid: hard-coded IDs + bounds discovery, 6 h freshness |
| 4 | Station IDs failed | the website drops the minus sign; the API needs it | IDs converted to negative |
| 5 | AQI upload failed on `'-'` | string in an int64 column | numeric coercion, pandas nullable ints |
| 6 | Hopsworks refused the Feature Group | default Delta library not installed, then Hudi chosen | explicit time-travel format, later Delta |
| 7 | Hourly cron delayed | GitHub schedules heavily loaded at minute 0 | cron moved to minute 17, then **37** |
| 8 | Workflow not detected | file not under `.github/workflows` | moved |
| 9 | Hopsworks budget exhausted on 13 Dec, account frozen for the month | Hudi computes statistics and starts a Spark job on every upload (estimated $0.45–0.70 per hour of job time) | new account, **Delta format, statistics off, no jobs**; data exported and re-imported with a one-time `migrate.yml` workflow |
| 10 | Timestamps misaligned | Open-Meteo returns local time | converted to UTC to match the live pipeline |

</details>

<details>
<summary><b>Preprocessing and training data (Dec 9–19)</b></summary>

| # | Problem | Fix |
|---|---|---|
| 11 | Calendar features were five hours off | computed from Karachi local time, EDA regenerated |
| 12 | Only 0.07 % of rows had AQI | wrote `data_diagnostics.py`, confirmed the pipeline was healthy and the *coverage* was the issue; AQI excluded from training |
| 13 | Label leakage at split boundaries | **24 h time embargo** between splits, recorded in metadata |
| 14 | Local Parquet snapshots contradicted "Feature Store as source of truth" | moved snapshots to Hopsworks (`karachi_training_targets`, `karachi_training_runs`, `karachi_baseline_metrics`) |
| 15 | `read(wallclock_time=…)` unsupported in the deployed environment | read latest state and prove reproducibility with SHA-256 data fingerprints |
| 16 | `sklearn` vs `scikit-learn`, missing `torch`, `joblib`, `statsmodels` in CI requirements | corrected the dependency files |

</details>

<details>
<summary><b>Model training (Dec 19–25)</b></summary>

| # | Problem | Root cause | Fix |
|---|---|---|---|
| 17 | LSTM: "No complete input sequences" | pandas compared Hopsworks microsecond timestamps with nanosecond `date_range`, so `DatetimeIndex.equals` was `False` on a gap-free series | replaced by a **span check**; verified 24,747 sequences, genuine gaps still rejected |
| 18 | SARIMAX took 2 h 43 min per target and wrote a 629 MB artifact | `append(refit=False)` re-runs the Kalman filter over all history at every origin | `extend()` instead: identical forecasts (max difference 0.0), **49× faster**; artifact stores only fitted parameters (~1 KB) |
| 19 | `read_champion_record` crashed on first run | no champion group exists yet (`group_id = None`) | guard moved before the read |
| 20 | Champion promotion failed from a laptop | HopsFS write outage (below) | **training runs in GitHub Actions** (`daily-training.yml`, 330 min timeout, concurrency-locked) |

</details>

<details>
<summary><b>Agent layer, LLM and dashboard (Dec 26 → Jan 10)</b></summary>

| # | Problem | Fix |
|---|---|---|
| 21 | Groq URL hard-coded in config | rebuilt on `langchain-groq`; retries and fallbacks are runnables |
| 22 | Hopsworks infers a column type from the first insert, so an all-null `error_message` column would break the table | explicit schemas for every table and a `coerce()` step |
| 23 | Each insert takes seconds, and writes can fail | rows buffered in memory, **one flush per table per run**, spill to `data/logs_fallback`, replay next run |
| 24 | Alert text quoted a peak time from an old forecast | template wording regenerated every run; LLM wording reused only when the hazard signature is unchanged; prompt forbids quoting clock times |
| 25 | Seasonal false drift | reference restricted to ± 21 days of the same season |
| 26 | Wind direction error looked huge | circular error everywhere (metrics, model drift) |
| 27 | Commits showed "Unverified" | the sandbox auto-signed with its own key; history rebuilt unsigned with identical trees |
| 28 | Streamlit Cloud `ModuleNotFoundError: langchain_core` | the dashboard imports `report_agent`, which imports the LLM module; added `langchain-core` and `langchain-groq` to `dashboard/requirements.txt` |
| 29 | Local dashboard empty after a green run | `.env` was not loaded, so the store silently fell back to local files; `load_dotenv` added |
| 30 | Workflows green without a Groq key | by design: the LLM is optional and failures are logged, not fatal |

</details>

---

## 🔁 8. CI/CD, Docker and the dashboard

### Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| `hourly-ingestion.yml` | cron `37 * * * *` and manual | job **ingestion** (fetch, clean, upsert features, 30 min timeout) then job **agents** (forecast, alert, report, drift; always runs, uploads fallback logs) |
| `daily-training.yml` | cron `20 21 * * *` (02:20 PKT) and `workflow_dispatch` with a `reason` | prepare targets → baseline → evaluate and promote models → SHAP/LIME; concurrency group prevents overlap |
| `migrate.yml` | manual, one-time | export/import helper used for the account migration |

Hourly run record (all 191 recorded runs): **99 success, 65 cancelled, 27 failed**.

| Period | What happened |
|---|---|
| 7–12 Dec | 23 failures and 2 cancellations during development (Hudi/Spark, schema and format bugs; the month ended with the 13 Dec account freeze) |
| 13–15 Dec | 33 of 33 runs succeeded on the new Delta account |
| 16–22 Dec | **mostly cancelled** (54 of 63): runs hung at the 30-minute limit on the HopsFS DataNode problem |
| 23–27 Dec | back to mostly green after the timeout was raised and retries were allowed |

The latest ingestion failure (`Ingestion completed with 1 failure(s)`) did not block the agents job, which ran and succeeded, as designed.

### Dashboard (Streamlit + Plotly)

| Tab | Content |
|---|---|
| **Forecast** | 24 h forecast for all 6 metrics, latest weather report, a clear label when a metric comes from the persistence fallback |
| **Agent activity** | active alerts with the three audience messages, alert history, LLM calls (prompt, response, latency, status), **failed agent calls** |
| **Drift & models** | PSI per metric over time, drift events, champion versions and validation scores |
| **EDA** | the 35 plots and the CSV reports |
| **Explainability** | SHAP global importance, SHAP and LIME local explanations for the newest forecast row |

SHAP/LIME explain a **Random Forest surrogate** trained on the same features and labels as the champion, because `TreeExplainer` cannot open an LSTM or SARIMAX and model-agnostic SHAP on 24-hour windows would be slow and unreadable. The dashboard states this. Wind direction (a two-output model) gets global importance only.

---

## ⚠️ 9. Honest limitations

1. **AQI has no trained model.** 207 labelled rows against a 500/100/100 gate. It will open by itself as hourly data accumulates; nothing is fabricated in the meantime.
2. **The 24 h persistence baseline is strong** for temperature and wind speed. Parity on the test split means the ML benefit there is small.
3. **Rain probability is worse than persistence on the test split** despite a large validation gain. Treat its forecast as indicative.
4. **Weather "truth" is Open-Meteo archive data**, not a Karachi station record.
5. **Drift findings are one day old.** Four metrics flagged and one retrain triggered, but whether it helped has not been measured, and no model drift has fired.
6. **Alert precision/recall is not yet measurable** (needs a trained AQI model and a few weeks of ledger).
7. **Groq model ids need attention:** two of the three default models return 404 for this account.
8. **HopsFS write instability** from outside CI (below) is why training and agents run on GitHub Actions rather than a laptop.
9. **The Dockerfile has been validated with `docker compose config` but not yet built in the authoring environment.**

---

## 📁 Project structure

```text
.
├── .github/workflows/         hourly-ingestion.yml · daily-training.yml · migrate.yml
├── dashboard/                 app.py · data_access.py · requirements.txt
├── data/
│   ├── raw/                   sample raw observations
│   └── eda/                   plots/ (35 PNG) · reports/ (4 CSV)
├── docs/                      REPORT_TEMPLATE.md
├── execution snippets/        screenshots of real runs (feature store, registry, workflows, logs)
├── src/
│   ├── ingestion/             Open-Meteo + AQICN clients, backfills
│   ├── feature_store/         Hopsworks client and raw feature groups
│   ├── preprocessing/         cleaning, AQI aggregation, features, targets, EDA, dataset builder
│   ├── training/              data prep, baseline, Ridge/RF/SARIMAX/LSTM, registry, orchestrator
│   ├── explainability/        SHAP + LIME
│   └── agents/                config · store · llm · forecasting · alert_rules · drift ·
│                              state · notify · 4 agents · graph · run_agents
├── tests/                     28 agent-layer tests + dashboard tests
├── Dockerfile · docker-compose.yml · .dockerignore
├── requirements.txt · requirements-pipeline.txt · injestion_requirements.txt
└── README.md
```

<details>
<summary><b>Hopsworks tables</b></summary>

| Group | Content |
|---|---|
| `raw_weather_observations`, `raw_aqi_observations` | ingested rows |
| `karachi_weather_observations`, `karachi_city_features` | cleaned, engineered features |
| `karachi_training_targets`, `karachi_training_runs`, `karachi_baseline_metrics` | supervised data and run metadata |
| `karachi_model_champions`, `karachi_model_evaluations` | registry pointers and every candidate's metrics |
| `karachi_forecast_ledger` | every 24 h forecast (long format) |
| `karachi_agent_calls`, `karachi_agent_failures` | LLM attempts and failures |
| `karachi_alerts`, `karachi_weather_reports` | alerts and reports |
| `karachi_drift_log` | one row per drift check |
| `karachi_agent_state`, `karachi_explanations` | agent memory, SHAP/LIME output |

</details>

---

## 🔧 Known infrastructure issue: HopsFS / DataNode connectivity

**Status:** under investigation · **Affected:** Hopsworks Delta Feature Group writes from some networks · **First observed:** December 2026

<details>
<summary><b>Problem, diagnostics and current resolution</b></summary>

### Problem

Fetching from Open-Meteo and AQICN and authenticating with Hopsworks work, but writing observations to Delta Feature Groups fails with:

```text
OSError: Generic HdfsObjectStore error
Operation failed
Connection to HopsFS failed after 3 attempts!
context deadline exceeded
```

The failure occurs inside the Hopsworks Python engine's Delta write when it reaches the HopsFS endpoint `hdfs://57.130.17.127:8020/apps/hive/warehouse/`. It was reproduced from local WSL and from GitHub Actions. Later, GitHub Actions writes succeeded again after retries, while WSL writes still fail.

### Connectivity tests (WSL)

| Service | Host | Port | Result |
|---|---|---:|---|
| Hopsworks API | `eu-west.cloud.hopsworks.ai` | 443 | SUCCESS |
| Feature Store | `eu-west.cloud.hopsworks.ai` | 9083 | TIMEOUT |
| Online Feature Store | `eu-west.cloud.hopsworks.ai` | 9085 | TIMEOUT |
| HopsFS NameNode RPC | `57.130.17.127` | 8020 | SUCCESS |
| DataNode data transfer | `57.130.17.127` | 50010 | TIMEOUT |
| DataNode IPC | `57.130.17.127` | 50020 | TIMEOUT |
| DataNode HTTPS | `57.130.17.127` | 50475 | TIMEOUT |

| Component | Version |
|---|---|
| Hopsworks client / HSFS | 5.2.5 |
| Python | 3.14.4 |
| NumPy | 2.4.6 |
| PyArrow | 26.0.1 |
| `hops-deltalake` | 1.4.0-post122 |

`pip check` reported no broken requirements. A temporary upgrade to client 5.3.1 produced a client/backend compatibility warning and did not help, so 5.2.5 was restored.

### Suspected root cause

The NameNode is reachable but the DataNode ports are not, so the evidence points at DataNode accessibility. **Limitation:** the ports were tested against the NameNode IP because the real externally advertised DataNode addresses were unavailable, so a DataNode outage is not independently confirmed. Hopsworks support would need to verify them.

### Impact and mitigation

- Hourly ingestion timed out between 16 and 22 Dec (see the run record above).
- The ingestion timeout was raised to **30 minutes**, because some uploads succeeded within about 15 minutes on repeated attempts.
- Training and agents run in GitHub Actions, where writes are reliable.
- The agent layer **never loses logs**: failed writes spill to `data/logs_fallback/` and replay on the next run.
- Feature Group schemas, Delta settings and working ingestion code were intentionally left unchanged.

</details>

---

## ✅ Evidence and reproducibility

- **Tests:** `pytest -q` runs 28 agent-layer tests (rules, drift maths, store coercion and fallback replay, LLM retry/fallback chain using a fake Groq server) plus dashboard import tests.
- **Screenshots** of every stage (feature groups, Hopsworks jobs, preprocessing logs, model registry, workflow history) are in [`execution snippets/`](execution%20snippets).
- **Logs behind this report:** GitHub Actions runs `52102348901` (training), `52098595435`, `52110569881`, `52128479632`, `52136584734`, `52151022215` (hourly + agents).
- **Reproducible training data:** each run stores Feature Group versions, split boundaries, the Git commit and SHA-256 fingerprints in `karachi_training_runs`.
- A fill-in template for the written submission is in [`docs/REPORT_TEMPLATE.md`](docs/REPORT_TEMPLATE.md).

<div align="center">

Built by **Zaigham Shah** for the 10Pearls Shine programme · [MIT licence](LICENSE)

</div>
