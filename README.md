# AgentWeather-10pshine

## Development Milestones

| # | Phase | Focus | Status |
|---|-------|-------|--------|
| 1 | **Phase 0: Project foundation** | Environment, architecture, GitHub repository, configuration | 🟢 Start here |
| 2 | **Phase 1: Data ingestion** | OpenWeather, AQICN, API integration and raw observations | ⬜ Done |
| 3 | **Phase 2: Data engineering and feature pipeline** | Cleaning, alignment, imputation, feature engineering and backfill | ⬜ Working |
| 4 | **Phase 3: Hopsworks Feature Store** | Feature groups, feature views and historical training datasets | ⬜ Working |
| 5 | **Phase 4: EDA and statistical forecasting** | Exploratory analysis, time-series analysis and naive baseline | ⬜ Planned |
| 6 | **Phase 5: Model training** | SARIMAX, Ridge/Random Forest, LSTM, evaluation and registry | ⬜ Planned |
| 7 | **Phase 6: Forecast and Alert agents** | LangGraph, forecasting, rule-based alerts and Groq reports | ⬜ Planned |
| 8 | **Phase 7: Drift detection and monitoring** | Data drift, model drift, logs and automated retraining triggers | ⬜ Planned |
| 9 | **Phase 8: CI/CD and automation** | GitHub Actions, scheduled pipelines and deployment automation | ⬜ Planned |
| 10 | **Phase 9: Dashboard and final deployment** | Streamlit, SHAP, reports, monitoring and final documentation | ⬜ Planned |

---

## AgentWeather Architecture

```mermaid
flowchart TD
    A["<b>External data sources</b><br/>OpenWeather API · AQICN API<br/>Weather, pollutants and historical observations"]
    B["<b>Data ingestion and feature engineering</b><br/>Python · Requests · Pandas · NumPy<br/>Cleaning · Alignment · Imputation · Feature generation"]
    C["<b>Hopsworks Feature Store</b><br/>Raw observations · Engineered features · Training data"]

    subgraph D["ML training and model selection"]
        direction TB
        D1["<b>SARIMAX</b><br/>Statistical"]
        D2["<b>Random Forest</b><br/>Classical ML"]
        D3["<b>LSTM</b><br/>Deep learning"]
        D4["Validation · Naive baseline · RMSE · MAE · R²"]
        D1 ~~~ D4
        D2 ~~~ D4
        D3 ~~~ D4
    end

    E["<b>Hopsworks Model Registry</b><br/>Store models, versions and validation performance"]

    subgraph F["LangGraph agentic layer"]
        direction TB
        F1["<b>Forecast Agent</b><br/>Generates forecasts"]
        F2["<b>Alert Agent</b><br/>Hazard detection"]
        F3["<b>Weather Report Agent</b><br/>News-style reports"]
        F4["<b>Drift Agent</b><br/>Data and model monitoring"]
        F1 ~~~ F2
        F3 ~~~ F4
    end

    G["<b>Forecast Ledger and monitoring</b><br/>Forecasts · Agent decisions · LLM calls · Drift events · Failures"]
    H["<b>Streamlit dashboard</b><br/>Forecasts · Reports · Alerts · EDA · SHAP · Drift · Agent activity"]
    I["<b>Automated with GitHub Actions</b><br/>Hourly ingestion · Hourly forecasting · Daily training · Drift-triggered retraining"]

    A --> B --> C --> D --> E --> F --> G --> H
    H -.-> I
```

## Known Infrastructure Issue: HopsFS / DataNode Connectivity Failure

**Status:** Under investigation  
**Affected services:** Hopsworks Feature Store, HopsFS and Delta Lake writes  
**Affected Feature Groups:** `raw_weather_observations`, `raw_aqi_observations`  
**First observed:** December 2026

### Problem

The hourly ingestion pipeline successfully fetches weather data from Open-Meteo and AQI data from AQICN and authenticates with Hopsworks. However, writing the observations to Delta Feature Groups fails with:

```text
OSError: Generic HdfsObjectStore error
Operation failed
Connection to HopsFS failed after 3 attempts!
context deadline exceeded
```

The failure occurs inside the Hopsworks Python Engine's Delta Lake write operation when attempting to access the HopsFS storage endpoint:

```text
hdfs://57.130.17.127:8020/apps/hive/warehouse/
```

The same issue occurs in both local WSL execution and GitHub Actions, despite no intentional changes to the ingestion implementation.

### Diagnostic Tests and Results

Connectivity tests were performed from the local WSL environment.

| Service | Host | Port | Result |
|---|---|---:|---|
| Hopsworks API | `eu-west.cloud.hopsworks.ai` | 443 | SUCCESS |
| Feature Store | `eu-west.cloud.hopsworks.ai` | 9083 | TIMEOUT |
| Online Feature Store | `eu-west.cloud.hopsworks.ai` | 9085 | TIMEOUT |
| HopsFS NameNode RPC | `57.130.17.127` | 8020 | SUCCESS |
| DataNode data transfer | `57.130.17.127` | 50010 | TIMEOUT |
| DataNode IPC | `57.130.17.127` | 50020 | TIMEOUT |
| DataNode HTTPS | `57.130.17.127` | 50475 | TIMEOUT |

Additional diagnostic results:

| Component | Installed version |
|---|---|
| Hopsworks client | 5.2.5 |
| HSFS | 5.2.5 |
| Python | 3.14.4 |
| NumPy | 2.4.6 |
| PyArrow | 26.0.1 |
| Delta Lake (`hops-deltalake`) | 1.4.0-post122 |

`python -m pip check` reported no broken requirements.

A temporary upgrade to Hopsworks client 5.3.1 produced a client/backend compatibility warning. The client was subsequently restored to 5.2.5, matching the Hopsworks backend, but the original storage connectivity failure persisted.

### Suspected Root Cause

The evidence points toward a HopsFS infrastructure or external storage connectivity outage, with DataNode accessibility being the primary suspected cause.

The NameNode RPC endpoint is reachable, but the tested DataNode ports are not. Delta Lake writes require access to the underlying HopsFS storage, not merely successful authentication or NameNode TCP connectivity.

**Important diagnostic limitation:** The DataNode ports were tested against the NameNode IP because the actual externally advertised DataNode addresses were not available. Therefore, a DataNode outage has not yet been independently confirmed. Hopsworks infrastructure support must verify the actual DataNode endpoints and their availability.

### Impact

- Hourly weather ingestion cannot persist observations to Hopsworks.
- AQI ingestion cannot persist station observations.
- GitHub Actions ingestion workflows fail or time out.
- Local WSL ingestion encounters the same storage failure.
- Downstream preprocessing and training pipelines cannot receive newly ingested observations.

### Actions Taken

1. Verified successful Open-Meteo and AQICN data retrieval.
2. Confirmed successful Hopsworks authentication over HTTPS.
3. Tested HopsFS NameNode and external Feature Store connectivity.
4. Verified client/backend version alignment.
5. Checked installed dependency versions and Python package consistency.
6. Reproduced the failure from both local WSL and GitHub Actions.
7. Avoided changing Feature Group schemas, Delta storage configuration and working ingestion logic.

### Current Resolution

The issue requires investigation by Hopsworks infrastructure support, particularly:

- HopsFS NameNode and DataNode availability.
- Externally advertised DataNode endpoints and port accessibility.
- External Feature Store service access.
- Delta Lake Python Engine connectivity to HopsFS storage.

No application-code workaround or storage-format migration has been applied. The existing Delta Feature Groups and ingestion implementation are retained pending infrastructure resolution.