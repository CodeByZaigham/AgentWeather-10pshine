# AgentWeather: Final Report (Karachi)

Fill each section from the sources named in brackets. Keep numbers traceable to a table or plot.

## 1. Data sources
- Weather: Open-Meteo forecast and archive APIs (hourly, 2022-11 onward). Variables, units, API limits.
- Air quality: AQICN live station readings (hourly only; no fabricated history). Station list and aggregation rule (`aqi_aggregation.py`).
- Coverage table: first/last timestamp, rows, share missing per variable [`data/eda/reports/dataset_overview.csv`, `target_availability.csv`].

## 2. Data cleaning and imputation
- Rules per variable (what is clipped, interpolated, forward-filled, left missing) and why [`data_cleaning.py`].
- Effect of imputation: share of imputed values per column.
- AQI decision: labelled history is short, so AQI uses a 24 h persistence baseline until the sample gate opens; state the row count and the date the gate opened.

## 3. Features and targets
- Feature groups (lags, rolling windows, calendar, wind sine/cosine). Direct 24 h-ahead targets; wind direction as sin/cos.
- Train / validation / test split by time, and leakage checks.

## 4. Models
| Target | Candidate families | Champion | Validation score | Persistence score | Improvement |
|---|---|---|---|---|---|
Source: `karachi_model_champions` and `karachi_model_evaluations` (the dashboard's Drift & models tab).
- Why these families (ridge, random forest, SARIMAX, LSTM), metric per target, promotion rule (beat persistence and the previous champion).
- Explainability: SHAP and LIME findings per target, and the surrogate-model caveat.

## 5. Agent layer
- Graph: load_state → forecast → alert → report (if due) → drift → finalize; per-agent failure isolation.
- Alert rules table (metric, thresholds, levels) [`alert_rules.py`].
- Alert quality: number of alerts issued/cleared, LLM vs template share, any false alarms or misses you found when comparing against observed weather.
- Drift detection: PSI and model-ratio thresholds, events detected, retraining triggered and its outcome [`karachi_drift_log`].
- LLM reliability: calls, success rate, median latency, failures by status, and how often the template fallback was used [`karachi_agent_calls`, `karachi_agent_failures`].

## 6. Issues and fixes
| Issue | Cause | Fix |
|---|---|---|
| LSTM: no complete input sequences | Index equality failed on timestamp unit mismatch | Span-based continuity check |
| SARIMAX: hours per target, 600 MB artifact | `append(refit=False)` re-filtered full history; full results stored | `extend()` and params-only artifact |
| Champion promotion crashed | HopsFS write outage from a local machine | Run training in GitHub Actions; agent logs spill to disk and replay |
| (add your own) | | |

## 7. Deployment and operations
- GitHub Actions: hourly ingestion + agents, daily and drift-triggered training. Secrets used.
- Dashboard hosting, link, and how to reproduce locally.

## 8. Limitations and future work
