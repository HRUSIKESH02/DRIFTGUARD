# DriftGuard

**A Label-Aware Multi-Signal Framework for Machine Learning Model Monitoring and Cross-Model Drift Impact Comparison.**

DriftGuard distinguishes harmless covariate input shifts from verified model degradation—even when ground-truth labels arrive delayed, out of order, partially, or never. It trains and isolates five tabular classifiers (**Logistic Regression**, **Decision Tree**, **Random Forest**, **XGBoost**, and **LightGBM**) on the **IBM Telco Customer Churn** dataset (`7,043` records, `21` features), monitors five independent signals, enforces strict label-coverage gating (`n >= 30`, `coverage >= 20%`), and visualizes live telemetry across **FastAPI**, **Streamlit + Plotly**, and **React + Vite**.

---

## Core Architecture

- **Five Independent Monitoring Signals:**
  1. **Data Drift (`src/monitoring/`):** Two-sample Kolmogorov–Smirnov (`KS`), Pearson’s Chi-Square (`χ²`), Population Stability Index (`PSI >= 0.25`), and **Benjamini–Hochberg False Discovery Rate (`BH-FDR`)** correction across `19` features.
  2. **Prediction Drift:** Class prediction rate shifts and predicted probability divergence (`KS`).
  3. **Data Quality & Schema Compliance (`src/data/`):** Missingness tracking, unexpected categories, bounds checks, and quarantining of invalid events (`stream_failed_events.jsonl`).
  4. **Delayed Label Availability (`src/labels/`):** Idempotent asynchronous matching via `event_id` in `SQLiteLabelStore` (`predictions`, `matched_labels`, `label_events_log`), rejecting duplicates, invalid targets, and unknown event IDs.
  5. **Evidence-Gated Model Performance:** Computes Accuracy, Precision, Recall, F1, ROC-AUC, and bootstrap CIs strictly on matched labels once `matched >= 30` and `coverage >= 20%`.

- **Label-Aware Alert Escalation & Diagnostics (`src/alerts/`):**
  - Escalates signals across temporal persistence and recovery hysteresis into **`NORMAL`**, **`WATCH`**, **`WARNING`**, **`CRITICAL`**, and **`INSUFFICIENT_EVIDENCE`**, paired with non-causal feature-level root-cause analysis (`RootCauseAnalyzer`) and advisory actions (`RecommendationEngine`).
  - Benchmarked against 90 seeded scenario runs in `experiments/phase6_baseline_comparison.csv`: **`95.6%` (`86/90`)** expected status alignment vs. simpler single-signal baselines (`46.7%`, `44.4%`, `68.9%`).

- **Controlled Cross-Model Drift Impact (`src/evaluation/`):**
  - Subjects all five registered classifiers to identical held-out stream windows (`1,400` rows), an identical `2.0x` sudden shift on `MonthlyCharges` (`PSI = 5.1791, KS p = 0.0`), and synchronized delayed feedback (`680/1,000` labels, `68.0%` coverage):
    - **Logistic Regression:** F1 `0.5929 -> 0.0000` (`ΔF1 = -0.5929`, `+100.00%` degradation, **`CRITICAL`**) while predicted confidence rose.
    - **XGBoost:** F1 `0.5714 -> 0.6117` (`ΔF1 = +0.0403`, **`WARNING`**, most resilient).

- **Multi-Interface Observability Stack:**
  - **FastAPI (`api/app.py`, port `8000`):** Read-only JSON telemetry endpoints (`/health`, `/api/models`, `/api/cross-model-drift`, `/api/overview`, `/api/drift`, `/api/predictions`, `/api/quality`, `/api/performance`, `/api/labels`, `/api/alerts`, `/api/diagnostics`).
  - **Streamlit Console (`dashboard/app.py`, port `8501`):** 4-tab Top-Nav UI with global model selector pills, tail-bounded fast log loader (`dashboard/data_loader.py`), rolling JSONL retention (`8,000 -> 4,000` lines), and Windows-safe coordinated **`Reset Live`**.
  - **React + Vite Landing UI (`frontend/`, port `5173`):** Tailwind CSS v4 + Framer Motion Bento landing interface connected live to `/api/cross-model-drift`.

---

## Project Structure

```text
DriftGuard/
├── api/                         # Read-only FastAPI REST server
├── configs/
│   └── default_config.json      # Centralized thresholds, splits, and paths
├── dashboard/                   # Streamlit Top-Nav dashboard & tail-read data_loader.py
├── data/
│   └── reference/               # WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 rows)
├── experiments/                 # Phase 4–7 & Cross-Model evaluation outputs/scripts
├── frontend/                    # React 19 + Vite + Tailwind CSS + Framer Motion UI
├── models/                      # Versioned registry (LR, DT, RF, XGBoost, LightGBM)
├── src/
│   ├── adapters/                # Sklearn, XGBoost, LightGBM unified adapters
│   ├── alerts/                  # Escalation engine, AlertHistoryStore SQLite, RCA & advisories
│   ├── core/                    # Typed configs, domain exceptions, structured contracts
│   ├── data/                    # Telco loader & SchemaValidator
│   ├── evaluation/              # Cross-Model Drift Impact experiment engine
│   ├── labels/                  # SQLiteLabelStore delayed-label matching & evaluation
│   ├── monitoring/              # DataDriftDetector, PredictionDriftDetector, DataQualityMonitor
│   ├── streaming/               # Producer/consumer, LiveMonitoringRunner & MultiModelMonitoringRunner
│   └── training/                # Leakage-free stratified split & 5-fold CV training pipelines
├── tests/                       # Automated unit, integration, API & dashboard tests
├── main.py                      # Unified CLI entrypoint
├── requirements.txt
└── README.md
```

---

## Setup Instructions (Windows / Python 3.11+)

```powershell
# 1. Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Install React frontend dependencies
cd frontend
npm install
cd ..
```

---

## How to Run the Application

Run the three UI/API services from **`DriftGuard/`** in separate PowerShell terminals:

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Analytics Dashboard (http://127.0.0.1:8501)
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501 --server.address 127.0.0.1

# Terminal 3 — React Landing UI (http://127.0.0.1:5173)
cd frontend
npm run dev
```

### Optional: Continuous Live Telemetry & Experiments

```powershell
# Continuous live single-pipeline stream (updates data/live/ every 10s)
.\.venv\Scripts\python.exe main.py --run-live --live-mode continuous --interval 10.0

# Continuous 5-model isolated stream (updates data/multi_model/ every 10s)
.\.venv\Scripts\python.exe main.py --run-multi-model-monitor --multi-mode continuous --interval 10.0

# Train & register all 5 models (LR, DT, RF, XGBoost, LightGBM)
.\.venv\Scripts\python.exe main.py --train-all-models

# Run controlled Cross-Model Drift Impact experiment (MonthlyCharges 2.0x)
.\.venv\Scripts\python.exe main.py --run-cross-model-drift --drift-type sudden --drift-feature MonthlyCharges --drift-magnitude 2.0
```

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py tests/test_live_pipeline.py
.\.venv\Scripts\python.exe -m pytest tests/test_cross_model_drift.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Deploy Live (Free Cloud Stack)

DriftGuard includes ready-to-deploy configs (`packages.txt`, `render.yaml`, `frontend/vercel.json`, `frontend/netlify.toml`):

1. **Streamlit Analytics Dashboard (`https://share.streamlit.io`):**
   - Repo: `HRUSIKESH02/DRIFTGUARD` • Branch: `main` • Main file: `dashboard/app.py`
2. **FastAPI Read-Only API (`https://render.com`):**
   - Connect `HRUSIKESH02/DRIFTGUARD` as a Web Service / Blueprint (`render.yaml`) — starts `uvicorn api.app:app --host 0.0.0.0 --port $PORT` with CORS enabled.
3. **React Landing UI (`https://vercel.com` or `https://netlify.com`):**
   - Root Directory: `frontend` • Build: `npm run build` • Output: `dist`
   - Environment variables:
     - `VITE_API_BASE_URL` = your live Render API URL
     - `VITE_DASHBOARD_URL` = your live Streamlit Cloud URL
