# UAV Li-Ion Battery IVHM & Predictive Intelligence Platform

An end-to-end **physics-informed battery health, state estimation (SoC/SoP/SoH), Bayesian RUL prognostics, SHAP explainability, Isolation Forest + rule-based anomaly diagnostics, and 4S pack-level Integrated Vehicle Health Management (IVHM)** web application built on the **NASA Ames PCoE Li-ion Battery Aging Dataset** (`34` 18650 cells: `B0005`–`B0056`).

> **Single-Source-of-Truth Dataset:** Production training, inference, APIs, and dashboard views run on verified NASA PCoE cell measurements (`7,565` experimental runs, `2,714` valid discharges, `759,023` time-series samples). Legacy mixed-dataset experiments are archived in `archive/` ([`reports/dataset_comparison.md`](reports/dataset_comparison.md)).

---

## 1. Platform Capabilities & Single-Page 4-Division Dashboard

### Division 1 · Overview (`BatteryOverview`)
1. **Cell Health & Telemetry Summary (4 Core Signals):**
   - Displays **Battery Health (%)**, **Remaining Charge (%)**, **Internal Resistance (`Re / Rct` mΩ)**, and **Cell Surface Temperature (`°C`)** alongside fleet-tier counts and lab data-quality audit flags.

### Division 2 · Battery Cell Matrix (`CellHealthGrid`)
2. **34-Cell Health Matrix (Grouped Safety Tiers):**
   - **Safe (Green):** `Health ≥ 85%` with clean sensor logs.
   - **Medium (Amber):** `75% ≤ Health < 85%` (approaching the `80%` End-of-Life threshold).
   - **Unsafe (Red):** `Health < 75%` or quarantined due to NASA lab testbed crash logs (`B0049`–`B0052`).
   - Clicking any cell updates its forecasts, diagnostics, and SHAP attribution.

### Division 3 · Prediction & SHAP Attribution
3. **ML Forecasts, Degradation Curves & Physics Prognostics:**
   - Forecasts **Future Battery Health (%)**, **Future Usable Capacity (Ah)** across `+5` to `+30` cycles, **Remaining Useful Life (Cycles to 80% EoL)**, and **+10-step operational profiles** (`Voltage`, `Current`, `Power`, `Remaining Cycle Energy`, and `Temperature`) with `90%` conformal intervals, plus **2RC-ECM / EKF SoC & SoP**, **Hybrid Physics-NN SoH**, **Particle Filter RUL**, and **IsolationForest + NASA Engineering Rule** anomaly diagnostics.
4. **Centralized SHAP Attribution (`ShapAttributionPanel`):**
   - Uses `TreeExplainer` for all 8 tabular regression models (`soh`, `capacity`, `rul`, `voltage`, `current`, `power`, `energy`, `temperature`), `KernelExplainer` on `IsolationForest.decision_function` for anomaly scoring, and `GradientExplainer` for the PyTorch `HybridSoHTCN` model, plus pack-level weakest-cell SHAP attribution.
   - Renders descending SHAP feature-importance bar charts, additive waterfall plots, plain-English explanations, and optional raw SHAP technical details.

### Division 4 · 4S Pack Simulation (`PackMatrixView`)
- **Cell-Level Voltage & Balancing Matrix (`Vc1–Vc4`):** Live DAQ vs. Replay Log mode with `4`-fault stress testing (`Coulomb Drift`, `Resistance Surge`, `Thermal Excursion`, `Accelerated Fade`), inline weakest-cell / critical alert callout inside the voltage bar chart, and active balancing indicators.
- **Floating AI Assistant (`ChatbotDrawer`) & Printable Dossier (`InspectionReport`):** Corner chatbot restricted strictly to dashboard battery/pack data, plus A4 PDF export including verified model metrics and global SHAP drivers.

---

## 2. Understanding Status & Data-Quality Flags

Built-in safety guardrails ensure corrupted lab files or physical edge cases never produce misleading predictions:

| Flag / Status in Dashboard | Meaning & Physical Cause | How the Platform Handles It |
|---|---|---|
| **`GO · PACK NOMINAL` / `SYSTEM ONLINE · NORMAL`** | Selected cell (`Health ≥ 85%`) or 4S pack is within voltage, `ΔV`, temperature, `ΔTpack`, `Tfet`, Coulomb-drift, RUL, and ECM residual limits. | Normal operation and routine logging. |
| **`ADVISORY · DERATE / MONITOR`** | Cell/pack crossed an Amber warning limit (`ΔV ≥ 120 mV`, `ΔT ≥ 5 °C`, `Tc ≥ 50 °C`, active cell balancing, or `75–85%` SoH). | Recommends climb power derate and monitoring the weakest cell. |
| **`NO-GO · CRITICAL PACK FAULT`** | Any single cell or pack-wide rule breached a critical limit (`≤ 2.85 V` CUV, `≥ 4.22 V` COV, `Tc ≥ 60 °C`, `Tfet ≥ 85 °C`, `ΔV ≥ 200 mV`, `ΔT ≥ 12 °C`, `≥ 12%` Coulomb drift, ECM innovation `≥ 250 mV`, or weakest-cell RUL `≤ 15` cycles). | Flags immediate abort / Return-to-Home. *(Note: healthy early cycles like `B0005–B0007` `#1–#30` and `B0018` `#1–#23` run `GO` through ~90%+ of replay before NASA's `≤ 2.85 V` end-of-discharge cutoff.)* |
| **`Testbed Software Crash Cohort`** (`B0049`–`B0052`) | NASA's lab control software crashed on these 4 cold-chamber cells (`extra_infos/README_49_50_51_52.txt`), producing physically corrupted impedance/voltage logs. | Automatically quarantined (`NO-GO` + forecasts withheld; substituted by `B0018` if selected as Pack Anchor `C4`). |
| **`Early Voltage Cutoffs`** (e.g., `B0041`) | Cold/high-load voltage collapses hitting `≤ 2.8 V` prematurely (`≤ 0.05 Ah` delivered). | Tracked separately as reliability events rather than smooth chemical fade. |
| **`Ongoing / Above 80% Limit`** (Right-Censored) | Lab test ended before dropping below `80%` EoL (`14` cells). | Never fabricates synthetic failure dates; RUL upper-bound consistency checked separately. |

---

## 3. Model Validation & Verified Accuracy

- **Zero-Leakage Splitting:** `27` development cells (`5-fold` battery-wise `GroupKFold` CV + OOF split conformal calibration) and **`7` untouched held-out test cells** (`B0007`, `B0018`, `B0028`, `B0032`, `B0044`, `B0048`, `B0055`), plus chronological within-battery splits (`70% / 15% / 15%`).
- **Held-Out Test Results ([`reports/nasa_final_model_evaluation.md`](reports/nasa_final_model_evaluation.md)):**
  - **Future SoH Forecasting:** `Test MAE = 1.85%`, `RMSE = 2.41%`, `R² = 0.9108` (`99.4%` conformal coverage)
  - **Capacity Degradation:** `Test MAE = 0.0344 Ah`, `RMSE = 0.0441 Ah`, `R² = 0.9676` (`99.8%` coverage)
  - **Remaining Useful Life (RUL):** `Test MAE = 16.80 cycles`, `RMSE = 19.94 cycles`, `R² = 0.6334` (`±38.42` cycles, `94.1%` coverage)
  - **Operational `+10-Step` Forecasts (`~93–203 s` ahead, vs. Persistence Baseline):**
    - Voltage: `R² = 0.8181` (vs. `0.6849` persistence; Chronological `0.9530`)
    - Current: `R² = 0.8506` (vs. `0.7944` persistence; Chronological `0.9725`)
    - Power (`P = V × I`): `R² = 0.9376` (vs. `0.8658` persistence; Chronological `0.9889`)
    - Remaining Energy: `R² = 0.9969` (Chronological `0.9951`)
    - Temperature: `R² = 0.9988` (vs. `0.9963` persistence; Chronological `0.9990`)
  - **Per-Regime Anomaly Calibration:** Calibrated strictly on clean `dev` cycles per ambient chamber (`4 °C`, `22–24 °C`, `43 °C`); held-out test statistical outlier rate is **`4.98%`**.

---

## 4. Repository Structure & Key Artifacts

- `src/data/`, `src/features/`, `src/evaluation/`, `src/nlp/` — NASA ingestion, causal feature pipelines, evaluation metrics, SHAP attribution, and validated Jinja2 NLP engine.
- `src/physics/` — 2RC-ECM calibration (`ecm_calibration.py`) and EKF SoC/SoP + Coulomb-drift estimator (`ekf_estimator.py`).
- `src/models/` — Tabular prognostics (`soh_model.py`, `capacity_model.py`, `rul_model.py`, `power_model.py`, `anomaly_model.py`, `maintenance_engine.py`, `model_registry.py`) plus PyTorch Hybrid SoH NN (`soh_hybrid_nn.py`), Particle Filter RUL (`particle_filter_rul.py`), and 4S Pack Digital Twin (`pack_twin.py`).
- `backend/` — FastAPI server (`main.py`, `routes/api.py`, `services/nasa_service.py`, `schemas/api_schemas.py`, SQLite prediction logging):
  - Core endpoints: `/api/health`, `/api/batteries`, `/api/batteries/compare`, `/api/battery/{id}/overview`, `/api/battery/{id}/history`, `/api/battery/predict`, `/api/battery/{id}/physics`, `/api/pack/evaluate`, `/api/explanations/generate`, `/api/models/performance`, `/api/predictions/history`.
- `frontend/` — Next.js 15 + TypeScript + Tailwind + Recharts single-page dashboard (`components/BatteryOverview.tsx`, `components/CellHealthGrid.tsx`, `components/ShapAttributionPanel.tsx`, `components/PackMatrixView.tsx`, `components/ChatbotDrawer.tsx`, `components/InspectionReport.tsx`, `lib/labels.ts`).
- `src/uav_battery_ivhm/` — Installable edge runtime package (`pip install -e .`): `DAQReader`, `IVHMEngine.step()`, feature extractor, 2RC-ECM EKF, Hybrid SoH NN, 2-layer physics/rule anomaly processor, Particle Filter RUL, and a latency profiler (`uav-ivhm-profile`). Configured by `configs/battery_pack.yaml`. See [Install the Edge IVHM Package](#4-install-the-edge-ivhm-package-uav_battery_ivhm).
- `tests/` — Automated pytest suite (`test_api.py`, `test_data_and_leakage.py`, `test_models_and_nlp.py`, `test_pack_diagnostics.py`, `test_uav_battery_ivhm.py`) and 4-fault injector (`fault_injector.py`).
- `artifacts/models/` — Pre-trained production models (`14` `.joblib` models, `soh_hybrid_nn.pt`, `ecm_params.json`, and `particle_filter_rul.json`).
- `reports/` — Benchmark & quality audit reports ([`reports/nasa_final_model_evaluation.md`](reports/nasa_final_model_evaluation.md), [`reports/nasa_data_quality.md`](reports/nasa_data_quality.md), [`reports/nasa_dataset_exploration.md`](reports/nasa_dataset_exploration.md), [`reports/nasa_feature_dictionary.csv`](reports/nasa_feature_dictionary.csv), [`reports/nasa_model_comparison.csv`](reports/nasa_model_comparison.csv)).

---

## 5. Quick Start (Run Locally)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. Prepare Processed Data
All production artifacts in `artifacts/models/` are already included in the repository. Because `data/processed/nasa_ts_forecast_features.parquet` (`141.4 MB`) exceeds GitHub's `100 MB` file limit, either extract `nasa_release_assets.zip` (created with `python scripts/build_release_bundle.py`) or regenerate `data/processed/` locally from the NASA dataset:
```powershell
python -m src.data.preprocessing
python -m src.features.engineering
```

*(Optional — retrain ML models, inspect physics/pack diagnostics, and run verification checks:)*
```powershell
python -u -m src.models.train_all
pytest -v
cd frontend; npm run lint; npm run build; cd ..
```

### 3. Start Backend & Frontend
Terminal 1 (FastAPI Backend on port `8000`):
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 (Next.js Dashboard on port `3000`):
```powershell
cd frontend
npm run dev
```
*(Or run `npm run start` after `npm run build` for production serving.)*

Open **http://localhost:3000** (API docs at **http://127.0.0.1:8000/docs**).

### 4. Install the Edge IVHM Package (`uav_battery_ivhm`)
`uav_battery_ivhm` is the installable real-time health-monitoring runtime (Python `>=3.10`). From the repository root:
```powershell
pip install -e .            # development install (reads configs/ and artifacts/ from this checkout)
pip install -e ".[dev]"     # + pytest
```
A regular `pip install .` also works outside the checkout: the build copies `configs/battery_pack.yaml` and the three runtime checkpoints from `artifacts/models/` (`ecm_params.json`, `soh_hybrid_nn.pt`, `particle_filter_rul.json`) into the wheel as bundled resources, so nothing is moved or duplicated in git. Optional extras: `.[tdms]`, `.[serial]`, `.[can]`.

Minimal usage:
```python
from uav_battery_ivhm import IVHMEngine, DAQReader
from uav_battery_ivhm.profiler import generate_synthetic_flight_df

engine = IVHMEngine()  # or IVHMEngine(config_path=..., soh_model_path=..., pf_priors_path=...)
for frame in DAQReader(mode="replay", source=generate_synthetic_flight_df(n_steps=60)).stream():
    result = engine.step(frame)
print(result["status"], result["health_score"])
```
Artifact paths come from explicit constructor arguments, then the `artifacts:` section of the config, then the defaults, and fall back to the bundled copies. A path that still cannot be found raises `FileNotFoundError` naming the missing file.

Benchmark `IVHMEngine.step()` latency, CPU and RAM with the bundled CLI:
```powershell
uav-ivhm-profile --steps 500 --warmup 20
```
Latency figures exclude the warmup frames; the first few steps in a fresh process are slower (PyTorch warm-up).
