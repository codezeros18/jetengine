# NASA C-MAPSS RUL Prediction — VS Code Migration & Execution Plan

## 0. Big Picture

Project ini adalah migrasi dari workflow Colab/Jupyter notebook ke struktur project VS Code yang lebih rapi, reusable, dan siap dikembangkan menjadi:

1. **Kaggle/research-quality RUL prediction pipeline**
2. **Reproducible ML project**
3. **SaaS-style prototype foundation** untuk predictive maintenance / engine health intelligence
4. **Portfolio project** yang bisa dijelaskan dari sisi ML, product, dan deployment

Dataset utama: **NASA C-MAPSS Turbofan Engine Degradation / RUL Prediction**.

Target ML:
- Predict **Remaining Useful Life (RUL)** untuk setiap engine di test dataset.
- RUL = jumlah cycle tersisa sebelum failure.
- Train data adalah run-to-failure.
- Test data berhenti sebelum failure, dan ground truth RUL tersedia di file `RUL_FDxxx.txt`.

Current notebook yang sudah ada:
- `NASA_C_MAPSS_RUL_Prediction_End_to_End_Baseline_Pipeline.ipynb`
- Isi notebook sudah mencakup batch 1–12:
  - environment setup
  - load FD001
  - RUL label
  - EDA
  - sensor quality
  - baseline model
  - feature engineering
  - XGBoost/LightGBM availability check
  - FD001 final test prediction
  - loader FD001–FD004
  - condition clustering
  - condition-aware normalization
  - model comparison
  - final prediction
  - SaaS-ready JSON-like output

Tujuan Claude Code:
- **Jangan rebuild dari nol tanpa alasan.**
- Audit notebook dulu.
- Extract logic yang sudah benar menjadi reusable scripts/modules.
- Rapikan menjadi project VS Code yang bisa dijalankan step-by-step.
- Tetap pertahankan notebook sebagai experiment/reference.
- Buat pipeline bebas data leakage.

---

## 1. Important Rules

### 1.1 No Data Leakage

Wajib dipatuhi:

- Validation split harus **by engine / unit_number**, bukan random row.
- Scaler hanya boleh `fit` pada train split.
- Validation/test hanya boleh `transform`.
- Jangan fit preprocessing dari full train + validation sebelum evaluasi.
- Jangan pakai informasi masa depan untuk feature engineering.
- Rolling features harus causal:
  - hanya memakai cycle saat ini dan masa lalu
  - tidak boleh memakai cycle masa depan
- Test data hanya boleh memakai data yang tersedia di file `test_FDxxx.txt`.

### 1.2 RUL Labeling

Untuk train:

```python
RUL = max_cycle_per_engine - current_cycle
```

Optional experiment:
- RUL capping/clipping, misalnya 125 atau 130.
- Tapi clipping harus dijadikan eksperimen, bukan default sembarangan.
- Laporkan performa capped vs uncapped.

Untuk test:
- Ambil last observed cycle per engine dari `test_FDxxx.txt`.
- Ground truth RUL ada di `RUL_FDxxx.txt`.
- Pastikan jumlah RUL sama dengan jumlah test engine.

### 1.3 Dataset Subsets

| Subset | Train engines | Test engines | Operating Conditions | Fault Modes | Difficulty |
|---|---:|---:|---:|---:|---|
| FD001 | 100 | 100 | 1 | 1 | Easy |
| FD002 | 260 | 259 | 6 | 1 | Medium-hard |
| FD003 | 100 | 100 | 1 | 2 | Medium |
| FD004 | 248 | 249 | 6 | 2 | Hard |

FD002 dan FD004 perlu perhatian khusus karena punya 6 operating conditions.

---

## 2. Recommended VS Code Folder Structure

Claude Code harus membuat/merapikan struktur seperti ini:

```text
cmapss-rul-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── pyproject.toml                       # optional
│
├── data/
│   ├── raw/
│   │   └── CMAPSSData/
│   │       ├── train_FD001.txt
│   │       ├── test_FD001.txt
│   │       ├── RUL_FD001.txt
│   │       ├── train_FD002.txt
│   │       ├── test_FD002.txt
│   │       ├── RUL_FD002.txt
│   │       ├── train_FD003.txt
│   │       ├── test_FD003.txt
│   │       ├── RUL_FD003.txt
│   │       ├── train_FD004.txt
│   │       ├── test_FD004.txt
│   │       └── RUL_FD004.txt
│   ├── processed/                        # generated, gitignored
│   └── sample/                           # optional small sample
│
├── notebooks/
│   ├── archive/
│   │   └── NASA_C_MAPSS_RUL_Prediction_End_to_End_Baseline_Pipeline.ipynb
│   ├── 01_fd001_exploration.ipynb
│   ├── 02_model_comparison.ipynb
│   └── 03_saas_output_demo.ipynb
│
├── src/
│   └── cmapss_rul/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── labeling.py
│       ├── validation.py
│       ├── eda.py
│       ├── features.py
│       ├── preprocessing.py
│       ├── models.py
│       ├── evaluation.py
│       ├── inference.py
│       ├── risk.py
│       └── reporting.py
│
├── scripts/
│   ├── 00_check_environment.py
│   ├── 01_validate_dataset.py
│   ├── 02_run_fd001_baseline.py
│   ├── 03_run_all_subsets_comparison.py
│   ├── 04_train_final_models.py
│   └── 05_generate_saas_demo_outputs.py
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   ├── reports/
│   └── models/
│
├── docs/
│   ├── PROJECT_CONTEXT.md
│   ├── METHODOLOGY.md
│   ├── DATASET_NOTES.md
│   ├── MODELING_EXPERIMENTS.md
│   ├── LEAKAGE_CHECKLIST.md
│   ├── SAAS_PRODUCT_DIRECTION.md
│   └── EXECUTION_LOG.md
│
└── tests/
    ├── test_data_loader.py
    ├── test_labeling.py
    ├── test_features.py
    └── test_inference.py
```

---

## 3. Dependency Plan

Claude Code should create `requirements.txt`.

Recommended dependencies:

```txt
numpy
pandas
scikit-learn
matplotlib
joblib
jupyter
ipykernel
nbformat
```

Optional dependencies:

```txt
xgboost
lightgbm
seaborn
plotly
fastapi
uvicorn
pydantic
python-multipart
```

Important:
- If `xgboost` or `lightgbm` is unavailable, fallback to:
  - `RandomForestRegressor`
  - `HistGradientBoostingRegressor`
  - `GradientBoostingRegressor`

---

## 4. Task Execution Rules for Claude Code

Use this workflow for every task:

```text
1. CHECK
   - Periksa apakah file/folder/function sudah ada.
   - Kalau sudah ada dan benar, jangan rebuild.

2. DECIDE
   - Jika sudah ada dan berfungsi → improve/refactor saja.
   - Jika sudah ada tapi broken → fix.
   - Jika belum ada → build dari spec.

3. VERIFY
   - Jalankan script/test terkait.
   - Pastikan acceptance criteria pass.

4. REPORT
   - Update docs/EXECUTION_LOG.md:
     - task id
     - status
     - files changed
     - verification result
     - next step
```

---

## 5. Sprint Plan

## Sprint 0 — Repo Setup & Audit

### TASK 0.1 — Audit Existing Files

Goal:
- Cek isi folder project.
- Cari notebook existing.
- Pastikan dataset path sudah benar.

Expected input:
- Notebook existing:
  - `NASA_C_MAPSS_RUL_Prediction_End_to_End_Baseline_Pipeline.ipynb`
- Dataset local:
  - `data/raw/CMAPSSData/`

Acceptance Criteria:
- Claude Code bisa menyebutkan file yang ditemukan.
- Notebook lama dipindahkan/di-copy ke `notebooks/archive/`.
- Dataset tidak dimasukkan ke Git.
- `.gitignore` dibuat/diupdate.

---

### TASK 0.2 — Create Project Structure

Goal:
- Buat folder structure standar.

Acceptance Criteria:
- Semua folder utama ada:
  - `src/cmapss_rul`
  - `scripts`
  - `notebooks`
  - `outputs`
  - `docs`
  - `tests`
- Ada `README.md`.
- Ada `requirements.txt`.
- Ada `.env.example`.

---

### TASK 0.3 — Environment Check

Create:
- `scripts/00_check_environment.py`

Script harus print:
- Python version
- working directory
- package availability:
  - numpy
  - pandas
  - sklearn
  - matplotlib
  - xgboost optional
  - lightgbm optional
- whether `data/raw/CMAPSSData` exists

Acceptance Criteria:
- Script bisa dijalankan:
  ```bash
  python scripts/00_check_environment.py
  ```
- Tidak crash jika optional package belum ada.

---

## Sprint 1 — Dataset Loader & Validation

### TASK 1.1 — Create Config

Create:
- `src/cmapss_rul/config.py`

Must contain:
- `COLUMN_NAMES`
- `INDEX_COLS`
- `SETTING_COLS`
- `SENSOR_COLS`
- `FEATURE_COLS`
- `SUBSET_METADATA`
- default paths

Acceptance Criteria:
- Bisa import:
  ```python
  from cmapss_rul.config import COLUMN_NAMES, SENSOR_COLS, SUBSET_METADATA
  ```

---

### TASK 1.2 — Data Loader

Create:
- `src/cmapss_rul/data_loader.py`

Functions:
- `load_cmapss_subset(data_dir, subset)`
- `load_all_available_subsets(data_dir)`
- `prepare_test_last_cycle(test_df, rul_df)`

Rules:
- Read txt with whitespace separator.
- Use correct column names.
- RUL file one column only.
- Validate row/column counts.

Acceptance Criteria:
- FD001 can be loaded.
- Function returns:
  - train_df
  - test_df
  - rul_df
- Test last cycle dataframe has:
  - one row per test engine
  - true_RUL column

---

### TASK 1.3 — Dataset Validation

Create:
- `src/cmapss_rul/validation.py`
- `scripts/01_validate_dataset.py`

Checks:
- Missing values
- Number of columns = 26
- Engine count
- Cycle monotonicity per engine
- RUL count matches test engine count
- Sensor unique counts
- Low variance features

Acceptance Criteria:
- Running:
  ```bash
  python scripts/01_validate_dataset.py
  ```
  creates:
  - `outputs/reports/dataset_validation_summary.csv`
  - `outputs/reports/feature_quality_summary.csv`

---

## Sprint 2 — Labeling & EDA

### TASK 2.1 — RUL Labeling

Create:
- `src/cmapss_rul/labeling.py`

Functions:
- `add_rul_label(train_df, cap=None)`
- `validate_rul_label(train_labeled)`

Acceptance Criteria:
- Last cycle for each train engine has RUL = 0.
- RUL is non-negative.
- Optional cap works.

---

### TASK 2.2 — EDA Utilities

Create:
- `src/cmapss_rul/eda.py`

Functions:
- `summarize_cycles(df)`
- `summarize_rul(train_labeled)`
- `feature_quality(df)`
- `correlation_with_rul(train_labeled)`
- `early_late_sensor_difference(train_labeled)`

Acceptance Criteria:
- Outputs dataframe summaries.
- Does not mutate original dataframe unless documented.

---

## Sprint 3 — Feature Engineering

### TASK 3.1 — Sensor Drop Candidates

Create:
- `src/cmapss_rul/features.py`

Functions:
- `detect_constant_features(df, feature_cols)`
- `detect_low_variance_features(df, feature_cols, threshold)`
- `select_base_features(train_df, feature_cols, strategy)`

Acceptance Criteria:
- Can identify constant features such as settings/sensors with one unique value.
- Does not drop features silently; returns candidate list first.

---

### TASK 3.2 — Causal Rolling Features

In `features.py`, implement:
- `add_causal_rolling_features(df, sensor_cols, windows)`
- `add_slope_features(df, sensor_cols, windows)`
- `build_last_cycle_features(df)`

Rules:
- Rolling must be grouped by engine.
- Rolling must not use future cycles.
- Test transformation must only use test sequence.

Acceptance Criteria:
- Feature generation works on FD001 train and test.
- No NaN remains after fill policy.
- Feature columns are consistent between train and test.

---

### TASK 3.3 — Condition-Aware Features

For FD002 and FD004:
- Use operational setting 1–3.
- Implement optional condition clustering.
- Implement condition-wise normalization.

Create functions:
- `fit_condition_clusters(train_df, n_clusters=6)`
- `apply_condition_clusters(df, model)`
- `fit_condition_sensor_stats(train_df, sensor_cols, condition_col)`
- `apply_condition_normalization(df, stats, sensor_cols, condition_col)`

Rules:
- Fit cluster/scaling only on train split.
- Apply to validation/test.
- No test fitting.

Acceptance Criteria:
- FD002 and FD004 can add `condition` feature.
- Condition-normalized sensor columns are created.
- No leakage.

---

## Sprint 4 — Modeling

### TASK 4.1 — Split by Engine

Create:
- `src/cmapss_rul/preprocessing.py`

Functions:
- `split_by_engine(train_labeled, test_size, random_state)`
- `prepare_row_level_xy(df, feature_cols, target_col)`
- `prepare_pseudo_test_validation(df)`

Acceptance Criteria:
- Train and validation engine IDs do not overlap.
- Pseudo-test validation returns one last observed row per validation engine with true RUL.

---

### TASK 4.2 — Model Candidates

Create:
- `src/cmapss_rul/models.py`

Functions:
- `get_baseline_models(random_state)`
- `get_strong_models(random_state)`
- `clone_model(model)`
- `train_model(model, X_train, y_train)`

Models:
- Naive mean baseline
- Ridge
- Random Forest
- HistGradientBoosting
- XGBoost if available
- LightGBM if available

Acceptance Criteria:
- Works even if XGBoost/LightGBM not installed.
- All model names are stable strings.

---

### TASK 4.3 — Evaluation

Create:
- `src/cmapss_rul/evaluation.py`

Functions:
- `compute_regression_metrics(y_true, y_pred)`
- `nasa_score(y_true, y_pred)` optional
- `evaluate_model_on_row_level(...)`
- `evaluate_model_on_pseudo_test(...)`
- `create_comparison_table(...)`

Metrics:
- MAE
- RMSE
- NASA score optional

Acceptance Criteria:
- Evaluation returns dataframe.
- Predictions clipped to minimum 0 only after model output.
- Evaluation does not train/fallback silently.

---

### TASK 4.4 — Run FD001 Baseline Script

Create:
- `scripts/02_run_fd001_baseline.py`

Script flow:
1. Load FD001.
2. Add RUL label.
3. Validate sensor quality.
4. Split by engine.
5. Train baseline models.
6. Evaluate row-level and pseudo-test.
7. Save:
   - metrics CSV
   - predictions CSV
   - actual vs predicted figure
   - feature importance if available

Output:
- `outputs/metrics/fd001_baseline_metrics.csv`
- `outputs/predictions/fd001_validation_predictions.csv`
- `outputs/figures/fd001_actual_vs_predicted.png`

Acceptance Criteria:
- Script runs end-to-end.
- Metrics are printed and saved.
- No leakage in split/scaling.

---

### TASK 4.5 — Run All Subsets Comparison

Create:
- `scripts/03_run_all_subsets_comparison.py`

Script flow:
1. Load FD001–FD004 if available.
2. Add RUL labels.
3. Prepare subset-specific features.
4. Use condition-aware preprocessing for FD002/FD004.
5. Train candidate models.
6. Evaluate per subset.
7. Save comparison table.

Output:
- `outputs/metrics/all_subsets_model_comparison.csv`

Acceptance Criteria:
- Missing dataset file does not crash whole script; it should skip with warning.
- Comparison table includes:
  - subset
  - model
  - MAE
  - RMSE
  - condition_aware
  - feature_count

---

## Sprint 5 — Final Inference & Artifacts

### TASK 5.1 — Train Final Models

Create:
- `scripts/04_train_final_models.py`

Goal:
- Use best model per subset from comparison result.
- Train on full train data.
- Predict test last-cycle RUL.
- Evaluate against `RUL_FDxxx.txt`.
- Save model artifacts.

Output:
- `outputs/models/fd001_best_model.joblib`
- `outputs/models/fd002_best_model.joblib`
- `outputs/models/fd003_best_model.joblib`
- `outputs/models/fd004_best_model.joblib`
- `outputs/predictions/fdxxx_final_predictions.csv`
- `outputs/metrics/final_test_metrics.csv`

Acceptance Criteria:
- Each available subset has final prediction CSV.
- Metrics saved.
- Final model includes preprocessing artifacts if needed.

---

### TASK 5.2 — SaaS-Ready Output

Create:
- `src/cmapss_rul/risk.py`
- `src/cmapss_rul/inference.py`
- `scripts/05_generate_saas_demo_outputs.py`

Functions:
- `map_rul_to_health_score(predicted_rul)`
- `map_rul_to_risk_category(predicted_rul)`
- `build_engine_health_output(...)`
- `predict_engine_health(input_df, model_artifact)`

Output JSON-like structure:

```json
{
  "engine_id": 1,
  "subset": "FD001",
  "predicted_RUL": 87.4,
  "health_score": 72,
  "risk_category": "Medium",
  "confidence_note": "Prediction is based on simulated C-MAPSS data and should be used as decision-support only.",
  "top_sensor_warnings": [],
  "recommendation": "Monitor degradation trend and schedule follow-up inspection if RUL keeps decreasing."
}
```

Rules:
- Do not overclaim.
- Always include disclaimer:
  - simulation / decision-support only
  - not safety-critical
  - requires domain validation before real-world use

Output:
- `outputs/reports/saas_demo_outputs.json`
- `outputs/reports/saas_demo_outputs.csv`

Acceptance Criteria:
- Generates outputs for selected test engines.
- No safety-critical claims.
- Clear risk category.

---

## Sprint 6 — Documentation

### TASK 6.1 — README

Update `README.md` with:
- Project overview
- Dataset explanation
- Folder structure
- Setup instructions
- How to run scripts
- Current results
- SaaS prototype direction
- Limitations

### TASK 6.2 — Methodology

Create `docs/METHODOLOGY.md`:
- CRISP-DM framing:
  - Business Understanding
  - Data Understanding
  - Data Preparation
  - Modeling
  - Evaluation
  - Deployment Prototype
- RUL formula
- Leakage prevention
- Feature engineering
- Condition-aware preprocessing

### TASK 6.3 — Product Direction

Create `docs/SAAS_PRODUCT_DIRECTION.md`:
- Product name idea
- Target user
- MVP features
- SaaS modules
- Upload CSV flow
- Prediction API flow
- Risk score flow
- Report generation flow
- Warnings and limitations

### TASK 6.4 — Execution Log

Maintain `docs/EXECUTION_LOG.md`:
- Each completed task
- Files changed
- Errors fixed
- Metrics produced
- Next action

---

## 6. VS Code Workflow for User

### Step 1 — Create venv

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Python 3.11 is unavailable:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Put Dataset

Put raw files here:

```text
data/raw/CMAPSSData/
```

Do not commit raw dataset to GitHub.

### Step 3 — Run Checks

```bash
python scripts/00_check_environment.py
python scripts/01_validate_dataset.py
```

### Step 4 — Run Baseline

```bash
python scripts/02_run_fd001_baseline.py
```

### Step 5 — Run All Subsets

```bash
python scripts/03_run_all_subsets_comparison.py
```

### Step 6 — Train Final

```bash
python scripts/04_train_final_models.py
```

### Step 7 — Generate SaaS Demo

```bash
python scripts/05_generate_saas_demo_outputs.py
```

---

## 7. Important Gitignore

`.gitignore` should include:

```gitignore
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/

data/raw/
data/processed/

outputs/models/
outputs/predictions/
outputs/figures/
outputs/metrics/
outputs/reports/

.env
*.joblib
*.pkl
```

Optional:
- If you want to commit example results, create `outputs/sample/`.

---

## 8. Definition of Done

Project dianggap selesai jika:

1. VS Code project structure rapi.
2. Notebook lama tersimpan sebagai archive/reference.
3. Dataset loader bisa membaca FD001–FD004.
4. RUL label benar.
5. Validation split by engine.
6. Scaler/preprocessing tidak leakage.
7. FD001 baseline script berjalan.
8. All-subset comparison script berjalan.
9. Final model prediction CSV tersedia.
10. SaaS-ready JSON output tersedia.
11. README dan methodology docs tersedia.
12. Semua hasil disimpan di `outputs/`.
13. User bisa menjalankan project dari terminal, bukan cuma notebook.

---

## 9. Recommended First Claude Code Action

Claude Code harus mulai dari:

1. Audit repo.
2. Buat folder structure.
3. Copy/move notebook lama ke `notebooks/archive/`.
4. Buat requirements.
5. Buat script environment check.
6. Jalankan environment check.
7. Stop dan laporkan hasil.

Jangan langsung coding semua pipeline sebelum environment dan dataset path valid.

---

## 10. Communication Style

Saat melapor ke user, gunakan format:

```text
TASK DONE:
- Task ID:
- Files created/updated:
- Verification command:
- Result:
- Issue:
- Next recommended task:
```

If blocked:

```text
BLOCKED:
- Task ID:
- Reason:
- What I need from you:
- Suggested fix:
```

---

## 11. Caveats & Safe Product Positioning

This project must not claim:
- certified aircraft safety system
- real aviation maintenance replacement
- automatic maintenance decision-maker
- failure guarantee

Safe positioning:
- predictive maintenance simulation
- RUL analytics sandbox
- decision-support prototype
- portfolio/research project
- explainable ML demo based on C-MAPSS simulated data

Final SaaS narrative:
> “A predictive maintenance intelligence sandbox that converts turbofan sensor time-series into RUL estimates, risk categories, sensor insights, and maintenance-support reports. It is designed for simulation, training, and decision-support exploration, not as a certified aviation safety system.”
