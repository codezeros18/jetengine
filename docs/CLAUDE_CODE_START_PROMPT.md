# Claude Code Start Prompt — NASA C-MAPSS RUL Prediction VS Code Migration

You are Claude Code working inside my VS Code project.

## Context

I am migrating my NASA C-MAPSS RUL Prediction project from Colab/Jupyter into a clean VS Code project.

Current notebook reference:
- `NASA_C_MAPSS_RUL_Prediction_End_to_End_Baseline_Pipeline.ipynb`

This notebook already contains an end-to-end baseline pipeline with:
- environment setup
- FD001 loading
- RUL label creation
- EDA
- sensor quality analysis
- train/validation split by engine
- baseline models
- feature engineering
- XGBoost/LightGBM availability check
- strong model comparison
- FD001 final prediction
- FD001–FD004 loader
- condition clustering
- condition-aware normalization
- all-subset model comparison
- final inference
- SaaS-ready JSON-like output

I want you to convert this into a proper VS Code project with reusable scripts/modules.

## Very Important Rules

Do not blindly rebuild everything.
Use this workflow:

1. CHECK  
   Inspect whether files/functions already exist.

2. DECIDE  
   - If existing and working → improve/refactor.
   - If existing but broken → fix.
   - If missing → build from spec.

3. VERIFY  
   Run the relevant script/test before marking task done.

4. REPORT  
   Update `docs/EXECUTION_LOG.md`.

## Data Leakage Rules

Strictly avoid leakage:

- Split validation by `unit_number`, not random rows.
- Fit scalers/preprocessors only on train split.
- Transform validation/test using train-fitted objects.
- Do not fit anything on test data.
- Rolling features must be causal and grouped by engine.
- Test features must use only available test sequence.

RUL label:
```python
RUL = max_cycle_per_engine - current_cycle
```

Test RUL:
- Use last observed cycle per engine from `test_FDxxx.txt`.
- Ground truth is in `RUL_FDxxx.txt`.

## Target Folder Structure

Create/repair this structure:

```text
cmapss-rul-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/
│   ├── raw/CMAPSSData/
│   ├── processed/
│   └── sample/
├── notebooks/
│   ├── archive/
│   ├── 01_fd001_exploration.ipynb
│   ├── 02_model_comparison.ipynb
│   └── 03_saas_output_demo.ipynb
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
├── scripts/
│   ├── 00_check_environment.py
│   ├── 01_validate_dataset.py
│   ├── 02_run_fd001_baseline.py
│   ├── 03_run_all_subsets_comparison.py
│   ├── 04_train_final_models.py
│   └── 05_generate_saas_demo_outputs.py
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   ├── reports/
│   └── models/
├── docs/
│   ├── PROJECT_CONTEXT.md
│   ├── METHODOLOGY.md
│   ├── DATASET_NOTES.md
│   ├── MODELING_EXPERIMENTS.md
│   ├── LEAKAGE_CHECKLIST.md
│   ├── SAAS_PRODUCT_DIRECTION.md
│   └── EXECUTION_LOG.md
└── tests/
```

## First Execution Scope

Start only with Sprint 0.

### Sprint 0 Tasks

#### TASK 0.1 — Audit Existing Repo

- List current files/folders.
- Find the notebook:
  - `NASA_C_MAPSS_RUL_Prediction_End_to_End_Baseline_Pipeline.ipynb`
- Move/copy it to:
  - `notebooks/archive/`
- Do not delete the original unless explicitly safe.
- Check whether `data/raw/CMAPSSData/` exists.
- Check whether any dataset files exist:
  - train_FD001.txt
  - test_FD001.txt
  - RUL_FD001.txt
  - train_FD002.txt
  - test_FD002.txt
  - RUL_FD002.txt
  - train_FD003.txt
  - test_FD003.txt
  - RUL_FD003.txt
  - train_FD004.txt
  - test_FD004.txt
  - RUL_FD004.txt

#### TASK 0.2 — Create Project Structure

Create folders:
- `src/cmapss_rul`
- `scripts`
- `notebooks/archive`
- `outputs/figures`
- `outputs/metrics`
- `outputs/predictions`
- `outputs/reports`
- `outputs/models`
- `docs`
- `tests`
- `data/raw/CMAPSSData`
- `data/processed`
- `data/sample`

Create files:
- `README.md`
- `requirements.txt`
- `.gitignore`
- `.env.example`
- `src/cmapss_rul/__init__.py`
- `docs/EXECUTION_LOG.md`

#### TASK 0.3 — Environment Check Script

Create:
- `scripts/00_check_environment.py`

It must print:
- Python version
- current working directory
- whether each folder exists
- package availability:
  - numpy
  - pandas
  - sklearn
  - matplotlib
  - joblib
  - xgboost optional
  - lightgbm optional
- whether dataset directory exists
- which FD files are found/missing

The script must not crash if optional packages are missing.

## Verification Commands

After Sprint 0, run:

```bash
python scripts/00_check_environment.py
```

## Reporting Format

After finishing Sprint 0, report:

```text
TASK DONE:
- Completed:
- Files created/updated:
- Verification command:
- Verification result:
- Missing dataset files, if any:
- Next recommended task:
```

Do not proceed to Sprint 1 until I approve or send the output of the environment check.
