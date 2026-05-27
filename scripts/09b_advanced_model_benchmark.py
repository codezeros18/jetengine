"""
09b_advanced_model_benchmark.py — Sprint 8.5: Advanced Model Benchmark.

Benchmarks LinearRegression, Lasso, ElasticNet, ExtraTrees, XGBoost, LightGBM,
CatBoost, and SimpleAverageEnsemble against the Sprint 8 baseline for FD001-FD004.

Requires cached cutoff feature files in outputs/features/.
If cache is missing, run first:
    python scripts/09_train_cutoff_models_all_fd.py

Run from the CMaps/ project root:
    python scripts/09b_advanced_model_benchmark.py
"""

import sys
import os
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from cmapss_rul.modeling import (
    MeanRegressor,
    SimpleEnsembleRegressor,
    get_model_input_columns,
    split_cutoff_dataset_by_engine,
    save_model_bundle,
    create_simple_ensemble,
    train_linear_regression_model,
    train_ridge_model,
    train_lasso_model,
    train_elasticnet_model,
    train_random_forest_model,
    train_extra_trees_model,
    train_hist_gradient_boosting_model,
    train_xgboost_model,
    train_lightgbm_model,
    train_catboost_model,
)
from cmapss_rul.evaluation import evaluate_predictions, create_prediction_dataframe
from cmapss_rul.data_loader import load_fd_dataset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEP          = "=" * 60
FD_LIST      = [(1, "FD001"), (2, "FD002"), (3, "FD003"), (4, "FD004")]
VAL_SIZE     = 0.2
RANDOM_STATE = 42
CAP          = 125
TARGETS      = [("RUL", "RUL"), ("RUL_clipped", "RUL_clipped")]

FEATURES_DIR    = "outputs/features"
REPORTS_DIR     = "outputs/reports"
MODELS_DIR      = "outputs/models"
PREDICTIONS_DIR = "outputs/predictions"

SPRINT8_PATH = "outputs/reports/all_fd_cutoff_model_comparison.csv"

# ---------------------------------------------------------------------------
# Model trainer registry
# ---------------------------------------------------------------------------

def _build_trainers(random_state: int) -> list[tuple]:
    """
    Return list of (name, trainer_fn) where trainer_fn(X, y) -> model | None.
    Optional models return None if the library is not installed.
    """
    rs = random_state
    return [
        ("MeanRegressor",        lambda X, y: _fit_mean(X, y)),
        ("LinearRegression",     lambda X, y: train_linear_regression_model(X, y)),
        ("Ridge",                lambda X, y: train_ridge_model(X, y)),
        ("Lasso",                lambda X, y: train_lasso_model(X, y)),
        ("ElasticNet",           lambda X, y: train_elasticnet_model(X, y)),
        ("RandomForest",         lambda X, y: train_random_forest_model(X, y, random_state=rs)),
        ("ExtraTrees",           lambda X, y: train_extra_trees_model(X, y, random_state=rs)),
        ("HistGradientBoosting", lambda X, y: train_hist_gradient_boosting_model(X, y, random_state=rs)),
        ("XGBoost",              lambda X, y: train_xgboost_model(X, y, random_state=rs)),
        ("LightGBM",             lambda X, y: train_lightgbm_model(X, y, random_state=rs)),
        ("CatBoost",             lambda X, y: train_catboost_model(X, y, random_state=rs)),
    ]


def _fit_mean(X, y):
    m = MeanRegressor()
    m.fit(X, y)
    return m


# ---------------------------------------------------------------------------
# Per-FD benchmark
# ---------------------------------------------------------------------------

def benchmark_fd(
    fd_number: int,
    fd_name: str,
    random_state: int,
) -> tuple[list[dict], list[dict]]:
    """
    Run the full advanced benchmark for one FD dataset.

    Returns (comparison_rows, diagnostic_rows).
    """
    print(f"\n{SEP}")
    print(f"  Benchmarking {fd_name} ...")
    print(SEP)

    # -- 1. Load cached features
    cache_cutoff = os.path.join(FEATURES_DIR, f"{fd_name}_cutoff_features.csv")
    cache_test   = os.path.join(FEATURES_DIR, f"{fd_name}_test_history_features.csv")

    if not os.path.isfile(cache_cutoff) or not os.path.isfile(cache_test):
        print(f"\n  [ERROR] Cached feature files not found for {fd_name}.")
        print("  Run first:  python scripts/09_train_cutoff_models_all_fd.py")
        sys.exit(1)

    t0 = time.time()
    cutoff_df    = pd.read_csv(cache_cutoff)
    test_feat_df = pd.read_csv(cache_test)
    for col in ["unit_number", "cutoff_cycle", "RUL", "RUL_clipped"]:
        if col in cutoff_df.columns:
            cutoff_df[col] = cutoff_df[col].astype(int)
    if "unit_number" in test_feat_df.columns:
        test_feat_df["unit_number"] = test_feat_df["unit_number"].astype(int)
    print(f"  Cache loaded in {time.time() - t0:.1f}s  "
          f"cutoff={cutoff_df.shape}  test={test_feat_df.shape}")

    # -- 2. Load RUL ground truth (diagnostic only — not used until after selection)
    _, _, rul_df = load_fd_dataset(fd_number)
    y_test_raw = rul_df["RUL"].to_numpy(dtype=np.float32)

    # -- 3. Engine-based split (same params as Sprint 8 for reproducibility)
    train_cut, val_cut = split_cutoff_dataset_by_engine(
        cutoff_df, val_size=VAL_SIZE, random_state=random_state
    )
    overlap = set(train_cut["unit_number"]) & set(val_cut["unit_number"])
    assert len(overlap) == 0, f"{fd_name}: engine overlap in split!"

    n_train_eng = train_cut["unit_number"].nunique()
    n_val_eng   = val_cut["unit_number"].nunique()
    print(f"  Split: train {len(train_cut)} rows / {n_train_eng} engines  |  "
          f"val {len(val_cut)} rows / {n_val_eng} engines  |  overlap={len(overlap)}")

    # -- 4. Feature columns and scaler
    model_feat_cols = get_model_input_columns(train_cut)
    test_feat_cols  = get_model_input_columns(test_feat_df)
    assert model_feat_cols == test_feat_cols, f"{fd_name}: train/test column mismatch"

    X_train_raw = train_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_val_raw   = val_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_test_raw  = test_feat_df[test_feat_cols].to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    scaler.fit(X_train_raw)
    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val   = scaler.transform(X_val_raw).astype(np.float32)
    X_test  = scaler.transform(X_test_raw).astype(np.float32)

    trainers = _build_trainers(random_state)

    comparison_rows: list[dict] = []
    diagnostic_rows: list[dict] = []

    for target_col, target_label in TARGETS:
        y_train = train_cut[target_col].to_numpy(dtype=np.float32)
        y_val   = val_cut[target_col].to_numpy(dtype=np.float32)

        print(f"\n  Target: {target_label}")

        # -- 5. Train all models and collect val predictions
        fitted_models:    dict = {}
        val_predictions:  dict = {}
        train_times:      dict = {}

        for name, trainer_fn in trainers:
            t0 = time.time()
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                model = trainer_fn(X_train, y_train)
            elapsed = round(time.time() - t0, 2)

            if model is None:
                print(f"    {name:<25} SKIPPED (not installed)")
                continue

            fitted_models[name]   = model
            val_predictions[name] = model.predict(X_val)
            train_times[name]     = elapsed

        # -- 6. Add ensemble (requires >= 2 strong models present)
        ens_pred = create_simple_ensemble(val_predictions)
        if ens_pred is not None:
            strong_present = [k for k in val_predictions
                              if k in {"RandomForest", "HistGradientBoosting",
                                       "XGBoost", "LightGBM", "CatBoost"}]
            try:
                ens_model = SimpleEnsembleRegressor(
                    {k: fitted_models[k] for k in strong_present}
                )
                fitted_models["SimpleEnsemble"]   = ens_model
                val_predictions["SimpleEnsemble"] = ens_pred
                train_times["SimpleEnsemble"]     = 0.0
            except ValueError:
                pass

        # -- 7. Evaluate on validation, collect rows
        best_rmse  = np.inf
        best_name  = ""
        best_model = None

        for name, y_pred in val_predictions.items():
            metrics = evaluate_predictions(y_val, y_pred)
            row = {
                "fd":           fd_name,
                "target":       target_label,
                "model":        name,
                "val_MAE":      round(metrics["MAE"],        2),
                "val_RMSE":     round(metrics["RMSE"],       2),
                "val_R2":       round(metrics["R2"],         4),
                "val_NASA":     round(metrics["NASA_score"], 1),
                "train_time_s": train_times.get(name, 0.0),
                "train_rows":   len(train_cut),
                "val_rows":     len(val_cut),
                "n_features":   len(model_feat_cols),
            }
            comparison_rows.append(row)

            skip_from_best = {"MeanRegressor"}
            if name not in skip_from_best and metrics["RMSE"] < best_rmse:
                best_rmse  = metrics["RMSE"]
                best_name  = name
                best_model = fitted_models[name]

        print(f"    Best: {best_name:<25} val RMSE={best_rmse:.2f}")

        # -- 8. Save best bundle
        bundle_path = os.path.join(
            MODELS_DIR, f"best_advanced_{fd_name}_{target_label}_model.joblib"
        )
        save_model_bundle(
            path=bundle_path,
            model=best_model,
            scaler=scaler,
            feature_columns=model_feat_cols,
            metadata={
                "fd": fd_name, "target": target_label,
                "model_name": best_name,
                "val_RMSE": round(best_rmse, 2),
                "sprint": "8.5",
                "n_features": len(model_feat_cols),
            },
        )

        # Save val predictions
        val_pred_df = create_prediction_dataframe(
            unit_numbers = val_cut["unit_number"].values,
            y_true       = y_val,
            y_pred       = val_predictions[best_name],
            extra_cols   = {"cutoff_cycle": val_cut["cutoff_cycle"].values},
        )
        val_pred_df.to_csv(
            os.path.join(PREDICTIONS_DIR,
                         f"{fd_name}_advanced_val_predictions_{target_label}.csv"),
            index=False,
        )

        # -- 9. Test diagnostic (after model selection — test RUL never seen before)
        y_test_pred = best_model.predict(X_test)

        m_raw = evaluate_predictions(y_test_raw, y_test_pred)
        diagnostic_rows.append({
            "fd": fd_name, "target": target_label, "model": best_name,
            "eval_against": "raw_test_RUL",
            "MAE":  round(m_raw["MAE"],        2),
            "RMSE": round(m_raw["RMSE"],        2),
            "R2":   round(m_raw["R2"],          4),
            "NASA": round(m_raw["NASA_score"],  1),
        })

        if target_label == "RUL_clipped":
            y_test_clipped = np.clip(y_test_raw, None, CAP)
            m_clip = evaluate_predictions(y_test_clipped, y_test_pred)
            diagnostic_rows.append({
                "fd": fd_name, "target": target_label, "model": best_name,
                "eval_against": "clipped_test_RUL",
                "MAE":  round(m_clip["MAE"],       2),
                "RMSE": round(m_clip["RMSE"],       2),
                "R2":   round(m_clip["R2"],         4),
                "NASA": round(m_clip["NASA_score"], 1),
            })

        # Save test predictions
        test_pred_df = create_prediction_dataframe(
            unit_numbers = test_feat_df["unit_number"].values,
            y_true       = y_test_raw,
            y_pred       = y_test_pred,
            extra_cols   = {"current_cycle": test_feat_df["current_cycle"].values},
        )
        test_pred_df.to_csv(
            os.path.join(PREDICTIONS_DIR,
                         f"{fd_name}_advanced_test_predictions_{target_label}.csv"),
            index=False,
        )

        # Print full validation table for this target
        comp_sub = pd.DataFrame(comparison_rows)
        comp_sub = comp_sub[
            (comp_sub["fd"] == fd_name) & (comp_sub["target"] == target_label)
        ].sort_values("val_RMSE")
        print(f"\n  Validation ({target_label}) — ranked by RMSE:")
        for _, row in comp_sub.iterrows():
            print(f"    {row['model']:<25}  RMSE={row['val_RMSE']:7.2f}  "
                  f"MAE={row['val_MAE']:7.2f}  R2={row['val_R2']:6.3f}  "
                  f"time={row['train_time_s']:6.1f}s")

    return comparison_rows, diagnostic_rows


# ---------------------------------------------------------------------------
# Sprint 8 vs 8.5 comparison
# ---------------------------------------------------------------------------

def print_sprint_comparison(
    all_comparison: list[dict],
    sprint8_path: str,
) -> None:
    """Print a side-by-side comparison of Sprint 8 and Sprint 8.5 best models."""
    print(f"\n{SEP}")
    print("  SPRINT 8 vs SPRINT 8.5 — BEST MODEL COMPARISON")
    print(SEP)

    if not os.path.isfile(sprint8_path):
        print("  [WARN] Sprint 8 comparison file not found — skipping comparison.")
        return

    s8_df = pd.read_csv(sprint8_path)
    s8_best = (
        s8_df[s8_df["model"] != "MeanRegressor"]
        .sort_values("val_RMSE")
        .groupby(["fd", "target"])
        .first()
        .reset_index()[["fd", "target", "model", "val_RMSE"]]
        .rename(columns={"model": "s8_model", "val_RMSE": "s8_RMSE"})
    )

    s85_df = pd.DataFrame(all_comparison)
    s85_best = (
        s85_df[s85_df["model"] != "MeanRegressor"]
        .sort_values("val_RMSE")
        .groupby(["fd", "target"])
        .first()
        .reset_index()[["fd", "target", "model", "val_RMSE"]]
        .rename(columns={"model": "s85_model", "val_RMSE": "s85_RMSE"})
    )

    merged = s8_best.merge(s85_best, on=["fd", "target"])
    merged["improvement"] = merged["s8_RMSE"] - merged["s85_RMSE"]
    merged["pct_improve"]  = (merged["improvement"] / merged["s8_RMSE"] * 100).round(1)

    print(f"\n  {'FD':<6} {'Target':<13} {'Sprint8 Model':<25} {'S8 RMSE':>8}  "
          f"{'Sprint8.5 Model':<25} {'S8.5 RMSE':>9}  {'Improve':>8}  {'%':>6}")
    print(f"  {'-'*5} {'-'*12} {'-'*24} {'-'*8}  {'-'*24} {'-'*9}  {'-'*8}  {'-'*6}")
    for _, row in merged.iterrows():
        flag = " <-- BETTER" if row["improvement"] > 0 else ""
        print(f"  {row['fd']:<6} {row['target']:<13} {row['s8_model']:<25} {row['s8_RMSE']:>8.2f}  "
              f"{row['s85_model']:<25} {row['s85_RMSE']:>9.2f}  "
              f"{row['improvement']:>+8.2f}  {row['pct_improve']:>5.1f}%{flag}")

    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- Sprint 8.5: Advanced Model Benchmark")
    print(SEP)
    print(f"  config: val_size={VAL_SIZE}  cap={CAP}  random_state={RANDOM_STATE}")
    print(f"  features: {FEATURES_DIR}")

    for d in [REPORTS_DIR, MODELS_DIR, PREDICTIONS_DIR]:
        os.makedirs(d, exist_ok=True)

    all_comparison:  list[dict] = []
    all_diagnostics: list[dict] = []
    wall_start = time.time()
    all_passed = True

    for fd_number, fd_name in FD_LIST:
        t0 = time.time()
        try:
            comp_rows, diag_rows = benchmark_fd(fd_number, fd_name, RANDOM_STATE)
            all_comparison.extend(comp_rows)
            all_diagnostics.extend(diag_rows)
            print(f"\n  [PASS] {fd_name}  ({time.time() - t0:.1f}s)")
        except Exception as exc:
            import traceback
            print(f"\n  [FAIL] {fd_name}: {exc}")
            traceback.print_exc()
            all_passed = False

    # -- Save combined reports
    print(f"\n{SEP}")
    print("  Saving combined reports ...")

    bench_path = os.path.join(REPORTS_DIR, "advanced_model_benchmark_all_fd.csv")
    pd.DataFrame(all_comparison).sort_values(
        ["fd", "target", "val_RMSE"]
    ).to_csv(bench_path, index=False)
    print(f"  Benchmark report       -> {bench_path}")

    comp_df = pd.DataFrame(all_comparison)
    best_summary = (
        comp_df[comp_df["model"] != "MeanRegressor"]
        .sort_values("val_RMSE")
        .groupby(["fd", "target"])
        .first()
        .reset_index()
    )
    best_path = os.path.join(REPORTS_DIR, "advanced_model_best_summary.csv")
    best_summary.to_csv(best_path, index=False)
    print(f"  Best summary report    -> {best_path}")

    diag_path = os.path.join(REPORTS_DIR, "advanced_model_test_diagnostic_metrics.csv")
    pd.DataFrame(all_diagnostics).to_csv(diag_path, index=False)
    print(f"  Diagnostic report      -> {diag_path}")

    # -- Best models summary table
    print(f"\n{SEP}")
    print("  SPRINT 8.5 BEST MODEL PER FD + TARGET (by val RMSE)")
    print(SEP)
    for _, row in best_summary.iterrows():
        print(f"  {row['fd']} | {row['target']:<12} | "
              f"{row['model']:<25} | "
              f"RMSE={row['val_RMSE']:.2f}  MAE={row['val_MAE']:.2f}  R2={row['val_R2']:.3f}")

    # -- Test diagnostic summary
    diag_df = pd.DataFrame(all_diagnostics)
    raw_diag = diag_df[diag_df["eval_against"] == "raw_test_RUL"]
    print(f"\n{SEP}")
    print("  TEST DIAGNOSTIC — raw test RUL (diagnostic only)")
    print(SEP)
    for _, row in raw_diag.iterrows():
        print(f"  {row['fd']} | {row['target']:<12} | "
              f"{row['model']:<25} | "
              f"RMSE={row['RMSE']:.2f}  MAE={row['MAE']:.2f}  "
              f"R2={row['R2']:.3f}  NASA={row['NASA']:.1f}")

    # -- Sprint 8 vs 8.5 comparison
    print_sprint_comparison(all_comparison, SPRINT8_PATH)

    total_elapsed = time.time() - wall_start
    print(f"\n{SEP}")
    if all_passed:
        print(f"  Sprint 8.5 complete. Total time: {total_elapsed:.1f}s")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
