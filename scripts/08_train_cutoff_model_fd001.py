"""
08_train_cutoff_model_fd001.py — Train and evaluate cutoff-based RUL models for FD001.
Run from the CMaps/ project root:
    python scripts/08_train_cutoff_model_fd001.py
"""

import sys
import os
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmapss_rul.data_loader   import load_fd_dataset
from cmapss_rul.preprocessing import add_train_rul, fit_scaler, transform_with_scaler
from cmapss_rul.features import (
    get_drop_candidates_for_fd,
    select_feature_columns,
    build_cutoff_feature_dataset,
    build_test_history_feature_dataset,
)
from cmapss_rul.modeling import (
    get_model_input_columns,
    split_cutoff_dataset_by_engine,
    train_cutoff_models,
    save_model_bundle,
    load_model_bundle,
)
from cmapss_rul.evaluation import evaluate_predictions, create_prediction_dataframe

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEP          = "=" * 60
FD_NUMBER    = 1
FD_TAG       = "FD001"
MIN_CYCLE    = 30
STEP         = 10
CAP          = 125
WINDOWS      = [5, 10, 20]
VAL_SIZE     = 0.2
RANDOM_STATE = 42
TARGETS      = [("RUL", "RUL"), ("RUL_clipped", "RUL_clipped")]

REPORTS_DIR     = "outputs/reports"
MODELS_DIR      = "outputs/models"
PREDICTIONS_DIR = "outputs/predictions"
FIGURES_DIR     = "outputs/figures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_metrics(name: str, m: dict) -> None:
    print(f"    {name:<25}  MAE={m['MAE']:7.2f}  RMSE={m['RMSE']:7.2f}  "
          f"R2={m['R2']:6.3f}  NASA={m['NASA_score']:12.1f}")


def _save_val_plot(tag: str, target_label: str, model_name: str,
                   y_true: np.ndarray, y_pred: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{tag} Cutoff | {target_label} | {model_name}", fontsize=11)

    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect")
    ax.set_xlabel("Actual RUL"); ax.set_ylabel("Predicted RUL")
    ax.set_title("Val: Actual vs Predicted"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.hist(y_pred - y_true, bins=40, color="coral", edgecolor="white")
    ax.axvline(0, color="black", lw=1, linestyle="--")
    ax.set_xlabel("Residual (pred - actual)"); ax.set_ylabel("Count")
    ax.set_title("Val: Residual Distribution")

    plt.tight_layout()
    fname = f"{tag}_cutoff_{target_label}_{model_name.replace(' ', '_')}_val.png"
    plt.savefig(os.path.join(FIGURES_DIR, fname), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(SEP)
    print(f"  NASA C-MAPSS -- Sprint 7: Cutoff Model Training ({FD_TAG})")
    print(SEP)

    for d in [REPORTS_DIR, MODELS_DIR, PREDICTIONS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------------ load
    print(f"\n[1] Loading {FD_TAG}...")
    train_raw, test_df, rul_df = load_fd_dataset(FD_NUMBER)
    train_df = add_train_rul(train_raw)

    # --------------------------------------------------------- feature select
    print("[2] Feature selection...")
    drop_cols    = get_drop_candidates_for_fd(FD_TAG)
    feature_cols = select_feature_columns(train_df, include_settings=True,
                                          drop_columns=drop_cols)
    print(f"    Dropped ({len(drop_cols)}): {drop_cols}")
    print(f"    Selected ({len(feature_cols)} raw sensor/setting columns)")

    # -------------------------------------------- build cutoff feature dataset
    print(f"\n[3] Building cutoff feature dataset (step={STEP}, windows={WINDOWS})...")
    t0 = time.time()
    cutoff_df = build_cutoff_feature_dataset(
        train_df, feature_cols,
        min_cycle=MIN_CYCLE, step=STEP, cap=CAP, windows=WINDOWS,
    )
    print(f"    Done in {time.time() - t0:.1f}s  |  shape={cutoff_df.shape}")

    # ------------------------------------------ build test history features
    print("[4] Building test history features...")
    t0 = time.time()
    test_feat_df = build_test_history_feature_dataset(test_df, feature_cols,
                                                      windows=WINDOWS)
    print(f"    Done in {time.time() - t0:.1f}s  |  shape={test_feat_df.shape}")

    # --------------------------------------------- engine-based split
    print("\n[5] Splitting cutoff dataset by engine...")
    train_cut, val_cut = split_cutoff_dataset_by_engine(
        cutoff_df, val_size=VAL_SIZE, random_state=RANDOM_STATE
    )
    n_train_eng = train_cut["unit_number"].nunique()
    n_val_eng   = val_cut["unit_number"].nunique()
    overlap     = set(train_cut["unit_number"]) & set(val_cut["unit_number"])
    print(f"    Train cutoff rows : {len(train_cut)}  ({n_train_eng} engines)")
    print(f"    Val   cutoff rows : {len(val_cut)}  ({n_val_eng} engines)")
    print(f"    Engine overlap    : {len(overlap)}  (must be 0)")

    # --------------------------------------------------------- validations
    print("\n[6] Validation checks...")
    assert len(overlap) == 0, f"Engine overlap: {overlap}"
    print("    [OK] No engine overlap between train and val splits")

    model_feat_cols = get_model_input_columns(train_cut)
    leakage = [c for c in model_feat_cols if c in
               {"unit_number", "cutoff_cycle", "max_cycle", "RUL", "RUL_clipped"}]
    assert not leakage, f"Leakage columns in model features: {leakage}"
    print(f"    [OK] No leakage columns in model features ({len(model_feat_cols)} features)")

    assert "max_cycle" not in cutoff_df.columns, "max_cycle found in cutoff dataset!"
    print("    [OK] max_cycle not in cutoff feature dataset")

    assert cutoff_df.isnull().sum().sum() == 0, "NaN in cutoff dataset!"
    assert test_feat_df.isnull().sum().sum() == 0, "NaN in test features!"
    print("    [OK] NaN count = 0 in both datasets")

    # Verify test feature columns match training feature columns
    test_feat_cols = get_model_input_columns(test_feat_df)
    assert test_feat_cols == model_feat_cols, (
        "Test feature columns do not match training feature columns!\n"
        f"Extras in test:  {set(test_feat_cols) - set(model_feat_cols)}\n"
        f"Missing in test: {set(model_feat_cols) - set(test_feat_cols)}"
    )
    print(f"    [OK] Test feature columns match training ({len(test_feat_cols)} cols)")

    # --------------------------------------------------------- fit scaler
    print("\n[7] Fitting StandardScaler on train cutoff features only...")
    X_train_raw = train_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_val_raw   = val_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_test_raw  = test_feat_df[test_feat_cols].to_numpy(dtype=np.float32)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train_raw)

    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val   = scaler.transform(X_val_raw).astype(np.float32)
    X_test  = scaler.transform(X_test_raw).astype(np.float32)
    print(f"    X_train: {X_train.shape}  |  X_val: {X_val.shape}  |  X_test: {X_test.shape}")

    # ----------------------------------------------- per-target experiments
    all_comparison_rows = []

    for target_col, target_label in TARGETS:
        print(f"\n{SEP}")
        print(f"  TARGET: {target_label}")
        print(SEP)

        y_train = train_cut[target_col].to_numpy(dtype=np.float32)
        y_val   = val_cut[target_col].to_numpy(dtype=np.float32)

        print(f"\n  Training models...")
        t0 = time.time()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted_models = train_cutoff_models(X_train, y_train,
                                                random_state=RANDOM_STATE)
        print(f"  Done in {time.time() - t0:.1f}s  |  "
              f"Models: {list(fitted_models.keys())}")

        print(f"\n  Validation results:")
        target_rows = []
        best_rmse   = np.inf
        best_name   = ""
        best_model  = None
        best_y_pred = None

        for model_name, model in fitted_models.items():
            y_pred  = model.predict(X_val)
            metrics = evaluate_predictions(y_val, y_pred)
            _print_metrics(model_name, metrics)

            row = {
                "fd":         FD_TAG,
                "target":     target_label,
                "model":      model_name,
                "val_MAE":    round(metrics["MAE"], 2),
                "val_RMSE":   round(metrics["RMSE"], 2),
                "val_R2":     round(metrics["R2"], 4),
                "val_NASA":   round(metrics["NASA_score"], 1),
                "train_rows": len(train_cut),
                "val_rows":   len(val_cut),
                "n_features": len(model_feat_cols),
            }
            target_rows.append(row)
            all_comparison_rows.append(row)

            if model_name != "MeanRegressor" and metrics["RMSE"] < best_rmse:
                best_rmse   = metrics["RMSE"]
                best_name   = model_name
                best_model  = model
                best_y_pred = y_pred.copy()

        # Ranked summary
        print(f"\n  Ranked by val RMSE ({target_label}):")
        for r in sorted(target_rows, key=lambda x: x["val_RMSE"]):
            print(f"    {r['model']:<25}  RMSE={r['val_RMSE']:.2f}  "
                  f"MAE={r['val_MAE']:.2f}  R2={r['val_R2']:.3f}  "
                  f"NASA={r['val_NASA']:.0f}")

        print(f"\n  Best model by val RMSE: {best_name} (RMSE={best_rmse:.2f})")

        # ----------------------------------------- save best model bundle
        bundle_path = os.path.join(
            MODELS_DIR, f"best_{FD_TAG}_cutoff_{target_label}_model.joblib"
        )
        save_model_bundle(
            path=bundle_path,
            model=best_model,
            scaler=scaler,
            feature_columns=model_feat_cols,
            metadata={
                "fd": FD_TAG, "target": target_label,
                "model_name": best_name,
                "val_RMSE": round(best_rmse, 2),
                "n_features": len(model_feat_cols),
                "min_cycle": MIN_CYCLE, "step": STEP,
                "cap": CAP, "windows": WINDOWS,
            },
        )
        print(f"  Model bundle saved -> {bundle_path}")

        # ------------------------------------ save validation predictions
        val_pred_df = create_prediction_dataframe(
            unit_numbers = val_cut["unit_number"].values,
            y_true       = y_val,
            y_pred       = best_y_pred,
            extra_cols   = {"cutoff_cycle": val_cut["cutoff_cycle"].values},
        )
        val_pred_path = os.path.join(
            PREDICTIONS_DIR, f"{FD_TAG}_cutoff_validation_predictions_{target_label}.csv"
        )
        val_pred_df.to_csv(val_pred_path, index=False)
        print(f"  Val predictions saved -> {val_pred_path}")

        # ------------------------------------ save validation scatter plot
        _save_val_plot(FD_TAG, target_label, best_name, y_val, best_y_pred)
        print(f"  Val plot saved -> outputs/figures/")

        # ==================================================== test diagnostic
        print(f"\n  [DIAGNOSTIC ONLY] Test set evaluation — "
              f"test RUL NOT used for model selection")

        # Load bundle to confirm save/load round-trip works
        bundle   = load_model_bundle(bundle_path)
        t_model  = bundle["model"]
        t_scaler = bundle["scaler"]
        t_cols   = bundle["feature_columns"]

        X_test_b = t_scaler.transform(
            test_feat_df[t_cols].to_numpy(dtype=np.float32)
        )
        y_test_pred = t_model.predict(X_test_b)

        # Ground-truth test RUL (for diagnostics only)
        y_test_true_raw = rul_df["RUL"].to_numpy(dtype=np.float32)

        # Evaluate against raw test RUL
        m_raw = evaluate_predictions(y_test_true_raw, y_test_pred)
        print(f"    vs raw test RUL   :  "
              f"MAE={m_raw['MAE']:.2f}  RMSE={m_raw['RMSE']:.2f}  "
              f"R2={m_raw['R2']:.3f}  NASA={m_raw['NASA_score']:.1f}")

        # If predicting clipped target, also evaluate vs clipped test RUL
        diag_rows = [{
            "fd": FD_TAG, "target": target_label, "model": best_name,
            "eval_against": "raw_test_RUL",
            "MAE":  round(m_raw["MAE"], 2), "RMSE": round(m_raw["RMSE"], 2),
            "R2":   round(m_raw["R2"], 4),  "NASA": round(m_raw["NASA_score"], 1),
        }]

        if target_label == "RUL_clipped":
            y_test_true_clipped = np.clip(y_test_true_raw, None, CAP)
            m_clipped = evaluate_predictions(y_test_true_clipped, y_test_pred)
            print(f"    vs clipped test RUL:  "
                  f"MAE={m_clipped['MAE']:.2f}  RMSE={m_clipped['RMSE']:.2f}  "
                  f"R2={m_clipped['R2']:.3f}  NASA={m_clipped['NASA_score']:.1f}")
            diag_rows.append({
                "fd": FD_TAG, "target": target_label, "model": best_name,
                "eval_against": "clipped_test_RUL",
                "MAE":  round(m_clipped["MAE"], 2), "RMSE": round(m_clipped["RMSE"], 2),
                "R2":   round(m_clipped["R2"], 4),  "NASA": round(m_clipped["NASA_score"], 1),
            })

        # Save test diagnostic predictions
        test_pred_df = create_prediction_dataframe(
            unit_numbers = test_feat_df["unit_number"].values,
            y_true       = y_test_true_raw,
            y_pred       = y_test_pred,
            extra_cols   = {"current_cycle": test_feat_df["current_cycle"].values},
        )
        test_pred_path = os.path.join(
            PREDICTIONS_DIR, f"{FD_TAG}_test_predictions_cutoff_{target_label}.csv"
        )
        test_pred_df.to_csv(test_pred_path, index=False)
        print(f"    Test predictions saved -> {test_pred_path}")

        # Save diagnostic metrics
        diag_path = os.path.join(
            REPORTS_DIR, f"{FD_TAG}_cutoff_test_diagnostic_metrics_{target_label}.csv"
        )
        pd.DataFrame(diag_rows).to_csv(diag_path, index=False)
        print(f"    Diagnostic metrics saved -> {diag_path}")

    # ------------------------------------------- save model comparison CSV
    comp_path = os.path.join(REPORTS_DIR, f"{FD_TAG}_cutoff_model_comparison.csv")
    pd.DataFrame(all_comparison_rows).sort_values(
        ["target", "val_RMSE"]
    ).to_csv(comp_path, index=False)
    print(f"\n  Model comparison saved -> {comp_path}")

    # ---------------------------------------------------------------- final
    print(f"\n{SEP}")
    print(f"  Sprint 7 ({FD_TAG}) complete.")
    print(f"  Cutoff samples used  : {len(cutoff_df)} train+val")
    print(f"  Model input features : {len(model_feat_cols)}")
    print(f"  Test engines scored  : {len(test_feat_df)} (diagnostic only)")
    print(SEP)


if __name__ == "__main__":
    main()
