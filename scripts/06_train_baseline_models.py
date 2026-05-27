"""
06_train_baseline_models.py — Train and compare baseline RUL models for FD001-FD004.
Writes outputs/reports/baseline_model_comparison.csv and validation plots.
Run from the CMaps/ project root:
    python scripts/06_train_baseline_models.py
"""

import sys
import os
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe on all OS
import matplotlib.pyplot as plt

from cmapss_rul.data_loader   import load_fd_dataset
from cmapss_rul.preprocessing import (
    add_train_rul, add_clipped_rul,
    split_by_engine, validate_no_engine_overlap,
    fit_scaler, transform_with_scaler, prepare_xy,
)
from cmapss_rul.features import (
    get_drop_candidates_for_fd, select_feature_columns, validate_feature_columns,
)
from cmapss_rul.modeling import (
    MeanRegressor,
    train_ridge_model,
    train_random_forest_model,
    train_hist_gradient_boosting_model,
    train_xgboost_model_optional,
    fit_and_evaluate_model,
)

SEP         = "=" * 60
REPORTS_DIR = "outputs/reports"
FIGURES_DIR = "outputs/figures"
VAL_SIZE    = 0.2
RUL_CAP     = 125
TARGETS     = [("RUL", "RUL"), ("RUL_clipped", "RUL_clipped")]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_models() -> list[tuple[str, object]]:
    """Return list of (name, unfitted model) pairs."""
    models = [
        ("MeanRegressor",           MeanRegressor()),
        ("Ridge",                   None),           # built after y is known
        ("RandomForest",            None),
        ("HistGradientBoosting",    None),
        ("XGBoost",                 None),
    ]
    return models


def _save_plots(tag: str, target_label: str,
                model_name: str, y_val: np.ndarray, y_pred: np.ndarray) -> None:
    """Save actual-vs-predicted scatter and residual histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{tag} | {target_label} | {model_name}", fontsize=11)

    # scatter
    ax = axes[0]
    ax.scatter(y_val, y_pred, alpha=0.25, s=8, color="steelblue")
    lo, hi = min(y_val.min(), y_pred.min()), max(y_val.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect")
    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title("Actual vs Predicted")
    ax.legend(fontsize=8)

    # residuals
    residuals = y_pred - y_val
    ax = axes[1]
    ax.hist(residuals, bins=40, color="coral", edgecolor="white")
    ax.axvline(0, color="black", lw=1, linestyle="--")
    ax.set_xlabel("Residual (pred - actual)")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution")

    plt.tight_layout()
    safe_name = model_name.replace(" ", "_")
    fname = f"{tag}_{target_label}_{safe_name}.png"
    plt.savefig(os.path.join(FIGURES_DIR, fname), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-FD pipeline
# ---------------------------------------------------------------------------

def run_fd(fd_number: int, all_results: list) -> None:
    tag = f"FD{fd_number:03d}"
    print(f"\n{SEP}")
    print(f"  {tag} — Baseline Modeling")
    print(SEP)

    # --- load & label ---
    train_raw, _, _ = load_fd_dataset(fd_number)
    train_df = add_train_rul(train_raw)
    train_df = add_clipped_rul(train_df, cap=RUL_CAP)

    # --- feature selection ---
    drop_cols    = get_drop_candidates_for_fd(tag)
    feature_cols = select_feature_columns(train_df, include_settings=True,
                                          drop_columns=drop_cols)
    validate_feature_columns(train_df, feature_cols)

    # --- engine-based split ---
    train_split, val_split = split_by_engine(train_df, val_size=VAL_SIZE)
    validate_no_engine_overlap(train_split, val_split)

    # --- scaler (fit on train only) ---
    scaler       = fit_scaler(train_split, feature_cols, scaler_type="standard")
    train_scaled = transform_with_scaler(train_split, feature_cols, scaler)
    val_scaled   = transform_with_scaler(val_split,   feature_cols, scaler)

    print(f"  Features         : {len(feature_cols)} "
          f"(dropped {len(drop_cols)} constant columns)")
    print(f"  Train rows       : {len(train_split)}  "
          f"({train_split['unit_number'].nunique()} engines)")
    print(f"  Val   rows       : {len(val_split)}  "
          f"({val_split['unit_number'].nunique()} engines)")

    best_per_target: dict[str, tuple[float, str, np.ndarray, np.ndarray]] = {}

    for target_col, target_label in TARGETS:
        print(f"\n  -- Target: {target_label} --")

        X_train, y_train = prepare_xy(train_scaled, feature_cols, target_col=target_col)
        X_val,   y_val   = prepare_xy(val_scaled,   feature_cols, target_col=target_col)

        experiments = [
            ("MeanRegressor",        MeanRegressor()),
            ("Ridge",                train_ridge_model(X_train, y_train)),
            ("RandomForest",         train_random_forest_model(X_train, y_train)),
            ("HistGradientBoosting", train_hist_gradient_boosting_model(X_train, y_train)),
        ]

        # Optional XGBoost
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xgb_model = train_xgboost_model_optional(X_train, y_train)
        if xgb_model is not None:
            experiments.append(("XGBoost", xgb_model))
        else:
            print("    [skip] XGBoost not installed")

        target_rows = []
        best_rmse   = np.inf
        best_name   = ""
        best_pred   = None

        for model_name, model in experiments:
            # Ridge, RF, HGB already fitted above; MeanRegressor needs fit()
            if isinstance(model, MeanRegressor):
                _, metrics = fit_and_evaluate_model(
                    model, X_train, y_train, X_val, y_val
                )
            else:
                y_pred  = model.predict(X_val)
                metrics = {}
                from cmapss_rul.evaluation import evaluate_predictions
                metrics = evaluate_predictions(y_val, y_pred)

            print(f"    {model_name:<25}  "
                  f"MAE={metrics['MAE']:7.2f}  "
                  f"RMSE={metrics['RMSE']:7.2f}  "
                  f"R2={metrics['R2']:6.3f}  "
                  f"NASA={metrics['NASA_score']:10.1f}")

            row = {
                "fd":          tag,
                "target":      target_label,
                "model":       model_name,
                "MAE":         round(metrics["MAE"],        2),
                "RMSE":        round(metrics["RMSE"],       2),
                "R2":          round(metrics["R2"],         4),
                "NASA_score":  round(metrics["NASA_score"], 1),
                "train_rows":  len(train_split),
                "val_rows":    len(val_split),
                "features":    len(feature_cols),
            }
            target_rows.append(row)
            all_results.append(row)

            if metrics["RMSE"] < best_rmse and model_name != "MeanRegressor":
                best_rmse = metrics["RMSE"]
                best_name = model_name
                if isinstance(model, MeanRegressor):
                    best_pred = model.predict(X_val)
                else:
                    best_pred = model.predict(X_val)

        # Store best for plotting
        best_per_target[target_label] = (best_rmse, best_name, y_val, best_pred)

        # Sorted summary
        sorted_rows = sorted(target_rows, key=lambda r: r["RMSE"]
                             if r["target"] == target_label else 1e9)
        print(f"\n  Ranked by RMSE ({target_label}):")
        for r in [rr for rr in sorted_rows if rr["target"] == target_label]:
            print(f"    {r['model']:<25}  RMSE={r['RMSE']:.2f}  "
                  f"MAE={r['MAE']:.2f}  NASA={r['NASA_score']:.0f}")

    # --- plots for best model per target ---
    for target_label, (best_rmse, best_name, y_val, y_pred) in best_per_target.items():
        if y_pred is not None:
            _save_plots(tag, target_label, best_name, y_val, y_pred)
            print(f"\n  Plot saved: {tag}_{target_label}_{best_name}.png  "
                  f"(RMSE={best_rmse:.2f})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- Sprint 5: Baseline Modeling")
    print(SEP)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_results: list[dict] = []
    all_passed  = True

    for fd in (1, 2, 3, 4):
        try:
            run_fd(fd, all_results)
            print(f"\n  [PASS] FD{fd:03d}")
        except Exception as exc:
            import traceback
            print(f"\n  [FAIL] FD{fd:03d}: {exc}")
            traceback.print_exc()
            all_passed = False

    # --- save combined report ---
    if all_results:
        csv_path = os.path.join(REPORTS_DIR, "baseline_model_comparison.csv")
        df = pd.DataFrame(all_results)
        df = df.sort_values(["fd", "target", "RMSE"]).reset_index(drop=True)
        df.to_csv(csv_path, index=False)
        print(f"\n  Report saved -> {csv_path}")

        # Print overall best per FD + target
        print(f"\n{SEP}")
        print("  BEST MODEL PER FD + TARGET (by RMSE)")
        print(SEP)
        best = (
            df[df["model"] != "MeanRegressor"]
            .sort_values("RMSE")
            .groupby(["fd", "target"])
            .first()
            .reset_index()
        )
        for _, row in best.iterrows():
            print(f"  {row['fd']} | {row['target']:<12} | "
                  f"{row['model']:<25} | "
                  f"RMSE={row['RMSE']:.2f}  MAE={row['MAE']:.2f}  "
                  f"NASA={row['NASA_score']:.0f}")

    print(f"\n{SEP}")
    if all_passed:
        print("  All four datasets completed successfully.")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
