"""
09_train_cutoff_models_all_fd.py — Train cutoff models for FD001–FD004.
Uses feature caching; re-run is fast after first build.
Run from the CMaps/ project root:
    python scripts/09_train_cutoff_models_all_fd.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from cmapss_rul.modeling import train_cutoff_pipeline_for_fd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEP          = "=" * 60
FD_LIST      = [(1, "FD001"), (2, "FD002"), (3, "FD003"), (4, "FD004")]
MIN_CYCLE    = 30
STEP         = 10
CAP          = 125
WINDOWS      = [5, 10, 20]
VAL_SIZE     = 0.2
RANDOM_STATE = 42
USE_CACHE    = True

REPORTS_DIR     = "outputs/reports"
MODELS_DIR      = "outputs/models"
PREDICTIONS_DIR = "outputs/predictions"
FEATURES_DIR    = "outputs/features"


def print_fd_result(r: dict) -> None:
    tag = r["fd_name"]
    print(f"\n{'-' * 55}")
    print(f"  {tag} -- Summary")
    print(f"{'-' * 55}")
    print(f"  Original train shape   : {r['train_shape']}")
    print(f"  Raw feature cols       : {r['raw_feature_count']}  "
          f"(dropped {len(r['dropped_columns'])}: {r['dropped_columns'] or 'none'})")
    print(f"  Cutoff feature shape   : {r['cutoff_shape']}")
    print(f"  Test feature shape     : {r['test_feat_shape']}")
    print(f"  Model input features   : {r['model_input_features']}")
    src = "cache" if r["cache_loaded"] else f"built in {r['feature_build_time']}s"
    print(f"  Features               : {src}")

    print(f"\n  Split (val_size={VAL_SIZE}):")
    print(f"    Train  rows/engines  : {r['train_cut_rows']} / {r['train_engines']}")
    print(f"    Val    rows/engines  : {r['val_cut_rows']}  / {r['val_engines']}")
    print(f"    Engine overlap       : {r['engine_overlap']}  (must be 0)")

    for target_label, best in r["best_per_target"].items():
        print(f"\n  Best ({target_label:<12}): "
              f"{best['model']:<25}  val RMSE={best['val_RMSE']:.2f}")

    # Full validation table per target
    comp_df = pd.DataFrame(r["comparison_rows"])
    for target_label in ["RUL", "RUL_clipped"]:
        sub = comp_df[comp_df["target"] == target_label].sort_values("val_RMSE")
        print(f"\n  Validation ({target_label}) — ranked by RMSE:")
        for _, row in sub.iterrows():
            print(f"    {row['model']:<25}  RMSE={row['val_RMSE']:7.2f}  "
                  f"MAE={row['val_MAE']:7.2f}  R2={row['val_R2']:6.3f}  "
                  f"NASA={row['val_NASA']:12.1f}")

    # Diagnostic test metrics
    diag_df = pd.DataFrame(r["diagnostic_rows"])
    print(f"\n  [DIAGNOSTIC ONLY] Test RUL — NOT used for model selection:")
    for _, row in diag_df.iterrows():
        print(f"    target={row['target']:<12}  vs {row['eval_against']:<20}  "
              f"RMSE={row['RMSE']:.2f}  MAE={row['MAE']:.2f}  "
              f"R2={row['R2']:.3f}  NASA={row['NASA']:.1f}")


def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- Sprint 8: All-FD Cutoff Model Training")
    print(SEP)
    print(f"  config: min_cycle={MIN_CYCLE}  step={STEP}  cap={CAP}  "
          f"windows={WINDOWS}  use_cache={USE_CACHE}")
    print(f"  output dirs: {REPORTS_DIR}  {MODELS_DIR}  {PREDICTIONS_DIR}  {FEATURES_DIR}")

    for d in [REPORTS_DIR, MODELS_DIR, PREDICTIONS_DIR, FEATURES_DIR]:
        os.makedirs(d, exist_ok=True)

    all_comparison:  list[dict] = []
    all_diagnostics: list[dict] = []
    wall_start = time.time()
    all_passed  = True

    for fd_number, fd_name in FD_LIST:
        print(f"\n{SEP}")
        print(f"  Processing {fd_name} ...")
        print(SEP)
        t0 = time.time()

        try:
            result = train_cutoff_pipeline_for_fd(
                fd_name      = fd_name,
                fd_number    = fd_number,
                min_cycle    = MIN_CYCLE,
                step         = STEP,
                cap          = CAP,
                windows      = WINDOWS,
                val_size     = VAL_SIZE,
                random_state = RANDOM_STATE,
                use_cache    = USE_CACHE,
                reports_dir     = REPORTS_DIR,
                models_dir      = MODELS_DIR,
                predictions_dir = PREDICTIONS_DIR,
                features_dir    = FEATURES_DIR,
            )
            elapsed = time.time() - t0

            print_fd_result(result)
            all_comparison.extend(result["comparison_rows"])
            all_diagnostics.extend(result["diagnostic_rows"])
            print(f"\n  [PASS] {fd_name}  ({elapsed:.1f}s total)")

        except Exception as exc:
            import traceback
            print(f"\n  [FAIL] {fd_name}: {exc}")
            traceback.print_exc()
            all_passed = False

    # -------------------------------------------------------- combined reports
    print(f"\n{SEP}")
    print("  Saving combined reports ...")
    print(SEP)

    if all_comparison:
        comp_path = os.path.join(REPORTS_DIR, "all_fd_cutoff_model_comparison.csv")
        pd.DataFrame(all_comparison).sort_values(
            ["fd", "target", "val_RMSE"]
        ).to_csv(comp_path, index=False)
        print(f"  Comparison report    -> {comp_path}")

    if all_diagnostics:
        diag_path = os.path.join(REPORTS_DIR, "all_fd_cutoff_test_diagnostic_metrics.csv")
        pd.DataFrame(all_diagnostics).to_csv(diag_path, index=False)
        print(f"  Diagnostic report    -> {diag_path}")

    # Print best-model summary table
    if all_comparison:
        comp_df = pd.DataFrame(all_comparison)
        best = (
            comp_df[comp_df["model"] != "MeanRegressor"]
            .sort_values("val_RMSE")
            .groupby(["fd", "target"])
            .first()
            .reset_index()
        )
        print(f"\n{SEP}")
        print("  BEST MODEL PER FD + TARGET (by val RMSE)")
        print(SEP)
        for _, row in best.iterrows():
            print(f"  {row['fd']} | {row['target']:<12} | "
                  f"{row['model']:<25} | "
                  f"RMSE={row['val_RMSE']:.2f}  MAE={row['val_MAE']:.2f}  "
                  f"R2={row['val_R2']:.3f}")

    if all_diagnostics:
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

    total_elapsed = time.time() - wall_start
    print(f"\n{SEP}")
    if all_passed:
        print(f"  All four datasets completed successfully.  "
              f"Total time: {total_elapsed:.1f}s")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
