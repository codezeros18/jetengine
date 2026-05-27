"""
05_test_split_scaling.py — Validate engine-based split and scaling pipeline.
Writes outputs/reports/split_scaling_summary.csv on success.
Run from the CMaps/ project root:
    python scripts/05_test_split_scaling.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from cmapss_rul.data_loader   import load_fd_dataset
from cmapss_rul.preprocessing import (
    add_train_rul,
    add_clipped_rul,
    split_by_engine,
    validate_no_engine_overlap,
    fit_scaler,
    transform_with_scaler,
    prepare_xy,
)
from cmapss_rul.features import (
    get_drop_candidates_for_fd,
    select_feature_columns,
    validate_feature_columns,
)

SEP         = "=" * 60
REPORTS_DIR = "outputs/reports"
VAL_SIZE    = 0.2
RUL_CAP     = 125


def process_fd(fd_number: int) -> dict:
    tag = f"FD{fd_number:03d}"
    print(f"\n{SEP}")
    print(f"  {tag} — Split + Scaling Pipeline")
    print(SEP)

    # 1. Load
    train_raw, _, _ = load_fd_dataset(fd_number)

    # 2. Add RUL labels
    train_df = add_train_rul(train_raw)
    train_df = add_clipped_rul(train_df, cap=RUL_CAP)

    # 3. Feature selection — drop confirmed constant columns
    drop_cols    = get_drop_candidates_for_fd(tag)
    feature_cols = select_feature_columns(
        train_df, include_settings=True, drop_columns=drop_cols
    )
    validate_feature_columns(train_df, feature_cols)

    print(f"  Dropped columns  ({len(drop_cols)})  : {drop_cols if drop_cols else '(none)'}")
    print(f"  Feature columns  ({len(feature_cols)}): {feature_cols}")

    # 4. Engine-based split
    train_split, val_split = split_by_engine(train_df, val_size=VAL_SIZE)

    n_train_engines = train_split["unit_number"].nunique()
    n_val_engines   = val_split["unit_number"].nunique()
    print(f"\n  Split (val_size={VAL_SIZE}):")
    print(f"    train rows     : {len(train_split)}")
    print(f"    val   rows     : {len(val_split)}")
    print(f"    train engines  : {n_train_engines}")
    print(f"    val   engines  : {n_val_engines}")

    # 5. Validate no engine overlap
    validate_no_engine_overlap(train_split, val_split)
    train_engines = set(train_split["unit_number"].unique())
    val_engines   = set(val_split["unit_number"].unique())
    overlap_count = len(train_engines & val_engines)
    print(f"    overlap count  : {overlap_count}  (must be 0)")
    assert overlap_count == 0, "Engine overlap detected!"

    # 6. Fit scaler on train split only
    scaler = fit_scaler(train_split, feature_cols, scaler_type="standard")

    # 7. Transform both splits
    train_scaled = transform_with_scaler(train_split, feature_cols, scaler)
    val_scaled   = transform_with_scaler(val_split,   feature_cols, scaler)

    # Verify non-feature columns are preserved
    for col in ["unit_number", "cycle", "RUL", "RUL_clipped"]:
        assert col in train_scaled.columns, f"Column {col!r} lost after scaling"

    # 8. Prepare X, y
    X_train, y_train = prepare_xy(train_scaled, feature_cols, target_col="RUL")
    X_val,   y_val   = prepare_xy(val_scaled,   feature_cols, target_col="RUL")

    print(f"\n  After scaling:")
    print(f"    X_train shape  : {X_train.shape}")
    print(f"    X_val   shape  : {X_val.shape}")
    print(f"    y_train        : min={y_train.min():.1f}  "
          f"mean={y_train.mean():.1f}  max={y_train.max():.1f}")
    print(f"    y_val          : min={y_val.min():.1f}  "
          f"mean={y_val.mean():.1f}  max={y_val.max():.1f}")

    # 9. Leakage guard — scaler was fit on train_split only
    # (Verified implicitly: val is transformed with train-fit scaler above)

    return {
        "fd":              tag,
        "total_train_rows": len(train_df),
        "train_rows":      len(train_split),
        "val_rows":        len(val_split),
        "train_engines":   n_train_engines,
        "val_engines":     n_val_engines,
        "engine_overlap":  overlap_count,
        "dropped_columns": len(drop_cols),
        "feature_count":   len(feature_cols),
        "X_train_shape":   str(X_train.shape),
        "X_val_shape":     str(X_val.shape),
        "y_train_min":     round(float(y_train.min()), 2),
        "y_train_mean":    round(float(y_train.mean()), 2),
        "y_train_max":     round(float(y_train.max()), 2),
        "y_val_min":       round(float(y_val.min()), 2),
        "y_val_mean":      round(float(y_val.mean()), 2),
        "y_val_max":       round(float(y_val.max()), 2),
    }


def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- Sprint 4: Split + Scaling Test")
    print(SEP)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary_rows = []
    all_passed   = True

    for fd in (1, 2, 3, 4):
        try:
            row = process_fd(fd)
            summary_rows.append(row)
            print(f"  [PASS] FD{fd:03d}")
        except Exception as exc:
            print(f"  [FAIL] FD{fd:03d}: {exc}")
            all_passed = False

    if summary_rows:
        csv_path = os.path.join(REPORTS_DIR, "split_scaling_summary.csv")
        pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
        print(f"\n  Summary report -> {csv_path}")

    print(f"\n{SEP}")
    if all_passed:
        print("  All four datasets passed split and scaling checks.")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
