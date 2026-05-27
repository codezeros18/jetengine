"""
07_build_cutoff_features_fd001.py — Build and validate cutoff feature datasets for FD001.
Run from the CMaps/ project root:
    python scripts/07_build_cutoff_features_fd001.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from cmapss_rul.data_loader  import load_fd_dataset
from cmapss_rul.preprocessing import add_train_rul
from cmapss_rul.features import (
    get_drop_candidates_for_fd,
    select_feature_columns,
    generate_cutoff_points,
    build_cutoff_feature_dataset,
    build_test_history_feature_dataset,
)

SEP         = "=" * 60
REPORTS_DIR = "outputs/reports"
FD_NUMBER   = 1
FD_TAG      = "FD001"
MIN_CYCLE   = 30
STEP        = 10
CAP         = 125
WINDOWS     = [5, 10, 20]
SAMPLE_ROWS = 500   # rows to write in sample CSV (full can be 2000+)


def main() -> None:
    print(SEP)
    print(f"  NASA C-MAPSS -- Sprint 6: Cutoff Feature Engineering ({FD_TAG})")
    print(SEP)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------ load
    print(f"\n[1] Loading {FD_TAG}...")
    train_raw, test_df, _ = load_fd_dataset(FD_NUMBER)
    train_df = add_train_rul(train_raw)

    print(f"  Original train shape : {train_df.shape}")
    print(f"  Train engines        : {train_df['unit_number'].nunique()}")
    print(f"  Test engines         : {test_df['unit_number'].nunique()}")

    # ----------------------------------------------------- feature selection
    print(f"\n[2] Feature selection...")
    drop_cols    = get_drop_candidates_for_fd(FD_TAG)
    feature_cols = select_feature_columns(train_df, include_settings=True,
                                          drop_columns=drop_cols)

    print(f"  Dropped columns  ({len(drop_cols)}) : {drop_cols}")
    print(f"  Selected features({len(feature_cols)}): {feature_cols}")

    # -------------------------------------------------------- cutoff preview
    print(f"\n[3] Generating cutoff points (min_cycle={MIN_CYCLE}, step={STEP})...")
    cutoff_table = generate_cutoff_points(train_df, min_cycle=MIN_CYCLE, step=STEP)
    samples_per_engine = cutoff_table.groupby("unit_number").size()

    print(f"  Total cutoff samples : {len(cutoff_table)}")
    print(f"  Cutoffs per engine   : min={samples_per_engine.min()}  "
          f"mean={samples_per_engine.mean():.1f}  "
          f"max={samples_per_engine.max()}")
    print(f"  RUL range            : min={cutoff_table['RUL'].min()}  "
          f"mean={cutoff_table['RUL'].mean():.1f}  "
          f"max={cutoff_table['RUL'].max()}")

    # ---------------------------------------- build train cutoff features
    print(f"\n[4] Building cutoff feature dataset "
          f"(windows={WINDOWS}, cap={CAP})...")
    t0 = time.time()
    cutoff_feat_df = build_cutoff_feature_dataset(
        train_df, feature_cols,
        min_cycle=MIN_CYCLE, step=STEP, cap=CAP, windows=WINDOWS,
    )
    elapsed = time.time() - t0

    # Derived columns from engineering
    meta_cols = ["unit_number", "cutoff_cycle", "RUL", "RUL_clipped"]
    eng_cols  = [c for c in cutoff_feat_df.columns if c not in meta_cols]

    print(f"  Done in {elapsed:.1f}s")
    print(f"  Cutoff feature dataset shape : {cutoff_feat_df.shape}")
    print(f"  Engineered feature count     : {len(eng_cols)}")
    print(f"  RUL range (train samples)    : "
          f"min={cutoff_feat_df['RUL'].min()}  "
          f"mean={cutoff_feat_df['RUL'].mean():.1f}  "
          f"max={cutoff_feat_df['RUL'].max()}")
    print(f"  RUL_clipped range            : "
          f"min={cutoff_feat_df['RUL_clipped'].min()}  "
          f"mean={cutoff_feat_df['RUL_clipped'].mean():.1f}  "
          f"max={cutoff_feat_df['RUL_clipped'].max()}")

    # ----------------------------------------- build test history features
    print(f"\n[5] Building test history feature dataset...")
    t0 = time.time()
    test_feat_df = build_test_history_feature_dataset(test_df, feature_cols,
                                                      windows=WINDOWS)
    elapsed = time.time() - t0

    print(f"  Done in {elapsed:.1f}s")
    print(f"  Test feature dataset shape : {test_feat_df.shape}")
    print(f"  One row per test engine    : "
          f"{len(test_feat_df)} == {test_df['unit_number'].nunique()}")

    # ------------------------------------------------------------ assertions
    print(f"\n[6] Running validation assertions...")

    # 1. cutoff_cycle <= max_cycle for every engine
    max_cycles = train_df.groupby("unit_number")["cycle"].max()
    cutoff_with_max = cutoff_feat_df.merge(
        max_cycles.rename("max_cycle").reset_index(), on="unit_number"
    )
    assert (cutoff_with_max["cutoff_cycle"] <= cutoff_with_max["max_cycle"]).all(), \
        "cutoff_cycle > max_cycle detected!"
    print("  [OK] cutoff_cycle <= max_cycle for all samples")

    # 2. RUL = max_cycle - cutoff_cycle
    expected_rul = cutoff_with_max["max_cycle"] - cutoff_with_max["cutoff_cycle"]
    assert (cutoff_with_max["RUL"] == expected_rul).all(), \
        "RUL != max_cycle - cutoff_cycle!"
    print("  [OK] RUL = max_cycle - cutoff_cycle")

    # 3. RUL_clipped <= 125
    assert (cutoff_feat_df["RUL_clipped"] <= CAP).all(), \
        f"RUL_clipped > {CAP} detected!"
    print(f"  [OK] RUL_clipped <= {CAP}")

    # 4. max_cycle NOT in engineered feature columns
    assert "max_cycle" not in cutoff_feat_df.columns, \
        "max_cycle leaked into model input features!"
    assert "max_cycle" not in test_feat_df.columns, \
        "max_cycle leaked into test feature columns!"
    print("  [OK] max_cycle not in any feature column")

    # 5. No future cycles: current_cycle in cutoff dataset matches cutoff_cycle
    assert (cutoff_feat_df["current_cycle"] == cutoff_feat_df["cutoff_cycle"]).all(), \
        "current_cycle != cutoff_cycle — possible future-data leak!"
    print("  [OK] current_cycle == cutoff_cycle (no future rows used)")

    # 6. Test feature dataset has exactly one row per test engine
    n_test_engines = test_df["unit_number"].nunique()
    assert len(test_feat_df) == n_test_engines, \
        f"Expected {n_test_engines} test rows, got {len(test_feat_df)}"
    assert test_feat_df["unit_number"].nunique() == n_test_engines, \
        "Duplicate unit_numbers in test feature dataset!"
    print(f"  [OK] Test feature dataset: exactly {n_test_engines} rows (one per engine)")

    # 7. No NaN in feature datasets
    nan_train = cutoff_feat_df.isnull().sum().sum()
    nan_test  = test_feat_df.isnull().sum().sum()
    assert nan_train == 0, f"NaN found in cutoff feature dataset: {nan_train}"
    assert nan_test  == 0, f"NaN found in test feature dataset: {nan_test}"
    print(f"  [OK] NaN count = 0 in both datasets")

    # 7b. Raw train data not modified
    assert "RUL" not in train_raw.columns, "train_raw was mutated!"
    print("  [OK] Raw training data not modified")

    # ----------------------------------------------------------------- save
    print(f"\n[7] Saving reports...")

    # Sample of cutoff feature dataset
    sample_path = os.path.join(REPORTS_DIR, f"{FD_TAG}_cutoff_feature_sample.csv")
    cutoff_feat_df.head(SAMPLE_ROWS).to_csv(sample_path, index=False)
    print(f"  Saved (first {SAMPLE_ROWS} rows) -> {sample_path}")

    # Summary statistics per engineered feature
    summary_path = os.path.join(REPORTS_DIR, f"{FD_TAG}_cutoff_feature_summary.csv")
    summary = cutoff_feat_df[eng_cols].describe().T.reset_index()
    summary.rename(columns={"index": "feature"}, inplace=True)
    summary.to_csv(summary_path, index=False)
    print(f"  Saved feature summary  -> {summary_path}")

    # Test history feature sample
    test_sample_path = os.path.join(REPORTS_DIR, f"{FD_TAG}_test_history_feature_sample.csv")
    test_feat_df.to_csv(test_sample_path, index=False)
    print(f"  Saved test features    -> {test_sample_path}")

    # ---------------------------------------------------------------- final
    print(f"\n{SEP}")
    print(f"  Sprint 6 ({FD_TAG}) complete.")
    print(f"  Cutoff training rows : {len(cutoff_feat_df)}")
    print(f"  Test prediction rows : {len(test_feat_df)}")
    print(f"  Engineered features  : {len(eng_cols)}")
    print(f"  All assertions       : PASS")
    print(SEP)


if __name__ == "__main__":
    main()
