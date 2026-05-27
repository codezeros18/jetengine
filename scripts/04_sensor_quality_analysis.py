"""
04_sensor_quality_analysis.py — Sensor and setting quality report for FD001-FD004.
Writes per-FD CSVs and a combined report to outputs/reports/.
Run from the CMaps/ project root:
    python scripts/04_sensor_quality_analysis.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from cmapss_rul.data_loader    import load_fd_dataset
from cmapss_rul.preprocessing  import add_train_rul
from cmapss_rul.features       import (
    get_feature_columns,
    detect_constant_columns,
    detect_low_variance_columns,
    summarize_sensor_quality,
)

SEP          = "=" * 60
REPORTS_DIR  = "outputs/reports"
LV_THRESHOLD = 1e-8
TOP_N        = 10


def analyze_fd(fd_number: int) -> pd.DataFrame:
    tag = f"FD{fd_number:03d}"
    print(f"\n{SEP}")
    print(f"  {tag} — Sensor Quality Analysis")
    print(SEP)

    train_df, _, _ = load_fd_dataset(fd_number)
    train_labeled  = add_train_rul(train_df)

    feat_cols = get_feature_columns(include_settings=True)
    print(f"  train shape      : {train_labeled.shape}")
    print(f"  feature columns  : {len(feat_cols)}  "
          f"(settings: 3, sensors: 21)")

    # --- constant columns ---
    constants = detect_constant_columns(train_labeled, feat_cols)
    print(f"\n  Constant columns ({len(constants)}) — strong drop candidates:")
    if constants:
        for c in constants:
            print(f"    {c}")
    else:
        print("    (none)")

    # --- low-variance columns ---
    low_var = detect_low_variance_columns(train_labeled, feat_cols, threshold=LV_THRESHOLD)
    non_const_lv = [c for c in low_var if c not in constants]
    print(f"\n  Low-variance columns (var <= {LV_THRESHOLD}) — review before dropping:")
    if non_const_lv:
        for c in non_const_lv:
            val = train_labeled[c].var()
            print(f"    {c:<15}  var={val:.2e}")
    else:
        print("    (none beyond constants)")

    # --- full quality report ---
    quality_df = summarize_sensor_quality(train_labeled, tag, threshold=LV_THRESHOLD)

    # top 10 lowest variance (excluding already-constant)
    non_const_q = quality_df[~quality_df["is_constant"]].copy()
    bot10 = non_const_q.nsmallest(TOP_N, "variance")[["column", "column_type", "variance", "std"]]
    print(f"\n  Top {TOP_N} lowest variance (non-constant):")
    print(bot10.to_string(index=False))

    # top 10 highest variance
    top10 = quality_df.nlargest(TOP_N, "variance")[["column", "column_type", "variance", "std"]]
    print(f"\n  Top {TOP_N} highest variance:")
    print(top10.to_string(index=False))

    # --- save per-FD report ---
    out_path = os.path.join(REPORTS_DIR, f"{tag}_sensor_quality.csv")
    quality_df.to_csv(out_path, index=False)
    print(f"\n  Saved -> {out_path}")

    return quality_df


def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- Sprint 3: Sensor Quality Analysis")
    print(SEP)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    all_reports = []
    all_passed  = True

    for fd in (1, 2, 3, 4):
        try:
            report = analyze_fd(fd)
            all_reports.append(report)
            print(f"  [PASS] FD{fd:03d}")
        except Exception as exc:
            print(f"  [FAIL] FD{fd:03d}: {exc}")
            all_passed = False

    # --- combined report ---
    if all_reports:
        combined_path = os.path.join(REPORTS_DIR, "sensor_quality_all_fd.csv")
        pd.concat(all_reports, ignore_index=True).to_csv(combined_path, index=False)
        print(f"\n  Combined report -> {combined_path}")

    # --- interpretation note ---
    print(f"\n{SEP}")
    print("  INTERPRETATION NOTES")
    print(SEP)
    print("""
  1. Do NOT automatically drop columns just because variance is low.
     A sensor with small absolute range can still encode a consistent
     degradation trend that is useful for RUL prediction.

  2. Constant columns (variance = 0, unique_count = 1) are strong drop
     candidates — they carry zero information and add noise to distance-
     based models. These will be handled in Sprint 4.

  3. Low-variance columns should be reviewed column-by-column before
     dropping. Plot them against cycle to check for any trend signal.

  4. FD002 and FD004 use 6 operating conditions instead of 1.
     Sensors that look constant in FD001 may show variation in FD002/FD004
     due to condition-switching. Always compare across sub-datasets before
     deciding to drop.

  5. No columns have been dropped in this sprint. This report is
     analysis-only.
""")

    print(SEP)
    if all_passed:
        print("  All four datasets analyzed successfully.")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
