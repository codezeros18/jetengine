"""
03_test_rul_labeling.py — Validate RUL labeling for FD001-FD004.
Writes outputs/reports/rul_summary.csv on success.
Run from the CMaps/ project root:
    python scripts/03_test_rul_labeling.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from cmapss_rul.data_loader import load_fd_dataset
from cmapss_rul.preprocessing import (
    add_train_rul,
    add_clipped_rul,
    get_last_cycle_per_engine,
    attach_test_rul,
)

SEP = "=" * 60
REPORTS_DIR = "outputs/reports"
RUL_CAP = 125


def check_fd(fd_number: int) -> dict:
    tag = f"FD{fd_number:03d}"
    print(f"\n{SEP}")
    print(f"  {tag}")
    print(SEP)

    # --- load ---
    train_df, test_df, rul_df = load_fd_dataset(fd_number)

    # --- train RUL ---
    train_labeled = add_train_rul(train_df)
    assert "RUL" in train_labeled.columns, "RUL column missing after add_train_rul"
    assert train_df.shape[1] == 26, "add_train_rul mutated input (column count changed)"
    assert "RUL" not in train_df.columns, "add_train_rul mutated input (RUL added to original)"

    rul_min  = int(train_labeled["RUL"].min())
    rul_mean = train_labeled["RUL"].mean()
    rul_max  = int(train_labeled["RUL"].max())
    assert rul_min == 0, f"Expected RUL min=0 (last cycle), got {rul_min}"

    print(f"  train RUL        : min={rul_min}  mean={rul_mean:.1f}  max={rul_max}")

    # --- clipped RUL ---
    train_clipped = add_clipped_rul(train_labeled, cap=RUL_CAP)
    assert "RUL_clipped" in train_clipped.columns, "RUL_clipped column missing"
    clip_min  = int(train_clipped["RUL_clipped"].min())
    clip_mean = train_clipped["RUL_clipped"].mean()
    clip_max  = int(train_clipped["RUL_clipped"].max())
    assert clip_min == 0,       f"Clipped RUL min should be 0, got {clip_min}"
    assert clip_max == RUL_CAP, f"Clipped RUL max should be {RUL_CAP}, got {clip_max}"

    print(f"  RUL_clipped      : min={clip_min}  mean={clip_mean:.1f}  max={clip_max}")

    # --- test last cycle ---
    last_cycle = get_last_cycle_per_engine(test_df)
    n_test_engines = test_df["unit_number"].nunique()
    assert len(last_cycle) == n_test_engines, (
        f"Expected {n_test_engines} last-cycle rows, got {len(last_cycle)}"
    )
    assert last_cycle["unit_number"].nunique() == n_test_engines, \
        "Duplicate unit_numbers in last_cycle output"
    assert last_cycle["unit_number"].is_monotonic_increasing, \
        "last_cycle not sorted by unit_number"

    print(f"  test last-cycle  : shape={last_cycle.shape}  engines={len(last_cycle)}")

    # --- attach test RUL ---
    test_labeled = attach_test_rul(last_cycle, rul_df)
    assert "RUL" in test_labeled.columns, "RUL column missing after attach_test_rul"
    assert len(test_labeled) == n_test_engines, \
        f"attach_test_rul changed row count: {len(test_labeled)} vs {n_test_engines}"
    assert test_labeled["RUL"].isnull().sum() == 0, "NaN in attached test RUL"
    # no leakage: last_cycle_df must not have been modified
    assert "RUL" not in last_cycle.columns, "attach_test_rul mutated input"

    trul_min  = int(test_labeled["RUL"].min())
    trul_mean = test_labeled["RUL"].mean()
    trul_max  = int(test_labeled["RUL"].max())

    print(f"  test RUL attached: shape={test_labeled.shape}")
    print(f"  test RUL values  : min={trul_min}  mean={trul_mean:.1f}  max={trul_max}")

    return {
        "fd":              tag,
        "train_rows":      len(train_labeled),
        "train_engines":   train_labeled["unit_number"].nunique(),
        "test_engines":    n_test_engines,
        "train_rul_min":   rul_min,
        "train_rul_mean":  round(rul_mean, 2),
        "train_rul_max":   rul_max,
        "test_rul_min":    trul_min,
        "test_rul_mean":   round(trul_mean, 2),
        "test_rul_max":    trul_max,
    }


def main() -> None:
    print(SEP)
    print("  NASA C-MAPSS -- RUL Labeling Test")
    print(SEP)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary_rows = []
    all_passed = True

    for fd in (1, 2, 3, 4):
        try:
            row = check_fd(fd)
            summary_rows.append(row)
            print(f"  [PASS] FD{fd:03d}")
        except Exception as exc:
            print(f"  [FAIL] FD{fd:03d}: {exc}")
            all_passed = False

    # --- write EDA summary CSV ---
    if summary_rows:
        csv_path = os.path.join(REPORTS_DIR, "rul_summary.csv")
        pd.DataFrame(summary_rows).to_csv(csv_path, index=False)
        print(f"\n  EDA summary written -> {csv_path}")

    print(f"\n{SEP}")
    if all_passed:
        print("  All four datasets passed RUL labeling checks.")
    else:
        print("  One or more datasets FAILED. Check errors above.")
    print(SEP)


if __name__ == "__main__":
    main()
