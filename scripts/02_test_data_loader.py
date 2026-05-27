"""
02_test_data_loader.py — Smoke-test data_loader for all four FD datasets.
Run from the CMaps/ project root:
    python scripts/02_test_data_loader.py
"""

import sys
import os

# Allow importing from src/ without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cmapss_rul.data_loader import get_column_names, load_fd_dataset

SEPARATOR = "=" * 60


def print_fd_summary(fd_number: int) -> None:
    tag = f"FD{fd_number:03d}"
    print(f"\n{SEPARATOR}")
    print(f"  {tag}")
    print(SEPARATOR)

    train_df, test_df, rul_df = load_fd_dataset(fd_number)

    # --- shapes ---
    print(f"  train shape      : {train_df.shape}")
    print(f"  test  shape      : {test_df.shape}")
    print(f"  RUL   shape      : {rul_df.shape}")

    # --- engine counts ---
    n_train_engines = train_df["unit_number"].nunique()
    n_test_engines  = test_df["unit_number"].nunique()
    print(f"  train engines    : {n_train_engines}")
    print(f"  test  engines    : {n_test_engines}")

    # --- cycle stats ---
    max_train_cycle = train_df.groupby("unit_number")["cycle"].max()
    print(f"  train max cycles : min={max_train_cycle.min()}  "
          f"mean={max_train_cycle.mean():.1f}  max={max_train_cycle.max()}")

    # --- RUL summary ---
    print(f"  RUL ground truth : min={rul_df['RUL'].min()}  "
          f"mean={rul_df['RUL'].mean():.1f}  max={rul_df['RUL'].max()}")

    # --- column names ---
    print(f"  columns ({len(train_df.columns)})      : {list(train_df.columns)}")

    # --- dtype spot-check ---
    assert train_df["unit_number"].dtype == int,  "unit_number must be int"
    assert train_df["cycle"].dtype == int,        "cycle must be int"
    assert rul_df["RUL"].dtype == int,            "RUL must be int"
    print("  dtype checks     : PASS")

    # --- no NaN ---
    assert train_df.isnull().sum().sum() == 0, "NaN found in train_df"
    assert test_df.isnull().sum().sum()  == 0, "NaN found in test_df"
    assert rul_df.isnull().sum().sum()   == 0, "NaN found in rul_df"
    print("  NaN checks       : PASS")


def main() -> None:
    print(SEPARATOR)
    print("  NASA C-MAPSS — Data Loader Test")
    print(SEPARATOR)

    col_names = get_column_names()
    print(f"\nColumn schema ({len(col_names)} columns):")
    print(f"  {col_names}")

    all_passed = True
    for fd in (1, 2, 3, 4):
        try:
            print_fd_summary(fd)
            print(f"  [PASS] FD{fd:03d}")
        except Exception as exc:
            print(f"  [FAIL] FD{fd:03d}: {exc}")
            all_passed = False

    print(f"\n{SEPARATOR}")
    if all_passed:
        print("  All four datasets loaded and validated successfully.")
    else:
        print("  One or more datasets failed. Check errors above.")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
