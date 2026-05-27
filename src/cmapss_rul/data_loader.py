"""
data_loader.py — Load raw C-MAPSS text files into typed pandas DataFrames.

C-MAPSS file format (train_FDxxx.txt / test_FDxxx.txt):
  - Space-separated, no header, 26 columns, trailing whitespace on each row.
  - Columns: unit_number, cycle, setting_1..3, sensor_1..21

RUL_FDxxx.txt:
  - One integer per line — the true RUL at the last observed cycle for each
    test engine, in the same order as unique unit_numbers in the test file.
"""

import os
import yaml
import pandas as pd


# ---------------------------------------------------------------------------
# Column schema
# ---------------------------------------------------------------------------

def get_column_names() -> list[str]:
    """Return the 26 ordered column names for C-MAPSS train/test files."""
    settings = [f"setting_{i}" for i in range(1, 4)]
    sensors  = [f"sensor_{i}"  for i in range(1, 22)]
    return ["unit_number", "cycle"] + settings + sensors


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path!r}\n"
            "Make sure you run from the CMaps/ project root."
        )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _fd_key(fd_number: int) -> str:
    return f"fd{fd_number:03d}_dir"


def _read_sensor_file(path: str, col_names: list[str]) -> pd.DataFrame:
    """Read a space-separated C-MAPSS sensor file (train or test)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path!r}")

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=col_names,
        engine="python",
    )

    # Drop phantom empty column that arises from trailing whitespace
    df = df.dropna(axis=1, how="all")

    # Enforce expected width
    if df.shape[1] != len(col_names):
        raise ValueError(
            f"Expected {len(col_names)} columns, got {df.shape[1]} in {path!r}"
        )

    df["unit_number"] = df["unit_number"].astype(int)
    df["cycle"]       = df["cycle"].astype(int)
    return df.reset_index(drop=True)


def _read_rul_file(path: str) -> pd.DataFrame:
    """Read a C-MAPSS RUL ground-truth file into a single-column DataFrame."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"RUL file not found: {path!r}")

    df = pd.read_csv(path, sep=r"\s+", header=None, names=["RUL"], engine="python")
    df = df.dropna(how="all")
    df["RUL"] = df["RUL"].astype(int)
    df.index = range(1, len(df) + 1)   # 1-based engine index matches test units
    df.index.name = "engine"
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_fd_dataset(
    fd_number: int,
    config_path: str = "configs/paths.yaml",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load one C-MAPSS sub-dataset.

    Parameters
    ----------
    fd_number   : int — 1, 2, 3, or 4
    config_path : str — path to configs/paths.yaml (relative to project root)

    Returns
    -------
    train_df : DataFrame  shape (n_rows, 26)
    test_df  : DataFrame  shape (n_rows, 26)
    rul_df   : DataFrame  shape (n_test_engines, 1)  index is 1-based engine ID
    """
    if fd_number not in (1, 2, 3, 4):
        raise ValueError(f"fd_number must be 1–4, got {fd_number!r}")

    cfg     = _load_config(config_path)
    key     = _fd_key(fd_number)
    fd_dir  = cfg.get(key)

    if fd_dir is None:
        raise KeyError(f"Key {key!r} not found in {config_path!r}")

    tag = f"FD{fd_number:03d}"
    col_names = get_column_names()

    train_df = _read_sensor_file(os.path.join(fd_dir, f"train_{tag}.txt"), col_names)
    test_df  = _read_sensor_file(os.path.join(fd_dir, f"test_{tag}.txt"),  col_names)
    rul_df   = _read_rul_file(os.path.join(fd_dir, f"RUL_{tag}.txt"))

    # Sanity check: RUL row count must equal unique test engine count
    n_test_engines = test_df["unit_number"].nunique()
    if len(rul_df) != n_test_engines:
        raise ValueError(
            f"{tag}: RUL file has {len(rul_df)} entries but test set has "
            f"{n_test_engines} unique engines."
        )

    return train_df, test_df, rul_df
