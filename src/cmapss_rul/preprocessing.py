"""
preprocessing.py — RUL labeling, engine-based splitting, and scaling for C-MAPSS.

Sprint 2 scope: RUL assignment only.
Sprint 4 scope: engine-based train/val split, scaler fit/transform, X/y prep.
Future scope: sequence construction, per-window normalization.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ---------------------------------------------------------------------------
# Train RUL labeling
# ---------------------------------------------------------------------------

def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and attach a RUL column to a training DataFrame.

    Formula per engine:
        RUL[t] = max_cycle_for_that_engine - cycle[t]

    The last observed cycle for each engine is treated as failure (RUL = 0).
    This is the standard piecewise-linear target used in C-MAPSS literature.

    Parameters
    ----------
    df : DataFrame with columns [unit_number, cycle, ...]

    Returns
    -------
    New DataFrame (input is not mutated) with an added integer column 'RUL'.
    """
    out = df.copy()
    max_cycle = out.groupby("unit_number")["cycle"].transform("max")
    out["RUL"] = (max_cycle - out["cycle"]).astype(int)
    return out


def add_clipped_rul(df: pd.DataFrame, cap: int = 125) -> pd.DataFrame:
    """
    Add a 'RUL_clipped' column by capping RUL at a fixed ceiling.

    Clipping is an experimental technique — it forces the model to focus on
    the degradation region close to failure, discarding the early-life flat
    region where health is still near-nominal. It improves some models (LSTM)
    and hurts others (tree-based). The original 'RUL' column is preserved.

    Parameters
    ----------
    df  : DataFrame that already has a 'RUL' column (output of add_train_rul)
    cap : int — maximum RUL value; default 125 (common in literature)

    Returns
    -------
    New DataFrame with an added integer column 'RUL_clipped'.
    """
    if "RUL" not in df.columns:
        raise ValueError("DataFrame must have a 'RUL' column. Run add_train_rul() first.")
    out = df.copy()
    out["RUL_clipped"] = out["RUL"].clip(upper=cap).astype(int)
    return out


# ---------------------------------------------------------------------------
# Test-set RUL preparation
# ---------------------------------------------------------------------------

def get_last_cycle_per_engine(test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the last observed cycle row for each test engine.

    C-MAPSS test files are truncated before failure — the last row per engine
    is the prediction point where we need to estimate RUL.

    Parameters
    ----------
    test_df : raw test DataFrame (26 columns, no RUL column)

    Returns
    -------
    DataFrame with exactly one row per unique unit_number, sorted by
    unit_number ascending. Index is reset to 0-based integers.
    """
    last = (
        test_df
        .sort_values(["unit_number", "cycle"])
        .groupby("unit_number", as_index=False)
        .last()
        .sort_values("unit_number")
        .reset_index(drop=True)
    )
    return last


def attach_test_rul(
    last_cycle_df: pd.DataFrame,
    rul_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach ground-truth RUL values to test last-cycle rows.

    RUL_FDxxx.txt lists one integer per test engine, in the same order as
    unit_numbers appear in the test file (ascending). This function aligns
    them positionally after sorting both sides by unit_number.

    Parameters
    ----------
    last_cycle_df : output of get_last_cycle_per_engine() — one row per engine,
                    sorted by unit_number
    rul_df        : DataFrame with column 'RUL' and 1-based integer index
                    (output of data_loader._read_rul_file / load_fd_dataset)

    Returns
    -------
    New DataFrame with an added integer column 'RUL'. Input is not mutated.

    Raises
    ------
    ValueError if engine counts do not match.
    """
    n_engines = len(last_cycle_df)
    n_rul     = len(rul_df)

    if n_engines != n_rul:
        raise ValueError(
            f"Engine count mismatch: last_cycle_df has {n_engines} rows "
            f"but rul_df has {n_rul} entries."
        )

    out = last_cycle_df.copy().sort_values("unit_number").reset_index(drop=True)
    out["RUL"] = rul_df["RUL"].values   # positional alignment after sort
    out["RUL"] = out["RUL"].astype(int)
    return out


# ---------------------------------------------------------------------------
# Engine-based train / validation split  (Sprint 4)
# ---------------------------------------------------------------------------

def split_by_engine(
    df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a labeled training DataFrame into train and validation sets by engine.

    All rows belonging to one engine go entirely to one split — no engine
    appears in both, which prevents data leakage through temporal correlation
    within an engine's run-to-failure sequence.

    Parameters
    ----------
    df           : DataFrame with a 'unit_number' column
    val_size     : fraction of engines assigned to validation (default 0.2)
    random_state : random seed for reproducibility

    Returns
    -------
    train_df, val_df — both are copies with reset indices
    """
    engines = sorted(df["unit_number"].unique())
    train_engines, val_engines = train_test_split(
        engines, test_size=val_size, random_state=random_state
    )
    train_set = set(train_engines)
    val_set   = set(val_engines)

    train_df = df[df["unit_number"].isin(train_set)].copy().reset_index(drop=True)
    val_df   = df[df["unit_number"].isin(val_set)].copy().reset_index(drop=True)
    return train_df, val_df


def validate_no_engine_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> bool:
    """
    Assert that no engine appears in both train and validation splits.

    Returns True if clean. Raises ValueError listing any overlapping engines.
    """
    train_engines = set(train_df["unit_number"].unique())
    val_engines   = set(val_df["unit_number"].unique())
    overlap = train_engines & val_engines
    if overlap:
        raise ValueError(
            f"Engine overlap detected between train and validation splits: {sorted(overlap)}"
        )
    return True


# ---------------------------------------------------------------------------
# Scaler fit / transform  (Sprint 4)
# ---------------------------------------------------------------------------

def fit_scaler(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    scaler_type: str = "standard",
):
    """
    Fit and return a scaler on the training split's feature columns.

    Must be called only on train_df — never on validation or test data.
    The returned scaler object is used by transform_with_scaler().

    Parameters
    ----------
    train_df     : training split DataFrame (output of split_by_engine)
    feature_cols : columns to fit the scaler on
    scaler_type  : "standard" (zero mean, unit variance) or
                   "minmax" (scale to [0, 1])

    Returns
    -------
    Fitted sklearn scaler object.
    """
    supported = {"standard": StandardScaler, "minmax": MinMaxScaler}
    if scaler_type not in supported:
        raise ValueError(
            f"scaler_type must be one of {list(supported.keys())}, "
            f"got {scaler_type!r}."
        )
    missing = [c for c in feature_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"Feature columns missing from train_df: {missing}")

    scaler = supported[scaler_type]()
    scaler.fit(train_df[feature_cols])
    return scaler


def transform_with_scaler(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler,
) -> pd.DataFrame:
    """
    Apply a pre-fitted scaler to feature columns and return a new DataFrame.

    Non-feature columns (unit_number, cycle, RUL, RUL_clipped, …) are
    preserved unchanged. Input DataFrame is not mutated.

    Parameters
    ----------
    df           : DataFrame to transform (train, val, or test)
    feature_cols : columns to transform — must match those used in fit_scaler
    scaler       : fitted sklearn scaler object

    Returns
    -------
    New DataFrame with feature_cols replaced by scaled values.
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns missing from DataFrame: {missing}")

    out = df.copy()
    out[feature_cols] = scaler.transform(df[feature_cols])
    return out


# ---------------------------------------------------------------------------
# X / y preparation  (Sprint 4)
# ---------------------------------------------------------------------------

def prepare_xy(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "RUL",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix X and target vector y from a scaled DataFrame.

    Parameters
    ----------
    df          : scaled DataFrame (output of transform_with_scaler)
    feature_cols: ordered list of feature column names
    target_col  : name of the target column (default 'RUL')

    Returns
    -------
    X : np.ndarray  shape (n_rows, n_features)
    y : np.ndarray  shape (n_rows,)
    """
    if target_col not in df.columns:
        raise ValueError(
            f"Target column {target_col!r} not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns missing from DataFrame: {missing}")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)
    return X, y
