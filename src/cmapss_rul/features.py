"""
features.py — Column schema helpers, sensor quality analysis, feature selection,
and cutoff/window feature engineering for C-MAPSS.

Sprint 3: column definitions and quality analysis.
Sprint 4: drop-candidate lookup, feature selection, column validation.
Sprint 6: cutoff-based history feature engineering for realistic RUL training.
Future:   sequence construction, LSTM input formatting.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Column schema helpers
# ---------------------------------------------------------------------------

def get_setting_columns() -> list[str]:
    """Return the three operational setting column names."""
    return ["setting_1", "setting_2", "setting_3"]


def get_sensor_columns() -> list[str]:
    """Return all 21 sensor column names in order."""
    return [f"sensor_{i}" for i in range(1, 22)]


def get_feature_columns(include_settings: bool = True) -> list[str]:
    """
    Return the full list of feature columns.

    Parameters
    ----------
    include_settings : bool
        If True (default), prepend setting_1–3 before sensor_1–21.
        If False, return sensor columns only.
    """
    if include_settings:
        return get_setting_columns() + get_sensor_columns()
    return get_sensor_columns()


# ---------------------------------------------------------------------------
# Column quality helpers
# ---------------------------------------------------------------------------

def summarize_column_quality(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """
    Compute basic descriptive statistics for a list of columns.

    Parameters
    ----------
    df      : DataFrame containing the columns to analyze
    columns : list of column names to summarize

    Returns
    -------
    DataFrame with one row per column and fields:
        column, unique_count, missing_count, variance, std, min, mean, max
    """
    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}")

    rows = []
    for col in columns:
        s = df[col]
        rows.append({
            "column":        col,
            "unique_count":  int(s.nunique()),
            "missing_count": int(s.isnull().sum()),
            "variance":      float(s.var()),
            "std":           float(s.std()),
            "min":           float(s.min()),
            "mean":          float(s.mean()),
            "max":           float(s.max()),
        })
    return pd.DataFrame(rows)


def detect_constant_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> list[str]:
    """
    Return column names that have exactly one unique non-null value.

    These are strong drop candidates — they carry zero information.
    """
    return [c for c in columns if df[c].nunique() <= 1]


def detect_low_variance_columns(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float = 1e-8,
) -> list[str]:
    """
    Return column names whose variance is at or below the given threshold.

    Low variance does not guarantee uselessness — columns with small absolute
    range but consistent degradation trends can still be predictive. Review
    before dropping.

    Parameters
    ----------
    threshold : float — variance cutoff (default 1e-8)
    """
    return [c for c in columns if df[c].var() <= threshold]


def summarize_sensor_quality(
    df: pd.DataFrame,
    fd_name: str,
    threshold: float = 1e-8,
) -> pd.DataFrame:
    """
    Build a complete per-column quality report for one FD dataset.

    Parameters
    ----------
    df       : training DataFrame (raw or RUL-labeled; sensor values unchanged)
    fd_name  : label string, e.g. "FD001"
    threshold: variance threshold for is_low_variance flag

    Returns
    -------
    DataFrame with one row per feature column and fields:
        fd, column, column_type, unique_count, missing_count,
        variance, std, min, mean, max, is_constant, is_low_variance
    """
    settings = get_setting_columns()
    sensors  = get_sensor_columns()
    all_cols = settings + sensors

    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{fd_name}: columns not found in DataFrame: {missing}")

    base = summarize_column_quality(df, all_cols)

    base.insert(0, "fd", fd_name)
    base.insert(2, "column_type",
                base["column"].apply(lambda c: "setting" if c in settings else "sensor"))
    base["is_constant"]     = base["variance"] == 0.0
    base["is_low_variance"] = base["variance"] <= threshold

    return base.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature selection utilities  (Sprint 4)
# ---------------------------------------------------------------------------

# Confirmed constant columns per sub-dataset, established from Sprint 3
# train-set analysis. These columns have unique_count == 1 across the full
# training set for that FD and carry zero predictive information.
_CONSTANT_DROP_CANDIDATES: dict[str, list[str]] = {
    "FD001": ["setting_3", "sensor_1", "sensor_5", "sensor_10",
              "sensor_16", "sensor_18", "sensor_19"],
    "FD002": [],
    "FD003": ["setting_3", "sensor_1", "sensor_5",
              "sensor_16", "sensor_18", "sensor_19"],
    "FD004": [],
}


def get_drop_candidates_for_fd(fd_name: str) -> list[str]:
    """
    Return the confirmed constant-column drop candidates for one sub-dataset.

    These were identified in Sprint 3 by running detect_constant_columns()
    on the full training set for each FD. FD002 and FD004 have no constant
    columns because their 6 operating conditions cause all sensors to vary.

    Parameters
    ----------
    fd_name : str — "FD001", "FD002", "FD003", or "FD004"

    Returns
    -------
    List of column name strings (may be empty).
    """
    key = fd_name.upper()
    if key not in _CONSTANT_DROP_CANDIDATES:
        raise ValueError(
            f"Unknown fd_name {fd_name!r}. Expected one of "
            f"{list(_CONSTANT_DROP_CANDIDATES.keys())}."
        )
    return list(_CONSTANT_DROP_CANDIDATES[key])


def select_feature_columns(
    df: pd.DataFrame,
    include_settings: bool = True,
    drop_columns: list[str] | None = None,
) -> list[str]:
    """
    Build the final feature column list for a given DataFrame.

    Starts from the full schema (settings + sensors, or sensors only), then
    removes any columns listed in drop_columns that are actually present.

    Parameters
    ----------
    df               : DataFrame to select from (used only to check presence)
    include_settings : if True, include setting_1–3 in the base set
    drop_columns     : columns to exclude; None or [] means no exclusions

    Returns
    -------
    Ordered list of selected column names.
    """
    base = get_feature_columns(include_settings=include_settings)
    drop_set = set(drop_columns) if drop_columns else set()
    selected = [c for c in base if c in df.columns and c not in drop_set]
    return selected


def validate_feature_columns(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """
    Raise ValueError if any column in feature_cols is missing from df.

    Parameters
    ----------
    df           : DataFrame to check against
    feature_cols : list of expected column names
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Feature columns missing from DataFrame: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


# ---------------------------------------------------------------------------
# Sprint 6 — Cutoff / window feature engineering
# ---------------------------------------------------------------------------

def calculate_recent_slope(values) -> float:
    """
    Compute the linear trend slope over the given values.

    Uses np.polyfit on 0-based integer x-axis. Returns 0.0 when fewer than
    two non-NaN values are available (slope is undefined for a single point).

    Parameters
    ----------
    values : 1-D array-like of numeric values

    Returns
    -------
    float — slope of the best-fit line
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=float)
    slope, _ = np.polyfit(x, arr, 1)
    return float(slope)


def build_history_features(
    history_df: pd.DataFrame,
    feature_cols: list[str],
    windows: list[int] = (5, 10, 20),
) -> dict:
    """
    Build a flat feature dictionary from one engine's history up to a cutoff.

    Feature groups produced per column in feature_cols:
      last_<col>          — sensor value at the final (cutoff) cycle
      mean_w{W}_<col>     — mean of last W observations
      std_w{W}_<col>      — std of last W observations  (0.0 if < 2 points)
      slope_w{W}_<col>    — linear slope over last W observations

    Plus one global feature:
      current_cycle       — the cutoff cycle (max cycle in history_df)

    Parameters
    ----------
    history_df   : DataFrame containing only rows for one engine, cycles <= cutoff
    feature_cols : selected raw sensor/setting column names (no derived columns)
    windows      : list of window sizes; uses all available rows if shorter

    Returns
    -------
    dict — flat feature dictionary (no NaN for any key)
    """
    df_sorted = history_df.sort_values("cycle")
    feat: dict = {}
    feat["current_cycle"] = int(df_sorted["cycle"].iloc[-1])

    for col in feature_cols:
        series = df_sorted[col].to_numpy(dtype=float)

        feat[f"last_{col}"] = float(series[-1]) if len(series) > 0 else 0.0

        for w in windows:
            recent = series[-w:]            # last w rows (or all if shorter)

            feat[f"mean_w{w}_{col}"]  = float(np.nanmean(recent))
            feat[f"std_w{w}_{col}"]   = (float(np.nanstd(recent, ddof=1))
                                          if len(recent) >= 2 else 0.0)
            feat[f"slope_w{w}_{col}"] = calculate_recent_slope(recent)

    return feat


def generate_cutoff_points(
    train_df: pd.DataFrame,
    min_cycle: int = 30,
    step: int = 10,
    include_failure_near_end: bool = True,
) -> pd.DataFrame:
    """
    Generate a table of (engine, cutoff_cycle, RUL) training samples.

    For each engine, cutoff cycles are generated from min_cycle up to
    (but not including) max_cycle in increments of step. When
    include_failure_near_end=True the failure point (cutoff == max_cycle,
    RUL == 0) is appended explicitly.

    max_cycle is recorded in this table ONLY to compute RUL targets.
    It must never be included as a model input feature downstream.

    Parameters
    ----------
    train_df                : full training DataFrame with unit_number and cycle
    min_cycle               : earliest cutoff cycle to include
    step                    : cycle increment between samples
    include_failure_near_end: whether to append the final failure point

    Returns
    -------
    DataFrame with columns: unit_number, cutoff_cycle, max_cycle, RUL, RUL_clipped
    """
    max_cycles = train_df.groupby("unit_number")["cycle"].max()
    rows = []

    for engine_id, max_cycle in max_cycles.items():
        cutoffs = list(range(min_cycle, max_cycle, step))
        if include_failure_near_end:
            if not cutoffs or cutoffs[-1] != max_cycle:
                cutoffs.append(int(max_cycle))

        for cutoff in cutoffs:
            rul = int(max_cycle) - int(cutoff)
            rows.append({
                "unit_number":  engine_id,
                "cutoff_cycle": int(cutoff),
                "max_cycle":    int(max_cycle),
                "RUL":          rul,
                "RUL_clipped":  min(rul, 125),
            })

    return pd.DataFrame(rows).reset_index(drop=True)


def build_cutoff_feature_dataset(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    min_cycle: int = 30,
    step: int = 10,
    cap: int = 125,
    windows: list[int] = (5, 10, 20),
) -> pd.DataFrame:
    """
    Build an engine-level feature dataset using partial history windows.

    Each row represents one engine at one cutoff cycle: the model observes
    sensor data up to that cycle and must predict remaining RUL. This mirrors
    the test-time prediction scenario where the full run-to-failure is unknown.

    Leakage prevention:
      - History slice is strictly rows with cycle <= cutoff_cycle.
      - max_cycle is NOT included in any feature column.
      - Features are derived only from the sliced history.

    Parameters
    ----------
    train_df     : raw or RUL-labeled training DataFrame
    feature_cols : selected raw sensor/setting columns (no derived columns)
    min_cycle    : earliest cutoff (default 30)
    step         : cycle step between cutoffs (default 10)
    cap          : RUL clipping ceiling (default 125)
    windows      : rolling window sizes for statistics

    Returns
    -------
    DataFrame — one row per (engine, cutoff). Columns:
        unit_number, cutoff_cycle, RUL, RUL_clipped, <engineered features>
    """
    cutoff_table = generate_cutoff_points(
        train_df, min_cycle=min_cycle, step=step, include_failure_near_end=True
    )
    # Re-apply cap to allow custom cap values
    cutoff_table["RUL_clipped"] = cutoff_table["RUL"].clip(upper=cap)

    rows = []
    for engine_id, engine_group in train_df.groupby("unit_number", sort=True):
        engine_sorted  = engine_group.sort_values("cycle")
        engine_cutoffs = cutoff_table[cutoff_table["unit_number"] == engine_id]

        for _, cp in engine_cutoffs.iterrows():
            cutoff_cycle = int(cp["cutoff_cycle"])
            history      = engine_sorted[engine_sorted["cycle"] <= cutoff_cycle]

            if len(history) == 0:
                continue

            feat = build_history_features(history, feature_cols, windows=windows)
            feat["unit_number"]  = engine_id
            feat["cutoff_cycle"] = cutoff_cycle
            feat["RUL"]          = int(cp["RUL"])
            feat["RUL_clipped"]  = int(cp["RUL_clipped"])
            rows.append(feat)

    result = pd.DataFrame(rows)
    meta   = ["unit_number", "cutoff_cycle", "RUL", "RUL_clipped"]
    other  = [c for c in result.columns if c not in meta]
    return result[meta + other].reset_index(drop=True)


def build_test_history_feature_dataset(
    test_df: pd.DataFrame,
    feature_cols: list[str],
    windows: list[int] = (5, 10, 20),
) -> pd.DataFrame:
    """
    Build features from each test engine's full available history.

    C-MAPSS test files are truncated before failure. We use the entire
    available trajectory for each engine to make a single prediction.
    No RUL is attached here — ground truth is kept separate in RUL_FDxxx.txt.

    Parameters
    ----------
    test_df      : raw test DataFrame (no RUL column)
    feature_cols : selected raw sensor/setting columns

    Returns
    -------
    DataFrame — exactly one row per test engine, sorted by unit_number.
        Columns: unit_number, current_cycle, <engineered features>
    """
    rows = []
    for engine_id, engine_group in test_df.groupby("unit_number", sort=True):
        engine_sorted = engine_group.sort_values("cycle")
        feat = build_history_features(engine_sorted, feature_cols, windows=windows)
        feat["unit_number"] = engine_id
        rows.append(feat)

    result  = pd.DataFrame(rows)
    meta    = ["unit_number", "current_cycle"]
    other   = [c for c in result.columns if c not in meta]
    return result[meta + other].reset_index(drop=True)
