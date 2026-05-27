"""
modeling.py — Baseline regression models for C-MAPSS RUL prediction.

Sprint 5: MeanRegressor, Ridge, RandomForest, HistGradientBoosting,
          optional XGBoost, unified fit-evaluate helper.
Sprint 7: cutoff-dataset column gating, engine-based split, model bundle
          save/load, batch training helper.
Sprint 8: end-to-end reusable pipeline for one FD with feature caching.
Future:   LSTM, CNN-LSTM, Transformer, sequence-based training.
"""

import os
import time as _time
import warnings
import numpy as np
import joblib
import pandas as pd
from sklearn.linear_model    import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble        import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler

from cmapss_rul.evaluation import evaluate_predictions, create_prediction_dataframe

# Imported here so train_cutoff_pipeline_for_fd is self-contained.
# None of these modules import from modeling.py, so no circular dependency.
from cmapss_rul.data_loader   import load_fd_dataset
from cmapss_rul.preprocessing import add_train_rul
from cmapss_rul.features      import (
    get_drop_candidates_for_fd,
    select_feature_columns,
    build_cutoff_feature_dataset,
    build_test_history_feature_dataset,
)


# ---------------------------------------------------------------------------
# Mean baseline
# ---------------------------------------------------------------------------

class MeanRegressor:
    """
    Trivial baseline that always predicts the training mean.

    Establishes the floor — any useful model must beat this.
    """

    def __init__(self):
        self._mean: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanRegressor":
        self._mean = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError("Call fit() before predict().")
        return np.full(len(X), self._mean, dtype=np.float32)

    def __repr__(self) -> str:
        return f"MeanRegressor(mean={self._mean})"


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def train_ridge_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Ridge:
    """Fit and return a Ridge regression model."""
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_random_forest_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int | None = None,
    random_state: int = 42,
) -> RandomForestRegressor:
    """
    Fit and return a RandomForestRegressor.

    Parameters kept moderate (n_estimators=100) so training finishes in
    reasonable time on a laptop for all four FD datasets.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_hist_gradient_boosting_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    """
    Fit and return a HistGradientBoostingRegressor.

    Used as a strong gradient-boosting baseline that requires no extra
    installation — it ships with scikit-learn >= 0.21.
    """
    model = HistGradientBoostingRegressor(random_state=random_state)
    model.fit(X_train, y_train)
    return model


def train_xgboost_model_optional(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """
    Fit an XGBoost model if xgboost is installed; return None otherwise.

    The caller is responsible for checking whether the returned value is None
    before using it. This function never raises ImportError.
    """
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=random_state,
            verbosity=0,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model
    except ImportError:
        warnings.warn(
            "xgboost is not installed — XGBoost model skipped. "
            "Install with: pip install xgboost",
            UserWarning,
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Sprint 8.5 — Advanced model trainers
# ---------------------------------------------------------------------------

def train_linear_regression_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> LinearRegression:
    """Fit and return a plain OLS LinearRegression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_lasso_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Lasso:
    """Fit and return a Lasso regression model."""
    model = Lasso(alpha=alpha, max_iter=5000)
    model.fit(X_train, y_train)
    return model


def train_elasticnet_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
) -> ElasticNet:
    """Fit and return an ElasticNet regression model."""
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)
    model.fit(X_train, y_train)
    return model


def train_extra_trees_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    random_state: int = 42,
) -> ExtraTreesRegressor:
    """Fit and return an ExtraTreesRegressor (laptop-safe params)."""
    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """
    Fit and return an XGBRegressor with tuned params; return None if not installed.

    Uses slower learning_rate (0.03) and more estimators (500) than the old
    train_xgboost_model_optional so it generalises better.
    """
    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=random_state,
            verbosity=0,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model
    except ImportError:
        warnings.warn(
            "xgboost not installed — XGBoost skipped. pip install xgboost",
            UserWarning, stacklevel=2,
        )
        return None


def train_lightgbm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """Fit and return an LGBMRegressor; return None if lightgbm not installed."""
    try:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        return model
    except ImportError:
        warnings.warn(
            "lightgbm not installed — LightGBM skipped. pip install lightgbm",
            UserWarning, stacklevel=2,
        )
        return None


def train_catboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """Fit and return a CatBoostRegressor; return None if catboost not installed."""
    try:
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(
            iterations=500,
            learning_rate=0.03,
            depth=6,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
        )
        model.fit(X_train, y_train)
        return model
    except ImportError:
        warnings.warn(
            "catboost not installed — CatBoost skipped. pip install catboost",
            UserWarning, stacklevel=2,
        )
        return None


class SimpleEnsembleRegressor:
    """
    Simple average ensemble over a fixed set of pre-fitted strong models.

    Implements the sklearn predict interface so it can be saved in a model
    bundle and used transparently in any evaluation helper.
    """

    _STRONG = frozenset({
        "RandomForest", "HistGradientBoosting",
        "XGBoost", "LightGBM", "CatBoost",
    })

    def __init__(self, models: dict):
        """
        Parameters
        ----------
        models : dict of {model_name: fitted_model}
            Only names in _STRONG are kept; the rest are ignored.
        """
        self._models = {k: v for k, v in models.items() if k in self._STRONG}
        if len(self._models) < 2:
            raise ValueError(
                f"SimpleEnsembleRegressor needs >= 2 strong models; got {list(self._models)}"
            )

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.stack([m.predict(X) for m in self._models.values()], axis=0)
        return preds.mean(axis=0)

    def __repr__(self) -> str:
        return f"SimpleEnsembleRegressor({list(self._models.keys())})"


def create_simple_ensemble(prediction_dict: dict) -> np.ndarray | None:
    """
    Average val/test predictions from available strong models.

    Parameters
    ----------
    prediction_dict : {model_name: np.ndarray of predictions}

    Returns
    -------
    Averaged prediction array, or None if fewer than 2 strong models present.
    """
    STRONG = {"RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"}
    available = {k: np.asarray(v) for k, v in prediction_dict.items() if k in STRONG}
    if len(available) < 2:
        return None
    return np.stack(list(available.values()), axis=0).mean(axis=0)


# ---------------------------------------------------------------------------
# Unified fit-and-evaluate helper
# ---------------------------------------------------------------------------

def fit_and_evaluate_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
) -> tuple:
    """
    Fit a model on training data, evaluate on validation data.

    Works with any sklearn-compatible model (has .fit() and .predict()).

    Parameters
    ----------
    model   : unfitted sklearn-compatible model or MeanRegressor
    X_train : (n_train, n_features) array
    y_train : (n_train,) array
    X_val   : (n_val, n_features) array
    y_val   : (n_val,) array

    Returns
    -------
    fitted_model, metrics_dict
        metrics_dict keys: MAE, RMSE, R2, NASA_score
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    metrics = evaluate_predictions(y_val, y_pred)
    return model, metrics


# ---------------------------------------------------------------------------
# Sprint 7 — Cutoff dataset utilities
# ---------------------------------------------------------------------------

# Columns that carry metadata or targets — never model inputs
_EXCLUDED_FROM_FEATURES = {
    "unit_number", "cutoff_cycle", "max_cycle", "RUL", "RUL_clipped",
}


def get_model_input_columns(df: pd.DataFrame) -> list[str]:
    """
    Return ordered list of model-input columns from a cutoff or test feature DataFrame.

    Removes unit_number, cutoff_cycle, max_cycle, RUL, RUL_clipped so that
    no metadata or target leaks into the feature matrix.

    Parameters
    ----------
    df : cutoff feature DataFrame or test history feature DataFrame

    Returns
    -------
    List of column names safe to pass as model input.
    """
    cols = [c for c in df.columns if c not in _EXCLUDED_FROM_FEATURES]
    if not cols:
        raise ValueError("No model-input columns remain after excluding metadata/targets.")
    return cols


def split_cutoff_dataset_by_engine(
    cutoff_df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a cutoff feature DataFrame into train/val by engine.

    All cutoff samples that belong to one engine go entirely to one split,
    preventing temporal leakage from the same engine's trajectory.

    Parameters
    ----------
    cutoff_df    : output of build_cutoff_feature_dataset — has unit_number column
    val_size     : fraction of engines to assign to validation
    random_state : random seed

    Returns
    -------
    train_cutoff_df, val_cutoff_df — both reset-indexed
    """
    engines = sorted(cutoff_df["unit_number"].unique())
    train_engines, val_engines = train_test_split(
        engines, test_size=val_size, random_state=random_state
    )
    train_set = set(train_engines)
    val_set   = set(val_engines)

    train_df = cutoff_df[cutoff_df["unit_number"].isin(train_set)].copy().reset_index(drop=True)
    val_df   = cutoff_df[cutoff_df["unit_number"].isin(val_set)].copy().reset_index(drop=True)
    return train_df, val_df


def train_cutoff_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> dict:
    """
    Train all baseline models on the cutoff feature dataset.

    Returns a dict of {model_name: fitted_model}. XGBoost is included only
    if the package is installed; its absence is reported but does not crash.

    Parameters
    ----------
    X_train      : (n_samples, n_features) scaled feature array
    y_train      : (n_samples,) target array
    random_state : random seed for reproducible models

    Returns
    -------
    dict mapping model name string to fitted model object
    """
    fitted: dict = {}

    mean_reg = MeanRegressor()
    mean_reg.fit(X_train, y_train)
    fitted["MeanRegressor"] = mean_reg

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    fitted["Ridge"] = ridge

    rf = RandomForestRegressor(
        n_estimators=100, n_jobs=-1, random_state=random_state
    )
    rf.fit(X_train, y_train)
    fitted["RandomForest"] = rf

    hgb = HistGradientBoostingRegressor(random_state=random_state)
    hgb.fit(X_train, y_train)
    fitted["HistGradientBoosting"] = hgb

    xgb = train_xgboost_model_optional(X_train, y_train, random_state=random_state)
    if xgb is not None:
        fitted["XGBoost"] = xgb

    return fitted


def save_model_bundle(
    path: str,
    model,
    scaler,
    feature_columns: list[str],
    metadata: dict | None = None,
) -> None:
    """
    Persist a trained model together with its scaler and feature schema.

    The bundle can be loaded with load_model_bundle() and used for inference
    on any DataFrame that contains the same feature columns.

    Parameters
    ----------
    path            : full file path ending in .joblib
    model           : fitted sklearn-compatible model
    scaler          : fitted sklearn scaler used to transform features
    feature_columns : ordered list of column names the model expects
    metadata        : optional dict of extra info (fd_name, target, RMSE, …)
    """
    bundle = {
        "model":           model,
        "scaler":          scaler,
        "feature_columns": feature_columns,
        "metadata":        metadata or {},
    }
    joblib.dump(bundle, path)


def load_model_bundle(path: str) -> dict:
    """
    Load a model bundle saved by save_model_bundle().

    Returns
    -------
    dict with keys: model, scaler, feature_columns, metadata
    """
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Sprint 8 — Reusable end-to-end pipeline for one FD dataset
# ---------------------------------------------------------------------------

def train_cutoff_pipeline_for_fd(
    fd_name: str,
    fd_number: int,
    min_cycle: int = 30,
    step: int = 10,
    cap: int = 125,
    windows: list | None = None,
    val_size: float = 0.2,
    random_state: int = 42,
    use_cache: bool = True,
    reports_dir: str = "outputs/reports",
    models_dir: str = "outputs/models",
    predictions_dir: str = "outputs/predictions",
    features_dir: str = "outputs/features",
) -> dict:
    """
    Run the complete cutoff-feature training pipeline for one C-MAPSS sub-dataset.

    Steps
    -----
    1.  Load raw train / test / RUL files.
    2.  Compute train RUL labels.
    3.  Select raw feature columns (drop confirmed constant columns).
    4.  Build cutoff feature dataset and test history feature dataset —
        loaded from CSV cache if available and use_cache=True.
    5.  Split cutoff dataset by engine (no row overlap between splits).
    6.  Validate no engine leakage.
    7.  Fit StandardScaler on train cutoff features only.
    8.  For each target in {RUL, RUL_clipped}:
          a. Train all baseline models.
          b. Evaluate on validation split.
          c. Select best model by validation RMSE.
          d. Save model bundle.
          e. Save validation prediction CSV.
    9.  Run diagnostic test evaluation after model selection
        (test RUL is never seen before the best model is chosen).
    10. Return a result dict for combined reporting.

    Parameters
    ----------
    fd_name      : e.g. "FD001"
    fd_number    : 1 / 2 / 3 / 4
    min_cycle    : earliest cutoff to include
    step         : cycle increment between cutoff samples
    cap          : RUL clipping ceiling
    windows      : rolling window sizes (default [5, 10, 20])
    val_size     : engine fraction for validation
    random_state : random seed
    use_cache    : load pre-built feature CSVs if they exist
    *_dir        : output directory paths (relative to project root)

    Returns
    -------
    dict with keys:
        fd_name, train_shape, raw_feature_count, dropped_columns,
        cutoff_shape, test_feat_shape, model_input_features,
        train_cut_rows, val_cut_rows, train_engines, val_engines,
        engine_overlap, feature_build_time,
        comparison_rows   (list of dicts — one per model×target),
        diagnostic_rows   (list of dicts — test diagnostic results)
    """
    if windows is None:
        windows = [5, 10, 20]

    TARGETS = [("RUL", "RUL"), ("RUL_clipped", "RUL_clipped")]

    for d in [reports_dir, models_dir, predictions_dir, features_dir]:
        os.makedirs(d, exist_ok=True)

    # -- 1. Load raw data
    train_raw, test_df, rul_df = load_fd_dataset(fd_number)
    train_df = add_train_rul(train_raw)

    # -- 2. Feature selection
    drop_cols    = get_drop_candidates_for_fd(fd_name)
    feature_cols = select_feature_columns(train_df, include_settings=True,
                                          drop_columns=drop_cols)

    # -- 3. Build / load cached features
    cache_cutoff = os.path.join(features_dir, f"{fd_name}_cutoff_features.csv")
    cache_test   = os.path.join(features_dir, f"{fd_name}_test_history_features.csv")

    t0 = _time.time()
    if use_cache and os.path.isfile(cache_cutoff) and os.path.isfile(cache_test):
        cutoff_df    = pd.read_csv(cache_cutoff)
        test_feat_df = pd.read_csv(cache_test)
        # Restore integer types after CSV round-trip
        for col in ["unit_number", "cutoff_cycle", "RUL", "RUL_clipped"]:
            if col in cutoff_df.columns:
                cutoff_df[col] = cutoff_df[col].astype(int)
        if "unit_number" in test_feat_df.columns:
            test_feat_df["unit_number"] = test_feat_df["unit_number"].astype(int)
        cache_loaded = True
    else:
        cutoff_df    = build_cutoff_feature_dataset(
            train_df, feature_cols,
            min_cycle=min_cycle, step=step, cap=cap, windows=windows,
        )
        test_feat_df = build_test_history_feature_dataset(
            test_df, feature_cols, windows=windows
        )
        cutoff_df.to_csv(cache_cutoff, index=False)
        test_feat_df.to_csv(cache_test, index=False)
        cache_loaded = False
    build_time = _time.time() - t0

    # -- 4. Engine-based split
    train_cut, val_cut = split_cutoff_dataset_by_engine(
        cutoff_df, val_size=val_size, random_state=random_state
    )
    n_train_eng = train_cut["unit_number"].nunique()
    n_val_eng   = val_cut["unit_number"].nunique()
    overlap     = set(train_cut["unit_number"]) & set(val_cut["unit_number"])

    # -- 5. Validation assertions
    assert len(overlap) == 0, f"{fd_name}: engine overlap in split: {overlap}"
    model_feat_cols = get_model_input_columns(train_cut)
    leakage = [c for c in model_feat_cols if c in _EXCLUDED_FROM_FEATURES]
    assert not leakage, f"{fd_name}: leakage columns: {leakage}"
    assert "max_cycle" not in cutoff_df.columns
    assert cutoff_df.isnull().sum().sum() == 0, f"{fd_name}: NaN in cutoff dataset"
    test_feat_cols = get_model_input_columns(test_feat_df)
    assert test_feat_cols == model_feat_cols, f"{fd_name}: test/train column mismatch"

    # -- 6. Fit scaler on train split only
    X_train_raw = train_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_val_raw   = val_cut[model_feat_cols].to_numpy(dtype=np.float32)
    X_test_raw  = test_feat_df[test_feat_cols].to_numpy(dtype=np.float32)

    scaler  = StandardScaler()
    scaler.fit(X_train_raw)
    X_train = scaler.transform(X_train_raw).astype(np.float32)
    X_val   = scaler.transform(X_val_raw).astype(np.float32)
    X_test  = scaler.transform(X_test_raw).astype(np.float32)

    comparison_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    best_per_target: dict       = {}

    # -- 7. Per-target training loop
    for target_col, target_label in TARGETS:
        y_train = train_cut[target_col].to_numpy(dtype=np.float32)
        y_val   = val_cut[target_col].to_numpy(dtype=np.float32)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted_models = train_cutoff_models(X_train, y_train,
                                                random_state=random_state)

        best_rmse  = np.inf
        best_name  = ""
        best_model = None
        best_pred  = None

        for model_name, model in fitted_models.items():
            y_pred  = model.predict(X_val)
            metrics = evaluate_predictions(y_val, y_pred)

            row = {
                "fd":         fd_name,
                "target":     target_label,
                "model":      model_name,
                "val_MAE":    round(metrics["MAE"],        2),
                "val_RMSE":   round(metrics["RMSE"],       2),
                "val_R2":     round(metrics["R2"],         4),
                "val_NASA":   round(metrics["NASA_score"], 1),
                "train_rows": len(train_cut),
                "val_rows":   len(val_cut),
                "n_features": len(model_feat_cols),
                "cache_loaded": cache_loaded,
            }
            comparison_rows.append(row)

            if model_name != "MeanRegressor" and metrics["RMSE"] < best_rmse:
                best_rmse  = metrics["RMSE"]
                best_name  = model_name
                best_model = model
                best_pred  = y_pred.copy()

        best_per_target[target_label] = {
            "model": best_name, "val_RMSE": round(best_rmse, 2)
        }

        # Save bundle
        bundle_path = os.path.join(
            models_dir, f"best_{fd_name}_cutoff_{target_label}_model.joblib"
        )
        save_model_bundle(
            path=bundle_path,
            model=best_model,
            scaler=scaler,
            feature_columns=model_feat_cols,
            metadata={
                "fd": fd_name, "target": target_label,
                "model_name": best_name, "val_RMSE": round(best_rmse, 2),
                "n_features": len(model_feat_cols),
                "min_cycle": min_cycle, "step": step,
                "cap": cap, "windows": windows,
            },
        )

        # Save validation predictions
        val_pred_df = create_prediction_dataframe(
            unit_numbers = val_cut["unit_number"].values,
            y_true       = y_val,
            y_pred       = best_pred,
            extra_cols   = {"cutoff_cycle": val_cut["cutoff_cycle"].values},
        )
        val_pred_df.to_csv(
            os.path.join(predictions_dir,
                         f"{fd_name}_cutoff_validation_predictions_{target_label}.csv"),
            index=False,
        )

        # -- 8. Diagnostic test eval (after selection — test RUL never seen before)
        y_test_raw = rul_df["RUL"].to_numpy(dtype=np.float32)
        y_test_pred = best_model.predict(X_test)

        m_raw = evaluate_predictions(y_test_raw, y_test_pred)
        diagnostic_rows.append({
            "fd": fd_name, "target": target_label, "model": best_name,
            "eval_against": "raw_test_RUL",
            "MAE":  round(m_raw["MAE"],        2),
            "RMSE": round(m_raw["RMSE"],        2),
            "R2":   round(m_raw["R2"],          4),
            "NASA": round(m_raw["NASA_score"],  1),
        })

        if target_label == "RUL_clipped":
            y_test_clipped = np.clip(y_test_raw, None, cap)
            m_clip = evaluate_predictions(y_test_clipped, y_test_pred)
            diagnostic_rows.append({
                "fd": fd_name, "target": target_label, "model": best_name,
                "eval_against": "clipped_test_RUL",
                "MAE":  round(m_clip["MAE"],       2),
                "RMSE": round(m_clip["RMSE"],       2),
                "R2":   round(m_clip["R2"],         4),
                "NASA": round(m_clip["NASA_score"], 1),
            })

        # Save test predictions
        test_pred_df = create_prediction_dataframe(
            unit_numbers = test_feat_df["unit_number"].values,
            y_true       = y_test_raw,
            y_pred       = y_test_pred,
            extra_cols   = {"current_cycle": test_feat_df["current_cycle"].values},
        )
        test_pred_df.to_csv(
            os.path.join(predictions_dir,
                         f"{fd_name}_test_predictions_cutoff_{target_label}.csv"),
            index=False,
        )

        # Save per-FD per-target diagnostic metrics
        pd.DataFrame(
            [r for r in diagnostic_rows if r["fd"] == fd_name
             and r["target"] == target_label]
        ).to_csv(
            os.path.join(reports_dir,
                         f"{fd_name}_cutoff_test_diagnostic_metrics_{target_label}.csv"),
            index=False,
        )

    return {
        "fd_name":             fd_name,
        "train_shape":         train_df.shape,
        "raw_feature_count":   len(feature_cols),
        "dropped_columns":     drop_cols,
        "cutoff_shape":        cutoff_df.shape,
        "test_feat_shape":     test_feat_df.shape,
        "model_input_features": len(model_feat_cols),
        "train_cut_rows":      len(train_cut),
        "val_cut_rows":        len(val_cut),
        "train_engines":       n_train_eng,
        "val_engines":         n_val_eng,
        "engine_overlap":      len(overlap),
        "feature_build_time":  round(build_time, 1),
        "cache_loaded":        cache_loaded,
        "comparison_rows":     comparison_rows,
        "diagnostic_rows":     diagnostic_rows,
        "best_per_target":     best_per_target,
    }
