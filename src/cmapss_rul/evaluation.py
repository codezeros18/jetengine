"""
evaluation.py — Prediction metrics and reporting for C-MAPSS RUL models.

Sprint 5: regression metrics, NASA asymmetric score, combined evaluator.
Sprint 7: prediction DataFrame builder for per-engine analysis.
Future:   residual plots, RUL-vs-actual curves, per-engine score breakdown.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute standard regression metrics.

    Parameters
    ----------
    y_true : array-like of true RUL values
    y_pred : array-like of predicted RUL values

    Returns
    -------
    dict with keys: MAE, RMSE, R2
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE":  float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2":   float(r2_score(y_true, y_pred)),
    }


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    NASA asymmetric health score for RUL prediction.

    Convention:  d = y_pred - y_true
      d < 0  : early prediction (conservative) — penalized less
               contribution = exp(-d / 13) - 1
      d >= 0 : late prediction (over-optimistic) — penalized more
               contribution = exp(d / 10) - 1

    Lower score is better. A perfect predictor scores 0.
    Late errors are penalized roughly 1.7× more than early errors of the
    same magnitude, reflecting the asymmetric cost of false safety assurance
    in prognostics applications.

    Parameters
    ----------
    y_true : array-like of true RUL values
    y_pred : array-like of predicted RUL values

    Returns
    -------
    float — total NASA score (sum over all samples)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    d = y_pred - y_true
    scores = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(scores.sum())


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute MAE, RMSE, R2, and NASA score in one call.

    Parameters
    ----------
    y_true : array-like of true RUL values
    y_pred : array-like of predicted RUL values

    Returns
    -------
    dict with keys: MAE, RMSE, R2, NASA_score
    """
    metrics = regression_metrics(y_true, y_pred)
    metrics["NASA_score"] = nasa_score(y_true, y_pred)
    return metrics


def create_prediction_dataframe(
    unit_numbers,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra_cols: dict | None = None,
) -> pd.DataFrame:
    """
    Build a per-row prediction DataFrame for analysis and export.

    Parameters
    ----------
    unit_numbers : array-like of engine IDs (may repeat for cutoff datasets)
    y_true       : array-like of ground-truth RUL values
    y_pred       : array-like of predicted RUL values
    extra_cols   : optional dict of {col_name: array} to append (e.g. cutoff_cycle)

    Returns
    -------
    DataFrame with columns: unit_number, y_true, y_pred, error, abs_error
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error  = y_pred - y_true

    df = pd.DataFrame({
        "unit_number": np.asarray(unit_numbers),
        "y_true":      y_true,
        "y_pred":      y_pred,
        "error":       error,
        "abs_error":   np.abs(error),
    })
    if extra_cols:
        for col, values in extra_cols.items():
            df[col] = np.asarray(values)
    return df
