"""Evaluation metrics for regression models implemented from scratch in NumPy."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from gradient_lab.exceptions import DataValidationError
from gradient_lab.math_engine.losses import ensure_target_vector

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RegressionMetrics:
    """Standard regression evaluation metrics."""

    mse: float
    half_mse: float
    rmse: float
    mae: float
    r2: float

    def to_dict(self) -> dict[str, float]:
        """Return dictionary representation of metrics."""
        return asdict(self)


def _validate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[FloatArray, FloatArray]:
    y_t = ensure_target_vector(y_true)
    y_p = ensure_target_vector(y_pred)
    if y_t.shape[0] != y_p.shape[0]:
        raise DataValidationError(
            f"Prediction length mismatch: y_true has {y_t.shape[0]}, y_pred has {y_p.shape[0]}."
        )
    return y_t, y_p


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute standard Mean Squared Error: (1/m) * sum((y_pred - y_true)^2)."""
    y_t, y_p = _validate_predictions(y_true, y_pred)
    return float(np.mean((y_p - y_t) ** 2))


def half_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Half Mean Squared Error: (1/2m) * sum((y_pred - y_true)^2)."""
    return 0.5 * mean_squared_error(y_true, y_pred)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error: (1/m) * sum(|y_pred - y_true|)."""
    y_t, y_p = _validate_predictions(y_true, y_pred)
    return float(np.mean(np.abs(y_p - y_t)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Coefficient of Determination (R^2).

    Handles zero-variance targets cleanly without dividing by zero.
    """
    y_t, y_p = _validate_predictions(y_true, y_pred)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if np.isclose(ss_res, 0.0) else 0.0
    return float(1.0 - (ss_res / ss_tot))


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """Compute all standard regression metrics in one call."""
    mse = mean_squared_error(y_true, y_pred)
    return RegressionMetrics(
        mse=mse,
        half_mse=0.5 * mse,
        rmse=float(np.sqrt(mse)),
        mae=mean_absolute_error(y_true, y_pred),
        r2=r2_score(y_true, y_pred),
    )
