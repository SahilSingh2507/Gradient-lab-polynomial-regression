"""Pure NumPy cost functions, predictions, and analytical gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gradient_lab.exceptions import DataValidationError, OptimizationError

CostFunctionName = Literal["mse", "mae", "huber"]
SUPPORTED_COST_FUNCTIONS: tuple[CostFunctionName, ...] = ("mse", "mae", "huber")

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GradientResult:
    """Analytical cost and gradients for linear parameters (weights, bias)."""

    cost: float
    grad_weights: FloatArray
    grad_bias: float


def ensure_feature_matrix(X: np.ndarray | list[float] | list[list[float]]) -> FloatArray:
    """Validate and coerce feature input into a finite 2D float64 array of shape (m, n)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise DataValidationError(f"Expected 1D or 2D feature array, got {arr.ndim}D.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise DataValidationError("Feature matrix cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise DataValidationError("Feature matrix contains NaN or infinite values.")
    return arr


def ensure_target_vector(y: np.ndarray | list[float]) -> FloatArray:
    """Validate and coerce target input into a finite 1D float64 array of shape (m,)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise DataValidationError(f"Expected 1D target vector, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise DataValidationError("Target vector cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise DataValidationError("Target vector contains NaN or infinite values.")
    return arr


def validate_xy(
    X: np.ndarray | list[float] | list[list[float]],
    y: np.ndarray | list[float],
) -> tuple[FloatArray, FloatArray]:
    """Validate matching feature matrix X (m, n) and target vector y (m,)."""
    X_arr = ensure_feature_matrix(X)
    y_arr = ensure_target_vector(y)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise DataValidationError(
            f"Sample count mismatch: X has {X_arr.shape[0]} rows, y has {y_arr.shape[0]} elements."
        )
    return X_arr, y_arr


def normalize_weights(weights: np.ndarray | float | list[float], n_features: int) -> FloatArray:
    """Coerce scalar or vector weights into a finite 1D float64 vector of shape (n_features,)."""
    w_arr = np.asarray(weights, dtype=np.float64)
    if w_arr.ndim == 0:
        w_arr = np.full((n_features,), float(w_arr), dtype=np.float64)
    else:
        w_arr = w_arr.ravel()
    if w_arr.shape[0] != n_features:
        raise OptimizationError(
            f"Weight dimension mismatch: expected {n_features}, got {w_arr.shape[0]}."
        )
    if not np.all(np.isfinite(w_arr)):
        raise OptimizationError("Weights contain NaN or infinite values.")
    return w_arr


def predict_linear(
    X: np.ndarray | list[float] | list[list[float]],
    weights: np.ndarray | float | list[float],
    bias: float,
) -> FloatArray:
    """Compute linear predictions y_hat = X @ w + b."""
    X_arr = ensure_feature_matrix(X)
    w_arr = normalize_weights(weights, X_arr.shape[1])
    if not np.isfinite(bias):
        raise OptimizationError("Bias must be finite.")
    return X_arr @ w_arr + float(bias)


def compute_cost(
    y_true: FloatArray,
    y_pred: FloatArray,
    cost_fn: CostFunctionName = "mse",
    huber_delta: float = 1.0,
) -> float:
    """Compute scalar cost J for predictions y_pred against targets y_true.

    For MSE, uses the optimization convention J = (1 / 2m) * sum((y_pred - y_true)^2).
    """
    y_t = ensure_target_vector(y_true)
    y_p = ensure_target_vector(y_pred)
    if y_t.shape[0] != y_p.shape[0]:
        raise DataValidationError("y_true and y_pred must have the same length.")

    residuals = y_p - y_t
    if cost_fn == "mse":
        return float(0.5 * np.mean(residuals**2))
    if cost_fn == "mae":
        return float(np.mean(np.abs(residuals)))
    if cost_fn == "huber":
        if huber_delta <= 0:
            raise OptimizationError("Huber delta must be positive.")
        abs_err = np.abs(residuals)
        quadratic = np.minimum(abs_err, huber_delta)
        linear = abs_err - quadratic
        return float(np.mean(0.5 * quadratic**2 + huber_delta * linear))
    raise OptimizationError(f"Unsupported cost function: {cost_fn!r}")


def compute_cost_and_gradients(
    X: np.ndarray | list[float] | list[list[float]],
    y: np.ndarray | list[float],
    weights: np.ndarray | float | list[float],
    bias: float,
    cost_fn: CostFunctionName = "mse",
    huber_delta: float = 1.0,
) -> GradientResult:
    """Compute cost J(w, b) and exact analytical partial derivatives dJ/dw and dJ/db."""
    X_arr, y_arr = validate_xy(X, y)
    m, n = X_arr.shape
    w_arr = normalize_weights(weights, n)
    if not np.isfinite(bias):
        raise OptimizationError("Bias must be finite.")

    y_pred = X_arr @ w_arr + float(bias)
    residuals = y_pred - y_arr

    if cost_fn == "mse":
        cost = float(0.5 * np.mean(residuals**2))
        residual_deriv = residuals
    elif cost_fn == "mae":
        cost = float(np.mean(np.abs(residuals)))
        residual_deriv = np.sign(residuals)
    elif cost_fn == "huber":
        if huber_delta <= 0:
            raise OptimizationError("Huber delta must be positive.")
        abs_err = np.abs(residuals)
        quadratic = np.minimum(abs_err, huber_delta)
        linear = abs_err - quadratic
        cost = float(np.mean(0.5 * quadratic**2 + huber_delta * linear))
        residual_deriv = np.where(abs_err <= huber_delta, residuals, huber_delta * np.sign(residuals))
    else:
        raise OptimizationError(f"Unsupported cost function: {cost_fn!r}")

    grad_w = (X_arr.T @ residual_deriv) / m
    grad_b = float(np.mean(residual_deriv))
    return GradientResult(cost=cost, grad_weights=grad_w, grad_bias=grad_b)


def compute_cost_grid_1d(
    x: np.ndarray,
    y: np.ndarray,
    w_values: np.ndarray,
    b_values: np.ndarray,
    cost_fn: CostFunctionName = "mse",
    huber_delta: float = 1.0,
) -> FloatArray:
    """Evaluate cost surface J(w, b) over a 2D mesh of weights and biases for 1D regression.

    Returns array of shape (len(b_values), len(w_values)) so rows index b and cols index w.
    """
    X_arr, y_arr = validate_xy(x, y)
    if X_arr.shape[1] != 1:
        raise DataValidationError("2D cost surface grid requires a single feature (1D x).")
    x_1d = X_arr[:, 0]

    # Broadcast shapes: (B, W, m)
    W_grid, B_grid = np.meshgrid(w_values, b_values)
    preds = W_grid[..., np.newaxis] * x_1d[np.newaxis, np.newaxis, :] + B_grid[..., np.newaxis]
    residuals = preds - y_arr[np.newaxis, np.newaxis, :]

    if cost_fn == "mse":
        return np.asarray(0.5 * np.mean(residuals**2, axis=-1), dtype=np.float64)
    if cost_fn == "mae":
        return np.asarray(np.mean(np.abs(residuals), axis=-1), dtype=np.float64)
    if cost_fn == "huber":
        abs_err = np.abs(residuals)
        quadratic = np.minimum(abs_err, huber_delta)
        linear = abs_err - quadratic
        return np.asarray(
            np.mean(0.5 * quadratic**2 + huber_delta * linear, axis=-1),
            dtype=np.float64,
        )
    raise OptimizationError(f"Unsupported cost function: {cost_fn!r}")
