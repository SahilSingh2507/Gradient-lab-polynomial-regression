"""Linear Regression model implemented from scratch using NumPy."""

from __future__ import annotations

import numpy as np

from gradient_lab.exceptions import ModelConfigurationError, OptimizationError
from gradient_lab.math_engine.losses import (
    CostFunctionName,
    FloatArray,
    GradientResult,
    compute_cost,
    compute_cost_and_gradients,
    ensure_feature_matrix,
    normalize_weights,
    predict_linear,
)
from gradient_lab.math_engine.metrics import RegressionMetrics, evaluate_regression
from gradient_lab.models.base import BaseRegressionModel, ModelParameters


class LinearRegressionModel(BaseRegressionModel):
    """Linear Regression: y_hat = X @ w + b (or w * x + b for 1D inputs)."""

    def __init__(
        self,
        n_features: int = 1,
        initial_weights: np.ndarray | float | list[float] | None = None,
        initial_bias: float = 0.0,
    ) -> None:
        if n_features < 1:
            raise ModelConfigurationError("n_features must be at least 1.")
        if not np.isfinite(initial_bias):
            raise ModelConfigurationError("initial_bias must be finite.")

        self.n_features = int(n_features)
        if initial_weights is None:
            self.weights = np.zeros(self.n_features, dtype=np.float64)
        else:
            self.weights = normalize_weights(initial_weights, self.n_features).copy()
        self.bias = float(initial_bias)

    def get_parameters(self) -> ModelParameters:
        """Return an immutable snapshot of current weights and bias."""
        return ModelParameters(weights=self.weights.copy(), bias=float(self.bias))

    def set_parameters(self, weights: np.ndarray | float | list[float], bias: float) -> None:
        """Update model parameters after validating dimensions and finiteness."""
        self.weights = normalize_weights(weights, self.n_features).copy()
        if not np.isfinite(bias):
            raise OptimizationError("Updated bias is not finite.")
        self.bias = float(bias)

    def apply_gradient_step(
        self,
        grad_weights: np.ndarray,
        grad_bias: float,
        learning_rate: float,
    ) -> ModelParameters:
        """Perform a single gradient descent update: theta <- theta - alpha * grad."""
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise OptimizationError("learning_rate must be a positive finite number.")
        gw = normalize_weights(grad_weights, self.n_features)
        if not np.isfinite(grad_bias):
            raise OptimizationError("Gradient with respect to bias is not finite.")

        new_w = self.weights - learning_rate * gw
        new_b = self.bias - learning_rate * float(grad_bias)
        self.set_parameters(new_w, new_b)
        return self.get_parameters()

    def predict(self, X: np.ndarray) -> FloatArray:
        """Compute predictions y_hat = X @ w + b."""
        X_arr = ensure_feature_matrix(X)
        if X_arr.shape[1] != self.n_features:
            raise ModelConfigurationError(
                f"Expected {self.n_features} feature(s), got {X_arr.shape[1]}."
            )
        return predict_linear(X_arr, self.weights, self.bias)

    def compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> float:
        """Evaluate scalar cost J(w, b) on dataset (X, y)."""
        y_pred = self.predict(X)
        return compute_cost(y, y_pred, cost_fn=cost_fn)

    def compute_gradients(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> GradientResult:
        """Compute cost and analytical gradients (dJ/dw, dJ/db) on dataset (X, y)."""
        return compute_cost_and_gradients(X, y, self.weights, self.bias, cost_fn=cost_fn)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> RegressionMetrics:
        """Compute MSE, Half-MSE, RMSE, MAE, and R^2 on dataset (X, y)."""
        y_pred = self.predict(X)
        return evaluate_regression(y, y_pred)
