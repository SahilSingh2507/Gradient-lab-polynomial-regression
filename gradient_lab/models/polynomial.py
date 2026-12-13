"""Polynomial Regression model with leakage-free feature transformation."""

from __future__ import annotations

import numpy as np

from gradient_lab.config import MAX_POLY_DEGREE, MIN_POLY_DEGREE
from gradient_lab.data.preprocessing import FeaturePipeline
from gradient_lab.exceptions import ModelConfigurationError
from gradient_lab.math_engine.losses import (
    CostFunctionName,
    FloatArray,
    GradientResult,
    ensure_feature_matrix,
)
from gradient_lab.math_engine.metrics import RegressionMetrics, evaluate_regression
from gradient_lab.models.base import BaseRegressionModel, ModelParameters
from gradient_lab.models.linear import LinearRegressionModel


class PolynomialRegressionModel(BaseRegressionModel):
    """Polynomial Regression built on PolynomialFeatureTransformer + LinearRegressionModel."""

    def __init__(
        self,
        degree: int = 2,
        standardize: bool = True,
        initial_bias: float = 0.0,
    ) -> None:
        if not isinstance(degree, int | np.integer) or isinstance(degree, bool):
            raise ModelConfigurationError("Polynomial degree must be an integer.")
        if degree < MIN_POLY_DEGREE or degree > MAX_POLY_DEGREE:
            raise ModelConfigurationError(
                f"Polynomial degree must be between {MIN_POLY_DEGREE} and {MAX_POLY_DEGREE}."
            )
        self.degree = int(degree)
        self.standardize = standardize
        self.initial_bias = float(initial_bias)
        self.pipeline = FeaturePipeline(degree=self.degree, standardize=self.standardize)
        self._linear: LinearRegressionModel | None = None

    @property
    def is_initialized(self) -> bool:
        """Whether feature transformation and internal linear weights are initialized."""
        return self.pipeline.is_fitted and self._linear is not None

    @property
    def weights(self) -> FloatArray:  # type: ignore[override]
        """Current polynomial feature weights."""
        if self._linear is None:
            raise ModelConfigurationError("Model features have not been initialized yet.")
        return self._linear.weights

    @property
    def bias(self) -> float:  # type: ignore[override]
        """Current intercept term."""
        if self._linear is None:
            return self.initial_bias
        return self._linear.bias

    def fit_transform_features(
        self,
        X_train: np.ndarray,
        initial_weights: np.ndarray | float | list[float] | None = None,
        initial_bias: float | None = None,
    ) -> FloatArray:
        """Fit polynomial + scaling pipeline strictly on X_train and initialize linear model."""
        X_transformed = self.pipeline.fit_transform(X_train)
        n_poly_features = X_transformed.shape[1]
        bias_val = self.initial_bias if initial_bias is None else float(initial_bias)
        self._linear = LinearRegressionModel(
            n_features=n_poly_features,
            initial_weights=initial_weights,
            initial_bias=bias_val,
        )
        return X_transformed

    def transform_features(self, X: np.ndarray) -> FloatArray:
        """Transform raw features X using the already-fitted training pipeline."""
        if not self.pipeline.is_fitted:
            raise ModelConfigurationError(
                "Polynomial pipeline must be fitted on training data before transforming."
            )
        return self.pipeline.transform(X)

    def set_parameters(self, weights: np.ndarray | float | list[float], bias: float) -> None:
        """Set weights and bias on the underlying linear model."""
        if self._linear is None:
            raise ModelConfigurationError("Call fit_transform_features(X_train) first.")
        self._linear.set_parameters(weights, bias)

    def get_parameters(self) -> ModelParameters:
        """Return immutable snapshot of current parameters."""
        if self._linear is None:
            raise ModelConfigurationError("Model parameters are not initialized.")
        return self._linear.get_parameters()

    def with_parameters(
        self, weights: np.ndarray | float | list[float], bias: float
    ) -> PolynomialRegressionModel:
        """Return a shallow view sharing the fitted pipeline with specific weights and bias."""
        if not self.pipeline.is_fitted or self._linear is None:
            raise ModelConfigurationError("Fit pipeline before cloning with new parameters.")
        clone = PolynomialRegressionModel(
            degree=self.degree,
            standardize=self.standardize,
            initial_bias=float(bias),
        )
        clone.pipeline = self.pipeline
        clone._linear = LinearRegressionModel(
            n_features=self._linear.n_features,
            initial_weights=weights,
            initial_bias=float(bias),
        )
        return clone

    def get_feature_names(self, input_names: list[str] | None = None) -> list[str]:
        """Return readable polynomial term names after pipeline fit."""
        if not self.pipeline.is_fitted:
            raise ModelConfigurationError("Fit pipeline before requesting feature names.")
        if self.pipeline.poly is not None:
            return self.pipeline.poly.get_feature_names(input_names)
        if input_names is not None:
            return list(input_names)
        return ["x"]

    def predict_from_transformed(self, X_transformed: np.ndarray) -> FloatArray:
        """Predict directly from already-transformed polynomial features."""
        if self._linear is None:
            raise ModelConfigurationError("Model must be initialized before predicting.")
        return self._linear.predict(X_transformed)

    def predict(self, X: np.ndarray) -> FloatArray:
        """Transform raw input features X using training statistics and predict."""
        X_arr = ensure_feature_matrix(X)
        X_transformed = self.transform_features(X_arr)
        return self.predict_from_transformed(X_transformed)

    def compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> float:
        """Compute cost on raw features X and targets y."""
        X_transformed = self.transform_features(X)
        if self._linear is None:
            raise ModelConfigurationError("Model must be initialized first.")
        return self._linear.compute_cost(X_transformed, y, cost_fn=cost_fn)

    def compute_gradients(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> GradientResult:
        """Compute gradients wrt polynomial weights and bias on raw X and targets y."""
        X_transformed = self.transform_features(X)
        if self._linear is None:
            raise ModelConfigurationError("Model must be initialized first.")
        return self._linear.compute_gradients(X_transformed, y, cost_fn=cost_fn)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> RegressionMetrics:
        """Evaluate model metrics on raw features X and targets y."""
        y_pred = self.predict(X)
        return evaluate_regression(y, y_pred)
