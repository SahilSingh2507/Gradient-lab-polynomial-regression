"""Base interfaces and parameter containers for regression models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gradient_lab.math_engine.losses import CostFunctionName, GradientResult
from gradient_lab.math_engine.metrics import RegressionMetrics

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ModelParameters:
    """Immutable snapshot of linear model parameters."""

    weights: FloatArray
    bias: float


class BaseRegressionModel(ABC):
    """Abstract base class for parameterized regression models."""

    weights: FloatArray
    bias: float

    @abstractmethod
    def predict(self, X: np.ndarray) -> FloatArray:
        """Predict target values for input features X."""

    @abstractmethod
    def compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> float:
        """Compute model cost on (X, y)."""

    @abstractmethod
    def compute_gradients(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cost_fn: CostFunctionName = "mse",
    ) -> GradientResult:
        """Compute analytical cost and parameter gradients on (X, y)."""

    @abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> RegressionMetrics:
        """Evaluate predictions against targets y."""
