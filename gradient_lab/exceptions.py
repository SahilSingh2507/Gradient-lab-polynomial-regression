"""Domain-specific exceptions with clear user-facing diagnostics."""

from __future__ import annotations


class GradientLabError(Exception):
    """Base exception for all Gradient Lab domain errors."""


class DataValidationError(GradientLabError):
    """Raised when dataset loading, feature selection, or splitting receives invalid input."""


class ModelConfigurationError(GradientLabError):
    """Raised when model hyperparameters (e.g., polynomial degree) are invalid."""


class OptimizationError(GradientLabError):
    """Raised when optimizer hyperparameters or state are invalid."""


class NumericalDivergenceError(OptimizationError):
    """Raised when optimization diverges (NaN, Inf, or overflow)."""
