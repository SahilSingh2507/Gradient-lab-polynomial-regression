"""Unified experiment execution across models and optimization algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gradient_lab.config import DEFAULT_RANDOM_SEED, DEFAULT_TOLERANCE
from gradient_lab.math_engine.losses import CostFunctionName
from gradient_lab.math_engine.metrics import RegressionMetrics
from gradient_lab.models.polynomial import PolynomialRegressionModel
from gradient_lab.optimizers.base import OptimizationResult
from gradient_lab.optimizers.gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
    StochasticGradientDescent,
)
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver

OptimizerKey = Literal["batch", "sgd", "mini_batch", "ols"]


@dataclass(frozen=True)
class PreparedDataset:
    """Immutable train/test dataset bundle shared consistently across experiments."""

    dataset_name: str
    feature_names: list[str]
    target_name: str
    X_train: NDArray[np.float64]
    X_test: NDArray[np.float64]
    y_train: NDArray[np.float64]
    y_test: NDArray[np.float64]


@dataclass
class OptimizerRunSummary:
    """Complete outcome of fitting a regression model with a specific optimizer."""

    optimizer_key: OptimizerKey
    model: PolynomialRegressionModel
    result: OptimizationResult
    train_metrics: RegressionMetrics
    test_metrics: RegressionMetrics


def run_regression_experiment(
    dataset: PreparedDataset,
    *,
    optimizer_key: OptimizerKey,
    degree: int = 1,
    standardize: bool = True,
    cost_fn: CostFunctionName = "mse",
    learning_rate: float = 0.05,
    max_iterations: int = 200,
    batch_size: int = 16,
    initial_bias: float = 0.0,
    initial_weights: np.ndarray | float | list[float] | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
) -> OptimizerRunSummary:
    """Train and evaluate a linear or polynomial regression model without data leakage."""
    model = PolynomialRegressionModel(
        degree=degree,
        standardize=standardize,
        initial_bias=initial_bias,
    )
    X_train_feat = model.fit_transform_features(
        dataset.X_train,
        initial_weights=initial_weights,
        initial_bias=initial_bias,
    )

    if optimizer_key == "ols":
        result = OrdinaryLeastSquaresSolver(cost_fn=cost_fn).solve(X_train_feat, dataset.y_train)
    elif optimizer_key == "batch":
        opt = BatchGradientDescent(
            learning_rate=learning_rate,
            max_iterations=max_iterations,
            cost_fn=cost_fn,
            tolerance=DEFAULT_TOLERANCE,
        )
        result = opt.optimize(
            X_train_feat,
            dataset.y_train,
            initial_weights=initial_weights,
            initial_bias=initial_bias,
        )
    elif optimizer_key == "sgd":
        opt = StochasticGradientDescent(
            learning_rate=learning_rate,
            max_iterations=max_iterations,
            cost_fn=cost_fn,
            tolerance=DEFAULT_TOLERANCE,
            seed=seed,
        )
        result = opt.optimize(
            X_train_feat,
            dataset.y_train,
            initial_weights=initial_weights,
            initial_bias=initial_bias,
        )
    elif optimizer_key == "mini_batch":
        opt = MiniBatchGradientDescent(
            learning_rate=learning_rate,
            max_iterations=max_iterations,
            batch_size=batch_size,
            cost_fn=cost_fn,
            tolerance=DEFAULT_TOLERANCE,
            seed=seed,
        )
        result = opt.optimize(
            X_train_feat,
            dataset.y_train,
            initial_weights=initial_weights,
            initial_bias=initial_bias,
        )
    else:
        raise ValueError(f"Unsupported optimizer_key: {optimizer_key!r}")

    if not result.diverged:
        model.set_parameters(result.weights, result.bias)

    train_metrics = model.evaluate(dataset.X_train, dataset.y_train)
    test_metrics = model.evaluate(dataset.X_test, dataset.y_test)
    return OptimizerRunSummary(
        optimizer_key=optimizer_key,
        model=model,
        result=result,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )


def compare_optimizers_on_dataset(
    dataset: PreparedDataset,
    *,
    degree: int = 1,
    standardize: bool = True,
    cost_fn: CostFunctionName = "mse",
    batch_lr: float = 0.05,
    sgd_lr: float = 0.01,
    mini_batch_lr: float = 0.03,
    batch_size: int = 16,
    max_iterations: int = 150,
    seed: int = DEFAULT_RANDOM_SEED,
) -> list[OptimizerRunSummary]:
    """Run Batch GD, SGD, Mini-Batch GD, and OLS on identical dataset splits and preprocessing."""
    configs: list[tuple[OptimizerKey, float]] = [
        ("batch", batch_lr),
        ("sgd", sgd_lr),
        ("mini_batch", mini_batch_lr),
        ("ols", 0.0),
    ]
    return [
        run_regression_experiment(
            dataset,
            optimizer_key=opt_key,
            degree=degree,
            standardize=standardize,
            cost_fn=cost_fn,
            learning_rate=lr if opt_key != "ols" else 0.05,
            max_iterations=max_iterations,
            batch_size=batch_size,
            seed=seed,
        )
        for opt_key, lr in configs
    ]


def build_comparison_dataframe(summaries: list[OptimizerRunSummary]) -> pd.DataFrame:
    """Format optimizer comparison metrics into a clean summary DataFrame."""
    rows: list[dict[str, object]] = []
    for s in summaries:
        res = s.result
        param_preview = (
            f"w={res.weights[0]:.4f}, b={res.bias:.4f}"
            if len(res.weights) == 1
            else f"||w||={float(np.linalg.norm(res.weights)):.4f}, b={res.bias:.4f}"
        )
        rows.append(
            {
                "Optimizer": res.optimizer_name,
                "Status": res.status_label,
                "Iterations": res.iterations_completed,
                "Param Updates": res.total_parameter_updates,
                "Final Cost J": float(res.final_cost),
                "Train RMSE": float(s.train_metrics.rmse),
                "Test RMSE": float(s.test_metrics.rmse),
                "Test MAE": float(s.test_metrics.mae),
                "Test R²": float(s.test_metrics.r2),
                "Runtime (ms)": float(res.runtime_seconds * 1000.0),
                "Parameters": param_preview,
            }
        )
    return pd.DataFrame(rows)
