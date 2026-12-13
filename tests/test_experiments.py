"""Unit tests for experiment execution, comparison, and CSV history management."""

from __future__ import annotations

import numpy as np
import pytest

from gradient_lab.data.generators import generate_linear_dataset
from gradient_lab.data.preprocessing import train_test_split_arrays
from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import (
    PreparedDataset,
    build_comparison_dataframe,
    compare_optimizers_on_dataset,
)


def _sample_prepared_dataset() -> PreparedDataset:
    df, _ = generate_linear_dataset(n_samples=80, slope=2.2, intercept=-0.8, noise_std=0.4, seed=5)
    X = df[["x"]].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    split = train_test_split_arrays(X, y, test_size=0.25, seed=5)
    return PreparedDataset(
        dataset_name="Synthetic Linear",
        feature_names=["x"],
        target_name="y",
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=split.y_test,
    )


def test_compare_optimizers_consistent_inputs() -> None:
    ds = _sample_prepared_dataset()
    summaries = compare_optimizers_on_dataset(
        ds,
        degree=1,
        standardize=True,
        batch_lr=0.1,
        sgd_lr=0.01,
        mini_batch_lr=0.05,
        max_iterations=120,
    )
    assert len(summaries) == 4
    df = build_comparison_dataframe(summaries)
    assert list(df["Optimizer"]) == [
        "Batch Gradient Descent",
        "Stochastic Gradient Descent",
        "Mini-Batch Gradient Descent (B=16)",
        "Ordinary Least Squares (OLS)",
    ]
    # All four should achieve high R^2 on clean linear data
    assert (df["Test R²"] > 0.95).all()


def test_experiment_store_lifecycle_and_csv_export() -> None:
    store = ExperimentStore()
    assert store.count == 0
    assert store.latest() is None
    assert store.export_csv() == ""

    rec1 = store.add_experiment(
        dataset_name="Linear",
        model_type="Linear Regression",
        degree=1,
        standardized=True,
        optimizer="Batch Gradient Descent",
        cost_fn="mse",
        learning_rate=0.05,
        max_iterations=100,
        iterations_completed=45,
        final_cost=0.12,
        train_mse=0.24,
        train_rmse=0.49,
        train_mae=0.38,
        train_r2=0.96,
        test_mse=0.28,
        test_rmse=0.53,
        test_mae=0.41,
        test_r2=0.95,
        runtime_ms=2.3,
        status="Converged",
    )
    assert rec1.experiment_id == "EXP-001"
    assert store.count == 1
    assert store.latest() == rec1

    csv_text = store.export_csv()
    assert "EXP-001" in csv_text
    assert "Batch Gradient Descent" in csv_text
    assert pytest.approx(store.to_dataframe().iloc[0]["test_r2"]) == 0.95

    store.reset()
    assert store.count == 0
    assert store.latest() is None
