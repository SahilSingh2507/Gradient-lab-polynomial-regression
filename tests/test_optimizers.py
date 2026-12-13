"""Unit tests for Batch GD, SGD, Mini-Batch GD, step-by-step updates, divergence, and OLS."""

from __future__ import annotations

import numpy as np
import pytest

from gradient_lab.exceptions import OptimizationError
from gradient_lab.models.polynomial import PolynomialRegressionModel
from gradient_lab.optimizers.gradient_descent import (
    BatchGradientDescent,
    MiniBatchGradientDescent,
    StochasticGradientDescent,
)
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver


def test_batch_gd_converges_to_exact_linear_solution() -> None:
    rng = np.random.default_rng(42)
    X = rng.uniform(-3.0, 3.0, size=(80, 1))
    y = 3.2 * X[:, 0] - 1.4

    opt = BatchGradientDescent(learning_rate=0.1, max_iterations=500, tolerance=1e-10)
    res = opt.optimize(X, y, initial_weights=0.0, initial_bias=0.0)

    assert res.converged is True
    assert res.diverged is False
    assert res.weights[0] == pytest.approx(3.2, abs=1e-4)
    assert res.bias == pytest.approx(-1.4, abs=1e-4)
    assert res.final_cost < 1e-8
    assert len(res.history) == res.iterations_completed + 1


def test_step_by_step_matches_full_optimize() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([3.0, 5.0, 7.0, 9.0])

    opt_full = BatchGradientDescent(learning_rate=0.05, max_iterations=10, tolerance=1e-12)
    full_res = opt_full.optimize(X, y, initial_weights=0.0, initial_bias=0.0)

    opt_step = BatchGradientDescent(learning_rate=0.05, max_iterations=10, tolerance=1e-12)
    state = opt_step.initialize(X, y, initial_weights=0.0, initial_bias=0.0)
    for _ in range(10):
        state = opt_step.step(X, y, state, n_steps=1)

    assert state.iterations_completed == full_res.iterations_completed
    np.testing.assert_allclose(state.weights, full_res.weights)
    assert state.bias == pytest.approx(full_res.bias)
    assert state.final_cost == pytest.approx(full_res.final_cost)


def test_sgd_and_minibatch_gd_converge_near_optimum() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, size=(100, 1))
    y = 2.0 * X[:, 0] + 0.5 + rng.normal(0.0, 0.05, size=100)

    sgd = StochasticGradientDescent(learning_rate=0.01, max_iterations=60, seed=7)
    res_sgd = sgd.optimize(X, y)
    assert not res_sgd.diverged
    assert res_sgd.weights[0] == pytest.approx(2.0, abs=0.1)
    assert res_sgd.bias == pytest.approx(0.5, abs=0.1)
    assert res_sgd.total_parameter_updates == res_sgd.iterations_completed * 100

    mbgd = MiniBatchGradientDescent(learning_rate=0.05, max_iterations=80, batch_size=20, seed=7)
    res_mb = mbgd.optimize(X, y)
    assert not res_mb.diverged
    assert res_mb.weights[0] == pytest.approx(2.0, abs=0.08)
    assert res_mb.bias == pytest.approx(0.5, abs=0.08)


def test_diverging_learning_rate_is_caught_gracefully() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0])

    opt = BatchGradientDescent(learning_rate=5.0, max_iterations=50)
    res = opt.optimize(X, y, initial_weights=0.0, initial_bias=0.0)

    assert res.diverged is True
    assert res.converged is False
    assert res.status == "diverged"
    assert "diverged" in res.message.lower() or "threshold" in res.message.lower()


def test_ols_solves_noiseless_linear_and_collinear_cases() -> None:
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
    y = 3.0 * X[:, 0] + 1.0

    ols = OrdinaryLeastSquaresSolver()
    res = ols.solve(X, y)

    assert res.status == "analytical_solution"
    assert res.iterations_completed == 0
    assert res.final_cost == pytest.approx(0.0, abs=1e-12)
    assert res.matrix_rank == 2  # [x, 2x, 1] has rank 2 despite 3 columns


def test_polynomial_regression_with_ols_and_gd() -> None:
    rng = np.random.default_rng(11)
    X_train = np.linspace(-2.0, 2.0, 40).reshape(-1, 1)
    y_train = 1.5 * X_train[:, 0] ** 2 - 2.0 * X_train[:, 0] + 0.5

    poly_ols = PolynomialRegressionModel(degree=2, standardize=True)
    X_poly_tr = poly_ols.fit_transform_features(X_train)
    res_ols = OrdinaryLeastSquaresSolver().solve(X_poly_tr, y_train)
    poly_ols.set_parameters(res_ols.weights, res_ols.bias)
    assert poly_ols.evaluate(X_train, y_train).mse < 1e-12

    poly_gd = PolynomialRegressionModel(degree=2, standardize=True)
    X_poly_gd = poly_gd.fit_transform_features(X_train)
    res_gd = BatchGradientDescent(learning_rate=0.2, max_iterations=400, tolerance=1e-10).optimize(
        X_poly_gd, y_train
    )
    poly_gd.set_parameters(res_gd.weights, res_gd.bias)
    assert poly_gd.evaluate(X_train, y_train).r2 > 0.9999

    # Unused rng guard removed cleanly
    _ = rng


def test_invalid_optimizer_hyperparameters() -> None:
    with pytest.raises(OptimizationError):
        BatchGradientDescent(learning_rate=-0.01)
    with pytest.raises(OptimizationError):
        BatchGradientDescent(max_iterations=0)
    with pytest.raises(OptimizationError):
        MiniBatchGradientDescent(batch_size=0)
