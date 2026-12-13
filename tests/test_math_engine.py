"""Unit tests for the pure NumPy mathematical engine."""

from __future__ import annotations

import numpy as np
import pytest

from gradient_lab.exceptions import DataValidationError, OptimizationError
from gradient_lab.math_engine.losses import (
    compute_cost,
    compute_cost_and_gradients,
    compute_cost_grid_1d,
    predict_linear,
)
from gradient_lab.math_engine.metrics import (
    evaluate_regression,
    half_mean_squared_error,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


def test_predict_linear_1d_and_nd() -> None:
    x = np.array([1.0, 2.0, 3.0])
    preds = predict_linear(x, weights=2.5, bias=-1.0)
    np.testing.assert_allclose(preds, np.array([1.5, 4.0, 6.5]))

    X_2d = np.array([[1.0, 2.0], [3.0, -1.0]])
    preds_2d = predict_linear(X_2d, weights=np.array([2.0, 0.5]), bias=1.0)
    np.testing.assert_allclose(preds_2d, np.array([4.0, 6.5]))


def test_mse_cost_and_gradients_hand_calculated() -> None:
    # y = 2x + 1 exactly -> with w=0, b=0:
    # x = [1, 2, 3], y = [3, 5, 7], y_hat = [0, 0, 0], residuals = [-3, -5, -7]
    # J = (1 / (2*3)) * (9 + 25 + 49) = 83 / 6
    # dJ/dw = (1/3) * (-3*1 - 5*2 - 7*3) = -34 / 3
    # dJ/db = (1/3) * (-3 - 5 - 7) = -5
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([3.0, 5.0, 7.0])
    res = compute_cost_and_gradients(x, y, weights=0.0, bias=0.0, cost_fn="mse")

    assert res.cost == pytest.approx(83.0 / 6.0)
    assert res.grad_weights[0] == pytest.approx(-34.0 / 3.0)
    assert res.grad_bias == pytest.approx(-5.0)


@pytest.mark.parametrize("cost_fn", ["mse", "huber"])
def test_analytical_gradients_match_central_finite_difference(cost_fn: str) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(25, 3))
    y = X @ np.array([1.5, -2.0, 0.7]) + 0.5 + rng.normal(scale=0.1, size=25)
    w = np.array([0.4, -0.9, 1.2])
    b = -0.3
    eps = 1e-6

    res = compute_cost_and_gradients(X, y, w, b, cost_fn=cost_fn)  # type: ignore[arg-type]

    # Check dJ/db
    c_plus = compute_cost_and_gradients(X, y, w, b + eps, cost_fn=cost_fn).cost  # type: ignore[arg-type]
    c_minus = compute_cost_and_gradients(X, y, w, b - eps, cost_fn=cost_fn).cost  # type: ignore[arg-type]
    num_grad_b = (c_plus - c_minus) / (2 * eps)
    assert res.grad_bias == pytest.approx(num_grad_b, rel=1e-5, abs=1e-6)

    # Check dJ/dw_i
    for i in range(len(w)):
        dw = np.zeros_like(w)
        dw[i] = eps
        c_p = compute_cost_and_gradients(X, y, w + dw, b, cost_fn=cost_fn).cost  # type: ignore[arg-type]
        c_m = compute_cost_and_gradients(X, y, w - dw, b, cost_fn=cost_fn).cost  # type: ignore[arg-type]
        num_grad_wi = (c_p - c_m) / (2 * eps)
        assert res.grad_weights[i] == pytest.approx(num_grad_wi, rel=1e-5, abs=1e-6)


def test_mae_cost_and_subgradients() -> None:
    x = np.array([1.0, 2.0])
    y = np.array([1.0, 5.0])
    # w=1, b=1 -> y_hat=[2, 3], residuals=[+1, -2]
    # MAE = (1 + 2)/2 = 1.5
    # sign(residuals) = [1, -1]
    # dJ/dw = (1*1 + (-1)*2)/2 = -0.5, dJ/db = (1 - 1)/2 = 0.0
    res = compute_cost_and_gradients(x, y, weights=1.0, bias=1.0, cost_fn="mae")
    assert res.cost == pytest.approx(1.5)
    assert res.grad_weights[0] == pytest.approx(-0.5)
    assert res.grad_bias == pytest.approx(0.0)


def test_cost_grid_1d_matches_pointwise_cost() -> None:
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    ws = np.array([0.0, 1.0, 2.0])
    bs = np.array([-1.0, 0.0])
    grid = compute_cost_grid_1d(x, y, ws, bs, cost_fn="mse")
    assert grid.shape == (2, 3)
    # At b=0.0 (row 1), w=2.0 (col 2) -> exact fit -> cost = 0
    assert grid[1, 2] == pytest.approx(0.0)
    # At b=-1.0 (row 0), w=1.0 (col 1) -> matches single call
    expected = compute_cost_and_gradients(x, y, weights=1.0, bias=-1.0, cost_fn="mse").cost
    assert grid[0, 1] == pytest.approx(expected)


def test_metrics_calculations() -> None:
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    # errors = [-0.5, 0.5, 0.0, 1.0], sq = [0.25, 0.25, 0, 1] -> sum=1.5 -> mse=0.375
    assert mean_squared_error(y_true, y_pred) == pytest.approx(0.375)
    assert half_mean_squared_error(y_true, y_pred) == pytest.approx(0.1875)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(0.375))
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(0.5)

    # ss_tot = sum((y - 2.875)^2) = 0.015625 + 11.390625 + 0.765625 + 17.015625 = 29.1875
    expected_r2 = 1.0 - (1.5 / 29.1875)
    assert r2_score(y_true, y_pred) == pytest.approx(expected_r2)

    summary = evaluate_regression(y_true, y_pred)
    assert summary.mse == pytest.approx(0.375)
    assert summary.r2 == pytest.approx(expected_r2)


def test_zero_variance_target_r2() -> None:
    y_true = np.array([5.0, 5.0, 5.0])
    assert r2_score(y_true, np.array([5.0, 5.0, 5.0])) == pytest.approx(1.0)
    assert r2_score(y_true, np.array([4.0, 5.0, 6.0])) == pytest.approx(0.0)


def test_invalid_inputs_raise_clear_errors() -> None:
    with pytest.raises(DataValidationError):
        predict_linear([], weights=1.0, bias=0.0)

    with pytest.raises(DataValidationError):
        compute_cost_and_gradients([1.0, np.nan], [1.0, 2.0], weights=1.0, bias=0.0)

    with pytest.raises(DataValidationError):
        compute_cost_and_gradients([1.0, 2.0], [1.0], weights=1.0, bias=0.0)

    with pytest.raises(OptimizationError):
        compute_cost(np.array([1.0]), np.array([1.0]), cost_fn="unknown")  # type: ignore[arg-type]

    with pytest.raises(OptimizationError):
        predict_linear(np.array([[1.0, 2.0]]), weights=np.array([1.0]), bias=0.0)
