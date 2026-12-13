"""Unit tests for LinearRegressionModel and PolynomialRegressionModel."""

from __future__ import annotations

import numpy as np
import pytest

from gradient_lab.exceptions import ModelConfigurationError
from gradient_lab.models.linear import LinearRegressionModel
from gradient_lab.models.polynomial import PolynomialRegressionModel


def test_linear_model_prediction_cost_gradients_and_step() -> None:
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 5.0, 7.0])

    model = LinearRegressionModel(n_features=1, initial_weights=0.0, initial_bias=0.0)
    grad_res = model.compute_gradients(X, y, cost_fn="mse")
    assert grad_res.cost == pytest.approx(83.0 / 6.0)
    assert grad_res.grad_weights[0] == pytest.approx(-34.0 / 3.0)
    assert grad_res.grad_bias == pytest.approx(-5.0)

    params = model.apply_gradient_step(grad_res.grad_weights, grad_res.grad_bias, learning_rate=0.1)
    assert params.weights[0] == pytest.approx(34.0 / 30.0)
    assert params.bias == pytest.approx(0.5)
    assert model.compute_cost(X, y, cost_fn="mse") < grad_res.cost


def test_polynomial_model_pipeline_and_evaluation() -> None:
    X_train = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    X_test = np.array([[3.0], [-3.0]])
    y_test = 2.0 * X_test.ravel() ** 2 + 1.0

    poly = PolynomialRegressionModel(degree=2, standardize=False)
    X_tr_feat = poly.fit_transform_features(X_train)
    assert X_tr_feat.shape == (5, 2)
    assert poly.get_feature_names() == ["x", "x^2"]

    # Set exact analytical weights: y = 0*x + 2*x^2 + 1
    poly.set_parameters(weights=np.array([0.0, 2.0]), bias=1.0)
    metrics_test = poly.evaluate(X_test, y_test)
    assert metrics_test.mse == pytest.approx(0.0)
    assert metrics_test.r2 == pytest.approx(1.0)


def test_polynomial_model_invalid_degree_and_unfitted_errors() -> None:
    with pytest.raises(ModelConfigurationError):
        PolynomialRegressionModel(degree=0)

    poly = PolynomialRegressionModel(degree=3)
    with pytest.raises(ModelConfigurationError):
        poly.predict(np.array([[1.0]]))
