"""Reference validation tests comparing custom NumPy engine against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_absolute_error as sk_mae
from sklearn.metrics import mean_squared_error as sk_mse
from sklearn.metrics import r2_score as sk_r2
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from gradient_lab.data.preprocessing import FeaturePipeline
from gradient_lab.math_engine.metrics import evaluate_regression
from gradient_lab.models.polynomial import PolynomialRegressionModel
from gradient_lab.optimizers.gradient_descent import BatchGradientDescent
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver


def test_ols_and_metrics_match_sklearn_exactly() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(80, 4))
    true_w = np.array([2.5, -1.3, 0.4, 3.1])
    y = X @ true_w - 0.8 + rng.normal(scale=0.3, size=80)

    ols_res = OrdinaryLeastSquaresSolver().solve(X, y)
    sk_model = SklearnLinearRegression().fit(X, y)

    np.testing.assert_allclose(ols_res.weights, sk_model.coef_, rtol=1e-6, atol=1e-6)
    assert ols_res.bias == pytest.approx(float(sk_model.intercept_), rel=1e-6, abs=1e-6)

    y_pred_ours = X @ ols_res.weights + ols_res.bias
    y_pred_sk = sk_model.predict(X)
    m_ours = evaluate_regression(y, y_pred_ours)

    assert m_ours.mse == pytest.approx(sk_mse(y, y_pred_sk), rel=1e-8)
    assert m_ours.mae == pytest.approx(sk_mae(y, y_pred_sk), rel=1e-8)
    assert m_ours.r2 == pytest.approx(sk_r2(y, y_pred_sk), rel=1e-8)


def test_polynomial_pipeline_and_gd_match_sklearn_ols() -> None:
    rng = np.random.default_rng(99)
    X_train = rng.uniform(-2.5, 2.5, size=(60, 1))
    X_test = rng.uniform(-2.5, 2.5, size=(20, 1))
    y_train = 0.5 * X_train[:, 0] ** 3 - X_train[:, 0] + 1.2 + rng.normal(scale=0.2, size=60)
    y_test = 0.5 * X_test[:, 0] ** 3 - X_test[:, 0] + 1.2 + rng.normal(scale=0.2, size=20)

    # Compare FeaturePipeline vs sklearn PolynomialFeatures + StandardScaler
    pipe = FeaturePipeline(degree=3, standardize=True)
    X_tr_ours = pipe.fit_transform(X_train)
    X_te_ours = pipe.transform(X_test)

    sk_poly = PolynomialFeatures(degree=3, include_bias=False)
    sk_scaler = StandardScaler()
    X_tr_sk = sk_scaler.fit_transform(sk_poly.fit_transform(X_train))
    X_te_sk = sk_scaler.transform(sk_poly.transform(X_test))

    np.testing.assert_allclose(X_tr_ours, X_tr_sk, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(X_te_ours, X_te_sk, rtol=1e-6, atol=1e-6)

    # Compare PolynomialRegressionModel + OLS & BatchGD vs sklearn
    poly_model = PolynomialRegressionModel(degree=3, standardize=True)
    X_tr_feat = poly_model.fit_transform_features(X_train)
    ols_res = OrdinaryLeastSquaresSolver().solve(X_tr_feat, y_train)
    poly_model.set_parameters(ols_res.weights, ols_res.bias)

    sk_reg = SklearnLinearRegression().fit(X_tr_sk, y_train)
    np.testing.assert_allclose(poly_model.predict(X_test), sk_reg.predict(X_te_sk), atol=1e-6)
    test_metrics = poly_model.evaluate(X_test, y_test)
    assert test_metrics.mse == pytest.approx(sk_mse(y_test, sk_reg.predict(X_te_sk)), rel=1e-6)

    # Also verify Batch GD converges to the same OLS minimum
    gd_res = BatchGradientDescent(learning_rate=0.2, max_iterations=3000, tolerance=1e-11).optimize(
        X_tr_feat, y_train
    )
    assert gd_res.converged
    np.testing.assert_allclose(gd_res.weights, ols_res.weights, atol=1e-3)
    assert gd_res.bias == pytest.approx(ols_res.bias, abs=1e-3)
