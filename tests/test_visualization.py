"""Smoke and structural tests for Plotly visualization builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gradient_lab.optimizers.gradient_descent import BatchGradientDescent
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver
from gradient_lab.visualization.comparison import (
    plot_optimizer_convergence_comparison,
    plot_optimizer_metrics_bar,
    plot_polynomial_bias_variance_curve,
    plot_polynomial_degree_comparison,
)
from gradient_lab.visualization.cost_surface import (
    plot_cost_contour_and_trajectory,
    plot_cost_surface_3d,
)
from gradient_lab.visualization.plots import (
    plot_actual_vs_predicted,
    plot_cost_vs_iteration,
    plot_parameter_history,
    plot_regression_fit,
)


def test_core_and_surface_plots_build_valid_traces() -> None:
    X = np.linspace(-2.0, 2.0, 20).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 1.0

    gd_res = BatchGradientDescent(learning_rate=0.1, max_iterations=15).optimize(X, y)
    ols_res = OrdinaryLeastSquaresSolver().solve(X, y)

    fig_fit = plot_regression_fit(X[:, 0], y, X[:, 0], X @ gd_res.weights + gd_res.bias)
    assert len(fig_fit.data) == 2

    fig_cost = plot_cost_vs_iteration(gd_res.history, log_scale=True)
    assert len(fig_cost.data) == 1

    fig_params = plot_parameter_history(gd_res.history)
    assert len(fig_params.data) == 3

    fig_avp = plot_actual_vs_predicted(y, X @ gd_res.weights + gd_res.bias)
    assert len(fig_avp.data) == 2

    fig_contour = plot_cost_contour_and_trajectory(
        X[:, 0], y, gd_res.history, ols_point=(float(ols_res.weights[0]), ols_res.bias)
    )
    assert len(fig_contour.data) == 5

    fig_3d = plot_cost_surface_3d(
        X[:, 0], y, gd_res.history, ols_point=(float(ols_res.weights[0]), ols_res.bias)
    )
    assert len(fig_3d.data) == 3


def test_comparison_plots_build_valid_traces() -> None:
    X = np.linspace(-2.0, 2.0, 20).reshape(-1, 1)
    y = X[:, 0] ** 2 + 0.5
    gd_res = BatchGradientDescent(learning_rate=0.1, max_iterations=10).optimize(X, y)
    ols_res = OrdinaryLeastSquaresSolver().solve(X, y)

    fig_cmp = plot_optimizer_convergence_comparison([gd_res, ols_res])
    assert len(fig_cmp.data) == 1  # 1 GD trace + 1 OLS hline annotation

    df_bar = pd.DataFrame({"Optimizer": ["Batch GD", "OLS"], "Test RMSE": [0.42, 0.35]})
    fig_bar = plot_optimizer_metrics_bar(df_bar)
    assert len(fig_bar.data) == 1

    xc = np.linspace(-2.0, 2.0, 30)
    fig_poly = plot_polynomial_degree_comparison(X[:, 0], y, None, None, {1: (xc, xc), 2: (xc, xc**2)})
    assert len(fig_poly.data) == 3

    df_err = pd.DataFrame({"Degree": [1, 2, 3], "Train RMSE": [1.0, 0.2, 0.1], "Test RMSE": [1.1, 0.25, 0.4]})
    fig_bv = plot_polynomial_bias_variance_curve(df_err)
    assert len(fig_bv.data) == 2
