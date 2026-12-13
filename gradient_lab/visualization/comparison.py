"""Comparison visualizations for optimizers and polynomial degrees."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from gradient_lab.config import PALETTE
from gradient_lab.optimizers.base import OptimizationResult
from gradient_lab.visualization.theme import COLOR_SEQUENCE, apply_scientific_layout


def plot_optimizer_convergence_comparison(
    results: list[OptimizationResult],
    log_scale: bool = False,
    title: str = "Optimizer Convergence Comparison (Cost vs. Iteration)",
    height: int = 420,
) -> go.Figure:
    """Overlay iterative GD convergence trajectories alongside an OLS analytical reference line."""
    fig = go.Figure()
    color_idx = 0

    for res in results:
        if res.status == "analytical_solution":
            fig.add_hline(
                y=res.final_cost,
                line_dash="dash",
                line_color=PALETTE.accent_success,
                line_width=2.0,
                annotation_text=f"OLS Analytical J = {res.final_cost:.4f}",
                annotation_position="top right",
                annotation_font_color=PALETTE.accent_success,
            )
            continue

        iters = [s.iteration for s in res.history]
        costs = [s.cost for s in res.history]
        fig.add_trace(
            go.Scatter(
                x=iters,
                y=costs,
                mode="lines",
                name=res.optimizer_name,
                line={"color": COLOR_SEQUENCE[color_idx % len(COLOR_SEQUENCE)], "width": 2.4},
            )
        )
        color_idx += 1

    apply_scientific_layout(
        fig, title=title, xaxis_title="Iteration / Epoch", yaxis_title="Training Cost J", height=height
    )
    if log_scale:
        fig.update_yaxes(type="log")
    return fig


def plot_optimizer_metrics_bar(
    comparison_df: pd.DataFrame,
    metric_col: str = "Test RMSE",
    title: str = "Test Error Comparison Across Optimizers",
    height: int = 360,
) -> go.Figure:
    """Bar chart comparing an evaluation metric or runtime across optimization methods."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=comparison_df["Optimizer"],
            y=comparison_df[metric_col],
            marker_color=list(COLOR_SEQUENCE[: len(comparison_df)]),
            text=[f"{v:.4f}" if isinstance(v, float) else str(v) for v in comparison_df[metric_col]],
            textposition="outside",
        )
    )
    return apply_scientific_layout(
        fig, title=title, xaxis_title="Method", yaxis_title=metric_col, height=height, show_legend=False
    )


def plot_polynomial_degree_comparison(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray | None,
    y_test: np.ndarray | None,
    degree_curves: dict[int, tuple[np.ndarray, np.ndarray]],
    title: str = "Polynomial Regression Degree Comparison",
    height: int = 440,
) -> go.Figure:
    """Plot multiple fitted polynomial degree curves on the same train/test dataset."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.asarray(x_train).ravel(),
            y=np.asarray(y_train).ravel(),
            mode="markers",
            name="Train Data",
            marker={"color": PALETTE.accent_primary, "size": 7, "opacity": 0.8},
        )
    )

    if x_test is not None and y_test is not None:
        fig.add_trace(
            go.Scatter(
                x=np.asarray(x_test).ravel(),
                y=np.asarray(y_test).ravel(),
                mode="markers",
                name="Test Data",
                marker={"color": PALETTE.accent_warning, "size": 7, "symbol": "diamond", "opacity": 0.8},
            )
        )

    for idx, (deg, (xc, yc)) in enumerate(sorted(degree_curves.items())):
        fig.add_trace(
            go.Scatter(
                x=xc.ravel(),
                y=yc.ravel(),
                mode="lines",
                name=f"Degree {deg}",
                line={"color": COLOR_SEQUENCE[idx % len(COLOR_SEQUENCE)], "width": 2.4},
            )
        )

    return apply_scientific_layout(fig, title=title, xaxis_title="x", yaxis_title="y", height=height)


def plot_polynomial_bias_variance_curve(
    errors_df: pd.DataFrame,
    title: str = "Training vs. Testing Error Across Polynomial Degrees (Underfitting → Overfitting)",
    height: int = 380,
) -> go.Figure:
    """Plot Train vs. Test RMSE across polynomial degrees to illustrate under/overfitting."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=errors_df["Degree"],
            y=errors_df["Train RMSE"],
            mode="lines+markers",
            name="Train RMSE",
            line={"color": PALETTE.accent_primary, "width": 2.5},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=errors_df["Degree"],
            y=errors_df["Test RMSE"],
            mode="lines+markers",
            name="Test RMSE",
            line={"color": PALETTE.accent_danger, "width": 2.5},
            marker={"size": 7, "symbol": "diamond"},
        )
    )

    return apply_scientific_layout(
        fig, title=title, xaxis_title="Polynomial Degree", yaxis_title="RMSE", height=height
    )
