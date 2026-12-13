"""Core Plotly visualizations for regression fits, loss curves, and parameter traces."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from gradient_lab.config import PALETTE
from gradient_lab.optimizers.base import OptimizationStep
from gradient_lab.visualization.theme import COLOR_SEQUENCE, apply_scientific_layout


def plot_regression_fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_curve: np.ndarray | None = None,
    y_curve: np.ndarray | None = None,
    x_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    title: str = "Dataset & Regression Fit",
    x_label: str = "x",
    y_label: str = "y",
    curve_label: str = "Model Prediction",
    height: int = 420,
) -> go.Figure:
    """Plot training/testing scatter points alongside a predicted regression line or curve."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.asarray(x_train).ravel(),
            y=np.asarray(y_train).ravel(),
            mode="markers",
            name="Train Data",
            marker={
                "color": PALETTE.accent_primary,
                "size": 7,
                "opacity": 0.85,
                "line": {"width": 0.8, "color": PALETTE.background},
            },
        )
    )

    if x_test is not None and y_test is not None:
        fig.add_trace(
            go.Scatter(
                x=np.asarray(x_test).ravel(),
                y=np.asarray(y_test).ravel(),
                mode="markers",
                name="Test Data",
                marker={
                    "color": PALETTE.accent_warning,
                    "size": 7,
                    "symbol": "diamond",
                    "opacity": 0.85,
                    "line": {"width": 0.8, "color": PALETTE.background},
                },
            )
        )

    if x_curve is not None and y_curve is not None:
        fig.add_trace(
            go.Scatter(
                x=np.asarray(x_curve).ravel(),
                y=np.asarray(y_curve).ravel(),
                mode="lines",
                name=curve_label,
                line={"color": PALETTE.accent_success, "width": 2.8},
            )
        )

    return apply_scientific_layout(fig, title=title, xaxis_title=x_label, yaxis_title=y_label, height=height)


def plot_cost_vs_iteration(
    history: list[OptimizationStep],
    title: str = "Cost Function J(w, b) vs. Iteration",
    log_scale: bool = False,
    height: int = 380,
) -> go.Figure:
    """Plot scalar optimization cost across iterations from recorded OptimizationSteps."""
    iterations = [s.iteration for s in history]
    costs = [s.cost for s in history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=costs,
            mode="lines+markers" if len(iterations) <= 60 else "lines",
            name="Cost J",
            line={"color": PALETTE.accent_primary, "width": 2.5},
            marker={"size": 5, "color": PALETTE.accent_primary},
            hovertemplate="Iteration %{x}<br>Cost J = %{y:.6f}<extra></extra>",
        )
    )

    apply_scientific_layout(fig, title=title, xaxis_title="Iteration", yaxis_title="Cost J", height=height)
    if log_scale:
        fig.update_yaxes(type="log")
    return fig


def plot_parameter_history(
    history: list[OptimizationStep],
    weight_labels: list[str] | None = None,
    title: str = "Parameter & Gradient Evolution",
    height: int = 400,
) -> go.Figure:
    """Plot parameter trajectories (weights, bias) and gradient norm over iterations."""
    iterations = [s.iteration for s in history]
    n_weights = len(history[0].weights) if history else 1
    labels = weight_labels or ([f"w_{i}" for i in range(n_weights)] if n_weights > 1 else ["w"])

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Model Parameters (w, b)", "Gradient Norm ||∇J||"),
        horizontal_spacing=0.1,
    )

    for idx in range(min(n_weights, 6)):
        w_vals = [float(s.weights[idx]) for s in history]
        fig.add_trace(
            go.Scatter(
                x=iterations,
                y=w_vals,
                mode="lines",
                name=labels[idx],
                line={"color": COLOR_SEQUENCE[idx % len(COLOR_SEQUENCE)], "width": 2.2},
            ),
            row=1,
            col=1,
        )

    b_vals = [s.bias for s in history]
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=b_vals,
            mode="lines",
            name="bias (b)",
            line={"color": PALETTE.accent_warning, "width": 2.2, "dash": "dot"},
        ),
        row=1,
        col=1,
    )

    grad_norms = [s.grad_norm for s in history]
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=grad_norms,
            mode="lines",
            name="||∇J||",
            line={"color": PALETTE.accent_danger, "width": 2.2},
        ),
        row=1,
        col=2,
    )

    apply_scientific_layout(fig, title=title, height=height)
    fig.update_xaxes(title_text="Iteration", row=1, col=1)
    fig.update_xaxes(title_text="Iteration", row=1, col=2)
    fig.update_yaxes(title_text="Parameter Value", row=1, col=1)
    fig.update_yaxes(title_text="L2 Gradient Norm", row=1, col=2)
    return fig


def plot_actual_vs_predicted(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_test: np.ndarray | None = None,
    y_test_pred: np.ndarray | None = None,
    title: str = "Actual vs. Predicted Values",
    height: int = 380,
) -> go.Figure:
    """Plot actual targets against model predictions with an ideal y = y_hat diagonal."""
    fig = go.Figure()

    all_vals = [np.asarray(y_train).ravel(), np.asarray(y_train_pred).ravel()]
    fig.add_trace(
        go.Scatter(
            x=np.asarray(y_train).ravel(),
            y=np.asarray(y_train_pred).ravel(),
            mode="markers",
            name="Train",
            marker={"color": PALETTE.accent_primary, "size": 7, "opacity": 0.8},
        )
    )

    if y_test is not None and y_test_pred is not None:
        yt = np.asarray(y_test).ravel()
        yp = np.asarray(y_test_pred).ravel()
        all_vals.extend([yt, yp])
        fig.add_trace(
            go.Scatter(
                x=yt,
                y=yp,
                mode="markers",
                name="Test",
                marker={"color": PALETTE.accent_warning, "size": 7, "symbol": "diamond", "opacity": 0.85},
            )
        )

    concat = np.concatenate(all_vals)
    v_min, v_max = float(np.min(concat)), float(np.max(concat))
    fig.add_trace(
        go.Scatter(
            x=[v_min, v_max],
            y=[v_min, v_max],
            mode="lines",
            name="Ideal (y = y_hat)",
            line={"color": PALETTE.text_muted, "width": 1.6, "dash": "dash"},
        )
    )

    return apply_scientific_layout(
        fig, title=title, xaxis_title="Actual y", yaxis_title="Predicted y_hat", height=height
    )
