"""2D contour and 3D cost-surface visualizations for two-parameter linear regression."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from gradient_lab.config import PALETTE
from gradient_lab.math_engine.losses import CostFunctionName, compute_cost_grid_1d
from gradient_lab.optimizers.base import OptimizationStep
from gradient_lab.visualization.theme import apply_scientific_layout


def _compute_surface_bounds(
    history: list[OptimizationStep],
    ols_point: tuple[float, float] | None = None,
    grid_size: int = 55,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clean (w, b) mesh ranges encompassing the entire GD path and OLS optimum."""
    w_pts = [float(s.weights[0]) for s in history]
    b_pts = [float(s.bias) for s in history]
    if ols_point is not None:
        w_pts.append(float(ols_point[0]))
        b_pts.append(float(ols_point[1]))

    w_min, w_max = min(w_pts), max(w_pts)
    b_min, b_max = min(b_pts), max(b_pts)

    w_span = max(2.0, (w_max - w_min) * 1.45)
    b_span = max(2.0, (b_max - b_min) * 1.45)
    w_center = 0.5 * (w_min + w_max)
    b_center = 0.5 * (b_min + b_max)

    w_vals = np.linspace(w_center - 0.6 * w_span, w_center + 0.6 * w_span, grid_size)
    b_vals = np.linspace(b_center - 0.6 * b_span, b_center + 0.6 * b_span, grid_size)
    return w_vals, b_vals


def plot_cost_contour_and_trajectory(
    x: np.ndarray,
    y: np.ndarray,
    history: list[OptimizationStep],
    cost_fn: CostFunctionName = "mse",
    ols_point: tuple[float, float] | None = None,
    title: str = "Cost Contour J(w, b) & Optimization Trajectory",
    height: int = 440,
) -> go.Figure:
    """Plot 2D cost contour levels over (w, b) with actual Gradient Descent steps overlaid."""
    w_vals, b_vals = _compute_surface_bounds(history, ols_point=ols_point, grid_size=60)
    z_grid = compute_cost_grid_1d(x, y, w_vals, b_vals, cost_fn=cost_fn)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=w_vals,
            y=b_vals,
            z=z_grid,
            colorscale="Cividis",
            ncontours=26,
            contours={"coloring": "heatmap", "showlabels": False},
            colorbar={"title": "Cost J", "thickness": 14, "len": 0.85},
            hovertemplate="w = %{x:.3f}<br>b = %{y:.3f}<br>J = %{z:.4f}<extra></extra>",
        )
    )

    w_path = [float(s.weights[0]) for s in history]
    b_path = [float(s.bias) for s in history]
    iters = [s.iteration for s in history]

    fig.add_trace(
        go.Scatter(
            x=w_path,
            y=b_path,
            mode="lines+markers",
            name="GD Trajectory",
            line={"color": PALETTE.accent_primary, "width": 2.5},
            marker={"size": 6, "color": PALETTE.accent_primary},
            customdata=iters,
            hovertemplate="Iter %{customdata}<br>w = %{x:.4f}<br>b = %{y:.4f}<extra></extra>",
        )
    )

    # Start & current markers
    fig.add_trace(
        go.Scatter(
            x=[w_path[0]],
            y=[b_path[0]],
            mode="markers",
            name="Initial (w₀, b₀)",
            marker={"size": 11, "color": PALETTE.accent_warning, "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[w_path[-1]],
            y=[b_path[-1]],
            mode="markers",
            name="Current (w, b)",
            marker={"size": 11, "color": PALETTE.accent_success, "symbol": "diamond"},
        )
    )

    if ols_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[ols_point[0]],
                y=[ols_point[1]],
                mode="markers",
                name="OLS Optimum",
                marker={
                    "size": 13,
                    "color": "#FFFFFF",
                    "symbol": "star",
                    "line": {"width": 1.2, "color": PALETTE.background},
                },
            )
        )

    return apply_scientific_layout(
        fig, title=title, xaxis_title="Weight (w)", yaxis_title="Bias (b)", height=height
    )


def plot_cost_surface_3d(
    x: np.ndarray,
    y: np.ndarray,
    history: list[OptimizationStep],
    cost_fn: CostFunctionName = "mse",
    ols_point: tuple[float, float] | None = None,
    title: str = "3D Cost Surface J(w, b) & Descent Path",
    height: int = 480,
) -> go.Figure:
    """Plot interactive 3D cost surface J(w, b) with the actual optimization trajectory."""
    w_vals, b_vals = _compute_surface_bounds(history, ols_point=ols_point, grid_size=45)
    z_grid = compute_cost_grid_1d(x, y, w_vals, b_vals, cost_fn=cost_fn)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=w_vals,
            y=b_vals,
            z=z_grid,
            colorscale="Viridis",
            opacity=0.82,
            showscale=False,
            hovertemplate="w = %{x:.3f}<br>b = %{y:.3f}<br>J = %{z:.4f}<extra></extra>",
        )
    )

    w_path = [float(s.weights[0]) for s in history]
    b_path = [float(s.bias) for s in history]
    z_path = [float(s.cost) for s in history]

    fig.add_trace(
        go.Scatter3d(
            x=w_path,
            y=b_path,
            z=z_path,
            mode="lines+markers",
            name="GD Trajectory",
            line={"color": PALETTE.accent_primary, "width": 5},
            marker={"size": 4, "color": PALETTE.accent_warning},
        )
    )

    if ols_point is not None:
        ols_z = float(
            compute_cost_grid_1d(
                x, y, np.array([ols_point[0]]), np.array([ols_point[1]]), cost_fn=cost_fn
            )[0, 0]
        )
        fig.add_trace(
            go.Scatter3d(
                x=[ols_point[0]],
                y=[ols_point[1]],
                z=[ols_z],
                mode="markers",
                name="OLS Optimum",
                marker={"size": 7, "color": PALETTE.accent_success, "symbol": "diamond"},
            )
        )

    apply_scientific_layout(fig, title=title, height=height)
    fig.update_layout(
        scene={
            "xaxis_title": "Weight (w)",
            "yaxis_title": "Bias (b)",
            "zaxis_title": "Cost J(w, b)",
            "bgcolor": "#0C0C0E",
        },
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
    )
    return fig
