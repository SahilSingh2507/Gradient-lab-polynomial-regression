"""Module D: Gradient Descent Studio — Interactive 2-parameter optimization studio."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from gradient_lab.data.preprocessing import StandardScaler
from gradient_lab.exceptions import OptimizationError
from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import PreparedDataset
from gradient_lab.math_engine.losses import CostFunctionName, predict_linear
from gradient_lab.math_engine.metrics import evaluate_regression
from gradient_lab.optimizers.base import OptimizationResult
from gradient_lab.optimizers.gradient_descent import GDMode, GradientDescentOptimizer
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver
from gradient_lab.ui.state import update_live_training_status
from gradient_lab.ui.styles import (
    render_metric_strip,
    render_page_header,
    render_section_header,
    status_badge_html,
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


def _sync_gd_live_metrics(
    result: OptimizationResult,
    x_train_opt: np.ndarray,
    x_test_opt: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple:
    y_tr_pred = predict_linear(x_train_opt, result.weights, result.bias)
    y_te_pred = predict_linear(x_test_opt, result.weights, result.bias)
    tr_m = evaluate_regression(y_train, y_tr_pred)
    te_m = evaluate_regression(y_test, y_te_pred)
    update_live_training_status(
        model_name="Linear Regression (ŷ = wx + b)",
        optimizer_name=result.optimizer_name,
        status=result.status_label,
        loss=result.final_cost,
        train_metrics=tr_m,
        test_metrics=te_m,
    )
    return tr_m, te_m, y_tr_pred, y_te_pred


def render_gd_studio_page() -> None:
    """Render Module D: step-by-step & full-run Gradient Descent Studio."""
    prepared: PreparedDataset | None = st.session_state.get("prepared_dataset")
    if prepared is None:
        render_page_header(
            "Gradient Descent Studio",
            "Set parameters, step through updates, and inspect gradients and cost.",
            section="gradient_lab/gd_studio",
        )
        st.warning("Load or generate a dataset in Data Explorer first.")
        return

    render_page_header(
        "Gradient Descent Studio",
        "Set parameters, step through updates, and inspect gradients and cost.",
        section="gradient_lab/gd_studio",
        right_html=f'<span class="gl-badge">Dataset: {html.escape(prepared.dataset_name)}</span>',
    )

    # Configuration Panel
    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            feat_name = st.selectbox(
                "Feature x",
                options=prepared.feature_names,
                help="2-parameter model ŷ = wx + b operates on a single selected feature.",
            )
            feat_idx = prepared.feature_names.index(feat_name)
        with c2:
            gd_mode: GDMode = st.selectbox(  # type: ignore[assignment]
                "GD Variant",
                options=["batch", "sgd", "mini_batch"],
                format_func=lambda m: {
                    "batch": "Batch GD",
                    "sgd": "Stochastic GD",
                    "mini_batch": "Mini-Batch GD",
                }[m],
            )
        with c3:
            cost_fn: CostFunctionName = st.selectbox(  # type: ignore[assignment]
                "Cost Function",
                options=["mse", "mae", "huber"],
                format_func=lambda c: {
                    "mse": "MSE (1/2m)",
                    "mae": "MAE (1/m)",
                    "huber": "Huber (δ=1.0)",
                }[c],
            )
        with c4:
            learning_rate = st.number_input(
                "Learning Rate (α)",
                min_value=0.0001,
                max_value=50.0,
                value=0.08,
                step=0.01,
                format="%.4f",
            )
        with c5:
            max_iterations = st.number_input(
                "Max Iterations",
                min_value=1,
                max_value=5000,
                value=80,
                step=10,
            )
        with c6:
            standardize_x = st.checkbox(
                "Standardize x",
                value=True,
                help="Recommended so cost contours are well-conditioned; uncheck to optimize in raw x units.",
            )

        p1, p2, p3, p4 = st.columns([1.0, 1.0, 1.0, 2.2])
        with p1:
            init_w = st.number_input("Initial Weight (w₀)", value=-2.0, step=0.5, format="%.3f")
        with p2:
            init_b = st.number_input("Initial Bias (b₀)", value=-2.0, step=0.5, format="%.3f")
        with p3:
            batch_size = (
                st.number_input("Mini-Batch Size", min_value=2, max_value=256, value=16, step=4)
                if gd_mode == "mini_batch"
                else 16
            )
        with p4:
            if cost_fn == "mse":
                st.latex(
                    r"J(w,b)=\frac{1}{2m}\sum(wx_i+b-y_i)^2,\quad "
                    r"\frac{\partial J}{\partial w}=\frac{1}{m}\sum (wx_i+b-y_i)x_i,\quad "
                    r"\frac{\partial J}{\partial b}=\frac{1}{m}\sum (wx_i+b-y_i)"
                )
            elif cost_fn == "mae":
                st.latex(
                    r"J(w,b)=\frac{1}{m}\sum|wx_i+b-y_i|,\quad "
                    r"\frac{\partial J}{\partial w}=\frac{1}{m}\sum \mathrm{sign}(\hat{y}_i-y_i)x_i"
                )
            else:
                st.latex(
                    r"J_\delta(w,b)=\frac{1}{m}\sum L_\delta(wx_i+b-y_i),\quad \delta=1.0"
                )

    # Prepare feature arrays (fit scaler ONLY on training data)
    x_tr_raw = prepared.X_train[:, [feat_idx]]
    x_te_raw = prepared.X_test[:, [feat_idx]]
    scaler = StandardScaler().fit(x_tr_raw) if standardize_x else None
    x_tr_opt = scaler.transform(x_tr_raw) if scaler is not None else x_tr_raw
    x_te_opt = scaler.transform(x_te_raw) if scaler is not None else x_te_raw

    config_sig = (
        prepared.dataset_name,
        feat_name,
        gd_mode,
        cost_fn,
        float(learning_rate),
        int(max_iterations),
        int(batch_size),
        float(init_w),
        float(init_b),
        bool(standardize_x),
    )

    try:
        optimizer = GradientDescentOptimizer(
            mode=gd_mode,
            learning_rate=float(learning_rate),
            max_iterations=int(max_iterations),
            batch_size=int(batch_size),
            cost_fn=cost_fn,
        )
    except OptimizationError as exc:
        st.error(str(exc))
        return

    # Auto-initialize if config changed or state missing
    if st.session_state.get("gd_result") is None or st.session_state.get("gd_config") != config_sig:
        init_state = optimizer.initialize(
            x_tr_opt,
            prepared.y_train,
            initial_weights=float(init_w),
            initial_bias=float(init_b),
        )
        ols_ref = OrdinaryLeastSquaresSolver(cost_fn=cost_fn).solve(x_tr_opt, prepared.y_train)
        st.session_state["gd_result"] = init_state
        st.session_state["gd_ols_ref"] = ols_ref
        st.session_state["gd_config"] = config_sig

    # Execution Toolbar
    b1, b2, b3, b4, b5 = st.columns([1.1, 1.0, 1.0, 1.3, 1.4])
    with b1:
        if st.button("Initialize / Reset", width="stretch"):
            st.session_state["gd_result"] = optimizer.initialize(
                x_tr_opt, prepared.y_train, initial_weights=float(init_w), initial_bias=float(init_b)
            )
    with b2:
        if st.button("Step (+1 Iter)", width="stretch"):
            cur = st.session_state["gd_result"]
            st.session_state["gd_result"] = optimizer.step(x_tr_opt, prepared.y_train, cur, n_steps=1)
    with b3:
        if st.button("Step (+10 Iters)", width="stretch"):
            cur = st.session_state["gd_result"]
            remaining = max(1, int(max_iterations) - cur.iterations_completed)
            st.session_state["gd_result"] = optimizer.step(
                x_tr_opt, prepared.y_train, cur, n_steps=min(10, remaining)
            )
    with b4:
        if st.button("Run Complete GD", type="primary", width="stretch"):
            st.session_state["gd_result"] = optimizer.optimize(
                x_tr_opt, prepared.y_train, initial_weights=float(init_w), initial_bias=float(init_b)
            )

    res: OptimizationResult = st.session_state["gd_result"]
    ols_ref: OptimizationResult = st.session_state["gd_ols_ref"]
    latest_step = res.history[-1]

    ols_meta = (
        f'<span class="gl-badge">OLS exact: w*={float(ols_ref.weights[0]):.4f}, '
        f'b*={ols_ref.bias:.4f}, J*={ols_ref.final_cost:.5f}</span>'
    )
    st.markdown(
        f'<div style="display:flex; align-items:center; justify-content:space-between; '
        f'flex-wrap:wrap; gap:0.5rem; margin: 0.35rem 0 0.6rem 0;">'
        f'<div>{status_badge_html(res.status_label)}</div>'
        f'<div>{ols_meta}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if res.diverged:
        st.error(res.message)
    elif res.converged:
        st.success(res.message)

    tr_m, te_m, y_tr_pred, y_te_pred = _sync_gd_live_metrics(
        res, x_tr_opt, x_te_opt, prepared.y_train, prepared.y_test
    )

    with b5:
        if st.button("Save to Experiments", width="stretch"):
            store: ExperimentStore = st.session_state["experiment_store"]
            rec = store.add_experiment(
                dataset_name=prepared.dataset_name,
                model_type="Linear Regression",
                degree=1,
                standardized=standardize_x,
                optimizer=res.optimizer_name,
                cost_fn=cost_fn,
                learning_rate=float(learning_rate),
                max_iterations=int(max_iterations),
                iterations_completed=res.iterations_completed,
                final_cost=res.final_cost,
                train_mse=tr_m.mse,
                train_rmse=tr_m.rmse,
                train_mae=tr_m.mae,
                train_r2=tr_m.r2,
                test_mse=te_m.mse,
                test_rmse=te_m.rmse,
                test_mae=te_m.mae,
                test_r2=te_m.r2,
                runtime_ms=res.runtime_seconds * 1000.0,
                status=res.status_label,
                notes=f"w={float(res.weights[0]):.4f}, b={res.bias:.4f}",
            )
            st.toast(f"Saved {rec.experiment_id} to Experiment History.")

    # Unified Live Optimization Telemetry Strip
    render_metric_strip(
        [
            ("Iteration", f"{res.iterations_completed} / {int(max_iterations)}", f"Updates: {res.total_parameter_updates}"),
            ("Weight (w)", f"{float(latest_step.weights[0]):.5f}", f"Initial w₀: {float(init_w):.3f}"),
            ("Bias (b)", f"{latest_step.bias:.5f}", f"Initial b₀: {float(init_b):.3f}"),
            ("∂J / ∂w", f"{float(latest_step.grad_weights[0]):.5f}", f"||∇J||: {latest_step.grad_norm:.5f}"),
            ("∂J / ∂b", f"{latest_step.grad_bias:.5f}", "Intercept gradient"),
            ("Cost J", f"{latest_step.cost:.5f}", f"Test RMSE: {te_m.rmse:.4f}"),
        ]
    )

    # Primary Plots Row 1: Regression Fit & Cost vs Iteration
    v1, v2 = st.columns(2, gap="medium")
    with v1, st.container(border=True):
            x_curve_raw = np.linspace(float(np.min(x_tr_raw)), float(np.max(x_tr_raw)), 150).reshape(-1, 1)
            x_curve_opt = scaler.transform(x_curve_raw) if scaler is not None else x_curve_raw
            y_curve = predict_linear(x_curve_opt, res.weights, res.bias)
            fig_fit = plot_regression_fit(
                x_tr_raw[:, 0],
                prepared.y_train,
                x_curve=x_curve_raw[:, 0],
                y_curve=y_curve,
                x_test=x_te_raw[:, 0],
                y_test=prepared.y_test,
                title=f"Regression Line at Iteration {res.iterations_completed}",
                x_label=feat_name,
                y_label=prepared.target_name,
                curve_label=f"ŷ (iter {res.iterations_completed})",
            )
            st.plotly_chart(fig_fit, width="stretch")

    with v2, st.container(border=True):
            log_cost = st.checkbox("Logarithmic Cost Axis", value=False, key="gd_log_cost")
            fig_cost = plot_cost_vs_iteration(res.history, log_scale=log_cost)
            st.plotly_chart(fig_cost, width="stretch")

    # Primary Plots Row 2: Cost Surface Trajectory & Parameter Updates
    with st.container(border=True):
        s_tab1, s_tab2, s_tab3 = st.tabs(
            ["2D Cost Contour & Trajectory", "3D Cost Surface & Descent Path", "Parameter & Gradient Evolution"]
        )
        ols_pt = (float(ols_ref.weights[0]), float(ols_ref.bias))
        with s_tab1:
            fig_contour = plot_cost_contour_and_trajectory(
                x_tr_opt[:, 0], prepared.y_train, res.history, cost_fn=cost_fn, ols_point=ols_pt
            )
            st.plotly_chart(fig_contour, width="stretch")
        with s_tab2:
            fig_3d = plot_cost_surface_3d(
                x_tr_opt[:, 0], prepared.y_train, res.history, cost_fn=cost_fn, ols_point=ols_pt
            )
            st.plotly_chart(fig_3d, width="stretch")
        with s_tab3:
            fig_params = plot_parameter_history(res.history, weight_labels=[f"w ({feat_name})"])
            st.plotly_chart(fig_params, width="stretch")

    # Diagnostics: History Table & Actual vs Predicted
    d_col1, d_col2 = st.columns([1.25, 1.0], gap="medium")
    with d_col1:
        render_section_header("Parameter Update History", f"{len(res.history)} steps")
        hist_rows = [
            {
                "Iter": s.iteration,
                "w": round(float(s.weights[0]), 6),
                "b": round(s.bias, 6),
                "Cost J": round(s.cost, 6),
                "∂J/∂w": round(float(s.grad_weights[0]), 6),
                "∂J/∂b": round(s.grad_bias, 6),
                "||∇J||": round(s.grad_norm, 6),
            }
            for s in reversed(res.history)
        ]
        st.dataframe(pd.DataFrame(hist_rows), width="stretch", height=340, hide_index=True)

    with d_col2:
        render_section_header("Metrics & Fit")
        m_df = pd.DataFrame(
            [
                {
                    "Split": "Train",
                    "MSE": round(tr_m.mse, 4),
                    "RMSE": round(tr_m.rmse, 4),
                    "MAE": round(tr_m.mae, 4),
                    "R²": round(tr_m.r2, 4),
                },
                {
                    "Split": "Test",
                    "MSE": round(te_m.mse, 4),
                    "RMSE": round(te_m.rmse, 4),
                    "MAE": round(te_m.mae, 4),
                    "R²": round(te_m.r2, 4),
                },
            ]
        )
        st.dataframe(m_df, width="stretch", hide_index=True)
        with st.container(border=True):
            fig_avp = plot_actual_vs_predicted(
                prepared.y_train, y_tr_pred, prepared.y_test, y_te_pred, height=270
            )
            st.plotly_chart(fig_avp, width="stretch")
