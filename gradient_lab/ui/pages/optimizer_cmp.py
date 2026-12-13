"""Module E: Optimizer Comparison — Batch GD vs. SGD vs. Mini-Batch GD vs. OLS."""

from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from gradient_lab.config import MAX_POLY_DEGREE, MIN_POLY_DEGREE
from gradient_lab.exceptions import GradientLabError
from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import (
    PreparedDataset,
    build_comparison_dataframe,
    compare_optimizers_on_dataset,
)
from gradient_lab.math_engine.losses import CostFunctionName
from gradient_lab.ui.state import update_live_training_status
from gradient_lab.ui.styles import render_page_header, render_section_header
from gradient_lab.visualization.comparison import (
    plot_optimizer_convergence_comparison,
    plot_optimizer_metrics_bar,
)
from gradient_lab.visualization.plots import plot_regression_fit
from gradient_lab.visualization.theme import COLOR_SEQUENCE


def render_optimizer_comparison_page() -> None:
    """Render Module E comparing iterative GD variants and closed-form OLS on identical data."""
    prepared: PreparedDataset | None = st.session_state.get("prepared_dataset")
    if prepared is None:
        render_page_header(
            "Optimizer Comparison",
            "Run Batch GD, SGD, Mini-Batch GD, and OLS on the same dataset split.",
            section="gradient_lab/compare",
        )
        st.warning("Load or generate a dataset in Data Explorer first.")
        return

    render_page_header(
        "Optimizer Comparison",
        "Run Batch GD, SGD, Mini-Batch GD, and OLS on the same dataset split.",
        section="gradient_lab/compare",
        right_html=f'<span class="gl-badge">Dataset: {html.escape(prepared.dataset_name)}</span>',
    )

    with st.expander("Method Notes: Iterative GD vs. Analytical OLS", expanded=False):
        st.markdown(
            "- **Batch, SGD, and Mini-Batch GD** minimize $J(\\mathbf{w}, b)$ iteratively using gradient steps.\n"
            "- **OLS** solves the linear least-squares problem directly using SVD (`np.linalg.lstsq`) without a learning rate."
        )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            degree = st.slider("Polynomial Degree", MIN_POLY_DEGREE, MAX_POLY_DEGREE, 1, key="cmp_deg")
        with c2:
            standardize = st.checkbox("Standardize Features", value=True, key="cmp_std")
        with c3:
            cost_fn: CostFunctionName = st.selectbox(  # type: ignore[assignment]
                "Cost Function (for GD & eval)",
                options=["mse", "mae", "huber"],
                key="cmp_cost",
            )
        with c4:
            max_iters = st.number_input("Max Epochs / Iterations", min_value=10, max_value=2000, value=120, step=10)

        l1, l2, l3, l4 = st.columns(4)
        with l1:
            batch_lr = st.number_input("Batch GD α", min_value=0.0001, max_value=10.0, value=0.08, step=0.01, format="%.4f")
        with l2:
            sgd_lr = st.number_input("SGD α", min_value=0.0001, max_value=5.0, value=0.01, step=0.005, format="%.4f")
        with l3:
            mb_lr = st.number_input("Mini-Batch GD α", min_value=0.0001, max_value=10.0, value=0.04, step=0.01, format="%.4f")
        with l4:
            mb_size = st.number_input("Mini-Batch Size", min_value=2, max_value=256, value=16, step=4)

        b_run, b_save = st.columns([1.2, 1.0])
        with b_run:
            run_cmp = st.button("Run All 4 Optimizers", type="primary", width="stretch")

    if run_cmp:
        try:
            summaries = compare_optimizers_on_dataset(
                prepared,
                degree=int(degree),
                standardize=standardize,
                cost_fn=cost_fn,
                batch_lr=float(batch_lr),
                sgd_lr=float(sgd_lr),
                mini_batch_lr=float(mb_lr),
                batch_size=int(mb_size),
                max_iterations=int(max_iters),
            )
            st.session_state["optimizer_cmp_summaries"] = (summaries, int(degree), standardize, cost_fn)
            best = min(summaries, key=lambda s: s.test_metrics.rmse)
            update_live_training_status(
                model_name=f"Degree {degree} Regression",
                optimizer_name=best.result.optimizer_name,
                status=best.result.status_label,
                loss=best.result.final_cost,
                train_metrics=best.train_metrics,
                test_metrics=best.test_metrics,
            )
        except GradientLabError as exc:
            st.error(str(exc))
            return

    cmp_state = st.session_state.get("optimizer_cmp_summaries")
    if cmp_state is None:
        st.info("Set learning rates above and click Run All 4 Optimizers.")
        return

    summaries, run_deg, run_std, run_cost = cmp_state
    cmp_df = build_comparison_dataframe(summaries)

    with b_save:
        if st.button("Save All 4 Runs to Experiment History", width="stretch"):
            store: ExperimentStore = st.session_state["experiment_store"]
            lr_map = {"batch": float(batch_lr), "sgd": float(sgd_lr), "mini_batch": float(mb_lr), "ols": None}
            for s in summaries:
                store.add_experiment(
                    dataset_name=prepared.dataset_name,
                    model_type="Linear Regression" if run_deg == 1 else f"Polynomial (deg={run_deg})",
                    degree=run_deg,
                    standardized=run_std,
                    optimizer=s.result.optimizer_name,
                    cost_fn=run_cost,
                    learning_rate=lr_map[s.optimizer_key],
                    max_iterations=int(max_iters) if s.optimizer_key != "ols" else None,
                    iterations_completed=s.result.iterations_completed,
                    final_cost=s.result.final_cost,
                    train_mse=s.train_metrics.mse,
                    train_rmse=s.train_metrics.rmse,
                    train_mae=s.train_metrics.mae,
                    train_r2=s.train_metrics.r2,
                    test_mse=s.test_metrics.mse,
                    test_rmse=s.test_metrics.rmse,
                    test_mae=s.test_metrics.mae,
                    test_r2=s.test_metrics.r2,
                    runtime_ms=s.result.runtime_seconds * 1000.0,
                    status=s.result.status_label,
                )
            st.toast("Saved all 4 optimizer runs to Experiment History.")

    render_section_header("Benchmark Summary Table", f"Degree {run_deg} · {run_cost.upper()}")
    st.dataframe(
        cmp_df.round(
            {
                "Final Cost J": 5,
                "Train RMSE": 4,
                "Test RMSE": 4,
                "Test MAE": 4,
                "Test R²": 4,
                "Runtime (ms)": 3,
            }
        ),
        width="stretch",
        hide_index=True,
    )

    v1, v2 = st.columns([1.25, 1.0], gap="medium")
    with v1, st.container(border=True):
            log_scale = st.checkbox("Logarithmic Cost Axis", value=False, key="cmp_log")
            fig_conv = plot_optimizer_convergence_comparison(
                [s.result for s in summaries], log_scale=log_scale
            )
            st.plotly_chart(fig_conv, width="stretch")
    with v2, st.container(border=True):
            metric_choice = st.selectbox(
                "Bar Chart Metric",
                options=["Test RMSE", "Final Cost J", "Runtime (ms)", "Test R²"],
            )
            fig_bar = plot_optimizer_metrics_bar(
                cmp_df, metric_col=metric_choice, title=f"{metric_choice} by Optimizer"
            )
            st.plotly_chart(fig_bar, width="stretch")

    # If 1D feature, overlay all fitted curves
    if prepared.X_train.shape[1] == 1:
        with st.container(border=True):
            x_min = float(min(np.min(prepared.X_train), np.min(prepared.X_test)))
            x_max = float(max(np.max(prepared.X_train), np.max(prepared.X_test)))
            x_grid = np.linspace(x_min, x_max, 200).reshape(-1, 1)

            fig_fits = plot_regression_fit(
                prepared.X_train[:, 0],
                prepared.y_train,
                x_test=prepared.X_test[:, 0],
                y_test=prepared.y_test,
                title="Predicted Curves Across All 4 Methods",
                x_label=prepared.feature_names[0],
                y_label=prepared.target_name,
            )
            for idx, s in enumerate(summaries):
                y_g = s.model.predict(x_grid)
                fig_fits.add_trace(
                    go.Scatter(
                        x=x_grid[:, 0],
                        y=y_g,
                        mode="lines",
                        name=s.result.optimizer_name,
                        line={"color": COLOR_SEQUENCE[idx % len(COLOR_SEQUENCE)], "width": 2.2},
                    )
                )
            st.plotly_chart(fig_fits, width="stretch")
