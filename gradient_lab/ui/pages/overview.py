"""Module A: Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import PreparedDataset
from gradient_lab.math_engine.metrics import RegressionMetrics
from gradient_lab.ui.styles import (
    render_kv_list,
    render_metric_strip,
    render_page_header,
    render_section_header,
    status_badge_html,
)


def render_overview_page() -> None:
    """Render the Gradient Lab overview page from current session state."""
    store: ExperimentStore = st.session_state["experiment_store"]
    prepared: PreparedDataset | None = st.session_state.get("prepared_dataset")
    latest_loss: float | None = st.session_state.get("latest_loss")
    train_metrics: RegressionMetrics | None = st.session_state.get("latest_train_metrics")
    test_metrics: RegressionMetrics | None = st.session_state.get("latest_test_metrics")
    status_val: str = st.session_state["training_status"]

    render_page_header(
        "Gradient Lab Overview",
        "Current dataset, active model state, and saved runs.",
        section="gradient_lab/overview",
        right_html=status_badge_html(status_val),
    )

    loss_str = f"{latest_loss:.6f}" if latest_loss is not None else "—"
    loss_sub = "J(w, b)" if latest_loss is not None else "Not run"

    render_metric_strip(
        [
            ("Status", status_val),
            ("Model", st.session_state["active_model_name"]),
            ("Optimizer", st.session_state["active_optimizer_name"]),
            ("Loss", loss_str, loss_sub),
            ("Saved Runs", str(store.count), "Session log"),
        ]
    )

    col_left, col_right = st.columns([1.0, 1.15], gap="large")

    with col_left:
        render_section_header("Dataset")
        if prepared is not None:
            formula = st.session_state.get("dataset_formula") or "—"
            render_kv_list(
                [
                    ("Name", prepared.dataset_name),
                    ("Formula", str(formula)),
                    ("Features (X)", ", ".join(prepared.feature_names)),
                    ("Target (y)", prepared.target_name),
                    ("Train rows", f"{len(prepared.y_train)}"),
                    ("Test rows", f"{len(prepared.y_test)}"),
                ]
            )
        else:
            st.info("No dataset loaded. Open Data Explorer to load or generate data.")

        render_section_header("Modules", "NumPy / Plotly")
        render_kv_list(
            [
                ("Data Explorer", "CSV upload, synthetic data, train/test split"),
                ("Gradient Descent Studio", "Step-by-step GD, gradients, 2D/3D cost plots"),
                ("Regression & Poly Lab", "Polynomial degree 1 to 10 fitting"),
                ("Optimizer Comparison", "Batch GD, SGD, Mini-Batch GD, and OLS"),
                ("Experiments", "Run history, comparison table, CSV export"),
                ("Theory Lab", "Equations and learning-rate test"),
            ]
        )

    with col_right:
        render_section_header("Latest Model Results", st.session_state["active_model_name"])
        if train_metrics is None or test_metrics is None:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="padding: 1.15rem 0.4rem; font-family: 'IBM Plex Mono', monospace;">
                        <div style="font-size: 0.86rem; font-weight: 600; color: #FAFAFA; margin-bottom: 0.35rem;">
                            No model run yet.
                        </div>
                        <div style="font-size: 0.78rem; color: #A1A1AA; line-height: 1.55;">
                            Run training in Gradient Descent Studio, Regression &amp; Poly Lab,
                            or Optimizer Comparison to compute train and test metrics.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            eval_df = pd.DataFrame(
                [
                    {
                        "Split": "Train",
                        "MSE": round(train_metrics.mse, 5),
                        "RMSE": round(train_metrics.rmse, 5),
                        "MAE": round(train_metrics.mae, 5),
                        "R²": round(train_metrics.r2, 5),
                    },
                    {
                        "Split": "Test",
                        "MSE": round(test_metrics.mse, 5),
                        "RMSE": round(test_metrics.rmse, 5),
                        "MAE": round(test_metrics.mae, 5),
                        "R²": round(test_metrics.r2, 5),
                    },
                ]
            )
            st.dataframe(eval_df, width="stretch", hide_index=True)

            render_metric_strip(
                [
                    ("Train RMSE", f"{train_metrics.rmse:.4f}", f"R² = {train_metrics.r2:.4f}"),
                    ("Test RMSE", f"{test_metrics.rmse:.4f}", f"R² = {test_metrics.r2:.4f}"),
                ]
            )

    render_section_header("Recent Runs", f"{store.count} saved")
    if store.count == 0:
        st.info("No saved runs. Save a run from any training page to view it here.")
    else:
        df_hist = store.to_dataframe().iloc[::-1].head(8)
        display_cols = [
            "experiment_id",
            "dataset_name",
            "model_type",
            "optimizer",
            "iterations_completed",
            "final_cost",
            "train_rmse",
            "test_rmse",
            "test_r2",
            "status",
        ]
        st.dataframe(df_hist[display_cols], width="stretch", hide_index=True)
