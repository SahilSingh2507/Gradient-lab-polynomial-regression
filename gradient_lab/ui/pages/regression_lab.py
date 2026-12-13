"""Module C + Additional Feature: Regression Lab & Interactive Polynomial Playground."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from gradient_lab.config import MAX_POLY_DEGREE, MIN_POLY_DEGREE
from gradient_lab.exceptions import GradientLabError
from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import (
    OptimizerKey,
    PreparedDataset,
    run_regression_experiment,
)
from gradient_lab.math_engine.metrics import evaluate_regression
from gradient_lab.models.polynomial import PolynomialRegressionModel
from gradient_lab.ui.state import update_live_training_status
from gradient_lab.ui.styles import (
    render_metric_strip,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from gradient_lab.visualization.comparison import (
    plot_polynomial_bias_variance_curve,
    plot_polynomial_degree_comparison,
)
from gradient_lab.visualization.plots import (
    plot_actual_vs_predicted,
    plot_cost_vs_iteration,
    plot_regression_fit,
)


def _single_feature_dataset(prepared: PreparedDataset, feat_idx: int) -> PreparedDataset:
    """Slice a single feature for 1D polynomial curve visualization."""
    return PreparedDataset(
        dataset_name=prepared.dataset_name,
        feature_names=[prepared.feature_names[feat_idx]],
        target_name=prepared.target_name,
        X_train=prepared.X_train[:, [feat_idx]],
        X_test=prepared.X_test[:, [feat_idx]],
        y_train=prepared.y_train,
        y_test=prepared.y_test,
    )


def render_regression_lab_page() -> None:
    """Render Linear/Polynomial Regression Lab and Interactive Polynomial Playground."""
    prepared: PreparedDataset | None = st.session_state.get("prepared_dataset")
    if prepared is None:
        render_page_header(
            "Regression & Polynomial Playground",
            "Fit polynomial curves (degree 1 to 10) and compare train vs. test error.",
            section="gradient_lab/poly_lab",
        )
        st.warning("Load or generate a dataset in Data Explorer first.")
        return

    render_page_header(
        "Regression & Polynomial Playground",
        "Fit polynomial curves (degree 1 to 10) and compare train vs. test error.",
        section="gradient_lab/poly_lab",
        right_html=f'<span class="gl-badge">Dataset: {html.escape(prepared.dataset_name)}</span>',
    )

    feat_name = st.selectbox(
        "Active Feature for Curve Visualization",
        options=prepared.feature_names,
        key="poly_feat_select",
    )
    feat_idx = prepared.feature_names.index(feat_name)
    ds_1d = _single_feature_dataset(prepared, feat_idx)

    tab_single, tab_compare = st.tabs(
        ["Interactive Degree Playground (1–10)", "Multi-Degree Comparison (Underfitting vs. Overfitting)"]
    )

    with tab_single:
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([1.2, 1.1, 1.0, 1.0, 1.0])
            with c1:
                degree = st.slider(
                    "Polynomial Degree",
                    min_value=MIN_POLY_DEGREE,
                    max_value=MAX_POLY_DEGREE,
                    value=3,
                )
            with c2:
                solver_choice = st.selectbox(
                    "Training Solver",
                    options=["ols", "batch"],
                    format_func=lambda k: (
                        "Analytical OLS (np.linalg.lstsq)"
                        if k == "ols"
                        else "Batch Gradient Descent"
                    ),
                )
            with c3:
                standardize = st.checkbox(
                    "Standardize Polynomial Features",
                    value=True,
                    help="Fits mean/std strictly on training polynomial features to prevent data leakage and ill-conditioning.",
                )
            with c4:
                lr = st.number_input(
                    "GD Learning Rate (α)",
                    min_value=0.0001,
                    max_value=5.0,
                    value=0.08,
                    step=0.01,
                    format="%.4f",
                    disabled=(solver_choice == "ols"),
                )
            with c5:
                max_iter = st.number_input(
                    "GD Iterations",
                    min_value=5,
                    max_value=3000,
                    value=150,
                    step=25,
                    disabled=(solver_choice == "ols"),
                )

            with st.expander("Feature Pipeline Notes", expanded=False):
                st.markdown(
                    f"1. **Polynomial features** (`degree={degree}`): expands scalar $x$ into "
                    r"$\phi(x) = [x, x^2, \dots, x^d]^T$."
                )
                st.markdown(
                    "2. **Standardization**: mean $\\mu_j$ and std $\\sigma_j$ are computed on "
                    "`X_train` only and applied to `X_test`."
                )
                st.markdown(
                    r"3. **Linear model**: $\hat{y} = \mathbf{w}^T \tilde{\phi}(x) + b$."
                )

            b_run, b_save = st.columns([1.2, 1.0])
            with b_run:
                run_clicked = st.button("Train Polynomial Model", type="primary", width="stretch")

        if run_clicked or st.session_state.get("poly_single_run") is None:
            try:
                opt_key: OptimizerKey = "ols" if solver_choice == "ols" else "batch"
                summary = run_regression_experiment(
                    ds_1d,
                    optimizer_key=opt_key,
                    degree=int(degree),
                    standardize=standardize,
                    cost_fn="mse",
                    learning_rate=float(lr),
                    max_iterations=int(max_iter),
                )
                st.session_state["poly_single_run"] = (summary, ds_1d)
                update_live_training_status(
                    model_name=f"Polynomial Regression (deg={degree})",
                    optimizer_name=summary.result.optimizer_name,
                    status=summary.result.status_label,
                    loss=summary.result.final_cost,
                    train_metrics=summary.train_metrics,
                    test_metrics=summary.test_metrics,
                )
            except GradientLabError as exc:
                st.error(str(exc))
                return

        summary, run_ds = st.session_state["poly_single_run"]
        res = summary.result
        model: PolynomialRegressionModel = summary.model

        with b_save:
            if st.button("Save Polynomial Run to Experiments", width="stretch"):
                store: ExperimentStore = st.session_state["experiment_store"]
                rec = store.add_experiment(
                    dataset_name=run_ds.dataset_name,
                    model_type=f"Polynomial (deg={model.degree})",
                    degree=model.degree,
                    standardized=model.standardize,
                    optimizer=res.optimizer_name,
                    cost_fn="mse",
                    learning_rate=float(lr) if solver_choice != "ols" else None,
                    max_iterations=int(max_iter) if solver_choice != "ols" else None,
                    iterations_completed=res.iterations_completed,
                    final_cost=res.final_cost,
                    train_mse=summary.train_metrics.mse,
                    train_rmse=summary.train_metrics.rmse,
                    train_mae=summary.train_metrics.mae,
                    train_r2=summary.train_metrics.r2,
                    test_mse=summary.test_metrics.mse,
                    test_rmse=summary.test_metrics.rmse,
                    test_mae=summary.test_metrics.mae,
                    test_r2=summary.test_metrics.r2,
                    runtime_ms=res.runtime_seconds * 1000.0,
                    status=res.status_label,
                )
                st.toast(f"Saved {rec.experiment_id} to Experiment History.")

        if res.diverged:
            st.error(res.message)
        elif res.condition_number is not None and res.condition_number > 1e8:
            st.warning(res.message)

        # If trained with GD, let user scrub actual GD iteration snapshots!
        selected_step = res.history[-1]
        if len(res.history) > 1:
            iter_idx = st.slider(
                "Inspect Regression Curve Across Actual Gradient Descent Iterations",
                min_value=0,
                max_value=len(res.history) - 1,
                value=len(res.history) - 1,
                help="Displays the exact computed curve and cost from the recorded GD iteration.",
            )
            selected_step = res.history[iter_idx]

        # Build temporary view model at selected_step parameters without mutating stored model
        x_min = float(min(np.min(run_ds.X_train), np.min(run_ds.X_test)))
        x_max = float(max(np.max(run_ds.X_train), np.max(run_ds.X_test)))
        x_grid = np.linspace(x_min, x_max, 240).reshape(-1, 1)

        view_model = model.with_parameters(selected_step.weights, selected_step.bias)

        y_grid = view_model.predict(x_grid)
        tr_eval = evaluate_regression(run_ds.y_train, view_model.predict(run_ds.X_train))
        te_eval = evaluate_regression(run_ds.y_test, view_model.predict(run_ds.X_test))

        st.markdown(
            f'<div style="display:flex; align-items:center; justify-content:space-between; '
            f'margin: 0.35rem 0 0.55rem 0;">'
            f'<div>{status_badge_html(res.status_label)}</div>'
            f'<span class="gl-badge">Degree {model.degree} · Step {selected_step.iteration} · J={selected_step.cost:.5f}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        render_metric_strip(
            [
                ("Train RMSE", f"{tr_eval.rmse:.4f}", f"Train MSE: {tr_eval.mse:.4f}"),
                ("Test RMSE", f"{te_eval.rmse:.4f}", f"Test MSE: {te_eval.mse:.4f}"),
                ("Train R²", f"{tr_eval.r2:.4f}", f"Train MAE: {tr_eval.mae:.4f}"),
                ("Test R²", f"{te_eval.r2:.4f}", f"Test MAE: {te_eval.mae:.4f}"),
            ]
        )

        p1, p2 = st.columns([1.2, 1.0], gap="medium")
        with p1, st.container(border=True):
                fig_poly = plot_regression_fit(
                    run_ds.X_train[:, 0],
                    run_ds.y_train,
                    x_curve=x_grid[:, 0],
                    y_curve=y_grid,
                    x_test=run_ds.X_test[:, 0],
                    y_test=run_ds.y_test,
                    title=f"Degree {model.degree} Polynomial Fit (Iteration {selected_step.iteration})",
                    x_label=feat_name,
                    y_label=run_ds.target_name,
                    curve_label=f"Poly deg={model.degree}",
                )
                st.plotly_chart(fig_poly, width="stretch")

        with p2, st.container(border=True):
                if len(res.history) > 1:
                    fig_loss = plot_cost_vs_iteration(res.history, title="GD Training Cost J vs. Iteration")
                    st.plotly_chart(fig_loss, width="stretch")
                else:
                    fig_avp = plot_actual_vs_predicted(
                        run_ds.y_train,
                        view_model.predict(run_ds.X_train),
                        run_ds.y_test,
                        view_model.predict(run_ds.X_test),
                    )
                    st.plotly_chart(fig_avp, width="stretch")

        # Learned Parameters Table
        term_names = model.get_feature_names([feat_name])
        coef_df = pd.DataFrame(
            {
                "Term": [*term_names, "bias (b)"],
                "Weight": [*[float(w) for w in selected_step.weights], float(selected_step.bias)],
                "Gradient (∂J/∂θ)": [
                    *[float(g) for g in selected_step.grad_weights],
                    float(selected_step.grad_bias),
                ],
            }
        )
        render_section_header("Learned Parameters & Current Gradients", f"{len(coef_df)} terms")
        st.dataframe(coef_df, width="stretch", hide_index=True)

    with tab_compare:
        with st.container(border=True):
            cc1, cc2, cc3 = st.columns([1.8, 1.0, 1.0])
            with cc1:
                selected_degrees = st.multiselect(
                    "Degrees to Compare",
                    options=list(range(MIN_POLY_DEGREE, MAX_POLY_DEGREE + 1)),
                    default=[1, 2, 3, 6, 9],
                )
            with cc2:
                cmp_solver = st.selectbox(
                    "Comparison Solver",
                    options=["ols", "batch"],
                    format_func=lambda k: "OLS (Exact)" if k == "ols" else "Batch GD (500 iters)",
                    key="poly_cmp_solver",
                )
            with cc3:
                cmp_std = st.checkbox("Standardize Features", value=True, key="poly_cmp_std")

            if st.button("Compare Polynomial Degrees", type="primary"):
                if not selected_degrees:
                    st.warning("Select at least one polynomial degree.")
                else:
                    x_min = float(min(np.min(ds_1d.X_train), np.min(ds_1d.X_test)))
                    x_max = float(max(np.max(ds_1d.X_train), np.max(ds_1d.X_test)))
                    x_grid = np.linspace(x_min, x_max, 240).reshape(-1, 1)

                    degree_curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                    err_rows: list[dict[str, object]] = []
                    for deg in sorted(selected_degrees):
                        opt_k: OptimizerKey = "ols" if cmp_solver == "ols" else "batch"
                        s = run_regression_experiment(
                            ds_1d,
                            optimizer_key=opt_k,
                            degree=int(deg),
                            standardize=cmp_std,
                            learning_rate=0.05,
                            max_iterations=500,
                        )
                        degree_curves[int(deg)] = (x_grid[:, 0], s.model.predict(x_grid))
                        err_rows.append(
                            {
                                "Degree": int(deg),
                                "Train MSE": s.train_metrics.mse,
                                "Test MSE": s.test_metrics.mse,
                                "Train RMSE": s.train_metrics.rmse,
                                "Test RMSE": s.test_metrics.rmse,
                                "Train R²": s.train_metrics.r2,
                                "Test R²": s.test_metrics.r2,
                            }
                        )
                    st.session_state["poly_compare_runs"] = (degree_curves, pd.DataFrame(err_rows), ds_1d)

        if st.session_state.get("poly_compare_runs") is not None:
            degree_curves, err_df, cmp_ds = st.session_state["poly_compare_runs"]

            c_left, c_right = st.columns(2, gap="medium")
            with c_left, st.container(border=True):
                    fig_curves = plot_polynomial_degree_comparison(
                        cmp_ds.X_train[:, 0],
                        cmp_ds.y_train,
                        cmp_ds.X_test[:, 0],
                        cmp_ds.y_test,
                        degree_curves,
                    )
                    st.plotly_chart(fig_curves, width="stretch")
            with c_right, st.container(border=True):
                    fig_bv = plot_polynomial_bias_variance_curve(err_df)
                    st.plotly_chart(fig_bv, width="stretch")

            best_row = err_df.loc[err_df["Test RMSE"].idxmin()]
            st.info(
                f"Best Test RMSE at Degree {int(best_row['Degree'])} "
                f"(Test RMSE = {best_row['Test RMSE']:.4f}, Train RMSE = {best_row['Train RMSE']:.4f}). "
                "High train and test error at low degrees indicates underfitting; low train error with rising test error at high degrees indicates overfitting."
            )
            st.dataframe(err_df.round(4), width="stretch", hide_index=True)
