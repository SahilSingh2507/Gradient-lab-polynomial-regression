"""Module B: Data Explorer — CSV upload, synthetic datasets, diagnostics, and splitting."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from gradient_lab.data.generators import (
    generate_linear_dataset,
    generate_noisy_dataset,
    generate_polynomial_dataset,
)
from gradient_lab.data.loader import (
    MissingStrategy,
    analyze_dataframe,
    load_csv_dataset,
)
from gradient_lab.exceptions import DataValidationError
from gradient_lab.ui.state import build_prepared_dataset
from gradient_lab.ui.styles import (
    render_metric_strip,
    render_page_header,
    render_section_header,
)
from gradient_lab.visualization.plots import plot_regression_fit


def _invalidate_downstream_models() -> None:
    """Clear stale optimization results when the underlying dataset or split changes."""
    st.session_state["gd_result"] = None
    st.session_state["gd_ols_ref"] = None
    st.session_state["poly_single_run"] = None
    st.session_state["poly_compare_runs"] = None
    st.session_state["optimizer_cmp_summaries"] = None
    st.session_state["training_status"] = "Not Trained"
    st.session_state["latest_loss"] = None
    st.session_state["latest_train_metrics"] = None
    st.session_state["latest_test_metrics"] = None


def render_data_explorer_page() -> None:
    """Render dataset ingestion, validation, inspection, and train/test splitting."""
    df_initial: pd.DataFrame = st.session_state["raw_df"]
    active_name = st.session_state["dataset_name"]

    render_page_header(
        "Data Explorer",
        "Generate synthetic data or upload a CSV file, then set the train/test split.",
        section="gradient_lab/data",
        right_html=f'<span class="gl-badge">{html.escape(active_name)}</span>',
    )

    with st.container(border=True):
        tab_syn, tab_csv = st.tabs(["Synthetic Dataset Generator", "Upload CSV Dataset"])

        with tab_syn:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                syn_kind = st.selectbox("Relationship Type", ["linear", "polynomial", "noisy"])
            with c2:
                n_samples = st.number_input("Samples", min_value=20, max_value=2000, value=120, step=10)
            with c3:
                noise_std = st.slider("Noise Std (σ)", min_value=0.0, max_value=6.0, value=1.2, step=0.1)
            with c4:
                syn_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

            extra1, extra2, extra3 = st.columns(3)
            slope = 2.4
            intercept = 1.0
            poly_deg = 3
            outlier_frac = 0.08
            if syn_kind == "linear":
                with extra1:
                    slope = st.number_input("True Slope", value=2.4, step=0.2)
                with extra2:
                    intercept = st.number_input("True Intercept", value=1.0, step=0.2)
            elif syn_kind == "polynomial":
                with extra1:
                    poly_deg = st.slider("True Polynomial Degree", min_value=2, max_value=6, value=3)
            else:
                with extra1:
                    slope = st.number_input("Base Slope", value=1.8, step=0.2)
                with extra2:
                    intercept = st.number_input("Base Intercept", value=-0.5, step=0.2)
                with extra3:
                    outlier_frac = st.slider("Outlier Fraction", min_value=0.0, max_value=0.35, value=0.08, step=0.02)

            if st.button("Generate & Activate Synthetic Dataset", type="primary"):
                try:
                    if syn_kind == "linear":
                        df_new, spec = generate_linear_dataset(
                            n_samples=int(n_samples),
                            slope=float(slope),
                            intercept=float(intercept),
                            noise_std=float(noise_std),
                            seed=int(syn_seed),
                        )
                        ds_name = f"Synthetic Linear (n={int(n_samples)})"
                    elif syn_kind == "polynomial":
                        df_new, spec = generate_polynomial_dataset(
                            n_samples=int(n_samples),
                            degree=int(poly_deg),
                            noise_std=float(noise_std),
                            seed=int(syn_seed),
                        )
                        ds_name = f"Synthetic Poly deg={int(poly_deg)} (n={int(n_samples)})"
                    else:
                        df_new, spec = generate_noisy_dataset(
                            n_samples=int(n_samples),
                            slope=float(slope),
                            intercept=float(intercept),
                            noise_std=float(noise_std),
                            outlier_fraction=float(outlier_frac),
                            seed=int(syn_seed),
                        )
                        ds_name = f"Synthetic Noisy (n={int(n_samples)})"

                    st.session_state["raw_df"] = df_new
                    st.session_state["dataset_name"] = ds_name
                    st.session_state["dataset_formula"] = spec.true_formula
                    st.session_state["feature_columns"] = ["x"]
                    st.session_state["target_column"] = "y"
                    st.session_state["prepared_dataset"] = build_prepared_dataset(
                        df_new,
                        dataset_name=ds_name,
                        feature_columns=["x"],
                        target_column="y",
                        missing_strategy="drop",
                        test_size=st.session_state["test_size"],
                        seed=st.session_state["split_seed"],
                    )
                    _invalidate_downstream_models()
                    st.success(f"Activated {ds_name} | Ground truth: {spec.true_formula}")
                except DataValidationError as exc:
                    st.error(str(exc))

        with tab_csv:
            uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"])
            if uploaded is not None and st.button("Load Uploaded CSV", type="primary"):
                try:
                    df_csv = load_csv_dataset(uploaded)
                    summary_csv = analyze_dataframe(df_csv)
                    if len(summary_csv.numeric_columns) < 2:
                        raise DataValidationError(
                            "Uploaded CSV needs at least 2 numeric columns (1 feature + 1 target)."
                        )
                    default_feats = [summary_csv.numeric_columns[0]]
                    default_target = summary_csv.numeric_columns[-1]
                    st.session_state["raw_df"] = df_csv
                    st.session_state["dataset_name"] = f"CSV: {uploaded.name}"
                    st.session_state["dataset_formula"] = "External CSV upload"
                    st.session_state["feature_columns"] = default_feats
                    st.session_state["target_column"] = default_target
                    st.session_state["prepared_dataset"] = build_prepared_dataset(
                        df_csv,
                        dataset_name=f"CSV: {uploaded.name}",
                        feature_columns=default_feats,
                        target_column=default_target,
                        missing_strategy=st.session_state["missing_strategy"],
                        test_size=st.session_state["test_size"],
                        seed=st.session_state["split_seed"],
                    )
                    _invalidate_downstream_models()
                    st.success(f"Loaded '{uploaded.name}' ({df_csv.shape[0]} rows × {df_csv.shape[1]} cols).")
                except DataValidationError as exc:
                    st.error(str(exc))

    df: pd.DataFrame = st.session_state.get("raw_df", df_initial)
    summary = analyze_dataframe(df)

    render_section_header(
        f"Active Dataset: {st.session_state['dataset_name']}",
        st.session_state.get("dataset_formula") or "",
    )

    render_metric_strip(
        [
            ("Dimensions", f"{summary.n_rows} × {summary.n_cols}", "Rows × Columns"),
            ("Numeric Columns", str(len(summary.numeric_columns)), f"{len(summary.non_numeric_columns)} non-numeric"),
            ("Missing Values", str(summary.total_missing), "Across all columns"),
            ("Constant Features", str(len(summary.constant_columns)), "Zero-variance"),
        ]
    )

    if summary.non_numeric_columns:
        st.warning(f"Non-numeric columns excluded from numeric regression: {', '.join(summary.non_numeric_columns)}")
    if summary.constant_columns:
        st.warning(f"Constant (zero-variance) columns detected: {', '.join(summary.constant_columns)}")

    render_section_header("Features & Train/Test Split")
    all_cols = summary.columns
    default_feats = [c for c in st.session_state["feature_columns"] if c in all_cols]
    if not default_feats and summary.numeric_columns:
        default_feats = [summary.numeric_columns[0]]
    default_target = (
        st.session_state["target_column"]
        if st.session_state["target_column"] in all_cols
        else all_cols[-1]
    )

    with st.container(border=True):
        s1, s2, s3, s4, s5 = st.columns([1.4, 1.0, 0.9, 0.9, 0.7])
        with s1:
            selected_features = st.multiselect(
                "Feature Column(s) X",
                options=all_cols,
                default=default_feats,
            )
        with s2:
            selected_target = st.selectbox(
                "Target Column y",
                options=all_cols,
                index=all_cols.index(default_target),
            )
        with s3:
            missing_strat: MissingStrategy = st.selectbox(  # type: ignore[assignment]
                "Missing Value Handling",
                options=["drop", "mean", "median", "error"],
                index=["drop", "mean", "median", "error"].index(st.session_state["missing_strategy"]),
            )
        with s4:
            test_size = st.slider(
                "Test Split Ratio",
                min_value=0.1,
                max_value=0.5,
                value=float(st.session_state["test_size"]),
                step=0.05,
            )
        with s5:
            split_seed = st.number_input(
                "Split Seed",
                min_value=0,
                max_value=99999,
                value=int(st.session_state["split_seed"]),
            )

        if st.button("Apply Feature Selection & Split"):
            try:
                prepared = build_prepared_dataset(
                    df,
                    dataset_name=st.session_state["dataset_name"],
                    feature_columns=selected_features,
                    target_column=selected_target,
                    missing_strategy=missing_strat,
                    test_size=float(test_size),
                    seed=int(split_seed),
                )
                st.session_state["feature_columns"] = selected_features
                st.session_state["target_column"] = selected_target
                st.session_state["missing_strategy"] = missing_strat
                st.session_state["test_size"] = float(test_size)
                st.session_state["split_seed"] = int(split_seed)
                st.session_state["prepared_dataset"] = prepared
                _invalidate_downstream_models()
                st.success(
                    f"Prepared {len(prepared.y_train)} training and {len(prepared.y_test)} test samples."
                )
            except DataValidationError as exc:
                st.error(str(exc))

    t_prev, t_stats, t_viz = st.tabs(["Dataset Preview", "Missing Values & Descriptive Stats", "Scatter Inspection"])
    with t_prev:
        st.dataframe(df.head(50), width="stretch")
    with t_stats:
        miss_df = pd.DataFrame(
            {
                "Column": list(summary.missing_counts.keys()),
                "Missing Count": list(summary.missing_counts.values()),
                "Missing %": [round(100.0 * v / summary.n_rows, 2) for v in summary.missing_counts.values()],
                "Dtype": [str(df[c].dtype) for c in summary.missing_counts],
            }
        )
        c_m, c_d = st.columns([0.9, 1.3], gap="medium")
        with c_m:
            render_section_header("Missing-Value Analysis")
            st.dataframe(miss_df, width="stretch", hide_index=True)
        with c_d:
            render_section_header("Descriptive Statistics")
            if not summary.descriptive_stats.empty:
                st.dataframe(summary.descriptive_stats, width="stretch")
            else:
                st.info("No numeric columns available for descriptive statistics.")
    with t_viz:
        prepared_cur = st.session_state.get("prepared_dataset")
        if prepared_cur is not None:
            feat_idx = 0
            if len(prepared_cur.feature_names) > 1:
                chosen = st.selectbox("Feature to plot against target", prepared_cur.feature_names)
                feat_idx = prepared_cur.feature_names.index(chosen)
            fig = plot_regression_fit(
                prepared_cur.X_train[:, feat_idx],
                prepared_cur.y_train,
                x_test=prepared_cur.X_test[:, feat_idx],
                y_test=prepared_cur.y_test,
                title=f"{prepared_cur.target_name} vs. {prepared_cur.feature_names[feat_idx]}",
                x_label=prepared_cur.feature_names[feat_idx],
                y_label=prepared_cur.target_name,
            )
            st.plotly_chart(fig, width="stretch")
