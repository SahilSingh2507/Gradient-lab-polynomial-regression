"""Experiment Management Page — inspect, compare, reset, and export experiment history."""

from __future__ import annotations

import streamlit as st

from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.ui.styles import (
    render_metric_strip,
    render_page_header,
    render_section_header,
)


def render_experiments_page() -> None:
    """Render experiment log, side-by-side comparison, CSV export, and reset controls."""
    store: ExperimentStore = st.session_state["experiment_store"]

    render_page_header(
        "Experiment Management",
        "Inspect saved runs, compare parameters side by side, and export CSV.",
        section="gradient_lab/experiments",
        right_html=f'<span class="gl-badge">{store.count} saved</span>',
    )

    latest = store.latest()
    render_metric_strip(
        [
            ("Saved Runs", str(store.count), "Session log"),
            ("Latest ID", latest.experiment_id if latest else "—", latest.optimizer if latest else "None"),
            ("Latest Test RMSE", f"{latest.test_rmse:.4f}" if latest else "—", latest.dataset_name if latest else ""),
        ]
    )

    c_exp, c_rst, _ = st.columns([1.1, 1.1, 1.8])
    with c_exp:
        csv_data = store.export_csv()
        st.download_button(
            label="Export Experiment History (CSV)",
            data=csv_data,
            file_name="gradient_lab_experiments.csv",
            mime="text/csv",
            disabled=(store.count == 0),
            width="stretch",
        )
    with c_rst:
        if st.button("Reset Experiment History", disabled=(store.count == 0), width="stretch"):
            store.reset()
            st.success("Experiment history cleared.")
            st.rerun()

    if store.count == 0:
        st.info(
            "No saved runs yet. Save a run from Gradient Descent Studio, Regression & Poly Lab, or Optimizer Comparison."
        )
        return

    df_all = store.to_dataframe()
    render_section_header("Experiment History Table", f"{len(df_all)} runs")
    st.dataframe(df_all.iloc[::-1], width="stretch", hide_index=True)

    render_section_header("Compare Experiment Configurations")
    ids = df_all["experiment_id"].tolist()
    default_compare = ids[-2:] if len(ids) >= 2 else ids
    selected_ids = st.multiselect(
        "Select experiments to compare",
        options=ids,
        default=default_compare,
    )
    if selected_ids:
        subset = df_all[df_all["experiment_id"].isin(selected_ids)].set_index("experiment_id").T
        st.dataframe(subset, width="stretch")
