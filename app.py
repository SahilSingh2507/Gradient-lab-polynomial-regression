"""GRADIENT LAB — Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from gradient_lab.ui.pages.data_explorer import render_data_explorer_page
from gradient_lab.ui.pages.experiments import render_experiments_page
from gradient_lab.ui.pages.gd_studio import render_gd_studio_page
from gradient_lab.ui.pages.optimizer_cmp import render_optimizer_comparison_page
from gradient_lab.ui.pages.overview import render_overview_page
from gradient_lab.ui.pages.regression_lab import render_regression_lab_page
from gradient_lab.ui.pages.theory_lab import render_theory_lab_page
from gradient_lab.ui.state import init_session_state
from gradient_lab.ui.styles import inject_global_styles, render_kv_list

PAGES = {
    "Overview": render_overview_page,
    "Data Explorer": render_data_explorer_page,
    "Gradient Descent Studio": render_gd_studio_page,
    "Regression & Poly Lab": render_regression_lab_page,
    "Optimizer Comparison": render_optimizer_comparison_page,
    "Experiments": render_experiments_page,
    "Theory Lab": render_theory_lab_page,
}


def main() -> None:
    """Configure Streamlit shell, inject theme, and dispatch active workspace page."""
    st.set_page_config(
        page_title="Gradient Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_styles()
    init_session_state()

    with st.sidebar:
        st.markdown(
            """
            <div class="gl-sidebar-brand">
                <div class="gl-sidebar-brand-left">
                    <div class="gl-sidebar-logo">
                        <svg width="14" height="14" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <path d="M2 12.5C5.2 12.5 5.8 4 8.5 4C11.2 4 11.4 10.5 14 10.5" stroke="white" stroke-width="1.8" stroke-linecap="round"/>
                            <circle cx="8.5" cy="4" r="1.4" fill="white"/>
                        </svg>
                    </div>
                    <div>
                        <div class="gl-sidebar-name">Gradient Lab</div>
                        <div class="gl-sidebar-sub">Regression &amp; GD</div>
                    </div>
                </div>
                <span class="gl-sidebar-ver">v0.1</span>
            </div>
            <div class="gl-nav-label">Pages</div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Workspace",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )

        prepared = st.session_state.get("prepared_dataset")
        status_val = st.session_state.get("training_status", "Not Trained")
        exp_count = st.session_state["experiment_store"].count

        telemetry_rows: list[tuple[str, str]] = []
        if prepared is not None:
            telemetry_rows.append(("Dataset", prepared.dataset_name))
            telemetry_rows.append(("Split", f"{len(prepared.y_train)} / {len(prepared.y_test)}"))
        telemetry_rows.append(("Model", status_val))
        telemetry_rows.append(("Experiments", str(exp_count)))

        st.markdown(
            '<div class="gl-sidebar-panel"><div class="gl-nav-label">Active State</div></div>',
            unsafe_allow_html=True,
        )
        render_kv_list(telemetry_rows)

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
