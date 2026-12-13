"""Module F: Theory Lab — Mathematical foundations and interactive learning-rate intuition."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from gradient_lab.config import PALETTE
from gradient_lab.optimizers.gradient_descent import BatchGradientDescent
from gradient_lab.optimizers.ols import OrdinaryLeastSquaresSolver
from gradient_lab.ui.styles import render_page_header, render_section_header
from gradient_lab.visualization.theme import apply_scientific_layout


def render_theory_lab_page() -> None:
    """Render educational mathematical reference and live NumPy optimization intuition."""
    render_page_header(
        "Theory Lab",
        "Core equations for cost functions, gradients, learning rate, and OLS.",
        section="gradient_lab/theory",
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("#### 1. Cost Function")
            st.markdown(
                "A cost function $J(w, b)$ measures the error between predictions "
                r"$\hat{y}_i = wx_i + b$ and target values $y_i$ over $m$ samples:"
            )
            st.latex(r"J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(w x_i + b - y_i\right)^2")
            st.caption("The 1/2 factor cancels the exponent 2 when taking derivatives.")

        with st.container(border=True):
            st.markdown("#### 2. Gradients")
            st.markdown(
                "Partial derivatives measure how $J$ changes with each parameter. "
                "The gradient vector $\\nabla J(w, b)$ points in the direction of steepest increase:"
            )
            st.latex(
                r"\nabla J(w, b) = \begin{bmatrix} \frac{\partial J}{\partial w} \\ \frac{\partial J}{\partial b} \end{bmatrix}"
                r" = \begin{bmatrix} \frac{1}{m}\sum_{i=1}^{m} (wx_i + b - y_i)x_i \\ \frac{1}{m}\sum_{i=1}^{m} (wx_i + b - y_i) \end{bmatrix}"
            )

        with st.container(border=True):
            st.markdown("#### 3. Update Rule")
            st.markdown(
                "Gradient descent steps in the opposite direction ($-\\nabla J$) until $\\nabla J \\approx \\mathbf{0}$:"
            )
            st.latex(
                r"w \leftarrow w - \alpha \frac{\partial J}{\partial w}, \qquad "
                r"b \leftarrow b - \alpha \frac{\partial J}{\partial b}"
            )

    with col2:
        with st.container(border=True):
            st.markdown("#### 4. Learning Rate (α)")
            st.markdown(
                "The step size $\\alpha > 0$ scales each update along $-\\nabla J$:\n"
                "- **Too high:** steps overshoot the minimum and oscillate or diverge ($J \\to \\infty$).\n"
                "- **Too low:** updates are tiny and convergence takes many iterations."
            )

        with st.container(border=True):
            st.markdown("#### 5. Convergence")
            st.markdown(
                "Optimization stops when $\\|\\nabla J(w, b)\\|_2 \\le \\varepsilon$ or "
                "the cost change $|J_t - J_{t-1}| \\le \\varepsilon$."
            )

        with st.container(border=True):
            st.markdown("#### 6. Gradient Descent vs. OLS")
            st.markdown(
                "- **Gradient Descent:** iterative $O(K \\cdot m n)$ solver; works for any differentiable loss and large datasets (SGD / Mini-Batch).\n"
                "- **OLS:** direct closed-form solver for $\\mathbf{X}^T\\mathbf{X}\\theta = \\mathbf{X}^T\\mathbf{y}$ via SVD (`np.linalg.lstsq`), requiring no learning rate ($O(m n^2)$)."
            )

    render_section_header(
        "Learning Rate Test (y = 2x + 1)",
        "initial w0 = -3, b0 = -2",
    )

    with st.container(border=True):
        c_l1, c_l2, c_l3, c_iters = st.columns(4)
        with c_l1:
            alpha_low = st.number_input("Low α", min_value=0.0005, max_value=1.0, value=0.005, step=0.005, format="%.4f")
        with c_l2:
            alpha_good = st.number_input("Balanced α", min_value=0.001, max_value=2.0, value=0.12, step=0.02, format="%.4f")
        with c_l3:
            alpha_high = st.number_input("High α (try ≥ 0.45)", min_value=0.05, max_value=5.0, value=0.45, step=0.05, format="%.4f")
        with c_iters:
            n_steps = st.slider("Iterations", min_value=10, max_value=100, value=30)

        X_demo = np.linspace(-2.0, 2.0, 40).reshape(-1, 1)
        y_demo = 2.0 * X_demo[:, 0] + 1.0
        ols_demo = OrdinaryLeastSquaresSolver().solve(X_demo, y_demo)

        fig = go.Figure()
        regimes = [
            ("Low α", float(alpha_low), PALETTE.accent_warning),
            ("Balanced α", float(alpha_good), PALETTE.accent_success),
            ("High α", float(alpha_high), PALETTE.accent_danger),
        ]
        summaries = []
        for label, lr_val, color in regimes:
            res = BatchGradientDescent(learning_rate=lr_val, max_iterations=int(n_steps)).optimize(
                X_demo, y_demo, initial_weights=-3.0, initial_bias=-2.0
            )
            fig.add_trace(
                go.Scatter(
                    x=[s.iteration for s in res.history],
                    y=[s.cost for s in res.history],
                    mode="lines+markers",
                    name=f"{label} ({lr_val:.4f}) — {res.status_label}",
                    line={"color": color, "width": 2.4},
                    marker={"size": 5},
                )
            )
            summaries.append(
                f"**{label} (α={lr_val:.4f})**: {res.status_label}, final J = {res.final_cost:.4f} after {res.iterations_completed} steps"
            )

        fig.add_hline(
            y=ols_demo.final_cost,
            line_dash="dash",
            line_color=PALETTE.text_muted,
            annotation_text="OLS Minimum (J = 0)",
        )
        apply_scientific_layout(
            fig,
            title="Effect of Learning Rate α on Cost J(w, b) Over Iterations",
            xaxis_title="Iteration",
            yaxis_title="Cost J",
            height=390,
        )
        st.plotly_chart(fig, width="stretch")
        for line in summaries:
            st.markdown(f"- {line}")
