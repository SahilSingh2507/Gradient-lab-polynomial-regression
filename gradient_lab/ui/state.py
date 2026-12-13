"""Typed Streamlit session-state initialization and synchronization helpers."""

from __future__ import annotations

import numpy as np
import streamlit as st

from gradient_lab.config import DEFAULT_RANDOM_SEED, DEFAULT_TEST_SIZE
from gradient_lab.data.generators import generate_linear_dataset
from gradient_lab.data.loader import MissingStrategy, prepare_xy_from_dataframe
from gradient_lab.data.preprocessing import train_test_split_arrays
from gradient_lab.experiments.manager import ExperimentStore
from gradient_lab.experiments.runner import PreparedDataset
from gradient_lab.math_engine.metrics import RegressionMetrics


def build_prepared_dataset(
    df,
    *,
    dataset_name: str,
    feature_columns: list[str],
    target_column: str,
    missing_strategy: MissingStrategy,
    test_size: float,
    seed: int,
) -> PreparedDataset:
    """Validate selected columns, handle missing values, and split into train/test arrays."""
    X, y = prepare_xy_from_dataframe(
        df,
        feature_columns=feature_columns,
        target_column=target_column,
        missing_strategy=missing_strategy,
        allow_constant_features=False,
    )
    split = train_test_split_arrays(X, y, test_size=test_size, seed=seed, shuffle=True)
    return PreparedDataset(
        dataset_name=dataset_name,
        feature_names=list(feature_columns),
        target_name=target_column,
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=split.y_test,
    )


def init_session_state() -> None:
    """Initialize all persistent Streamlit session state entries cleanly once per session."""
    if "initialized" in st.session_state:
        return

    df, spec = generate_linear_dataset(
        n_samples=120, slope=2.4, intercept=1.2, noise_std=1.3, seed=DEFAULT_RANDOM_SEED
    )
    prepared = build_prepared_dataset(
        df,
        dataset_name="Synthetic Linear (Default)",
        feature_columns=["x"],
        target_column="y",
        missing_strategy="drop",
        test_size=DEFAULT_TEST_SIZE,
        seed=DEFAULT_RANDOM_SEED,
    )

    st.session_state["initialized"] = True
    st.session_state["raw_df"] = df
    st.session_state["dataset_name"] = "Synthetic Linear (Default)"
    st.session_state["dataset_formula"] = spec.true_formula
    st.session_state["feature_columns"] = ["x"]
    st.session_state["target_column"] = "y"
    st.session_state["missing_strategy"] = "drop"
    st.session_state["test_size"] = DEFAULT_TEST_SIZE
    st.session_state["split_seed"] = DEFAULT_RANDOM_SEED
    st.session_state["prepared_dataset"] = prepared

    # Overview & live training status (never fake/hardcoded metrics)
    st.session_state["active_model_name"] = "Linear Regression"
    st.session_state["active_optimizer_name"] = "Batch Gradient Descent"
    st.session_state["training_status"] = "Not Trained"
    st.session_state["latest_loss"] = None
    st.session_state["latest_train_metrics"] = None
    st.session_state["latest_test_metrics"] = None

    # Gradient Descent Studio state
    st.session_state["gd_result"] = None
    st.session_state["gd_ols_ref"] = None
    st.session_state["gd_scaler"] = None
    st.session_state["gd_x_train_raw"] = None
    st.session_state["gd_x_test_raw"] = None
    st.session_state["gd_y_train"] = None
    st.session_state["gd_y_test"] = None
    st.session_state["gd_x_train_opt"] = None
    st.session_state["gd_config"] = None

    # Polynomial Playground & Optimizer Comparison states
    st.session_state["poly_single_run"] = None
    st.session_state["poly_compare_runs"] = None
    st.session_state["optimizer_cmp_summaries"] = None

    # Experiment Store
    st.session_state["experiment_store"] = ExperimentStore()


def update_live_training_status(
    *,
    model_name: str,
    optimizer_name: str,
    status: str,
    loss: float | None,
    train_metrics: RegressionMetrics | None,
    test_metrics: RegressionMetrics | None,
) -> None:
    """Update live dashboard telemetry from an actual model training or step run."""
    st.session_state["active_model_name"] = model_name
    st.session_state["active_optimizer_name"] = optimizer_name
    st.session_state["training_status"] = status
    st.session_state["latest_loss"] = float(loss) if loss is not None and np.isfinite(loss) else None
    st.session_state["latest_train_metrics"] = train_metrics
    st.session_state["latest_test_metrics"] = test_metrics
