"""Unit tests for data generation, CSV validation, missing values, splitting, and scaling."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from gradient_lab.data.generators import (
    generate_linear_dataset,
    generate_noisy_dataset,
    generate_polynomial_dataset,
)
from gradient_lab.data.loader import (
    analyze_dataframe,
    load_csv_dataset,
    prepare_xy_from_dataframe,
)
from gradient_lab.data.preprocessing import (
    FeaturePipeline,
    PolynomialFeatureTransformer,
    StandardScaler,
    train_test_split_arrays,
)
from gradient_lab.exceptions import DataValidationError, ModelConfigurationError


def test_synthetic_generators_shapes_and_determinism() -> None:
    df1, spec1 = generate_linear_dataset(n_samples=50, slope=3.0, intercept=-2.0, noise_std=0.0, seed=1)
    df2, _ = generate_linear_dataset(n_samples=50, slope=3.0, intercept=-2.0, noise_std=0.0, seed=1)
    pd.testing.assert_frame_equal(df1, df2)
    assert spec1.kind == "linear"
    np.testing.assert_allclose(df1["y"], 3.0 * df1["x"] - 2.0, atol=1e-5)

    df_poly, spec_poly = generate_polynomial_dataset(n_samples=40, degree=3, noise_std=0.5, seed=9)
    assert len(df_poly) == 40
    assert spec_poly.kind == "polynomial"

    df_noisy, spec_noisy = generate_noisy_dataset(n_samples=60, outlier_fraction=0.1, seed=4)
    assert len(df_noisy) == 60
    assert spec_noisy.kind == "noisy"


def test_csv_loader_and_validation() -> None:
    csv_buf = io.StringIO("x,y,label\n1.0,2.0,a\n2.0,4.0,b\n3.0,,c\n")
    df = load_csv_dataset(csv_buf)
    summary = analyze_dataframe(df)
    assert summary.n_rows == 3
    assert summary.n_cols == 3
    assert summary.numeric_columns == ["x", "y"]
    assert summary.non_numeric_columns == ["label"]
    assert summary.total_missing == 1

    # Drop missing rows
    X, y = prepare_xy_from_dataframe(df, ["x"], "y", missing_strategy="drop")
    assert X.shape == (2, 1)
    assert y.shape == (2,)

    # Mean impute missing
    X_imp, y_imp = prepare_xy_from_dataframe(df, ["x"], "y", missing_strategy="mean")
    assert X_imp.shape == (3, 1)
    assert y_imp[2] == pytest.approx(3.0)

    # Error on non-numeric column
    with pytest.raises(DataValidationError, match="non-numeric"):
        prepare_xy_from_dataframe(df, ["label"], "y")

    # Error on empty CSV
    with pytest.raises(DataValidationError):
        load_csv_dataset(io.StringIO(""))


def test_constant_feature_rejection() -> None:
    df = pd.DataFrame({"const": [5.0, 5.0, 5.0, 5.0], "y": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(DataValidationError, match="Constant"):
        prepare_xy_from_dataframe(df, ["const"], "y", allow_constant_features=False)


def test_standard_scaler_prevents_leakage() -> None:
    X_train = np.array([[0.0], [2.0], [4.0]])
    X_test = np.array([[6.0]])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Train mean=2.0, std=sqrt(8/3)
    assert np.mean(X_train_s) == pytest.approx(0.0, abs=1e-12)
    assert np.std(X_train_s) == pytest.approx(1.0, abs=1e-12)
    expected_test = (6.0 - 2.0) / np.std(X_train)
    assert X_test_s[0, 0] == pytest.approx(expected_test)

    # Inverse transform recovers original values
    np.testing.assert_allclose(scaler.inverse_transform(X_train_s), X_train, atol=1e-12)


def test_polynomial_feature_transformer_and_pipeline() -> None:
    X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    X_test = np.array([[5.0]])

    poly = PolynomialFeatureTransformer(degree=3).fit(X_train)
    assert poly.get_feature_names() == ["x", "x^2", "x^3"]
    X_poly = poly.transform(X_test)
    np.testing.assert_allclose(X_poly, np.array([[5.0, 25.0, 125.0]]))

    pipe = FeaturePipeline(degree=3, standardize=True)
    X_tr_p = pipe.fit_transform(X_train)
    X_te_p = pipe.transform(X_test)
    assert X_tr_p.shape == (4, 3)
    assert X_te_p.shape == (1, 3)

    with pytest.raises(ModelConfigurationError):
        PolynomialFeatureTransformer(degree=11)
    with pytest.raises(ModelConfigurationError):
        PolynomialFeatureTransformer(degree=0)


def test_train_test_split() -> None:
    X = np.arange(20, dtype=np.float64).reshape(-1, 1)
    y = 2.0 * X.ravel() + 1.0
    split = train_test_split_arrays(X, y, test_size=0.25, seed=12)
    assert split.X_train.shape == (15, 1)
    assert split.X_test.shape == (5, 1)
    assert split.y_train.shape == (15,)
    assert split.y_test.shape == (5,)
