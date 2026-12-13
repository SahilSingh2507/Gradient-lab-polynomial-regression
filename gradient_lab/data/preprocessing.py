"""Train/test splitting, standardization, and polynomial feature expansion (no leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import NDArray

from gradient_lab.config import DEFAULT_RANDOM_SEED, MAX_POLY_DEGREE, MIN_POLY_DEGREE
from gradient_lab.exceptions import DataValidationError, ModelConfigurationError
from gradient_lab.math_engine.losses import ensure_feature_matrix, validate_xy

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DataSplit:
    """Container for training and testing splits."""

    X_train: FloatArray
    X_test: FloatArray
    y_train: FloatArray
    y_test: FloatArray


def train_test_split_arrays(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = DEFAULT_RANDOM_SEED,
    shuffle: bool = True,
) -> DataSplit:
    """Split X and y into deterministic train and test subsets using pure NumPy."""
    X_arr, y_arr = validate_xy(X, y)
    if not (0.05 <= test_size <= 0.9):
        raise DataValidationError("test_size must be between 0.05 and 0.90.")

    n_samples = X_arr.shape[0]
    if n_samples < 4:
        raise DataValidationError("At least 4 samples are required for train/test splitting.")

    n_test = max(1, min(n_samples - 1, int(round(n_samples * test_size))))
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]
    return DataSplit(
        X_train=X_arr[train_idx],
        X_test=X_arr[test_idx],
        y_train=y_arr[train_idx],
        y_test=y_arr[test_idx],
    )


class StandardScaler:
    """Zero-mean, unit-variance feature scaler fitted strictly on training data."""

    def __init__(self, allow_constant: bool = False) -> None:
        self.allow_constant = allow_constant
        self.mean_: FloatArray | None = None
        self.scale_: FloatArray | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether the scaler has been fitted on training data."""
        return self.mean_ is not None and self.scale_ is not None

    def fit(self, X: np.ndarray) -> StandardScaler:
        """Compute per-feature mean and standard deviation from X."""
        X_arr = ensure_feature_matrix(X)
        mean = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        zero_std = std == 0.0
        if np.any(zero_std):
            if not self.allow_constant:
                raise DataValidationError(
                    "Cannot standardize constant feature(s) with zero variance."
                )
            std = np.where(zero_std, 1.0, std)
        self.mean_ = mean
        self.scale_ = std
        return self

    def transform(self, X: np.ndarray) -> FloatArray:
        """Scale X using previously fitted training mean and standard deviation."""
        if not self.is_fitted or self.mean_ is None or self.scale_ is None:
            raise DataValidationError("StandardScaler must be fitted before calling transform().")
        X_arr = ensure_feature_matrix(X)
        if X_arr.shape[1] != self.mean_.shape[0]:
            raise DataValidationError(
                f"Feature count mismatch: expected {self.mean_.shape[0]}, got {X_arr.shape[1]}."
            )
        return np.asarray((X_arr - self.mean_) / self.scale_, dtype=np.float64)

    def fit_transform(self, X: np.ndarray) -> FloatArray:
        """Fit scaler on X and return standardized array."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> FloatArray:
        """Map standardized features back to original scale."""
        if not self.is_fitted or self.mean_ is None or self.scale_ is None:
            raise DataValidationError("StandardScaler must be fitted before inverse_transform().")
        X_arr = ensure_feature_matrix(X_scaled)
        return np.asarray(X_arr * self.scale_ + self.mean_, dtype=np.float64)


class PolynomialFeatureTransformer:
    """Expand feature matrix X into polynomial combinations up to `degree` (without bias column)."""

    def __init__(
        self,
        degree: int = 2,
        min_degree: int = MIN_POLY_DEGREE,
        max_degree: int = MAX_POLY_DEGREE,
    ) -> None:
        if not isinstance(degree, int | np.integer) or isinstance(degree, bool):
            raise ModelConfigurationError("Polynomial degree must be an integer.")
        if degree < min_degree or degree > max_degree:
            raise ModelConfigurationError(
                f"Polynomial degree must be between {min_degree} and {max_degree}, got {degree}."
            )
        self.degree = int(degree)
        self.n_input_features_: int | None = None
        self.powers_: list[tuple[int, ...]] = []

    @property
    def is_fitted(self) -> bool:
        """Whether feature combinations have been initialized for the input dimensionality."""
        return self.n_input_features_ is not None

    def fit(self, X: np.ndarray) -> PolynomialFeatureTransformer:
        """Record input dimensionality and construct polynomial exponent tuples."""
        X_arr = ensure_feature_matrix(X)
        n_features = X_arr.shape[1]
        self.n_input_features_ = n_features
        self.powers_ = []
        for deg in range(1, self.degree + 1):
            for comb in combinations_with_replacement(range(n_features), deg):
                self.powers_.append(comb)
        return self

    def transform(self, X: np.ndarray) -> FloatArray:
        """Transform X into polynomial feature matrix without adding a constant bias column."""
        if not self.is_fitted or self.n_input_features_ is None:
            raise DataValidationError(
                "PolynomialFeatureTransformer must be fitted before transform()."
            )
        X_arr = ensure_feature_matrix(X)
        if X_arr.shape[1] != self.n_input_features_:
            raise DataValidationError(
                f"Expected {self.n_input_features_} input features, got {X_arr.shape[1]}."
            )
        cols = [np.prod(X_arr[:, list(comb)], axis=1) for comb in self.powers_]
        return np.column_stack(cols).astype(np.float64)

    def fit_transform(self, X: np.ndarray) -> FloatArray:
        """Fit transformer on X and return expanded polynomial features."""
        return self.fit(X).transform(X)

    def get_feature_names(self, input_names: list[str] | None = None) -> list[str]:
        """Generate human-readable polynomial term names such as x, x^2, x1*x2."""
        if not self.is_fitted or self.n_input_features_ is None:
            raise DataValidationError("Fit transformer before requesting feature names.")
        if input_names is None:
            names = [f"x{i}" for i in range(self.n_input_features_)] if self.n_input_features_ > 1 else ["x"]
        else:
            if len(input_names) != self.n_input_features_:
                raise DataValidationError("input_names length must match n_input_features.")
            names = input_names

        out: list[str] = []
        for comb in self.powers_:
            counts: dict[int, int] = {}
            for idx in comb:
                counts[idx] = counts.get(idx, 0) + 1
            parts = [
                names[idx] if power == 1 else f"{names[idx]}^{power}"
                for idx, power in counts.items()
            ]
            out.append(" * ".join(parts))
        return out


class FeaturePipeline:
    """Leakage-free preprocessing pipeline combining polynomial expansion and standardization."""

    def __init__(self, degree: int = 1, standardize: bool = True) -> None:
        self.degree = degree
        self.standardize = standardize
        self.poly = PolynomialFeatureTransformer(degree=degree) if degree > 1 else None
        self.scaler = StandardScaler(allow_constant=False) if standardize else None
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Whether pipeline statistics have been fitted on training data."""
        return self._is_fitted

    def fit(self, X_train: np.ndarray) -> FeaturePipeline:
        """Fit polynomial expansion and scaler strictly on training features."""
        X_cur = ensure_feature_matrix(X_train)
        if self.poly is not None:
            X_cur = self.poly.fit_transform(X_cur)
        if self.scaler is not None:
            self.scaler.fit(X_cur)
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> FloatArray:
        """Apply fitted polynomial expansion and scaling to any dataset split."""
        if not self._is_fitted:
            raise DataValidationError("FeaturePipeline must be fitted on training data first.")
        X_cur = ensure_feature_matrix(X)
        if self.poly is not None:
            X_cur = self.poly.transform(X_cur)
        if self.scaler is not None:
            X_cur = self.scaler.transform(X_cur)
        return X_cur

    def fit_transform(self, X_train: np.ndarray) -> FloatArray:
        """Fit pipeline on X_train and transform X_train."""
        return self.fit(X_train).transform(X_train)
