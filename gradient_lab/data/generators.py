"""Synthetic dataset generators for regression and optimization experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from gradient_lab.config import DEFAULT_RANDOM_SEED
from gradient_lab.exceptions import DataValidationError

SyntheticDatasetKind = Literal["linear", "polynomial", "noisy"]


@dataclass(frozen=True)
class SyntheticDatasetSpec:
    """Metadata describing a generated synthetic dataset."""

    kind: SyntheticDatasetKind
    n_samples: int
    noise_std: float
    seed: int
    true_formula: str


def _validate_generator_args(
    n_samples: int,
    noise_std: float,
    x_min: float,
    x_max: float,
) -> None:
    if n_samples < 5:
        raise DataValidationError("n_samples must be at least 5.")
    if noise_std < 0:
        raise DataValidationError("noise_std cannot be negative.")
    if not (np.isfinite(x_min) and np.isfinite(x_max)) or x_min >= x_max:
        raise DataValidationError("x_min must be strictly less than x_max and finite.")


def generate_linear_dataset(
    n_samples: int = 120,
    slope: float = 2.5,
    intercept: float = 1.0,
    noise_std: float = 1.5,
    x_min: float = -5.0,
    x_max: float = 5.0,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, SyntheticDatasetSpec]:
    """Generate a synthetic 1D linear dataset: y = slope * x + intercept + epsilon."""
    _validate_generator_args(n_samples, noise_std, x_min, x_max)
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, size=n_samples)
    noise = rng.normal(0.0, noise_std, size=n_samples)
    y = slope * x + intercept + noise
    df = pd.DataFrame({"x": np.round(x, 6), "y": np.round(y, 6)})
    spec = SyntheticDatasetSpec(
        kind="linear",
        n_samples=n_samples,
        noise_std=noise_std,
        seed=seed,
        true_formula=f"y = {slope:.2f}x + {intercept:.2f} + N(0, {noise_std:.2f}^2)",
    )
    return df, spec


def generate_polynomial_dataset(
    n_samples: int = 120,
    degree: int = 3,
    noise_std: float = 1.2,
    x_min: float = -3.0,
    x_max: float = 3.0,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, SyntheticDatasetSpec]:
    """Generate a synthetic nonlinear polynomial dataset with controlled signal-to-noise."""
    _validate_generator_args(n_samples, noise_std, x_min, x_max)
    if degree < 2 or degree > 6:
        raise DataValidationError("Synthetic polynomial generator degree must be between 2 and 6.")

    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, size=n_samples)

    # Construct well-scaled coefficients so curves stay readable across x_min..x_max
    if degree == 2:
        y_clean = 0.8 * x**2 - 1.5 * x + 2.0
        formula = "y = 0.80x^2 - 1.50x + 2.00"
    elif degree == 3:
        y_clean = 0.45 * x**3 - 0.6 * x**2 - 1.8 * x + 1.5
        formula = "y = 0.45x^3 - 0.60x^2 - 1.80x + 1.50"
    else:
        # Smooth oscillatory polynomial approximation for higher degrees
        coeffs = [0.05 * ((-1) ** k) for k in range(degree, 0, -1)]
        y_clean = np.zeros_like(x)
        terms = []
        for idx, c in enumerate(coeffs):
            power = degree - idx
            y_clean += c * (x**power)
            terms.append(f"{c:+.2f}x^{power}")
        y_clean += 1.0
        formula = "y = " + " ".join(terms) + " + 1.00"

    noise = rng.normal(0.0, noise_std, size=n_samples)
    y = y_clean + noise
    df = pd.DataFrame({"x": np.round(x, 6), "y": np.round(y, 6)})
    spec = SyntheticDatasetSpec(
        kind="polynomial",
        n_samples=n_samples,
        noise_std=noise_std,
        seed=seed,
        true_formula=f"{formula} + N(0, {noise_std:.2f}^2)",
    )
    return df, spec


def generate_noisy_dataset(
    n_samples: int = 140,
    slope: float = 1.8,
    intercept: float = -0.5,
    noise_std: float = 3.0,
    outlier_fraction: float = 0.08,
    outlier_scale: float = 12.0,
    x_min: float = -5.0,
    x_max: float = 5.0,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[pd.DataFrame, SyntheticDatasetSpec]:
    """Generate a noisy dataset with heavy variance and optional high-leverage outliers."""
    _validate_generator_args(n_samples, noise_std, x_min, x_max)
    if not (0.0 <= outlier_fraction <= 0.4):
        raise DataValidationError("outlier_fraction must be between 0.0 and 0.4.")

    rng = np.random.default_rng(seed)
    x = rng.uniform(x_min, x_max, size=n_samples)
    noise = rng.normal(0.0, noise_std, size=n_samples)
    y = slope * x + intercept + noise

    n_outliers = int(round(outlier_fraction * n_samples))
    if n_outliers > 0:
        outlier_idx = rng.choice(n_samples, size=n_outliers, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_outliers)
        y[outlier_idx] += signs * rng.uniform(0.6 * outlier_scale, outlier_scale, size=n_outliers)

    df = pd.DataFrame({"x": np.round(x, 6), "y": np.round(y, 6)})
    spec = SyntheticDatasetSpec(
        kind="noisy",
        n_samples=n_samples,
        noise_std=noise_std,
        seed=seed,
        true_formula=(
            f"y = {slope:.2f}x + {intercept:.2f} + N(0, {noise_std:.2f}^2) "
            f"({n_outliers} outliers)"
        ),
    )
    return df, spec
