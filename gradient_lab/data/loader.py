"""CSV dataset loading, validation, missing-value analysis, and column extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import IO, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gradient_lab.exceptions import DataValidationError

MissingStrategy = Literal["drop", "mean", "median", "error"]


@dataclass(frozen=True)
class DatasetSummary:
    """Structural and statistical diagnostics for a loaded DataFrame."""

    n_rows: int
    n_cols: int
    columns: list[str]
    numeric_columns: list[str]
    non_numeric_columns: list[str]
    missing_counts: dict[str, int]
    total_missing: int
    constant_columns: list[str]
    descriptive_stats: pd.DataFrame


def load_csv_dataset(source: str | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Read and validate a CSV file into a pandas DataFrame."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("Uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Unable to parse CSV file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError("CSV file must be UTF-8 encoded text.") from exc
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"Failed to read CSV file: {exc}") from exc

    if df.empty or df.shape[0] < 2 or df.shape[1] < 2:
        raise DataValidationError(
            "Dataset must contain at least 2 rows and 2 columns (feature + target)."
        )
    return df


def analyze_dataframe(df: pd.DataFrame) -> DatasetSummary:
    """Compute dimensions, missing values, column types, and descriptive statistics."""
    if df.empty:
        raise DataValidationError("Dataset is empty.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [col for col in df.columns if col not in numeric_cols]
    missing_counts = {str(col): int(df[col].isna().sum()) for col in df.columns}
    total_missing = sum(missing_counts.values())

    constant_cols: list[str] = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) > 0 and float(series.std(ddof=0)) == 0.0:
            constant_cols.append(str(col))

    if numeric_cols:
        desc = df[numeric_cols].describe().T
        desc["missing"] = [missing_counts[col] for col in numeric_cols]
    else:
        desc = pd.DataFrame()

    return DatasetSummary(
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        columns=[str(c) for c in df.columns],
        numeric_columns=[str(c) for c in numeric_cols],
        non_numeric_columns=[str(c) for c in non_numeric_cols],
        missing_counts=missing_counts,
        total_missing=total_missing,
        constant_columns=constant_cols,
        descriptive_stats=desc,
    )


def prepare_xy_from_dataframe(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    missing_strategy: MissingStrategy = "drop",
    allow_constant_features: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract validated numeric feature matrix X and target vector y from a DataFrame."""
    if df.empty:
        raise DataValidationError("Dataset is empty.")
    if not feature_columns:
        raise DataValidationError("Select at least one feature column.")
    if not target_column:
        raise DataValidationError("Select a target column.")
    if target_column in feature_columns:
        raise DataValidationError("Target column cannot also be selected as a feature.")

    missing_cols = [c for c in [*feature_columns, target_column] if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Column(s) not found in dataset: {', '.join(missing_cols)}.")

    subset = df[[*feature_columns, target_column]].copy()

    # Check numeric convertibility explicitly so non-numeric columns yield clear diagnostics
    for col in subset.columns:
        if not pd.api.types.is_numeric_dtype(subset[col]):
            converted = pd.to_numeric(subset[col], errors="coerce")
            # If non-null values became NaN, the column has non-numeric strings
            bad_mask = subset[col].notna() & converted.isna()
            if bad_mask.any():
                raise DataValidationError(
                    f"Column '{col}' contains non-numeric values and cannot be used in regression."
                )
            subset[col] = converted

    if subset.isna().any().any():
        if missing_strategy == "error":
            raise DataValidationError(
                "Selected columns contain missing values. Choose a missing-value strategy (drop/mean/median)."
            )
        if missing_strategy == "drop":
            subset = subset.dropna(axis=0)
        elif missing_strategy == "mean":
            subset = subset.fillna(subset.mean(numeric_only=True))
        elif missing_strategy == "median":
            subset = subset.fillna(subset.median(numeric_only=True))
        else:
            raise DataValidationError(f"Unsupported missing_strategy: {missing_strategy!r}")

    if len(subset) < 2:
        raise DataValidationError(
            "Fewer than 2 valid rows remain after handling missing values."
        )

    X = subset[feature_columns].to_numpy(dtype=np.float64)
    y = subset[target_column].to_numpy(dtype=np.float64)

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise DataValidationError("Selected data contains infinite values.")

    if not allow_constant_features:
        stds = np.std(X, axis=0)
        const_indices = np.where(stds == 0.0)[0]
        if len(const_indices) > 0:
            const_names = [feature_columns[int(i)] for i in const_indices]
            raise DataValidationError(
                f"Constant (zero-variance) feature(s) detected: {', '.join(const_names)}."
            )

    return X, y
