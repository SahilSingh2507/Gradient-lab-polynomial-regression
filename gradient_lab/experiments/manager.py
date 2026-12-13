"""Experiment persistence, comparison table formatting, and CSV export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import pandas as pd


@dataclass(frozen=True)
class ExperimentRecord:
    """Immutable record of a completed ML optimization experiment."""

    experiment_id: str
    timestamp: str
    dataset_name: str
    model_type: str
    degree: int
    standardized: bool
    optimizer: str
    cost_fn: str
    learning_rate: float | None
    max_iterations: int | None
    iterations_completed: int
    final_cost: float
    train_mse: float
    train_rmse: float
    train_mae: float
    train_r2: float
    test_mse: float
    test_rmse: float
    test_mae: float
    test_r2: float
    runtime_ms: float
    status: str
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize record to a flat dictionary."""
        return asdict(self)


class ExperimentStore:
    """In-memory experiment log with comparison and CSV export capabilities."""

    def __init__(self) -> None:
        self._records: list[ExperimentRecord] = []
        self._counter: int = 0

    @property
    def count(self) -> int:
        """Number of recorded experiments."""
        return len(self._records)

    @property
    def records(self) -> list[ExperimentRecord]:
        """All recorded experiments in chronological order."""
        return list(self._records)

    def latest(self) -> ExperimentRecord | None:
        """Return the most recent experiment, or None if no experiments have been run."""
        return self._records[-1] if self._records else None

    def add_experiment(
        self,
        *,
        dataset_name: str,
        model_type: str,
        degree: int,
        standardized: bool,
        optimizer: str,
        cost_fn: str,
        learning_rate: float | None,
        max_iterations: int | None,
        iterations_completed: int,
        final_cost: float,
        train_mse: float,
        train_rmse: float,
        train_mae: float,
        train_r2: float,
        test_mse: float,
        test_rmse: float,
        test_mae: float,
        test_r2: float,
        runtime_ms: float,
        status: str,
        notes: str = "",
    ) -> ExperimentRecord:
        """Create and store a new ExperimentRecord with a deterministic sequential ID."""
        self._counter += 1
        record = ExperimentRecord(
            experiment_id=f"EXP-{self._counter:03d}",
            timestamp=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
            dataset_name=dataset_name,
            model_type=model_type,
            degree=degree,
            standardized=standardized,
            optimizer=optimizer,
            cost_fn=cost_fn,
            learning_rate=learning_rate,
            max_iterations=max_iterations,
            iterations_completed=iterations_completed,
            final_cost=final_cost,
            train_mse=train_mse,
            train_rmse=train_rmse,
            train_mae=train_mae,
            train_r2=train_r2,
            test_mse=test_mse,
            test_rmse=test_rmse,
            test_mae=test_mae,
            test_r2=test_r2,
            runtime_ms=runtime_ms,
            status=status,
            notes=notes,
        )
        self._records.append(record)
        return record

    def reset(self) -> None:
        """Clear all recorded experiments."""
        self._records.clear()
        self._counter = 0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert stored experiments to a formatted pandas DataFrame."""
        if not self._records:
            return pd.DataFrame()
        return pd.DataFrame([r.to_dict() for r in self._records])

    def export_csv(self) -> str:
        """Serialize experiment history to UTF-8 CSV text."""
        df = self.to_dataframe()
        if df.empty:
            return ""
        return df.to_csv(index=False)
