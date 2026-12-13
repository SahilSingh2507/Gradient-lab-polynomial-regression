"""Base optimization structures and state containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gradient_lab.math_engine.losses import CostFunctionName

FloatArray = NDArray[np.float64]
OptimizationStatus = Literal[
    "ready",
    "in_progress",
    "converged",
    "max_iterations",
    "diverged",
    "analytical_solution",
]


@dataclass(frozen=True)
class OptimizationStep:
    """Recorded state at a single optimization iteration/epoch."""

    iteration: int
    weights: FloatArray
    bias: float
    cost: float
    grad_weights: FloatArray
    grad_bias: float
    grad_norm: float
    step_updates: int = 0


@dataclass
class OptimizationResult:
    """Complete result and history produced by an optimizer run."""

    optimizer_name: str
    cost_fn: CostFunctionName
    weights: FloatArray
    bias: float
    final_cost: float
    iterations_completed: int
    total_parameter_updates: int
    status: OptimizationStatus
    converged: bool
    diverged: bool
    runtime_seconds: float
    message: str
    history: list[OptimizationStep] = field(default_factory=list)
    condition_number: float | None = None
    matrix_rank: int | None = None

    @property
    def status_label(self) -> str:
        """Human-readable status label for UI display."""
        labels: dict[OptimizationStatus, str] = {
            "ready": "Ready",
            "in_progress": "In Progress",
            "converged": "Converged",
            "max_iterations": "Max Iterations Reached",
            "diverged": "Diverged",
            "analytical_solution": "Solved Analytically (OLS)",
        }
        return labels[self.status]
