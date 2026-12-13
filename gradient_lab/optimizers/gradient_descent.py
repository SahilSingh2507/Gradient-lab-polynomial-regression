"""Iterative Gradient Descent optimizers: Batch, Stochastic, and Mini-Batch."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gradient_lab.config import (
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TOLERANCE,
    MAX_DIVERGENCE_THRESHOLD,
)
from gradient_lab.exceptions import OptimizationError
from gradient_lab.math_engine.losses import (
    CostFunctionName,
    compute_cost_and_gradients,
    normalize_weights,
    validate_xy,
)
from gradient_lab.optimizers.base import OptimizationResult, OptimizationStatus, OptimizationStep

FloatArray = NDArray[np.float64]
GDMode = Literal["batch", "sgd", "mini_batch"]


class GradientDescentOptimizer:
    """Unified iterative gradient descent engine supporting Batch, SGD, and Mini-Batch modes.

    Supports both full-run execution (`optimize`) and stateful step-by-step execution
    (`initialize` followed by repeated `step` calls).
    """

    def __init__(
        self,
        mode: GDMode = "batch",
        learning_rate: float = DEFAULT_LEARNING_RATE,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        batch_size: int = 16,
        cost_fn: CostFunctionName = "mse",
        tolerance: float = DEFAULT_TOLERANCE,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> None:
        if mode not in ("batch", "sgd", "mini_batch"):
            raise OptimizationError(f"Unsupported gradient descent mode: {mode!r}")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise OptimizationError("learning_rate must be a positive finite number.")
        if max_iterations < 1:
            raise OptimizationError("max_iterations must be at least 1.")
        if mode == "mini_batch" and batch_size < 1:
            raise OptimizationError("batch_size must be at least 1 for Mini-Batch GD.")
        if tolerance < 0 or not np.isfinite(tolerance):
            raise OptimizationError("tolerance must be non-negative and finite.")

        self.mode: GDMode = mode
        self.learning_rate = float(learning_rate)
        self.max_iterations = int(max_iterations)
        self.batch_size = int(batch_size)
        self.cost_fn: CostFunctionName = cost_fn
        self.tolerance = float(tolerance)
        self.seed = int(seed)

    @property
    def display_name(self) -> str:
        """Human-readable optimizer name."""
        names: dict[GDMode, str] = {
            "batch": "Batch Gradient Descent",
            "sgd": "Stochastic Gradient Descent",
            "mini_batch": f"Mini-Batch Gradient Descent (B={self.batch_size})",
        }
        return names[self.mode]

    def initialize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        initial_weights: np.ndarray | float | list[float] | None = None,
        initial_bias: float = 0.0,
    ) -> OptimizationResult:
        """Create initial iteration-0 state before performing any parameter updates."""
        X_arr, y_arr = validate_xy(X, y)
        n_features = X_arr.shape[1]
        if not np.isfinite(initial_bias):
            raise OptimizationError("initial_bias must be finite.")

        w0 = (
            np.zeros(n_features, dtype=np.float64)
            if initial_weights is None
            else normalize_weights(initial_weights, n_features).copy()
        )
        b0 = float(initial_bias)

        eval0 = compute_cost_and_gradients(X_arr, y_arr, w0, b0, cost_fn=self.cost_fn)
        grad_norm0 = float(np.hypot(np.linalg.norm(eval0.grad_weights), eval0.grad_bias))

        step0 = OptimizationStep(
            iteration=0,
            weights=w0.copy(),
            bias=b0,
            cost=eval0.cost,
            grad_weights=eval0.grad_weights.copy(),
            grad_bias=eval0.grad_bias,
            grad_norm=grad_norm0,
            step_updates=0,
        )
        return OptimizationResult(
            optimizer_name=self.display_name,
            cost_fn=self.cost_fn,
            weights=w0.copy(),
            bias=b0,
            final_cost=eval0.cost,
            iterations_completed=0,
            total_parameter_updates=0,
            status="ready",
            converged=False,
            diverged=False,
            runtime_seconds=0.0,
            message="Initialized at iteration 0.",
            history=[step0],
        )

    def _effective_batch_size(self, n_samples: int) -> int:
        if self.mode == "batch":
            return n_samples
        if self.mode == "sgd":
            return 1
        return min(self.batch_size, n_samples)

    def _run_one_epoch(
        self,
        X_arr: FloatArray,
        y_arr: FloatArray,
        weights: FloatArray,
        bias: float,
        epoch_index: int,
    ) -> tuple[FloatArray, float, int, bool]:
        """Execute one epoch of batch, mini-batch, or stochastic updates.

        Returns (updated_weights, updated_bias, num_updates, diverged_flag).
        """
        m = X_arr.shape[0]
        eff_batch = self._effective_batch_size(m)

        if self.mode == "batch":
            indices = np.arange(m)
        else:
            rng = np.random.default_rng(self.seed + epoch_index)
            indices = rng.permutation(m)

        w = weights.copy()
        b = float(bias)
        updates = 0

        for start in range(0, m, eff_batch):
            batch_idx = indices[start : start + eff_batch]
            X_batch = X_arr[batch_idx]
            y_batch = y_arr[batch_idx]
            grad_res = compute_cost_and_gradients(X_batch, y_batch, w, b, cost_fn=self.cost_fn)

            w_next = w - self.learning_rate * grad_res.grad_weights
            b_next = b - self.learning_rate * grad_res.grad_bias
            updates += 1

            if (
                not np.all(np.isfinite(w_next))
                or not np.isfinite(b_next)
                or float(np.max(np.abs(w_next))) > MAX_DIVERGENCE_THRESHOLD
                or abs(b_next) > MAX_DIVERGENCE_THRESHOLD
            ):
                return w, b, updates, True

            w = w_next
            b = b_next

        return w, b, updates, False

    def step(
        self,
        X: np.ndarray,
        y: np.ndarray,
        state: OptimizationResult,
        n_steps: int = 1,
    ) -> OptimizationResult:
        """Advance an existing OptimizationResult by `n_steps` iterations/epochs."""
        if n_steps < 1:
            raise OptimizationError("n_steps must be at least 1.")
        X_arr, y_arr = validate_xy(X, y)

        if state.diverged or state.converged:
            return state

        t_start = time.perf_counter()
        w = state.weights.copy()
        b = float(state.bias)
        history = list(state.history)
        total_updates = state.total_parameter_updates
        iter_num = state.iterations_completed
        status: OptimizationStatus = "in_progress"
        converged = False
        diverged = False
        message = "Optimization in progress."

        for _ in range(n_steps):
            prev_cost = history[-1].cost
            w_next, b_next, epoch_updates, blew_up = self._run_one_epoch(
                X_arr, y_arr, w, b, epoch_index=iter_num
            )
            total_updates += epoch_updates

            if blew_up:
                diverged = True
                status = "diverged"
                message = (
                    f"Optimization diverged at iteration {iter_num + 1} "
                    f"(learning_rate={self.learning_rate} is too large)."
                )
                break

            eval_res = compute_cost_and_gradients(
                X_arr, y_arr, w_next, b_next, cost_fn=self.cost_fn
            )
            if not np.isfinite(eval_res.cost) or eval_res.cost > MAX_DIVERGENCE_THRESHOLD:
                diverged = True
                status = "diverged"
                message = (
                    f"Cost exceeded stability threshold at iteration {iter_num + 1} "
                    f"(learning_rate={self.learning_rate} is too large)."
                )
                break

            iter_num += 1
            w = w_next
            b = b_next
            grad_norm = float(np.hypot(np.linalg.norm(eval_res.grad_weights), eval_res.grad_bias))
            history.append(
                OptimizationStep(
                    iteration=iter_num,
                    weights=w.copy(),
                    bias=b,
                    cost=eval_res.cost,
                    grad_weights=eval_res.grad_weights.copy(),
                    grad_bias=eval_res.grad_bias,
                    grad_norm=grad_norm,
                    step_updates=total_updates,
                )
            )

            cost_delta = abs(prev_cost - eval_res.cost)
            rel_tol = self.tolerance * max(1.0, abs(prev_cost))
            is_grad_converged = grad_norm <= self.tolerance
            is_batch_cost_converged = self.mode == "batch" and cost_delta <= rel_tol and iter_num >= 2

            if is_grad_converged or is_batch_cost_converged:
                converged = True
                status = "converged"
                message = f"Converged at iteration {iter_num} (||grad|| = {grad_norm:.3e})."
                break

        if not converged and not diverged and iter_num >= self.max_iterations:
            status = "max_iterations"
            message = f"Completed {iter_num} iterations without hitting tolerance {self.tolerance:.1e}."

        elapsed = state.runtime_seconds + (time.perf_counter() - t_start)
        return OptimizationResult(
            optimizer_name=self.display_name,
            cost_fn=self.cost_fn,
            weights=w.copy(),
            bias=b,
            final_cost=history[-1].cost,
            iterations_completed=iter_num,
            total_parameter_updates=total_updates,
            status=status,
            converged=converged,
            diverged=diverged,
            runtime_seconds=elapsed,
            message=message,
            history=history,
        )

    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        initial_weights: np.ndarray | float | list[float] | None = None,
        initial_bias: float = 0.0,
    ) -> OptimizationResult:
        """Run full optimization from initial parameters up to max_iterations."""
        state = self.initialize(X, y, initial_weights=initial_weights, initial_bias=initial_bias)
        return self.step(X, y, state, n_steps=self.max_iterations)


def BatchGradientDescent(
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    cost_fn: CostFunctionName = "mse",
    tolerance: float = DEFAULT_TOLERANCE,
) -> GradientDescentOptimizer:
    """Factory for Batch Gradient Descent optimizer."""
    return GradientDescentOptimizer(
        mode="batch",
        learning_rate=learning_rate,
        max_iterations=max_iterations,
        cost_fn=cost_fn,
        tolerance=tolerance,
    )


def StochasticGradientDescent(
    learning_rate: float = 0.01,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    cost_fn: CostFunctionName = "mse",
    tolerance: float = DEFAULT_TOLERANCE,
    seed: int = DEFAULT_RANDOM_SEED,
) -> GradientDescentOptimizer:
    """Factory for Stochastic Gradient Descent optimizer (batch_size=1)."""
    return GradientDescentOptimizer(
        mode="sgd",
        learning_rate=learning_rate,
        max_iterations=max_iterations,
        batch_size=1,
        cost_fn=cost_fn,
        tolerance=tolerance,
        seed=seed,
    )


def MiniBatchGradientDescent(
    learning_rate: float = 0.02,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    batch_size: int = 16,
    cost_fn: CostFunctionName = "mse",
    tolerance: float = DEFAULT_TOLERANCE,
    seed: int = DEFAULT_RANDOM_SEED,
) -> GradientDescentOptimizer:
    """Factory for Mini-Batch Gradient Descent optimizer."""
    return GradientDescentOptimizer(
        mode="mini_batch",
        learning_rate=learning_rate,
        max_iterations=max_iterations,
        batch_size=batch_size,
        cost_fn=cost_fn,
        tolerance=tolerance,
        seed=seed,
    )
