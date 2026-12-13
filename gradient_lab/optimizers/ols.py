"""Analytical Ordinary Least Squares (OLS) solver via SVD least squares."""

from __future__ import annotations

import time

import numpy as np

from gradient_lab.math_engine.losses import (
    CostFunctionName,
    compute_cost_and_gradients,
    validate_xy,
)
from gradient_lab.optimizers.base import OptimizationResult, OptimizationStep


class OrdinaryLeastSquaresSolver:
    """Closed-form Ordinary Least Squares solver using `np.linalg.lstsq`.

    Unlike Gradient Descent, OLS solves min_{w, b} ||X w + b - y||_2^2 analytically
    via SVD decomposition of the augmented design matrix [X | 1], handling collinear
    or rank-deficient feature matrices stably.
    """

    def __init__(self, cost_fn: CostFunctionName = "mse") -> None:
        self.cost_fn: CostFunctionName = cost_fn

    def solve(self, X: np.ndarray, y: np.ndarray) -> OptimizationResult:
        """Compute exact least-squares weights and bias without iterative updates."""
        X_arr, y_arr = validate_xy(X, y)
        m, _ = X_arr.shape

        t_start = time.perf_counter()
        X_aug = np.column_stack([X_arr, np.ones(m, dtype=np.float64)])
        theta, _, rank, _ = np.linalg.lstsq(X_aug, y_arr, rcond=None)
        elapsed = time.perf_counter() - t_start

        weights = np.asarray(theta[:-1], dtype=np.float64)
        bias = float(theta[-1])
        cond_num = float(np.linalg.cond(X_aug))

        eval_res = compute_cost_and_gradients(X_arr, y_arr, weights, bias, cost_fn=self.cost_fn)
        grad_norm = float(np.hypot(np.linalg.norm(eval_res.grad_weights), eval_res.grad_bias))

        step = OptimizationStep(
            iteration=0,
            weights=weights.copy(),
            bias=bias,
            cost=eval_res.cost,
            grad_weights=eval_res.grad_weights.copy(),
            grad_bias=eval_res.grad_bias,
            grad_norm=grad_norm,
            step_updates=0,
        )

        msg = "Solved analytically in closed form via SVD least squares (no iterative steps)."
        if cond_num > 1e8:
            msg += f" High condition number detected ({cond_num:.2e}); matrix is ill-conditioned."

        return OptimizationResult(
            optimizer_name="Ordinary Least Squares (OLS)",
            cost_fn=self.cost_fn,
            weights=weights,
            bias=bias,
            final_cost=eval_res.cost,
            iterations_completed=0,
            total_parameter_updates=0,
            status="analytical_solution",
            converged=True,
            diverged=False,
            runtime_seconds=elapsed,
            message=msg,
            history=[step],
            condition_number=cond_num,
            matrix_rank=int(rank),
        )
