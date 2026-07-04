"""
Thin CVXPY wrapper for reuse across optimisation modules.

Provides a functional interface to quadratic programming so individual
model modules don't need to import cvxpy directly.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp


def solve_qp(
    Q: np.ndarray,
    c: np.ndarray,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    A_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    lb: float = 0.0,
    ub: float = 1.0,
    maximise: bool = False,
) -> np.ndarray:
    """
    Solve: min (or max)  c'x + x'Qx
    subject to: A_eq x = b_eq, A_ineq x ≤ b_ineq, lb ≤ x ≤ ub.

    Returns the optimal x vector.
    """
    n = len(c)
    x = cp.Variable(n)

    expr = c @ x + cp.quad_form(x, Q)
    objective = cp.Maximize(expr) if maximise else cp.Minimize(expr)

    constraints: list = [x >= lb, x <= ub]
    if A_eq is not None and b_eq is not None:
        constraints.append(A_eq @ x == b_eq)
    if A_ineq is not None and b_ineq is not None:
        constraints.append(A_ineq @ x <= b_ineq)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL, warm_start=True)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"QP solve failed with status: {prob.status}")
    return x.value
