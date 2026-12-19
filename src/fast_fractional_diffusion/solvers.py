"""
Time-stepping solvers: preconditioned iterative solvers and a dense direct baseline.
"""

from typing import Callable, Optional, Tuple
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.sparse.linalg import gmres, LinearOperator

from .examples import BaseExample


class IterationCounter:
    """Callback that counts the iterations of the SciPy solvers, which do not return them."""

    def __init__(self):
        self.iters = 0

    def __call__(self, _):
        self.iters += 1


def dense_coefficient_matrix(ex: BaseExample) -> np.ndarray:
    """
    Builds the coefficient matrix M = I - I_ny ⊗ Bx - By ⊗ I_nx + D explicitly, as a full N x N
    array (see Operators for the notation). It is used by the dense solver and by the tests.
    """
    Bx = toeplitz(ex.bx)
    By = toeplitz(ex.by)

    # The Kronecker products are subtracted in place: np.kron would allocate an N x N matrix each
    M = np.eye(ex.N)
    # I_ny ⊗ Bx: ny copies of Bx along the diagonal
    for j in range(ex.ny):
        block = slice(j * ex.nx, (j + 1) * ex.nx)
        M[block, block] -= Bx
    # By ⊗ I_nx: the entries of By on rows and columns nx apart
    for i in range(ex.nx):
        M[i::ex.nx, i::ex.nx] -= By

    if ex.is_penalized:
        M[np.diag_indices(ex.N)] += ex.penalization.diag
    return M


def _run_time_steps(ex: BaseExample, solve: Callable, reps: int) -> Tuple[np.ndarray, float]:
    """
    Runs the time steps of the example, solving the linear system of each one with solve(b, u_curr),
    where b is the right-hand side and u_curr the current solution, usable as initial guess.

    Only the solves are timed, and each one is repeated reps times to get reliable times.

    Returns:
        Tuple[np.ndarray, float]: Solution at the final time and average time per time step (s).
    """
    u_curr = ex.u0
    u_prev = ex.u0   # no earlier solution: the first step uses f(u0)
    total_time = 0.0

    for t in ex.half_times:
        b = ex.compute_rhs(u_curr, u_prev, t)

        start = perf_counter()
        for _ in range(reps):
            u_new = solve(b, u_curr)
        total_time += (perf_counter() - start) / reps

        if ex.is_penalized:
            u_new[ex.penalization.outside_flat] = 0.0
        u_prev = u_curr
        u_curr = u_new

    return u_curr, total_time / ex.n_steps


def run_dense_solver(ex: BaseExample, reps: int = 10) -> Tuple[np.ndarray, float, float]:
    """
    Runs the time steps with a dense direct solver, the baseline for the iterative solvers.

    The coefficient matrix does not change between time steps, so it is assembled and factorized
    (Cholesky) only once, and each time step costs two triangular solves. The setup takes much
    longer than a solve, so it is timed once, while each solve is repeated reps times.

    Returns:
        Tuple[np.ndarray, float, float]: Solution at the final time, setup time (s) and average
        time per time step (s).
    """
    start = perf_counter()
    M_dense = dense_coefficient_matrix(ex)
    factor, lower = cho_factor(M_dense, overwrite_a=True)
    # LAPACK works on column-major arrays: transposing gives one without copying
    M_factor = (factor.T, not lower)
    setup_time = perf_counter() - start

    def solve(b, _):    # a direct solver needs no initial guess
        return cho_solve(M_factor, b)

    u, step_time = _run_time_steps(ex, solve, reps)
    return u, setup_time, step_time


def run_iterative_solver(
    ex: BaseExample,
    preconditioner: Optional[LinearOperator],
    solver: Callable,
    rtol: float,
    atol: float,
    reps: int = 10
) -> Tuple[np.ndarray, float, float]:
    """
    Runs the time steps with an iterative solver, starting each solve from the current solution.

    Args:
        ex (BaseExample): Example to solve, with its grid already set.
        preconditioner (LinearOperator or None): Inverse of the preconditioner, e.g. ex.tau.
        solver (Callable): SciPy solver, cg or gmres. The split preconditioners need gmres.
        rtol (float): Relative tolerance on the residual.
        atol (float): Absolute tolerance on the residual.
        reps (int, optional): Repetitions of each solve, to get reliable times (default: 10).

    Returns:
        Tuple[np.ndarray, float, float]: Solution at the final time, average iterations per time
        step and average time per time step (s).
    """
    counter = IterationCounter()
    # With "pr_norm" GMRES calls the callback at every iteration, not only at each restart
    options = {"callback_type": "pr_norm"} if solver is gmres else {}

    def solve(b, u_curr):
        u_new, info = solver(
            ex.coeff_mat, b, x0=u_curr, M=preconditioner, rtol=rtol, atol=atol,
            maxiter=ex.N, callback=counter, **options
        )
        if info > 0:
            warnings.warn(f"{solver.__name__} did not converge to the requested tolerance")
        return u_new

    u, step_time = _run_time_steps(ex, solve, reps)
    iterations = counter.iters / (reps * ex.n_steps)
    return u, iterations, step_time
