"""
Tests on the computed solutions, on a 32 x 32 grid.

Examples 1 and 2 have an exact solution, so their relative error is checked against a threshold.
Example 3 has none, so its solution is checked against a reference value. Finally, the solutions of
the dense direct solver and of the preconditioned iterative solver are compared.
"""

import numpy as np
import pytest
from scipy.sparse.linalg import cg

from fast_fractional_diffusion import (
    Example1, Example2, Example3, run_dense_solver, run_iterative_solver
)


@pytest.fixture(params=[Example1, Example2, Example3])
def ex(request):
    """Each example on a 32 x 32 grid."""
    kwargs = {} if request.param is Example1 else {"eta": 1e-2}
    ex = request.param(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(32, 32)
    return ex


def relative_error(u, u_ref):
    return np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)


@pytest.mark.parametrize("ex, max_error", [(Example1, 2e-3), (Example2, 1.5e-2)], indirect=["ex"])
def test_error_is_small(ex, max_error):
    """
    The thresholds are about twice the errors of the current code (9.5e-4 and 8.3e-3): loose enough
    to ignore round-off changes, tight enough to catch a wrong solution. The errors do not decrease
    on finer grids, because they come from the time step and the quadrature in Example 1, and from
    the penalization in Example 2.
    """
    u, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)
    assert relative_error(u, ex.u_exact) < max_error


@pytest.mark.parametrize("ex", [Example3], indirect=True)
def test_example3_solution(ex):
    """
    Snapshot test: Example 3 has no exact solution, so this only checks that the solution
    does not change. The reference value is max |u| at the final time, computed with this
    code. It is not an accurate value: with the time step of the paper (0.1) the scheme damps the
    solution too slowly, and with smaller steps max |u| tends to zero. The tolerance (rel=1e-6) is
    looser than the default because the solution depends on the solver tolerance (1e-8).
    """
    u, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)
    assert np.abs(u).max() == pytest.approx(0.1280432641780032, rel=1e-6)


def test_dense_solver(ex):
    """
    The dense solver is exact up to round-off, while CG stops when the relative residual is below
    rtol, so the two solutions must agree to about rtol (the largest difference is 3.6e-9, in
    Example 3).
    """
    rtol = 1e-8
    u, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol, atol=0.0, reps=1)
    u_dense, _, _ = run_dense_solver(ex, reps=1)
    assert relative_error(u, u_dense) < rtol
