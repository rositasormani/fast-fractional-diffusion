"""
Tests on the computed solutions.

Examples 1 and 2 have an exact solution, so their relative error is checked against
a threshold. Example 3 has none, so its solution is checked against a reference value.
Finally, the dense direct solver is checked against the preconditioned iterative solver.

All tests use n = 32: on finer grids the error stops decreasing (see below), so a finer
grid would only make the tests slower.
"""

import numpy as np
import pytest
from scipy.sparse.linalg import cg

from fast_fractional_diffusion import (
    Example1, Example2, Example3, run_dense_solver, run_iterative_solver
)


def test_example1_relative_error_is_small():
    """
    The threshold is about twice the error of the current code (9.49e-4): loose enough to
    ignore round-off changes, tight enough to catch a wrong solution.
    With only 10 time steps the time discretization error dominates, so the error does not
    decrease for n > 32.
    """
    n = 32
    ex = Example1(n_steps=10, T=1.0, n_quad=5)
    ex.set_grid(n, n)

    u_appr, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 2e-3


def test_example2_relative_error_is_small():
    """
    The threshold is about twice the error of the current code (8.29e-3).
    With eta = 1e-2 the penalization error dominates, so the error does not decrease
    for n > 32.
    """
    n = 32
    ex = Example2(n_steps=10, T=1.0, n_quad=5, eta=1e-2)
    ex.set_grid(n, n)

    u_appr, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 1.5e-2


def test_example3_solution():
    """
    Snapshot test: Example 3 has no exact solution, so this only checks that the solution
    does not change. The reference value is max |u| at the final time, computed with this
    code. It is not an accurate value: with the time step of the paper (0.1) the scheme damps the
    solution too slowly, and with smaller steps max |u| tends to zero. The tolerance (rel=1e-6) is
    looser than the default because the solution depends on the solver tolerance (1e-8).
    """
    n = 32
    ex = Example3(n_steps=10, T=1.0, n_quad=5, eta=1e-2)
    ex.set_grid(n, n)

    u_appr, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)
    max_u_appr = np.abs(u_appr).max()

    assert max_u_appr == pytest.approx(0.1280432641780032, rel=1e-6)


@pytest.mark.parametrize(
    "example_class, kwargs",
    [
        (Example1, {}),
        (Example2, {"eta": 1e-2}),
        (Example3, {"eta": 1e-2})
    ]
)
def test_dense_solution_matches_iterative(example_class, kwargs):
    """
    The dense solver is exact up to round-off, while CG stops once the relative residual
    is below rtol, so the two solutions must agree within rtol (measured differences:
    5.8e-10, 1.7e-10 and 3.6e-9 for examples 1, 2 and 3).
    Running all three examples also checks the penalization (examples 2 and 3) and the
    source term that depends on the solution (example 3) in the dense solver.
    """
    n = 32
    ex = example_class(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(n, n)

    rtol = 1e-8
    u_appr, _, _ = run_iterative_solver(ex, ex.tau, cg, rtol, atol=0.0, reps=1)
    u_dense, _, _ = run_dense_solver(ex, reps=1)

    rel_error = np.linalg.norm(u_dense - u_appr) / np.linalg.norm(u_dense)
    assert rel_error < rtol
