"""
Tests on the computed solutions.

Examples 1 and 2 have an exact solution, so their relative error is checked against
a threshold. Example 3 has none, so its solution is checked against a reference value.

All tests use n = 32: on finer grids the error stops decreasing (see below), so a finer
grid would only make the tests slower.
"""

import numpy as np
import pytest
from scipy.sparse.linalg import cg

from fast_fractional_diffusion.examples_setup import Example1, Example2, Example3
from fast_fractional_diffusion.simulation_setup import run_solver


def test_example1_relative_error_is_small():
    """
    The threshold is about twice the error of the current code (9.49e-4): loose enough to
    ignore round-off changes, tight enough to catch a wrong solution.
    With only 10 time steps the time discretization error dominates, so the error does not
    decrease for n > 32.
    """
    n = 32
    ex = Example1([n], [n], M=10, T=1.0, l=5)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 2e-3


def test_example2_relative_error_is_small():
    """
    The threshold is about twice the error of the current code (8.29e-3).
    With eta = 1e-2 the penalization error dominates, so the error does not decrease
    for n > 32.
    """
    n = 32
    ex = Example2([n], [n], M=10, T=1.0, l=5, eta=1e-2)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 1.5e-2


def test_example3_solution():
    """
    Snapshot test: Example 3 has no exact solution, so this only checks that the solution
    does not change. The reference value is max |u| at the final time, computed with the
    code at commit 94f910c. The tolerance (rel=1e-6) is looser than the default because the
    solution depends on the solver tolerance (1e-8).
    """
    n = 32
    ex = Example3([n], [n], M=10, T=1.0, l=5, eta=1e-2)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)
    max_u_appr = np.abs(u_appr).max()

    assert max_u_appr == pytest.approx(0.1327845418663289, rel=1e-6)
