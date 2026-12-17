import numpy as np
import pytest
from scipy.sparse.linalg import cg

from examples_setup import Example1, Example2, Example3
from simulation_setup import run_solver


def test_example1_relative_error_is_small():
    n = 32
    ex = Example1([n], [n], M=10, T=1.0, l=5)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 2e-3


def test_example2_relative_error_is_small():
    n = 32
    ex = Example2([n], [n], M=10, T=1.0, l=5, eta=1e-2)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    rel_error = np.linalg.norm(ex.u_exact - u_appr) / np.linalg.norm(ex.u_exact)
    assert rel_error < 1.5e-2


def test_example3_solution():
    n = 32
    ex = Example3([n], [n], M=10, T=1.0, l=5, eta=1e-2)
    ex.set_example(n, n)

    u_appr, _, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)
    max_u_appr = np.abs(u_appr).max()

    assert max_u_appr == pytest.approx(0.1327845418663289, rel=1e-6)