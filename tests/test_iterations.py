"""
Regression tests on the average number of iterations per time step.

The expected values are those produced by the code at commit 94f910c, not those of the
reference paper: these tests check that refactoring does not change the behaviour of the
solvers and preconditioners.
"""

import pytest
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion.examples_setup import Example1, Example2, Example3
from fast_fractional_diffusion.simulation_setup import run_solver


@pytest.mark.parametrize(
    "n, expected_strang, expected_tau",
    [
        (16, 8.0, 5.0),
        (32, 9.7, 5.0),
        (64, 12.1, 5.0),
    ],
)
def test_example1_iterations(n, expected_strang, expected_tau):
    """Example 1 is not penalized, so only the PCG preconditioners are tested."""
    ex = Example1([n], [n], M=10, T=1.0, l=5)
    ex.set_example(n, n)

    _, iters_strang, _ = run_solver(ex, ex.strang, cg, rtol=1e-8, atol=0.0, reps=1)
    _, iters_tau, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    assert iters_strang == pytest.approx(expected_strang)
    assert iters_tau == pytest.approx(expected_tau)


@pytest.mark.parametrize(
    "example_class, n, expected_strang, expected_tau, expected_strang_split, expected_tau_split",
    [
        (Example2, 16, 9.5, 5.2, 11.5, 5.5),
        (Example2, 32, 12.4, 6.0, 14.0, 6.0),
        (Example2, 64, 16.2, 6.0, 19.7, 6.6),
        (Example3, 16, 10.0, 6.0, 11.3, 6.0),
        (Example3, 32, 13.4, 6.0, 14.9, 6.4),
        (Example3, 64, 16.8, 6.0, 18.9, 6.1),
    ],
)
def test_penalized_examples_iterations(example_class, n, expected_strang, expected_tau,
                                       expected_strang_split, expected_tau_split):
    """
    Examples 2 and 3 are penalized, so the split preconditioners (GMRES) are tested as well.
    callback_type="pr_norm" makes SciPy's GMRES call the callback at every iteration
    (by default it is called once per restart cycle), so iterations are counted correctly.
    """
    ex = example_class([n], [n], M=10, T=1.0, l=5, eta=1e-2)
    ex.set_example(n, n)

    _, iters_strang, _ = run_solver(ex, ex.strang, cg, rtol=1e-8, atol=0.0, reps=1)
    _, iters_tau, _ = run_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

    _, iters_strang_split, _ = run_solver(ex, ex.strang_split, gmres, rtol=1e-8, atol=0.0, reps=1, callback_type="pr_norm")
    _, iters_tau_split, _ = run_solver(ex, ex.tau_split, gmres, rtol=1e-8, atol=0.0, reps=1, callback_type="pr_norm")

    assert iters_strang == pytest.approx(expected_strang)
    assert iters_tau == pytest.approx(expected_tau)
    assert iters_strang_split == pytest.approx(expected_strang_split)
    assert iters_tau_split == pytest.approx(expected_tau_split)
