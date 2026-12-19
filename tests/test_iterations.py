"""
Regression tests on the average number of iterations per time step.

The expected values are those produced by this code, not those of the reference paper: these
tests check that refactoring does not change the behaviour of the solvers and preconditioners.
Round-off alone can add or remove an iteration in some time steps, when the residual lands
very close to the tolerance, so the averages are compared with an absolute tolerance of 0.5.
"""

import pytest
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import Example1, Example2, Example3, run_iterative_solver


@pytest.mark.parametrize(
    "example_class, n, expected",
    [
        (Example1, 16, [8.0, 5.0]),
        (Example1, 32, [9.7, 5.0]),
        (Example1, 64, [12.1, 6.0]),
        (Example2, 16, [9.5, 5.5, 11.5, 6.0]),
        (Example2, 32, [12.2, 6.0, 14.0, 6.0]),
        (Example2, 64, [16.2, 6.0, 19.7, 7.0]),
        (Example3, 16, [10.0, 6.0, 11.4, 6.0]),
        (Example3, 32, [13.1, 6.0, 14.8, 6.8]),
        (Example3, 64, [16.6, 6.1, 19.9, 7.0]),
    ],
)
def test_iterations(example_class, n, expected):
    """
    The expected values are in the order Strang, Tau (CG) and, for the penalized examples only,
    Strang Split, Tau Split (GMRES).
    """
    kwargs = {} if example_class is Example1 else {"eta": 1e-2}
    ex = example_class(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(n, n)

    methods = [(ex.strang, cg), (ex.tau, cg)]
    if ex.is_penalized:
        methods += [(ex.strang_split, gmres), (ex.tau_split, gmres)]

    iterations = []
    for preconditioner, solver in methods:
        _, iters, _ = run_iterative_solver(ex, preconditioner, solver, 1e-8, 0.0, reps=1)
        iterations.append(iters)

    assert iterations == pytest.approx(expected, abs=0.5)
