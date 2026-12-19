"""
Demo: solves one example on an n x n grid and compares the iterative methods.

Prints the average iterations and time per time step of CG without preconditioner and with the
Strang and Tau preconditioners, plus GMRES with the split preconditioners for the penalized
Examples 2 and 3. Then it prints the relative error, if the exact solution is known, and plots the
solution.

With the time step used here, the solution of Example 3 is not accurate: the example is meant to
compare the methods.

Usage (from the repository root):
    python scripts/demo.py --example 2 --n 64
    python scripts/demo.py --help

For the comparison across grid sizes and with the dense solver, see benchmark.py.
"""

import argparse

import pandas as pd
from scipy.linalg import norm
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import (
    BaseExample, Example1, Example2, Example3, run_iterative_solver
)
from fast_fractional_diffusion.plotting import plot_solution


# Parameters of the experiments of the paper
N_STEPS = 10  # Number of time steps
T = 1.0       # Final time
N_QUAD = 5    # Quadrature points for the distributed order
ETA = 1e-2    # Penalization parameter (Examples 2 and 3)
RTOL = 1e-8   # Relative tolerance of the iterative solvers
ATOL = 0.0    # Absolute tolerance of the iterative solvers

REPS = 10     # Repetitions of each solve, to get reliable times

EXAMPLES = {1: Example1, 2: Example2, 3: Example3}


def run_demo(ex: BaseExample, n: int, plot: bool = True) -> None:
    """
    Solves the example with every method suited to it and prints the results.

    Args:
        ex (BaseExample): Example to solve.
        n (int): Number of interior grid points along each axis.
        plot (bool, optional): Whether to plot the solution (default: True).
    """
    ex.set_grid(n, n)

    methods = [
        ("CG", cg, None),
        ("CG + Strang", cg, ex.strang),
        ("CG + Tau", cg, ex.tau),
    ]
    if ex.is_penalized:
        methods += [
            ("GMRES + Strang Split", gmres, ex.strang_split),
            ("GMRES + Tau Split", gmres, ex.tau_split),
        ]

    rows = []
    for name, solver, preconditioner in methods:
        u_appr, iterations, step_time = run_iterative_solver(
            ex, preconditioner, solver, RTOL, ATOL, REPS
        )
        rows.append({
            "Method": name,
            "Iterations per step": iterations,
            "Time per step (ms)": 1000.0 * step_time,
        })
    results = pd.DataFrame(rows).set_index("Method").round(2)
    print(f"\n{type(ex).__name__}, n = {n}:")
    print(results.to_string())

    if ex.u_exact is not None:
        rel_error = norm(ex.u_exact - u_appr) / norm(ex.u_exact)
        print(f"\nRelative 2-norm error: {rel_error:.2e}")

    if plot:
        plot_solution(ex, u_appr)


def main():
    parser = argparse.ArgumentParser(
        description="Solve one example and compare the iterative methods."
    )
    parser.add_argument(
        "--example", type=int, choices=[1, 2, 3], default=1,
        help="Example to solve (default: 1).",
    )
    parser.add_argument(
        "--n", type=int, default=64,
        help="Number of interior grid points along each axis (default: 64).",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Do not plot the solution.",
    )
    args = parser.parse_args()

    example_class = EXAMPLES[args.example]
    if args.example == 1:
        ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD)
    else:
        ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD, eta=ETA)

    run_demo(ex, args.n, plot=not args.no_plot)


if __name__ == "__main__":
    main()
