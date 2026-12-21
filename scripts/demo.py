"""
Demo: solves one example on an n x n grid and compares the iterative methods.

Prints the average iterations and time per time step of CG without preconditioner and with the
Strang and Tau preconditioners, plus GMRES with the split preconditioners for the penalized
Examples 2 and 3. Then it prints the relative error, if the exact solution is known, and plots the
solution, on screen or to a PNG file.

Usage (from the repository root):
    python scripts/demo.py --example 2 --n 64
    python scripts/demo.py --example 2 --n 64 --save solution.png
    python scripts/demo.py --help

For the comparison across grid sizes and with the dense solver, see benchmark.py.
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy.linalg import norm
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import (
    BaseExample, Example1, Example2, Example3, run_iterative_solver
)
from fast_fractional_diffusion.plotting import plot_solution


RTOL = 1e-8   # Relative tolerance of the iterative solvers
ATOL = 0.0    # Absolute tolerance of the iterative solvers
REPS = 10     # Repetitions of each solve, to get reliable times

EXAMPLES = {1: Example1, 2: Example2, 3: Example3}


def run_demo(
    ex: BaseExample, n: int, plot: bool = True, path: Path | None = None
) -> None:
    """
    Solves the example with every method suited to it and prints the results.

    Args:
        ex (BaseExample): Example to solve.
        n (int): Number of interior grid points along each axis.
        plot (bool, optional): Whether to plot the solution (default: True).
        path (Path | None, optional): File where the plot is saved. If None (default),
            the plot is shown instead.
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
        plot_solution(ex, u_appr, path)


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
    parser.add_argument(
        "--save", type=Path, default=None,
        help="Save the plot of the solution to this PNG file instead of showing it.",
    )
    args = parser.parse_args()

    ex = EXAMPLES[args.example]()

    run_demo(ex, args.n, plot=not args.no_plot, path=args.save)


if __name__ == "__main__":
    main()
