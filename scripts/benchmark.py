"""
Benchmark: solves each example on a range of grid sizes with every method and saves the results to
a CSV file, one row per (example, n, method).

The methods are CG without preconditioner, CG with the Strang and Tau preconditioners, a dense
direct solver and, for the penalized Examples 2 and 3, GMRES with the split preconditioners.
Unpreconditioned CG and the dense solver are skipped on the largest grids, where they take too much
time or memory.

Usage (from the repository root):
    python scripts/benchmark.py --sizes 16 32 64 --output results/trial.csv
    python scripts/benchmark.py --help
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import (
    BaseExample, Example1, Example2, Example3, run_dense_solver, run_iterative_solver
)


# Parameters of the experiments of the paper
N_STEPS = 10  # Number of time steps
T = 1.0       # Final time
N_QUAD = 5    # Quadrature points for the distributed order
ETA = 1e-2    # Penalization parameter (Examples 2 and 3)
RTOL = 1e-8   # Relative tolerance of the iterative solvers
ATOL = 0.0    # Absolute tolerance of the iterative solvers

EXAMPLES = {1: Example1, 2: Example2, 3: Example3}

# Largest n for the baselines
DENSE_MAX_N = 128              # the dense matrix takes about 2 GB at n = 128
UNPRECONDITIONED_MAX_N = 512   # at n = 1024 it would take more than one hour


def reps_for(n: int) -> int:
    """Repetitions of each solve: short solves need more of them to get reliable times."""
    return 10 if n <= 128 else 1


def make_row(
    ex: BaseExample,
    n: int,
    method: str,
    u: np.ndarray,
    iterations: float,
    setup_time: float,
    step_time: float,
    reps: int
) -> dict:
    """
    Builds the row of results of one method. Times are in seconds. iterations is NaN for the dense
    solver, and the relative error is NaN when the exact solution is not known.
    """
    if ex.u_exact is not None:
        rel_error = np.linalg.norm(ex.u_exact - u) / np.linalg.norm(ex.u_exact)
    else:
        rel_error = np.nan

    return {
        "example": type(ex).__name__,
        "n": n,
        "unknowns": ex.N,
        "method": method,
        "iterations": iterations,
        "setup_time": setup_time,
        "step_time": step_time,
        "total_time": setup_time + ex.n_steps * step_time,
        "rel_error": rel_error,
        "reps": reps
    }


def benchmark_example(ex: BaseExample, n: int) -> list[dict]:
    """
    Solves the example on an n x n grid with every method and returns one row of results each.

    The setup time is that of the grid and the operators, the same for all the iterative methods;
    the dense solver adds the assembly and factorization of its matrix. The total time is the setup
    time plus n_steps times the time per step.
    """
    reps = reps_for(n)

    start = perf_counter()
    ex.set_grid(n, n)
    grid_setup_time = perf_counter() - start

    methods = []
    if n <= UNPRECONDITIONED_MAX_N:
        methods.append(("CG", cg, None))
    methods += [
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
        u, iterations, step_time = run_iterative_solver(
            ex, preconditioner, solver, RTOL, ATOL, reps
        )
        rows.append(make_row(ex, n, name, u, iterations, grid_setup_time, step_time, reps))
    if n <= DENSE_MAX_N:
        u, dense_setup_time, step_time = run_dense_solver(ex, reps)
        setup_time = grid_setup_time + dense_setup_time
        rows.append(make_row(ex, n, "Dense (Cholesky)", u, np.nan, setup_time, step_time, reps))

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Solve the examples with every method and save the results to a CSV file."
    )
    parser.add_argument(
        "--examples", type=int, choices=[1, 2, 3], nargs="+", default=[1, 2, 3],
        help="Examples to solve (default: all).",
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024],
        help="Numbers of grid points along each axis (default: powers of 2 from 16 to 1024).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark.csv"),
        help="Path to the output CSV file (default: results/benchmark.csv).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace the output file if it already exists.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists: change --output or add --overwrite.")

    # Start from an empty output file: results are appended after each (example, n)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)

    # Warm-up run, not saved: the first calls pay one-off costs (library loading, memory
    # allocation). Example 2 uses all three solver types (CG, GMRES and Cholesky).
    benchmark_example(Example2(n_steps=N_STEPS, T=T, n_quad=N_QUAD, eta=ETA), 16)

    for example in args.examples:
        example_class = EXAMPLES[example]
        if example == 1:
            ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD)
        else:
            ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD, eta=ETA)

        for n in args.sizes:
            start = perf_counter()
            rows = benchmark_example(ex, n)
            elapsed = perf_counter() - start

            # Append the rows; write the header only if the file does not exist yet
            pd.DataFrame(rows).to_csv(
                args.output, mode="a", header=not args.output.exists(), index=False
            )
            print(f"{type(ex).__name__}, n={n}: done in {elapsed:.1f} s")


if __name__ == "__main__":
    main()
