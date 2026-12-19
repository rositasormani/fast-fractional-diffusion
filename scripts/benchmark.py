"""
Benchmark: solves each example on a range of grid sizes with every method and saves
the results to a CSV file, one row per (example, n, method).

Methods: CG without preconditioner, CG with the Strang and Tau preconditioners, the dense
direct solver and, for the penalized examples (2 and 3), GMRES with the split preconditioners.
The dense solver and unpreconditioned CG are skipped beyond the sizes where they become
infeasible (memory and run time).

Usage (from the repository root):
    python scripts/benchmark.py --sizes 16 32 64
    python scripts/benchmark.py --help
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import BaseExample, Example1, Example2, Example3, run_solver, run_dense_solver


# Fixed parameters, as in the paper
N_STEPS = 10  # Number of time steps
T = 1.0       # Final time
N_QUAD = 5    # Quadrature points for the distributed order
ETA = 1e-2    # Penalty parameter (Examples 2 and 3)
RTOL = 1e-8
ATOL = 0.0

EXAMPLES = {1: Example1, 2: Example2, 3: Example3}

# Largest n for the baselines
DENSE_MAX_N = 128              # the dense matrix takes about 2 GB at n = 128
UNPRECONDITIONED_MAX_N = 512   # to check after the trial run


def reps_for(n: int) -> int:
    if n <= 128:
        return 10
    else:
        return 1


def make_row(
    ex: BaseExample,
    n: int,
    method_name: str,
    u: np.ndarray,
    iters: float,
    setup_time: float,
    step_time: float,
    reps: int
) -> dict:
    """
    Builds the row of results for one method: iterations and times as measured, total
    time = setup + n_steps * time per step, and the relative 2-norm error of the solution u
    (NaN when the example has no exact solution, and iterations NaN for the dense solver).
    """
    if ex.u_exact is not None:
        rel_error = np.linalg.norm(ex.u_exact - u) / np.linalg.norm(ex.u_exact)
    else:
        rel_error = np.nan

    return {
        "example": ex.__class__.__name__,
        "n": n,
        "unknowns": ex.N,
        "method": method_name,
        "iterations": iters,
        "setup_time": setup_time,
        "step_time": step_time,
        "total_time": setup_time + ex.n_steps * step_time,
        "rel_error": rel_error,
        "reps": reps
    }


def benchmark_example(ex: BaseExample, n: int) -> list[dict]:
    """
    Solves the example on an n x n grid with every method and returns one row of results
    per method.

    Setup time: grid and operators (set_grid) for all methods, plus matrix assembly
    and factorization for the dense solver. Total time = setup + n_steps * time per step.
    Unpreconditioned CG and the dense solver are skipped beyond UNPRECONDITIONED_MAX_N
    and DENSE_MAX_N.
    """
    reps = reps_for(n)

    start = perf_counter()
    ex.set_grid(n, n)
    grid_setup_time = perf_counter() - start

    methods = [
        ("CG + Strang", cg, ex.strang, {}),
        ("CG + Tau", cg, ex.tau, {})
    ]
    if ex.is_penalized:
        methods.extend([
            ("GMRES + Strang Split", gmres, ex.strang_split, {"callback_type": "pr_norm"}),
            ("GMRES + Tau Split", gmres, ex.tau_split, {"callback_type": "pr_norm"})
        ])
    if n <= UNPRECONDITIONED_MAX_N:
        methods.insert(0, ("CG", cg, None, {}))

    rows = []
    for name, solver, precond, kwargs in methods:
        u, iters, step_time = run_solver(ex, precond, solver, RTOL, ATOL, reps, **kwargs)
        rows.append(make_row(ex, n, name, u, iters, grid_setup_time, step_time, reps))
    if n <= DENSE_MAX_N:
        u, setup_dense_time, step_dense_time = run_dense_solver(ex, reps)
        rows.append(make_row(ex, n, "Dense (Cholesky)", u, np.nan, grid_setup_time + setup_dense_time, step_dense_time, reps))

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Solves each example on a range of grid sizes with every method and saves the results to a CSV file."
    )
    parser.add_argument(
        "--examples", type=int, choices=[1, 2, 3], nargs="+", default=[1, 2, 3],
        help="Examples to solve (default: [1, 2, 3]).",
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024],
        help="Spatial mesh sizes along each axis (default: [16, 32, 64, 128, 256, 512, 1024]).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark.csv"),
        help="Path to the output CSV file (default: results/benchmark.csv).",
    )
    args = parser.parse_args()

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
            print(f"{ex.__class__.__name__}, n={n}: done in {elapsed:.1f} s")


if __name__ == "__main__":
    main()