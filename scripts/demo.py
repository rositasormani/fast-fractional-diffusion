"""
Demo: solves one example on one n x n grid with every preconditioner suited to it.

Prints, for each preconditioner, the average iterations and CPU time per time step,
then the relative error against the exact solution (Examples 1 and 2 only), and
plots the computed solution.

Usage (from the repository root):
    python scripts/demo.py --example 2 --n 64
    python scripts/demo.py --help

For the comparison across grid sizes and with the unpreconditioned and dense solvers,
see the benchmark script.

Reference:
    Numerical Linear Algebra with Applications (DOI: 10.1002/nla.2536).
"""

import argparse
import pandas as pd
from scipy.linalg import norm
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import BaseExample, Example1, Example2, Example3, run_iterative_solver
from fast_fractional_diffusion.plotting import plot_solution


# Fixed parameters (not exposed on the command line)
N_STEPS = 10  # Number of time steps
T = 1.0       # Final time
N_QUAD = 5    # Quadrature points for the distributed order
ETA = 1e-2    # Penalty parameter (Examples 2 and 3)
RTOL = 1e-8
ATOL = 0.0
REPS = 10

EXAMPLES = {1: Example1, 2: Example2, 3: Example3}


def run_demo(
    ex: BaseExample,
    n: int,
    rtol: float = 1e-08,
    atol: float  = 0.0,
    reps: int = 10,
    plot: bool = True,
):
    """
    Solves the example on an n x n grid with CG and the Strang and Tau preconditioners,
    plus GMRES with the split preconditioners for the penalized examples (2 and 3).
    Prints the average iterations and CPU time per time step for each preconditioner and,
    when the exact solution is known, the relative 2-norm error of the solution.

    Args:
        ex (BaseExample): Example to solve.
        n (int): Number of grid points along each axis (nx = ny = n).
        rtol (float, optional): Relative tolerance for the iterative solvers (default: 1e-08).
        atol (float, optional): Absolute tolerance for the iterative solvers (default: 0.0).
        reps (int, optional): Repetitions of each solve, to get reliable CPU times (default: 10).
        plot (bool, optional): Whether to plot the computed solution (default: True).
    """
    # Set the linear operators
    ex.set_grid(n, n)

    # CG METHOD
    u_appr, iter_S, cpu_S = run_iterative_solver(ex, ex.strang, cg, rtol, atol, reps)
    _, iter_T, cpu_T = run_iterative_solver(ex, ex.tau, cg, rtol, atol, reps)

    results = {
        "Preconditioner": ["Strang", "Tau"],
        "Iterations per step": [iter_S, iter_T],
        "CPU time per step (s)": [cpu_S, cpu_T],
    }

    # GMRES METHOD (only for Examples 2 and 3 where penalization is applied)
    if ex.is_penalized:
        _, iter_Ss, cpu_Ss = run_iterative_solver(ex, ex.strang_split, gmres, rtol, atol, reps)
        _, iter_Ts, cpu_Ts = run_iterative_solver(ex, ex.tau_split, gmres, rtol, atol, reps)

        results["Preconditioner"].extend(["Strang Split", "Tau Split"])
        results["Iterations per step"].extend([iter_Ss, iter_Ts])
        results["CPU time per step (s)"].extend([cpu_Ss, cpu_Ts])

    results_df = pd.DataFrame(results).set_index("Preconditioner")
    print(f"\nIterations and CPU times for {ex.__class__.__name__} with n={n}:")
    print(results_df.to_string())

    # RELATIVE ERROR (only Examples 1 and 2 where the exact solution is known)
    if ex.u_exact is not None:
        rel_error = norm(ex.u_exact - u_appr) / norm(ex.u_exact)
        print(f"\nRelative 2-norm error: {rel_error:.2e}")

    if plot:
        plot_solution(ex, u_appr)


def main():
    parser = argparse.ArgumentParser(
        description="Solve one example with the Strang and Tau preconditioners."
    )
    parser.add_argument(
        "--example", type=int, choices=[1, 2, 3], default=1,
        help="Example to solve (default: 1).",
    )
    parser.add_argument(
        "--n", type=int, default=64,
        help="Spatial mesh size along each axis (default: 64).",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Do not plot the 3D solution.",
    )
    args = parser.parse_args()

    example_class = EXAMPLES[args.example]
    if args.example == 1:
        ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD)
    else:
        ex = example_class(n_steps=N_STEPS, T=T, n_quad=N_QUAD, eta=ETA)

    run_demo(
        ex=ex,
        n=args.n,
        rtol=RTOL,
        atol=ATOL,
        reps=REPS,
        plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
