"""
Penalization study: iterations and error of Example 2 when the penalization parameter eta
decreases.

A smaller eta makes the solution closer to zero outside the domain, so the error decreases until
the discretization error dominates. It also makes the coefficient matrix harder to precondition:
the Strang and Tau preconditioners need more and more iterations, while the split preconditioners
stay lower. Prints a table; it takes about 30 seconds.

Usage (from the repository root):
    python scripts/penalization.py
    python scripts/penalization.py --help
"""

import argparse

import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion import Example2, run_iterative_solver


ETAS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]   # Penalization parameters to compare
N = 128                                 # Grid points along each axis
RTOL = 1e-8                             # The same tolerance as in the benchmark


def penalization_study(etas: list[float], n: int) -> pd.DataFrame:
    """
    Solves Example 2 on an n x n grid for each penalization parameter in etas, with every iterative
    method. Returns one row per eta, with the mean number of iterations per time step of each
    method and the relative error, which is the same for all the methods.
    """
    rows = []
    for eta in etas:
        ex = Example2(eta=eta)
        ex.set_grid(n, n)
        methods = [
            ("CG", cg, None),
            ("CG + Strang", cg, ex.strang),
            ("CG + Tau", cg, ex.tau),
            ("GMRES + Strang Split", gmres, ex.strang_split),
            ("GMRES + Tau Split", gmres, ex.tau_split),
        ]

        row = {"eta": eta}
        for name, solver, preconditioner in methods:
            u, iterations, _ = run_iterative_solver(ex, preconditioner, solver, RTOL, 0.0, reps=1)
            row[name] = iterations
        row["error"] = np.linalg.norm(ex.u_exact - u) / np.linalg.norm(ex.u_exact)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Study the effect of penalization in Example 2.")
    parser.parse_args()

    df = penalization_study(ETAS, N)
    print(df.to_string(
        index=False,
        formatters={"eta": "{:.0e}".format, "error": "{:.1e}".format},
    ))


if __name__ == "__main__":
    main()