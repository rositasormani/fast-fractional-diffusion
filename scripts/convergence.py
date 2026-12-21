"""
Convergence study: error of Example 1 when the discretization is refined.

Grid points, time steps and quadrature points are doubled together, because each of them adds its
own error: refining only one would leave the others unchanged. The scheme has order 2 in all of
them, so the error should be divided by 4 each time. Prints a table and saves a figure.

Usage (from the repository root):
    python scripts/convergence.py
    python scripts/convergence.py --help
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg

from fast_fractional_diffusion import Example1, run_iterative_solver

# Same font sizes as the figures of the benchmark (plot_results.py, in this folder)
from plot_results import FONTS


SIZES = [16, 32, 64, 128, 256]   # Grid points along each axis
RTOL = 1e-10                     # Well below the discretization errors


def convergence_study(sizes: list[int]) -> pd.DataFrame:
    """
    Solves Example 1 for each n in sizes, with time steps and quadrature points proportional to n.
    Returns one row per n, with the relative error and the observed order of convergence: the base-2
    logarithm of the ratio between the previous error and the current one (n must double each time).
    """
    rows = []
    for n in sizes:
        n_steps = n_quad = 5 * n // 16
        ex = Example1(n_steps=n_steps, n_quad=n_quad)
        ex.set_grid(n, n)
        u, _, _ = run_iterative_solver(ex, ex.tau, cg, RTOL, atol=0.0, reps=1)
        error = np.linalg.norm(u - ex.u_exact) / np.linalg.norm(ex.u_exact)
        rows.append({"n": n, "n_steps": n_steps, "n_quad": n_quad, "error": error})

    df = pd.DataFrame(rows)
    df["order"] = np.log2(df["error"].shift() / df["error"])
    return df


def plot_convergence(df: pd.DataFrame, path: Path) -> None:
    """Draws the errors in df against n, with a reference line of order 2, and saves it to path."""
    with plt.rc_context(FONTS):
        fig, ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
        ax.plot(
            df["n"], df["error"], marker="o", linewidth=3, color="#257de0", label="Relative error"
        )

        # Reference line: an error that decreases as 1 / n^2
        reference = 0.5 * df["error"][0] * (df["n"][0] / df["n"])**2
        ax.plot(df["n"], reference, linestyle="--", color="#444444", label="Order 2")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(df["n"], df["n"])
        ax.set_xticks([], minor=True)
        ax.set_xlabel("Grid size n (n² unknowns)")
        ax.set_ylabel("Relative 2-norm error")
        ax.set_title("Grid, time steps and quadrature refined together")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.suptitle("Convergence of Example 1", fontweight="bold")
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Study the convergence of Example 1.")
    parser.add_argument(
        "--output", type=Path, default=Path("results/figures/convergence.png"),
        help="PNG file of the figure (default: results/figures/convergence.png).",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    df = convergence_study(SIZES)
    print(df.to_string(index=False))
    plot_convergence(df, args.output)


if __name__ == "__main__":
    main()
