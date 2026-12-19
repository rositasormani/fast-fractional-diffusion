"""
Plots the benchmark results saved by scripts/benchmark.py and saves the figures as PNG files.

Usage (from the repository root):
  python scripts/plot_results.py
  python scripts/plot_results.py --help
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Style of each method, the same in every figure: the color identifies the preconditioner,
# the line the solver (solid = CG, dashed = GMRES)
STYLES = {
    "CG": {"color": "#00b894", "marker": "s"},
    "CG + Strang": {"color": "#f47230", "marker": "^"},
    "CG + Tau": {"color": "#257de0", "marker": "o", "linewidth": 3},
    "GMRES + Strang Split": {"color": "#f47230", "marker": "^", "linestyle": "--", "markerfacecolor": "white"},
    "GMRES + Tau Split": {"color": "#257de0", "marker": "o", "linestyle": "--", "markerfacecolor": "white"},
    "Dense (Cholesky)": {"color": "#444444", "marker": "D"},
}


def plot_methods(ax: plt.Axes, df: pd.DataFrame, column: str) -> None:
    """
    Draws one line per method on ax: the given column of df against the number of unknowns.
    """
    for method, style in STYLES.items():
        data = df[df["method"] == method]
        data = data.dropna(subset=[column])  # the dense solver has no iterations
        if data.empty:
            continue
        ax.plot(data["unknowns"], data[column], label=method, **style)

    ax.set_xscale("log")
    ax.set_xlabel("Unknowns (n²)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")


def plot_total_time(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Main figure: total simulation time of each method for Example 1.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_methods(ax, df[df["example"] == "Example1"], "total_time")

    ax.set_yscale("log")
    ax.set_ylabel("Total time (s)")
    ax.set_title("Time to run the whole simulation (Example 1)")

    fig.savefig(output_dir / "total_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_iterations(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Average iterations per time step of each iterative method for Example 1.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_methods(ax, df[df["example"] == "Example1"], "iterations")

    ax.set_yscale("log")
    ax.set_ylabel("Iterations")
    ax.set_title("Average number of iterations per time step (Example 1)")

    fig.savefig(output_dir / "iterations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_penalized_examples(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Total simulation time of each method for the penalized examples (2 and 3), side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, example in zip(axes, ["Example2", "Example3"]):
        plot_methods(ax, df[df["example"] == example], "total_time")

        ax.set_yscale("log")
        ax.set_title(f"Time to run the whole simulation ({example.replace('Example', 'Example ')})")

    axes[0].set_ylabel("Total time (s)")
    fig.savefig(output_dir / "total_time_penalized.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plots the benchmark results.")
    parser.add_argument(
        "--input", type=Path, default=Path("results/benchmark.csv"),
        help="Input CSV file with benchmark results (default: results/benchmark.csv)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/figures"),
        help="Directory to save the figures (default: results/figures)."
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    plot_total_time(df, args.output_dir)
    plot_iterations(df, args.output_dir)
    plot_penalized_examples(df, args.output_dir)


if __name__ == "__main__":
    main()