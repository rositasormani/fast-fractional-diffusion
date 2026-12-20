"""
Prints the speed-ups and draws the figures (PNG files) of the results saved by benchmark.py.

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
    "GMRES + Strang Split": {
        "color": "#f47230", "marker": "^", "linestyle": "--", "markerfacecolor": "white"
    },
    "GMRES + Tau Split": {
        "color": "#257de0", "marker": "o", "linestyle": "--", "markerfacecolor": "white"
    },
    "Dense (Cholesky)": {"color": "#444444", "marker": "D"},
}


def speedup(df: pd.DataFrame, reference: str) -> pd.Series:
    """
    Returns the speed-up of each row of df over the reference method: the total time of the
    reference, on the same example and grid, divided by the total time of the row. It is NaN where
    the reference was not run.
    """
    # Times of the reference method: one row per example and grid
    ref = df.loc[df["method"] == reference, ["example", "n", "total_time"]]
    merged = df.merge(ref, on=["example", "n"], how="left", suffixes=("", "_ref"))
    return merged["total_time_ref"] / merged["total_time"]


def plot_methods(ax: plt.Axes, df: pd.DataFrame, column: str) -> None:
    """Draws on ax one line per method: the given column of df against the number of unknowns."""
    for method, style in STYLES.items():
        # The dense solver has no iterations: its line is skipped in that figure
        data = df[df["method"] == method].dropna(subset=[column])
        if data.empty:
            continue
        ax.plot(data["unknowns"], data[column], label=method, **style)

    ax.set_xscale("log")
    ax.set_yscale("log")
    grids = df[["n", "unknowns"]].drop_duplicates()
    ax.set_xticks(grids["unknowns"], [f"{n}²" for n in grids["n"]])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("Number of unknowns")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")


def plot_figure(
    df: pd.DataFrame, examples: list[int], column: str, title: str, ylabel: str, path: Path
) -> None:
    """
    Draws a figure with one plot per example, side by side, and saves it to path.

    Args:
        df (pd.DataFrame): Benchmark results.
        examples (list[int]): Numbers of the examples to plot.
        column (str): Column of df to plot, e.g. "total_time".
        title (str): Title of the figure.
        ylabel (str): Label of the vertical axis.
        path (Path): PNG file to write.
    """
    n_plots = len(examples)
    fig, axes = plt.subplots(
        1, n_plots, figsize=(1 + 6.5 * n_plots, 5), sharey=True, squeeze=False,
        layout="constrained"
    )
    for ax, example in zip(axes.flat, examples):
        plot_methods(ax, df[df["example"] == f"Example{example}"], column)
        ax.set_title(f"Example {example}")
    axes[0, 0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw the figures of the benchmark results.")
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
    df["speedup_cg"] = speedup(df, "CG")
    df["speedup_dense"] = speedup(df, "Dense (Cholesky)")

    table = df[df["method"].isin(["CG + Strang", "CG + Tau"])]
    columns = ["example", "n", "method", "speedup_cg", "speedup_dense"]
    print(table[columns].round(1).to_string(index=False))

    plot_figure(
        df, [1], "total_time", "Time to run the whole simulation", "Total time (s)",
        args.output_dir / "total_time.png"
    )
    
    plot_figure(
        df, [1], "iterations", "Average number of iterations per time step", "Iterations",
        args.output_dir / "iterations.png"
    )

    plot_figure(
        df, [2, 3], "total_time", "Time to run the whole simulation", "Total time (s)",
        args.output_dir / "total_time_penalized.png"
    )

    # Grids without the reference (CG is not run on the largest one) are left out
    data = df[df["method"].isin(["CG", "CG + Strang", "CG + Tau"])].dropna(subset=["speedup_cg"])
    plot_figure(
        data, [1, 2, 3], "speedup_cg", "Speed-up over CG without preconditioner", "Speed-up",
        args.output_dir / "speedup.png"
    )


if __name__ == "__main__":
    main()
