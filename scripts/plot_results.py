"""
Writes the tables (Markdown file) and draws the figures (PNG files) of the results saved by
benchmark.py.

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

# Font sizes of the figures, large enough to stay readable when a figure is shrunk to the width
# of a web page
FONTS = {
    "font.size": 12,
    "axes.titlesize": 13,
    "figure.titlesize": 16,
    "legend.fontsize": 12,
    "xtick.labelsize": 11,
}

# Grids shown in the table of total times
TABLE_SIZES = [128, 512, 2048]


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


def markdown_table(df: pd.DataFrame) -> str:
    """
    Returns df as a Markdown table, with the column names as header. The values are written with
    str, so the caller formats the numbers before passing df.
    """
    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, separator, *rows])


def number_examples(table: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces the class names in the column example of table (Example1, ...) with the numbers of the
    examples, under the header Example, which reads better in the tables of RESULTS.md.
    """
    table["example"] = table["example"].str.removeprefix("Example")
    return table.rename(columns={"example": "Example"})


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per example with the headline speed-ups: Strang and Tau over CG on the largest
    grid, and Tau over the dense solver on the largest grid where the dense solver was run. df must
    have the columns speedup_cg and speedup_dense.
    """
    n_max = df["n"].max()
    n_dense = df.loc[df["method"] == "Dense (Cholesky)", "n"].max()

    largest = df[df["n"] == n_max].pivot(index="example", columns="method", values="speedup_cg")
    dense = df[df["n"] == n_dense].pivot(index="example", columns="method", values="speedup_dense")

    table = pd.DataFrame({
        f"Strang vs CG (n = {n_max})": largest["CG + Strang"],
        f"Tau vs CG (n = {n_max})": largest["CG + Tau"],
        f"Tau vs dense (n = {n_dense})": dense["CG + Tau"],
    })
    return number_examples(table.reset_index())


def format_time(seconds: float) -> str:
    """
    Returns a time in seconds as text for a table: two decimals below 10 s, none above, with a
    thousands separator. A missing time (NaN, the method was not run) becomes a dash.
    """
    if pd.isna(seconds):
        return "–"
    if seconds < 10:
        return f"{seconds:.2f}"
    return f"{seconds:,.0f}"


def times_table(df: pd.DataFrame, sizes: list[int]) -> pd.DataFrame:
    """
    Returns the total times of every method on the given grids, formatted as text: one row per
    example and grid, one column per method in the order of STYLES. A dash marks a method that
    was not run.
    """
    data = df[df["n"].isin(sizes)]
    table = data.pivot(index=["example", "n"], columns="method", values="total_time")
    table = table.reindex(columns=list(STYLES))
    table = table.map(format_time)
    return number_examples(table.reset_index())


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
    ax.set_xticks(grids["unknowns"], grids["n"])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("Grid size n (n² unknowns)")
    ax.grid(alpha=0.3)


def plot_figure(
    df: pd.DataFrame, examples: list[int], column: str, title: str, ylabel: str, path: Path
) -> None:
    """
    Draws a figure with one plot per example, side by side, and one legend for all of them on the
    right, and saves it to path.

    Args:
        df (pd.DataFrame): Benchmark results.
        examples (list[int]): Numbers of the examples to plot.
        column (str): Column of df to plot, e.g. "total_time".
        title (str): Title of the figure.
        ylabel (str): Label of the vertical axis.
        path (Path): PNG file to write.
    """
    with plt.rc_context(FONTS):
        fig, axes = plt.subplots(
            1, len(examples), figsize=(15, 4.8), sharey=True, squeeze=False,
            layout="constrained"
        )
        for ax, example in zip(axes.flat, examples):
            plot_methods(ax, df[df["example"] == f"Example{example}"], column)
            ax.set_title(f"Example {example}")
        axes[0, 0].set_ylabel(ylabel)

        # One legend for the whole figure, with the methods of all the plots in the order of STYLES
        handles = {}
        for ax in axes.flat:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)
        labels = [method for method in STYLES if method in handles]
        fig.legend(
            [handles[label] for label in labels], labels, loc="outside right center",
            ncols=1, edgecolor="#cccccc", borderpad=0.6
        )
        fig.suptitle(title, fontweight="bold")
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Write the tables and draw the figures of the benchmark results."
    )
    parser.add_argument(
        "--input", type=Path, default=Path("results/benchmark.csv"),
        help="Input CSV file with benchmark results (default: results/benchmark.csv)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/figures"),
        help="Directory to save the figures (default: results/figures)."
    )
    parser.add_argument(
        "--tables", type=Path, default=Path("results/tables.md"),
        help="File in which to save the tables (default: results/tables.md)."
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    df["speedup_cg"] = speedup(df, "CG")
    df["speedup_dense"] = speedup(df, "Dense (Cholesky)")

    tables = [
        "## Speed-ups",
        markdown_table(summary_table(df).round(1)),
        "## Total time (s)",
        markdown_table(times_table(df, TABLE_SIZES)),
    ]
    args.tables.write_text("\n\n".join(tables) + "\n", encoding="utf-8")

    plot_figure(
        df, [1, 2, 3], "total_time", "Time to run the whole simulation", "Total time (s)",
        args.output_dir / "total_time.png"
    )

    plot_figure(
        df, [1, 2, 3], "iterations", "Average number of iterations per time step", "Iterations",
        args.output_dir / "iterations.png"
    )

    data = df[df["method"].isin(["CG", "CG + Strang", "CG + Tau"])]
    plot_figure(
        data, [1, 2, 3], "speedup_cg", "Speed-up over CG without preconditioner", "Speed-up",
        args.output_dir / "speedup.png"
    )


if __name__ == "__main__":
    main()
