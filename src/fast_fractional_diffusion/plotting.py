"""3D plots of the solutions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .examples import BaseExample


def plot_solution(
    ex: BaseExample, u_appr: np.ndarray, path: Path | None = None
) -> None:
    """
    Plots the approximate solution and, if known, the exact one as 3D surfaces.

    The figure is shown on screen, or saved to a file if a path is given.

    Args:
        ex (BaseExample): Example that was solved, with its grid.
        u_appr (np.ndarray): Approximate solution at the final time, as a vector.
        path (Path | None): File where the figure is saved. If None (default),
            the figure is shown instead.
    """
    solutions = {"Approximate solution": u_appr}
    if ex.u_exact is not None:
        solutions["Exact solution"] = ex.u_exact

    n_plots = len(solutions)
    fig, axes = plt.subplots(
        1, n_plots, figsize=(6 * n_plots, 5), squeeze=False,
        subplot_kw={"projection": "3d"}, layout="constrained"
    )
    for ax, (title, u) in zip(axes.flat, solutions.items()):
        U = u.reshape(ex.X.shape, order='F')
        surface = ax.plot_surface(ex.X, ex.Y, U, cmap="viridis")
        ax.set(title=title, xlabel="x", ylabel="y", zlabel="u")
        fig.colorbar(surface, ax=ax, shrink=0.5, aspect=5, pad=0.12)
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
    else:
        plt.show()
