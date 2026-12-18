"""Plotting utilities."""

import matplotlib.pyplot as plt
import numpy as np

from .examples import BaseExample


def plot_solution(ex: BaseExample, u_appr: np.ndarray):
    """
    Plots 3D surfaces of the approximate and (if available) exact solutions.

    Args:
        ex (BaseExample): The selected example.
        u_appr (np.ndarray): 1D array containing the approximate solution.
    """

    # Approximate solution
    U_appr = u_appr.reshape(ex.X.shape, order='F')

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(ex.X, ex.Y, U_appr, cmap='viridis', edgecolor='none')
    ax1.set_title('Approximate solution')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('u')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)

    # Exact solution
    if ex.u_exact is not None:
        U_exact = ex.u_exact.reshape(ex.X.shape, order='F')
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        surf2 = ax2.plot_surface(ex.X, ex.Y, U_exact, cmap='viridis', edgecolor='none')
        ax2.set_title('Exact solution')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_zlabel('u')
        fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)

    plt.tight_layout()
    plt.show()