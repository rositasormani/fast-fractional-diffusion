"""
Simulation setup module for numerical experiments.
"""

from typing import Callable, Tuple
from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import cg, LinearOperator

from .examples_setup import BaseExample


class IterationCounter:
  """
  Tracks the number of iterations performed by an iterative solver.
  Designed as a callback for SciPy solvers (CG, GMRES).
  """
  def __init__(self):
    self.iters: int = 0

  def __call__(self, *args, **kwargs):
    self.iters += 1


def run_solver(
  ex: BaseExample,
  M: LinearOperator,
  solver: Callable,
  rtol: float,
  atol: float,
  reps: int = 10,
  **kwargs
) -> Tuple[np.ndarray, float, float]:
  """
  Runs the chosen iterative solver over the time steps for reps repetitions.

  Returns:
    Tuple[np.ndarray, float, float]: Approximate solution at the final time,
    average iterations per time step and average CPU time per time step (s).
  """
  # Initialize the solution
  u_curr = ex.u0.copy()
  if ex.u1 is not None:
    u_new = ex.u1.copy()
  else:
    u_new = None

  # Initialize iterations and CPU counters
  counter = IterationCounter()
  total_iters = 0
  total_time = 0.0

  # Run iterative solver over the time steps
  for i, t in enumerate(ex.half_times):
    b = ex._compute_rhs(u_new, u_curr, t)

    start = perf_counter()

    for _ in range(reps):
      u_new, info = solver(ex.coeff_mat, b, x0=u_curr, maxiter=ex.N, M=M, rtol=rtol, atol=atol, callback=counter, **kwargs)

    total_time += (perf_counter() - start) / reps
    total_iters += counter.iters / reps
    counter.iters = 0

    if info > 0:
      solver_name = "CG" if solver == cg else "GMRES"
      print(f"WARNING: {solver_name} failed to converge at step {i + 1} (t={t}).")

    # Update solution
    u_curr = u_new.copy()
    if ex.is_penalized:
      u_curr[ex.pen.domain_complement_mask_flat] = 0.0

  # Compute average metrics per time step
  iters = total_iters / ex.M
  cpu = total_time / ex.M

  return u_curr, iters, cpu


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

