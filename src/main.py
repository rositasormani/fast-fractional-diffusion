"""
Main script to benchmark Strang and Tau preconditioners for CG and GMRES solvers
applied to time-dependent Fractional Differential Equations (FDEs).

Evaluates:
  - Convergence rates (average iterations per time step)
  - Computational efficiency (CPU execution times)
  - Numerical accuracy (relative 2-norm error against the exact solution, when available)

Reference:
  Numerical Linear Algebra with Applications (DOI: 10.1002/nla.2536).
"""

from typing import Sequence
import pandas as pd
from scipy.linalg import norm
from scipy.sparse.linalg import cg, gmres

from fast_fractional_diffusion.examples import BaseExample, Example1, Example2, Example3
from fast_fractional_diffusion.solvers import run_solver
from fast_fractional_diffusion.plotting import plot_solution


def benchmark_preconditioners(
  ex: BaseExample,
  x_mesh_sizes: Sequence[int] | int,
  y_mesh_sizes: Sequence[int] | int,
  rtol: float = 1e-08,
  atol: float  = 0.0,
  reps: int = 10
):
  """
  - Benchmarks convergence rates, CPU execution times and numerical error for the
  given example setup;
  - Plots the approximate solution against the exact solution (if available).

  Args:
    ex (BaseExample): Initialized BaseExample class instance.
    x_mesh_sizes (Sequence[int] | int): List of spatial grid sizes along the x axis (n1).
    y_mesh_sizes (Sequence[int] | int): List of spatial grid sizes along the y axis (n2).
    rtol (float, optional): Relative tolerance for iterative solvers (default: 1e-08).
    atol (float, optional): Absolute tolerance for iterative solvers (default: 0.0).
    reps (int, optional): Number of repetitions for CPU time benchmarking (default: 10).
  """
  iterations_records = []
  cpu_records = []
  error_records = []

  if type(x_mesh_sizes) == int:
    x_mesh_sizes = [x_mesh_sizes]
  if type(y_mesh_sizes) == int:
    y_mesh_sizes = [y_mesh_sizes]

  for n1, n2 in zip(x_mesh_sizes, y_mesh_sizes):
    # Set or update the linear operators for current mesh size
    ex.set_example(n1, n2)

    # CG METHOD
    u_appr, iter_S, cpu_S = run_solver(ex, ex.strang, cg, rtol, atol, reps)
    _, iter_T, cpu_T = run_solver(ex, ex.tau, cg, rtol, atol, reps)

    iter_row = {"(n1, n2)": (n1, n2), "Strang": iter_S, "Tau": iter_T}
    cpu_row = {"(n1, n2)": (n1, n2), "Strang": cpu_S, "Tau": cpu_T}

    # GMRES METHOD (only for Examples 2 and 3 where penalization is applied)
    if ex.is_penalized:
      _, iter_Ss, cpu_Ss = run_solver(ex, ex.strang_split, gmres, rtol, atol, reps, callback_type='pr_norm')
      _, iter_Ts, cpu_Ts = run_solver(ex, ex.tau_split, gmres, rtol, atol, reps, callback_type='pr_norm')

      iter_row.update({"Strang-split": iter_Ss, "Tau-split": iter_Ts})
      cpu_row.update({"Strang-split": cpu_Ss, "Tau-split": cpu_Ts})

    iterations_records.append(iter_row)
    cpu_records.append(cpu_row)

    # RELATIVE ERROR (only Examples 1 and 2 where the exact solution is known)
    if ex.u_exact is not None:
      rel_error = norm(ex.u_exact - u_appr) / norm(ex.u_exact)
      error_records.append({"(n1, n2)": (n1, n2), "Error": rel_error})

  # DISPLAY RESULTS
  df_iter = pd.DataFrame(iterations_records).set_index("(n1, n2)")
  df_cpu = pd.DataFrame(cpu_records).set_index("(n1, n2)")

  print("\n=== Iteration counts: ===")
  print(df_iter.to_string())

  print("\n=== CPU execution times (s) ===")
  print(df_cpu.to_string())

  if ex.u_exact is not None:
    df_err = pd.DataFrame(error_records).set_index("(n1, n2)")
    print("\n=== Relative 2-norm errors ===")
    print(df_err.to_string())

  plot_solution(ex, u_appr)


if __name__ == "__main__":
  # CONFIGURE PARAMETERS
  time_steps = 10          # M: Number of points in time grid
  final_time = 1.0         # T: Final time instant
  quadrature_points = 5    # l: Points in integration grid
  eta = 1e-02              # Penalty parameter (for Examples 2 and 3)

  # Solver tolerances
  rtol = 1e-08
  atol = 0.0
  reps = 10

  # Spatial mesh sizes (change as you wish)
  nx = [2**x for x in range(4, 7)]  # n1 = 16, 32, 64 (or a single int, e.g. 50)
  ny = nx

  # SELECT EXAMPLE
  ex = Example1(nx, ny, time_steps, final_time, quadrature_points)
  # ex = Example2(nx, ny, time_steps, final_time, quadrature_points, eta=eta)
  # ex = Example3(nx, ny, time_steps, final_time, quadrature_points, eta=eta)

  # --- RUN BENCHMARK ---
  benchmark_preconditioners(
    ex=ex,
    x_mesh_sizes=nx,
    y_mesh_sizes=ny,
    rtol=rtol,
    atol=atol,
    reps=reps,
  )