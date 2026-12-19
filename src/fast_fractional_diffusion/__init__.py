"""Fast solvers for 2D Riesz distributed-order space-fractional diffusion equations."""

from .examples import BaseExample, Example1, Example2, Example3
from .operators import Operators, Penalization
from .solvers import run_iterative_solver, run_dense_solver

__all__ = [
    "BaseExample",
    "Example1",
    "Example2",
    "Example3",
    "Operators",
    "Penalization",
    "run_iterative_solver",
    "run_dense_solver",
]
