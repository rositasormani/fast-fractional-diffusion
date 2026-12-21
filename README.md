# Fast solvers for fractional diffusion equations

Python solvers for two-dimensional fractional diffusion equations, accelerated with structured
preconditioners: on a 2048 × 2048 grid, a simulation that takes 3.5 hours with the plain
conjugate gradient method takes 80 seconds.

Fractional diffusion models lead to a large, dense linear system at every time step. This
repository solves them with the conjugate gradient method (CG) and two preconditioners, Strang
and Tau, applied with fast transforms. With the Tau preconditioner the simulation is
**up to 157 times faster** than CG without preconditioner on a 2048 × 2048 grid. A dense direct
solver is slower than both from 32 × 32 on and runs out of memory beyond 128 × 128, where
CG + Tau is already about **100 times faster** than it. The accuracy is the same for all of them.

![Speed-up over CG without preconditioner](results/figures/speedup.png)

The methods come from a paper I co-authored:
[Mazza, Serra-Capizzano, Sormani,
*Numerical Linear Algebra with Applications*, 2024](https://doi.org/10.1002/nla.2536).
The full results, the setup of the measurements and the commands to reproduce them are in
[RESULTS.md](RESULTS.md).

## The problem

Fractional diffusion equations model anomalous diffusion, in which a substance spreads faster
than classical diffusion predicts. The order of the fractional derivatives can be calibrated to
match the observed behaviour. In the distributed-order version solved here, the order is not
fixed but spread over an interval, here between 1 and 2; it has been applied, for instance, to
porous media and groundwater flow.

Fractional derivatives are nonlocal: after discretization on an n × n grid, every point is
coupled with all the points on its row and column. The coefficient matrix of the linear system
solved at each time step is therefore far from sparse: at n = 2048 it would have about 17
billion nonzero entries, 137 GB of memory. It has, however, a Toeplitz structure, which this
code exploits in two ways: it never builds the matrix, computing its products with vectors by
FFT in O(N log N) operations for N = n² unknowns, and it preconditions CG with two
approximations of the matrix, a circulant one (Strang) and one from the Tau algebra (Tau). They
are diagonalized by fast transforms, the FFT and the sine transform, so they can be inverted in
O(N log N) operations too.

## Installation

Python 3.10 or later. From a clone of the repository:

```bash
git clone https://github.com/rositasormani/fast-fractional-diffusion.git
cd fast-fractional-diffusion
pip install -e .
```

The dependencies are NumPy, SciPy, pandas and Matplotlib.

## Usage

### Scripts

| Script | What it does |
| --- | --- |
| `scripts/demo.py` | solves one example on one grid with every iterative method and plots the solution |
| `scripts/benchmark.py` | runs every method on every grid and saves the results to a CSV file |
| `scripts/plot_results.py` | draws the figures and writes the tables of the benchmark results |
| `scripts/convergence.py` | convergence study of Example 1 |
| `scripts/penalization.py` | study of the penalization parameter in Example 2 |

All of them run from the root of the repository and accept `--help`. For instance:

```text
$ python scripts/demo.py --example 2 --n 64 --no-plot
Example2, n = 64:
                      Iterations per step  Time per step (ms)
Method
CG                                   85.4               21.03
CG + Strang                          16.2                7.15
CG + Tau                              6.0                2.88
GMRES + Strang Split                 19.7               10.95
GMRES + Tau Split                     7.0                8.10

Relative 2-norm error: 9.44e-03
```

### As a library

```python
import numpy as np
from scipy.sparse.linalg import cg

from fast_fractional_diffusion import Example1, run_iterative_solver

ex = Example1()          # the parameters of the paper: 10 time steps up to T = 1
ex.set_grid(256, 256)    # 256 x 256 grid points
u, iterations, step_time = run_iterative_solver(ex, ex.tau, cg, rtol=1e-8, atol=0.0, reps=1)

error = np.linalg.norm(u - ex.u_exact) / np.linalg.norm(ex.u_exact)
print(f"{iterations:.1f} iterations and {step_time:.3f} s per time step, error {error:.1e}")
```

## Tests

```bash
pip install -e ".[dev]"
python -m pytest
```

The tests check the fast matrix-vector products and the preconditioners against their explicit
matrices, the iteration counts of the preconditioned methods, and the solutions of the three
examples, including that the dense solver gives the same solution as the iterative ones.
