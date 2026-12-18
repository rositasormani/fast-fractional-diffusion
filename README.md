## Algebra preconditionings for 2D Riesz distributed-order space-fractional diffusion equations on convex domains

**In short:** fractional diffusion models lead to large, dense linear systems that must be solved at every time step. This project compares two ways of speeding up their iterative solution (Strang circulant and Tau preconditioners), measuring iterations, CPU time and accuracy. With the Tau preconditioner the number of iterations stays almost constant as the grid is refined, while with the Strang preconditioner it keeps growing. The code is a Python port of the MATLAB experiments of a published paper and reproduces its results (see [Reproducibility](#reproducibility)).

This repository contains the Python implementation for benchmarking Strang circulant and Tau preconditioners applied to Krylov subspace solvers (CG and GMRES) for solving 2D time-dependent Riesz distributed-order space-fractional diffusion equations on convex domains.

This implementation replicates and validates the numerical experiments presented in:
> **Algebra preconditionings for 2D Riesz distributed-order space-fractional diffusion equations on convex domains**  
> Mariarosa Mazza, Stefano Serra-Capizzano, Rosita Luisa Sormani  
> *Numerical Linear Algebra with Applications*, 31(3), e2536 (2024).  
> DOI: [10.1002/nla.2536](https://doi.org/10.1002/nla.2536)

The repository includes three numerical test cases corresponding to Section 5 of the reference paper.

## Installation & Requirements

Requires Python 3.10+ and the scientific packages listed in `requirements.txt` (tested with Python 3.14):

```bash
pip install -r requirements.txt
```

## Usage

Execute the main script directly from the terminal:

```bash
python src/main.py
```

### Example selection
To select which example to run, open `main.py` and uncomment the example instance you wish to execute in the `if __name__ == "__main__":` block, while keeping the others commented out:

```python
# SELECT EXAMPLE
ex = Example1(nx, ny, time_steps, final_time, quadrature_points)
# ex = Example2(nx, ny, time_steps, final_time, quadrature_points, eta=eta)
# ex = Example3(nx, ny, time_steps, final_time, quadrature_points, eta=eta)
```

The spatial grid sizes are set in `main.py` (`nx = [2**x for x in range(4, 7)]`, i.e. n1 = n2 = 16, 32, 64); a single integer also works.

### Sample output
With the default settings, Example 1 prints tabular outputs for iteration counts, CPU execution times and relative 2-norm errors, followed by a 3D visualization (CPU times depend on the machine):

```text
=== Iteration counts: ===
          Strang  Tau
(n1, n2)             
(16, 16)     8.0  5.0
(32, 32)     9.7  5.0
(64, 64)    12.1  5.0

=== CPU execution times (s) ===
            Strang       Tau
(n1, n2)                    
(16, 16)  0.002555  0.001737
(32, 32)  0.003525  0.002173
(64, 64)  0.015407  0.006756

=== Relative 2-norm errors ===
             Error
(n1, n2)          
(16, 16)  0.010501
(32, 32)  0.000949
(64, 64)  0.002404
```

## Reproducibility

Average number of PCG iterations per time step for Example 1 (tolerance $10^{-8}$, $l = 5$, $\Delta t = 0.1$), compared with Table 1 of the reference paper:

| n1 = n2 | Strang (paper) | Strang (this code) | Tau (paper) | Tau (this code) |
|--------:|---------------:|-------------------:|------------:|----------------:|
| 16      | 8.00           | 8.0                | 5.00        | 5.0             |
| 32      | 9.70           | 9.7                | 5.00        | 5.0             |
| 64      | 12.10          | 12.1               | 6.00        | 5.0             |
| 128     | 14.90          | 14.9               | 6.00        | 5.9             |

The Strang iteration counts match the paper exactly. The Tau counts agree within one iteration: at n = 64 this code needs 5 iterations at every time step, while the paper reports 6. The cause has not been investigated yet; a possible one is the different stopping criteria of SciPy's `cg` and MATLAB's `pcg`. CPU times are not compared, since they depend on hardware and language.

## Repository structure

```text
.
├── docs
|    └── DistributedFDE.pdf     # The reference paper
├── src
|    ├── main.py                # Entry point
|    ├── solvers.py    # Iterative solver wrapper and 3D plotting
|    └── examples.py      # Core math operators and example definitions
├── requirements.txt            # Tested package versions
├── LICENSE                     # MIT License
└── README.md                   # Project documentation


```

### Module breakdown

**`main.py`**:
* Sets benchmark parameters.
* Calls `benchmark_preconditioners()` to evaluate convergence rates (average number of iterations per time step), execution time (CPU seconds) and relative 2-norm errors.
* Outputs pandas DataFrames and displays 3D surface comparisons.

**`solvers.py`**:
* `IterationCounter`: Tracks iteration counts for SciPy iterative solvers.
* `run_solver()`: Manages time-stepping, executes solvers (`cg`, `gmres`) and returns average iterations and CPU times over multiple repetitions (`reps`).
* `plot_solution()`: Generates 3D Matplotlib surface plots of the approximate solution and, when available, the exact solution.

**`examples.py`**:
* `Penalization`: Dataclass handling domain geometry masks and penalization parameters.
* `Operators`: SciPy `LinearOperator` wrappers for fast Toeplitz matrix-vector products (via circulant embedding and FFT) and preconditioner applications (via 2D FFT for Strang circulant preconditioner and via 2D DST-I for Tau preconditioners).
* `BaseExample`: Abstract base class setting up temporal grids, quadrature grids ($\alpha$), and weights ($\omega$).
* `Example1`, `Example2`, `Example3`: Concrete implementations of numerical tests.

## License and citation
This project is open-source and released under the MIT License (see `LICENSE`).

For questions, bug reports, or research collaboration: rositaluisa.sormani@uninsubria.it

If you use this code in your research or project, please cite the original publication:

```bibtex
@article{MazzaSerraCapizzanoSormani2024,
  author  = {Mazza, Mariarosa and Serra-Capizzano, Stefano and Sormani, Rosita Luisa},
  title   = {Algebra preconditionings for 2D Riesz distributed-order space-fractional diffusion equations on convex domains},
  journal = {Numerical Linear Algebra with Applications},
  volume  = {31},
  number  = {3},
  pages   = {e2536},
  doi     = {10.1002/nla.2536},
  year    = {2024}
}

```