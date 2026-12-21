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
