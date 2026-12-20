"""
Test problems: distributed-order fractional diffusion equations in 2D.

BaseExample holds the discretization shared by all problems; Example1, Example2 and Example3 are
the numerical examples of the reference paper (Mazza, Serra-Capizzano, Sormani, Numerical Linear
Algebra with Applications, 2024, DOI 10.1002/nla.2536).
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import gamma

from .operators import Operators, Penalization


def _R1(r: np.ndarray) -> np.ndarray:
    """Function R1 of Subsection 5.1 of the paper."""
    return (r**3 - r**2) / np.log(r)


def _R2(r: np.ndarray) -> np.ndarray:
    """Function R2 of Subsection 5.1 of the paper, the derivative of R1."""
    log_r = np.log(r)
    return (3.0 * r**2 - 2.0 * r) / log_r + (r - r**2) / log_r**2


def _R3(r: np.ndarray) -> np.ndarray:
    """Function R3 of Subsection 5.1 of the paper, the derivative of R2."""
    log_r = np.log(r)
    return (6.0 * r - 2.0) / log_r + (3.0 - 5.0 * r) / log_r**2 + 2.0 * (r - 1.0) / log_r**3


def _R(r: np.ndarray) -> np.ndarray:
    """
    Function R of Subsection 5.1 of the paper. The factors 24, 12 and 2 are gamma(5), 2 * gamma(4)
    and gamma(3).
    """
    return 24.0 * _R1(r) - 12.0 * _R2(r) + 2.0 * _R3(r)


def _P(s: np.ndarray, s_end: np.ndarray, c: float) -> np.ndarray:
    """
    Function P of Subsection 5.2 of the paper, for points s in the interval (-s_end, s_end). Q is
    the same function with x and y swapped, and c is the semi-axis of the ellipse along s.
    """
    left = s + s_end    # distances from the two ends of the interval
    right = s_end - s
    term1 = 24.0 * (_R1(left) + _R1(right))
    term2 = -24.0 * s_end * (_R2(left) + _R2(right))
    term3 = 8.0 * s_end**2 * (_R3(left) + _R3(right))
    return (term1 + term2 + term3) / c**4


class BaseExample(ABC):
    """
    Base class of the test problems: time steps, spatial grid and Toeplitz generators.

    An example is created with its time and quadrature parameters, then set_grid(nx, ny) builds
    everything that depends on the spatial grid, and can be called again to change the grid size.
    Subclasses extend set_grid with their operators and initial solution, and define the source
    term _f.

    Attributes:
        domx, domy (tuple): Intervals of the rectangular domain along x and y.
        is_penalized (bool): Whether the physical domain is smaller than the rectangle.
        half_times (np.ndarray): Midpoints of the time steps, where the source term is evaluated.
        X, Y (np.ndarray): Coordinates of the interior grid points, shape (nx, ny).
        bx, by (np.ndarray): First columns of the Toeplitz matrices Bx and By.
        coeff_mat, strang, tau, strang_split, tau_split (LinearOperator): Coefficient matrix and
            preconditioners, see Operators.
        u0 (np.ndarray): Initial solution.
        u_exact (np.ndarray or None): Exact solution at the final time, if known.
    """

    domx: tuple[float, float]
    domy: tuple[float, float]
    is_penalized: bool = False

    def __init__(self, n_steps: int = 10, T: float = 1.0, n_quad: int = 5):
        """
        Sets the time steps and the quadrature rule, which do not depend on the spatial grid. The
        default values are those of the experiments of the paper.

        Args:
            n_steps (int, optional): Number of time steps (default: 10).
            T (float, optional): Final time instant (default: 1.0).
            n_quad (int, optional): Number of quadrature points for the distributed-order integral
                (default: 5).
        """
        self.n_steps = n_steps
        self.T = T
        self.dt = self.T / self.n_steps
        self.half_times = self.dt * (np.arange(self.n_steps) + 0.5)

        # Midpoint rule for the integral over the fractional orders alpha in (1, 2)
        self.n_quad = n_quad
        dalpha = 1.0 / self.n_quad
        self.alpha = 1.0 + dalpha * (np.arange(self.n_quad) + 0.5)
        # The kernel rho(alpha) = -2 * gamma(5 - alpha) * cos(pi * alpha / 2) times the constant
        # -1 / (2 * cos(pi * alpha / 2)) of the Riesz derivative simplifies to gamma(5 - alpha);
        # dt / 2 comes from the time discretization
        self._quad_weights = 0.5 * self.dt * dalpha * gamma(5.0 - self.alpha)

        # Set by the examples that have it, otherwise None
        self.u_exact: np.ndarray | None = None

    def _compute_omega(self, n_max: int) -> np.ndarray:
        """
        Computes the coefficients omega_k of the weighted and shifted Grunwald-Letnikov scheme
        (eq. 3 of the paper) for all quadrature nodes alpha.

        Returns an array of shape (n_quad, n_max + 1), with one row per node. n_max is the largest
        number of grid points along an axis, so the same coefficients serve both Bx and By.
        """
        alpha = self.alpha[:, np.newaxis]   # column: one row per quadrature node
        k = np.arange(1, n_max + 1)

        # Grunwald-Letnikov coefficients: g_0 = 1, g_k = (1 - (alpha + 1) / k) * g_(k-1)
        g = np.hstack((np.ones((self.n_quad, 1)), np.cumprod((k - alpha - 1.0) / k, axis=1)))

        # Weighted and shifted: omega_k = gamma_1 * g_k + gamma_0 * g_(k-1) + gamma_m1 * g_(k-2)
        gamma_1 = (alpha**2 + 3.0 * alpha + 2.0) / 12.0
        gamma_0 = (4.0 - alpha**2) / 6.0
        gamma_m1 = (alpha**2 - 3.0 * alpha + 2.0) / 12.0
        omega = gamma_1 * g
        omega[:, 1:] += gamma_0 * g[:, :-1]
        omega[:, 2:] += gamma_m1 * g[:, :-2]
        return omega

    def _toeplitz_column(self, omega: np.ndarray, n: int, h: float) -> np.ndarray:
        """
        Computes the first column of the symmetric Toeplitz matrix Bx or By, for n grid points with
        step h. Left and right derivatives use the same coefficients, shifted by one point: the
        diagonal is 2*w_1, the next entry w_0 + w_2, and then w_3, w_4, ...
        """
        w = (self._quad_weights / h**self.alpha) @ omega   # sum over the quadrature nodes
        return np.concatenate(([2.0 * w[1], w[0] + w[2]], w[3:n + 1]))

    def set_grid(self, nx: int, ny: int) -> None:
        """
        Sets the spatial grid and the Toeplitz matrices Bx and By that depend on it. The examples
        extend this method with their operators, initial solution and source term.

        Args:
            nx (int): Number of interior grid points along x.
            ny (int): Number of interior grid points along y.
        """
        self.nx = nx
        self.ny = ny
        self.N = nx * ny

        x, hx = np.linspace(*self.domx, nx + 2, retstep=True)
        y, hy = np.linspace(*self.domy, ny + 2, retstep=True)
        self.X, self.Y = np.meshgrid(x[1:-1], y[1:-1], indexing="ij")

        omega = self._compute_omega(max(nx, ny))
        self.bx = self._toeplitz_column(omega, nx, hx)
        self.by = self._toeplitz_column(omega, ny, hy)

    def _set_operators(self, penalization: Penalization | None = None) -> None:
        """
        Creates the matrix operators and preconditioners for the current grid. Without penalization
        the split preconditioners are None.
        """
        ops = Operators(self.bx, self.by, penalization)
        self.coeff_mat = ops.coeff_mat
        self._rhs_mat = ops.rhs_mat
        self.strang = ops.strang
        self.tau = ops.tau
        self.strang_split = ops.strang_split
        self.tau_split = ops.tau_split

    def compute_rhs(self, u_curr: np.ndarray, u_prev: np.ndarray, t: float) -> np.ndarray:
        """
        Computes the right-hand side R @ u_curr + dt * f(u_mid, t) of the linear system.

        The source term is evaluated at the midpoint t of the step, where the solution u_mid is
        not known yet: it is extrapolated from the current solution and the previous one (eq. 6 of
        the paper). At the first step there is no previous solution, so u_prev = u0. This replaces
        the explicit midpoint step of the paper, which is unstable on these grids.
        """
        u_mid = 1.5 * u_curr - 0.5 * u_prev   # extrapolation at the midpoint t of the step
        return self._rhs_mat @ u_curr + self.dt * self._f(u_mid, t)

    @abstractmethod
    def _f(self, u: np.ndarray, t: float) -> np.ndarray:
        """Computes the source term f at time t, for the solution u."""


class Example1(BaseExample):
    """
    Example 1 of the paper: unit square, no penalization, with exact solution
    u(x, y, t) = exp(t) * x^2 * (1 - x)^2 * y^2 * (1 - y)^2.
    """

    domx = (0.0, 1.0)
    domy = (0.0, 1.0)

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx, ny)
        self._set_operators()

        # Initial solution u0 and exact solution u_exact
        px = self.X**2 * (1.0 - self.X)**2
        py = self.Y**2 * (1.0 - self.Y)**2
        self.u0 = (px * py).ravel(order='F')
        self.u_exact = np.exp(self.T) * self.u0

        # Source term at t = 0; f(t) = exp(t) * f0
        Rx = _R(self.X) + _R(1.0 - self.X)
        Ry = _R(self.Y) + _R(1.0 - self.Y)
        f0 = px * py - px * Ry - py * Rx
        self._f0 = f0.ravel(order='F')

    def _f(self, u: np.ndarray, t: float) -> np.ndarray:
        return np.exp(t) * self._f0


class PenalizedBaseExample(BaseExample):
    """
    Base class of the penalized problems (Examples 2 and 3).

    The physical domain is the ellipse (x/a)^2 + (y/b)^2 < 1. The equation is solved on the
    rectangle [-a, a] x [-b, b] that contains it, with a penalization that pushes the solution to
    zero outside the ellipse.
    """

    a = 0.25
    b = 0.25
    domx = (-a, a)
    domy = (-b, b)
    is_penalized = True

    def __init__(self, n_steps: int = 10, T: float = 1.0, n_quad: int = 5, eta: float = 1e-2):
        """
        Args:
            eta (float, optional): Penalization parameter: the smaller it is, the closer to zero
                the solution outside the ellipse (default: 1e-2). The other arguments are those of
                BaseExample.
        """
        super().__init__(n_steps, T, n_quad)
        self.eta = eta

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx, ny)

        ellipse = (self.X / self.a)**2 + (self.Y / self.b)**2 - 1.0   # negative inside the domain
        outside = ellipse >= 0.0
        self.penalization = Penalization(self.eta, self.dt, outside)
        self._set_operators(self.penalization)

        # Initial solution, zero outside the domain
        self.u0 = np.where(outside, 0.0, ellipse**2).ravel(order='F')


class Example2(PenalizedBaseExample):
    """
    Example 2 of the paper: elliptic domain, with exact solution
    u(x, y, t) = exp(-t) * ((x/a)^2 + (y/b)^2 - 1)^2.
    """

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx, ny)
        self.u_exact = np.exp(-self.T) * self.u0

        # Source term at t = 0, zero outside the domain; f(t) = exp(-t) * f0
        inside = ~self.penalization.outside
        x, y = self.X[inside], self.Y[inside]
        x_end = (self.a / self.b) * np.sqrt(self.b**2 - y**2)
        y_end = (self.b / self.a) * np.sqrt(self.a**2 - x**2)
        P_plus_Q = np.zeros_like(self.X)
        P_plus_Q[inside] = _P(x, x_end, self.a) + _P(y, y_end, self.b)
        self._f0 = -self.u0 - P_plus_Q.ravel(order='F')

    def _f(self, u: np.ndarray, t: float) -> np.ndarray:
        return np.exp(-t) * self._f0


class Example3(PenalizedBaseExample):
    """
    Example 3 of the paper: same domain and initial solution as Example 2, with the nonlinear source
    term f(u) = u * (1 - u). The exact solution is not known.
    """

    def __init__(self, n_steps: int = 10, T: float = 0.01, n_quad: int = 5, eta: float = 1e-2):
        """
        The default final time is shorter than in the paper (1.0): there the solution has already
        decayed to zero, and with only 10 steps the scheme cannot follow it.
        """
        super().__init__(n_steps, T, n_quad, eta)

    def _f(self, u: np.ndarray, t: float) -> np.ndarray:
        return u * (1.0 - u)
