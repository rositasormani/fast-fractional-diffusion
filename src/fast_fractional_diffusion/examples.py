"""
Test problems: distributed-order fractional diffusion equations in 2D.

BaseExample holds the discretization shared by all problems; Example1, Example2 and Example3 are
the numerical examples of the reference paper (Mazza, Serra-Capizzano, Sormani, Numerical Linear
Algebra with Applications, 2024, DOI 10.1002/nla.2536).
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np
from scipy.special import gamma

from .operators import Operators, Penalization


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
        u0 (np.ndarray): Initial solution.
        u1 (np.ndarray or None): Explicit approximation of the first time step (Example 3 only).
        u_exact (np.ndarray or None): Exact solution at the final time, if known.
    """

    domx: Tuple[float, float] = (0.0, 1.0)
    domy: Tuple[float, float] = (0.0, 1.0)
    is_penalized: bool = False

    def __init__(self, n_steps: int, T: float, n_quad: int):
        """
        Sets the time steps and the quadrature rule, which do not depend on the spatial grid.

        Args:
            n_steps (int): Number of time steps.
            T (float): Final time instant.
            n_quad (int): Number of quadrature points for the distributed-order integral.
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

        # Set by the examples that have them, otherwise None
        self.u1: Optional[np.ndarray] = None
        self.u_exact: Optional[np.ndarray] = None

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

    def _compute_rhs(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        """Computes the right-hand side vector for the time-stepping iteration."""
        return self._rhs_mat @ u_curr + self.dt * self._f(u_new, u_curr, t)

    @abstractmethod
    def _f(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        """Computes source term vector f."""
        pass

    @staticmethod
    def _R1(r: np.ndarray) -> np.ndarray:
        """Helper function R1 as defined in Subsection 5.1."""
        logr = np.emath.log(r)
        return (r**3 - r**2) / logr

    @staticmethod
    def _R2(r: np.ndarray) -> np.ndarray:
        """Helper function R2 as defined in Subsection 5.1."""
        r2 = r**2
        logr = np.emath.log(r)
        logr2 = logr**2
        return (3.0 * r2 - 2.0 * r) / logr + (r - r2) / logr2

    @staticmethod
    def _R3(r: np.ndarray) -> np.ndarray:
        """Helper function R3 as defined in Subsection 5.1."""
        logr = np.emath.log(r)
        logr2 = logr**2
        logr3 = logr**3
        return (6.0 * r - 2.0) / logr + (3.0 - 5.0 * r) / logr2 + 2.0 * (r - 1.0) / logr3


class Example1(BaseExample):
    """Concrete implementation for Example 1 of the reference paper."""

    domx = (0.0, 1.0)
    domy = (0.0, 1.0)

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx=nx, ny=ny)

        # Linear system setup
        ops = Operators(self.bx, self.by)
        self.coeff_mat = ops.coeff_mat
        self.strang = ops.strang
        self.tau = ops.tau

        # Solutions setup
        X_inv = 1.0 - self.X
        Y_inv = 1.0 - self.Y
        xx2 = (self.X**2) * (X_inv**2)
        yy2 = (self.Y**2) * (Y_inv**2)
        xxyy2 = xx2 * yy2

        self.u0 = xxyy2.ravel(order='F')
        self.u_exact = np.exp(self.T) * self.u0

        # Source term setup
        self._rhs_mat = ops.rhs_mat
        term1 = xx2 * (self._R(self.Y) + self._R(Y_inv))
        term2 = yy2 * (self._R(self.X) + self._R(X_inv))
        self._initial_source_term = (xxyy2 - term1 - term2).ravel(order='F')

    def _f(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        return np.exp(t) * self._initial_source_term

    def _R(self, r: np.ndarray) -> np.ndarray:
        """Helper function R as defined in Subsection 5.1."""
        return 24.0 * self._R1(r) - 12.0 * self._R2(r) + 2.0 * self._R3(r)


class PenalizedBaseExample(BaseExample, ABC):
    """Intermediate class for penalized domain problems (Examples 2 and 3)."""

    a: float = 0.25
    b: float = 0.25
    domx: Tuple[float, float] = (-a, a)
    domy: Tuple[float, float] = (-b, b)
    is_penalized: bool = True

    def __init__(
        self,
        n_steps: int,
        T: float,
        n_quad: int,
        eta: float,
    ) -> None:
        super().__init__(n_steps, T, n_quad)
        self.eta = eta

    def _setup_penalization(self) -> Operators:
        """Sets up domain penalization mask, matrix operators and initial solution."""
        self.domain_equation = (self.X / self.a)**2 + (self.Y / self.b)**2 - 1.0
        outside = self.domain_equation >= 0.0
        self.penalization = Penalization(self.eta, self.dt, outside)

        ops = Operators(self.bx, self.by, self.penalization)
        self.coeff_mat = ops.coeff_mat
        self.strang = ops.strang
        self.tau = ops.tau
        self.strang_split = ops.strang_split
        self.tau_split = ops.tau_split
        self._rhs_mat = ops.rhs_mat

        self.u0 = (self.domain_equation**2).ravel(order='F')
        self.u0[self.penalization.outside_flat] = 0.0
        return ops


class Example2(PenalizedBaseExample):
    """Concrete implementation for Example 2 of the reference paper."""

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx=nx, ny=ny)
        self._setup_penalization()

        self.u_exact = np.exp(-self.T) * self.u0
        self._initial_source_term = -self.u0 - self._P() - self._Q()

    def _f(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        res = np.exp(-t) * self._initial_source_term
        return res.real

    def _P(self) -> np.ndarray:
        """Helper function P(x,y) as defined in Subsection 5.2."""
        XR = (self.a / self.b) * np.emath.sqrt(self.b**2 - self.Y**2)
        XL = -XR
        ZL = self.X - XL
        ZR = XR - self.X

        a4 = self.a**4
        term1 = (24.0 / a4) * (self._R1(ZL) + self._R1(ZR))
        term2 = (24.0 / a4) * (XL * self._R2(ZL) - XR * self._R2(ZR))
        term3 = (8.0 / a4) * ((XL**2) * self._R3(ZL) + (XR**2) * self._R3(ZR))

        res = term1 + term2 + term3
        res[self.penalization.outside] = 0.0
        return res.ravel(order='F')
 
    def _Q(self) -> np.ndarray:
        """Helper function Q(x,y) as defined in Subsection 5.2."""
        YR = (self.b / self.a) * np.emath.sqrt(self.a**2 - self.X**2)
        YL = -YR
        ZL = self.Y - YL
        ZR = YR - self.Y

        b4 = self.b**4
        term1 = (24.0 / b4) * (self._R1(ZL) + self._R1(ZR))
        term2 = (24.0 / b4) * (YL * self._R2(ZL) - YR * self._R2(ZR))
        term3 = (8.0 / b4) * ((YL**2) * self._R3(ZL) + (YR**2) * self._R3(ZR))

        res = term1 + term2 + term3
        res[self.penalization.outside] = 0.0
        return res.ravel(order='F')


class Example3(PenalizedBaseExample):
    """Concrete implementation for Example 3 of the reference paper."""

    def set_grid(self, nx: int, ny: int) -> None:
        super().set_grid(nx=nx, ny=ny)
        ops = self._setup_penalization()

        # Explicit midpoint method to obtain the solution at the first time step 
        F_input = self.u0 + 0.5 * self.dt * (ops._partial_dot(self.u0) + self.u0 * (1.0 - self.u0))
        self.u1 = self.u0 + self.dt * (ops._partial_dot(F_input) + F_input * (1.0 - F_input))

    def _f(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        u_input = 1.5 * u_new - 0.5 * u_curr
        return u_input * (1.0 - u_input)