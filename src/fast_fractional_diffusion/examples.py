"""
Numerical examples and problem setup module.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np
from scipy.special import gamma

from .operators import Operators, Penalization


class BaseExample(ABC):
    """Abstract base class representing a numerical example setup."""

    # Domain defaults (overridden by subclasses if needed)
    domx: Tuple[float, float] = (0.0, 1.0)
    domy: Tuple[float, float] = (0.0, 1.0)

    def __init__(
        self,
        M: int,
        T: float,
        l: int
    ):
        """
        Initializes shared time-dependent and fractional coefficients.

        Args:
            M (int): Number of time grid points.
            T (float): Final time instant.
            l (int): Number of integral discretization grid points.
        """
        # Time mesh configuration
        self.M = M
        self.T = T
        self.dt = self.T / self.M
        self.times = self.dt * np.arange(M)
        self.half_times = self.times + self.dt / 2.0

        # Quadrature mesh configuration
        self.l = l
        self.dalpha = 1.0 / self.l
        self.alpha = 1.0 + self.dalpha * (np.arange(self.l) + 0.5)

        # Spatial grid attributes (initialized via set_example)
        self.n1: int = 0
        self.n2: int = 0
        self.N: int = 0
        self.X: np.ndarray = np.empty((0, 0))
        self.Y: np.ndarray = np.empty((0, 0))
        self.bx: np.ndarray = np.empty(0)
        self.by: np.ndarray = np.empty(0)

        # Problem status flags and arrays  
        self._rhs_mat = None  
        self.is_penalized: bool = False
        self.u0: np.ndarray = np.empty(0)
        self.u1: Optional[np.ndarray] = None
        self.u_exact: Optional[np.ndarray] = None

        self._base_factor = 0.5 * self.dt * self.dalpha * gamma(5.0 - self.alpha)

    def _compute_omega(self, n_max: int) -> np.ndarray:
        """
        Computes the omega coefficients, from which set_example builds the generators of the
        Toeplitz matrices Bx and By, for all quadrature nodes alpha.

        They are recomputed for each grid size instead of once for the largest size: the cost
        is O(l * n_max), negligible compared to the solve.

        Args:
            n_max (int): Largest number of grid points along an axis, max(n1, n2).

        Returns:
            np.ndarray: Array of shape (l, n_max + 1); row j holds the coefficients for alpha[j].
        """
        alpha2 = self.alpha**2
        gamma_1 = (alpha2 + 3.0 * self.alpha + 2.0) / 12.0
        gamma_0 = (4.0 - alpha2) / 6.0
        gamma_m1 = (alpha2 - 3.0 * self.alpha + 2.0) / 12.0

        k_indices = np.arange(1, n_max + 1)
        g_coeffs = (k_indices - self.alpha[:, np.newaxis] - 1.0) / k_indices
        g = np.hstack([np.ones((self.l, 1)), np.cumprod(g_coeffs, axis=1)])

        return (
            gamma_1[:, np.newaxis] * g 
            + gamma_0[:, np.newaxis] * np.pad(g[:, :-1], ((0, 0), (1, 0)))
            + gamma_m1[:, np.newaxis] * np.pad(g[:, :-2], ((0, 0), (2, 0)))
        )

    def set_example(self, n1: int, n2: int) -> None:
        """
        Sets or updates spatial grids and matrix operators for dimensions (n1, n2).

        Args:
            n1 (int): Number of interior grid points along the x direction.
            n2 (int): Number of interior grid points along the y direction.
        """
        # Set the spatial meshes
        self.n1 = n1
        self.n2 = n2
        self.N = n1 * n2

        h1 = (self.domx[1] - self.domx[0]) / (n1 + 1)
        x = self.domx[0] + np.arange(1, n1 + 1) * h1

        h2 = (self.domy[1] - self.domy[0]) / (n2 + 1)
        y = self.domy[0] + np.arange(1, n2 + 1) * h2

        self.X, self.Y = np.meshgrid(x, y, indexing="ij")

        # Compute generators for the Toeplitz matrices Bx and By
        n_max = max(n1, n2)
        omega = self._compute_omega(n_max)

        cx = self._base_factor / (h1**self.alpha)
        vecx = np.sum(omega * cx[:, np.newaxis], axis=0)
        self.bx = np.concatenate(([2.0 * vecx[1], vecx[0] + vecx[2]], vecx[3:n1 + 1]))

        cy = self._base_factor / (h2**self.alpha)
        vecy = np.sum(omega * cy[:, np.newaxis], axis=0)
        self.by = np.concatenate(([2.0 * vecy[1], vecy[0] + vecy[2]], vecy[3:n2 + 1]))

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

    def set_example(self, n1: int, n2: int) -> None:
        super().set_example(n1=n1, n2=n2)

        self.is_penalized = False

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

    def __init__(
        self,
        M: int,
        T: float,
        l: int,
        eta: float,
    ) -> None:
        super().__init__(M, T, l)
        self.eta = eta
        self.is_penalized = True

    def _setup_penalization(self) -> Operators:
        """Sets up domain penalization mask, matrix operators and initial solution."""
        self.domain_equation = (self.X / self.a)**2 + (self.Y / self.b)**2 - 1.0
        self.domain_mask = self.domain_equation < 0.0
        self.pen = Penalization(self.eta, self.dt, self.domain_mask)

        ops = Operators(self.bx, self.by, self.pen)
        self.coeff_mat = ops.coeff_mat
        self.strang = ops.strang
        self.tau = ops.tau
        self.strang_split = ops.strang_split
        self.tau_split = ops.tau_split
        self._rhs_mat = ops.rhs_mat

        self.u0 = (self.domain_equation**2).ravel(order='F')
        self.u0[self.pen.domain_complement_mask_flat] = 0.0
        return ops


class Example2(PenalizedBaseExample):
    """Concrete implementation for Example 2 of the reference paper."""

    def set_example(self, n1: int, n2: int) -> None:
        super().set_example(n1=n1, n2=n2)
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
        res[self.pen.domain_complement_mask] = 0.0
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
        res[self.pen.domain_complement_mask] = 0.0
        return res.ravel(order='F')


class Example3(PenalizedBaseExample):
    """Concrete implementation for Example 3 of the reference paper."""

    def set_example(self, n1: int, n2: int) -> None:
        super().set_example(n1=n1, n2=n2)
        ops = self._setup_penalization()

        # Explicit midpoint method to obtain the solution at the first time step 
        F_input = self.u0 + 0.5 * self.dt * (ops._partial_dot(self.u0) + self.u0 * (1.0 - self.u0))
        self.u1 = self.u0 + self.dt * (ops._partial_dot(F_input) + F_input * (1.0 - F_input))

    def _f(self, u_new: np.ndarray, u_curr: np.ndarray, t: float) -> np.ndarray:
        u_input = 1.5 * u_new - 0.5 * u_curr
        return u_input * (1.0 - u_input)