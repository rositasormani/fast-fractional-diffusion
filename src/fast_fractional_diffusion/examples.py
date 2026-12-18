"""
Numerical examples and problem setup module.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import numpy.typing as npt
from scipy.fft import fft, ifft, fft2, ifft2, dst, dstn, idstn
from scipy.sparse.linalg import LinearOperator
from scipy.special import gamma


@dataclass
class Penalization:
  """
  Dataclass holding domain penalization parameters and masks.
  
  Attributes:
    eta (float): Penalization parameter.
    dt (float): Time step size.
    domain_mask (np.ndarray): Boolean array of shape (n1, n2) where True 
                              indicates the physical domain.
  """
  eta: float
  dt: float
  domain_mask: np.ndarray

  def __post_init__(self):
    # We assume domain_mask is 2D: shape (n1, n2)
    self.domain_complement_mask = ~self.domain_mask
    self.domain_complement_mask_flat = self.domain_complement_mask.ravel(order='F')
    self.constant = self.dt / (2.0 * self.eta)
    # The diagonal of the penalization matrix, flattened for 1D array operations
    self.diag = self.constant * self.domain_complement_mask_flat


class Operators:
  """
  Represents the matrix operators and preconditioners in the linear systems.
  """
  def __init__(self, bx: npt.ArrayLike, by: npt.ArrayLike, pen: Optional[Penalization] = None):
    """
    Initializes the linear system matrices and preconditioners.
    
    Args:
      bx (array_like): 1D array with the first column of the Toeplitz matrix Bx.
      by (array_like): 1D array with the first column of the Toeplitz matrix By.
      pen (Penalization, optional): Configuration for domain penalization. Defaults to None.
    """
    self.bx = np.asarray(bx)
    if self.bx.ndim != 1:
      raise ValueError("bx must be a 1D array.")
    self.n1 = len(self.bx)

    self.by = np.asarray(by)
    if self.by.ndim != 1:
      raise ValueError("by must be a 1D array.")
    self.n2 = len(self.by)
    
    # Penalization configuration
    if pen is not None and not isinstance(pen, Penalization):
      raise ValueError("pen must be None or an instance of Penalization.")
    self.penalization = pen

    # Size, shape and type of the linear system
    self.N = self.n1 * self.n2
    self.shape = (self.N, self.N)
    self.dtype = np.result_type(self.bx.dtype, self.by.dtype)

    # Coefficient and right-hand side matrix operators
    self.coeff_mat = LinearOperator(shape=self.shape, matvec=self._coeff_dot, dtype=self.dtype)
    self.rhs_mat = LinearOperator(shape=self.shape, matvec=self._rhs_dot, dtype=self.dtype)

    # Preconditioners operators
    self.strang = LinearOperator(shape=self.shape, matvec=self._strang_solve, dtype=self.dtype)
    self.tau = LinearOperator(shape=self.shape, matvec=self._tau_solve, dtype=self.dtype)

    if self.penalization is not None:
      self.strang_split = LinearOperator(shape=self.shape, matvec=self._strang_split_solve, dtype=self.dtype)
      self.tau_split = LinearOperator(shape=self.shape, matvec=self._tau_split_solve, dtype=self.dtype)
    else:
      self.strang_split = None
      self.tau_split = None

    # CIRCULANT EMBEDDING SETUP (for efficient Toeplitz matrix-vector product)
    self._eigsCx = fft(np.concatenate([self.bx, self.bx[-1:0:-1]]))
    self._eigsCy = fft(np.concatenate([self.by, self.by[-1:0:-1]]))

    # STRANG PRECONDITIONERS SETUP
    m1 = self.n1 // 2
    m2 = self.n2 // 2
    eigsSx = fft(np.concatenate((self.bx[0:m1+1], self.bx[self.n1-m1-1:0:-1])))
    eigsSy = fft(np.concatenate((self.by[0:m2+1], self.by[self.n2-m2-1:0:-1])))

    _lambda_S = 1.0 - eigsSx[:, np.newaxis] - eigsSy[np.newaxis, :]
    self._lambda_S_inv = 1.0 / _lambda_S

    if self.penalization is not None:
      self._lambda_S_pen_inv = 1.0 / (_lambda_S + self.penalization.constant)

    # TAU PRECONDITIONERS SETUP
    tx = self.bx - np.concatenate((self.bx[2:], np.zeros(2)))
    ty = self.by - np.concatenate((self.by[2:], np.zeros(2)))
    alpha1 = np.pi * np.arange(1, self.n1 + 1) / (self.n1 + 1)
    eigsTx = dst(tx, type=1) / np.sin(alpha1)
    alpha2 = np.pi * np.arange(1, self.n2 + 1) / (self.n2 + 1)
    eigsTy = dst(ty, type=1) / np.sin(alpha2)

    _lambda_T = 1.0 - eigsTx[:, np.newaxis] - eigsTy[np.newaxis, :]
    self._lambda_T_inv = 1.0 / _lambda_T

    if self.penalization is not None:
      self._lambda_T_pen_inv = 1.0 / (_lambda_T + self.penalization.constant)

  def _check_array(self, x: npt.ArrayLike) -> np.ndarray:
    "Checks array compatibility with the linear system dimensions."
    x_arr = np.asarray(x)
    if x_arr.ndim != 1:
      raise ValueError("Input must be a 1D array.")
    if len(x_arr) != self.N:
      raise ValueError(f"Incompatible dimensions: expected length {self.N}, got {len(x_arr)}.")
    return x_arr

  def _partial_dot(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Computes (Ax + Ay - D) @ x using circulant embedding and FFT,
    where D is the penalization matrix (if present).

    Args:
      x (np.ndarray): 1D array of length N.

    Returns:
      np.ndarray: Result of the matrix-vector product.
    """
    x_arr = self._check_array(x)
    X = x_arr.reshape(self.n1, self.n2, order='F')

    # Ax @ x
    Y1 = np.pad(X, ((0, self.n1 - 1), (0, 0)))
    Z1 = ifft(self._eigsCx[:, np.newaxis] * fft(Y1, axis=0), axis=0)
    term1 = Z1[:self.n1, :]

    # Ay @ x
    Y2 = np.pad(X, ((0, 0), (0, self.n2 - 1)))
    Z2 = ifft(self._eigsCy[np.newaxis, :] * fft(Y2, axis=1), axis=1)
    term2 = Z2[:, :self.n2]

    if self.penalization is not None:
      res = (term1 + term2).ravel(order='F') - self.penalization.diag * x_arr
    else:
      res = (term1 + term2).ravel(order='F')

    return res.real
    
  def _coeff_dot(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Computes M @ x, with M the coefficient matrix.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of the matrix-vector product.
    """
    return np.asarray(x) - self._partial_dot(x)

  def _rhs_dot(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Computes R @ x, with R the right-hand side matrix.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of the matrix-vector product.
    """
    return np.asarray(x) + self._partial_dot(x)

  def _strang_solve(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Action of the Strang preconditioner S^-1 on x, using 2D FFT.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of S^-1 @ x.
    """
    x_arr = self._check_array(x)
    X = x_arr.reshape(self.n1, self.n2, order='F')
    Y = ifft2(self._lambda_S_inv * fft2(X))

    return Y.ravel(order='F').real

  def _strang_split_solve(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Action of the split Strang preconditioner S^-1 on x, using 2D FFT.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of S^-1 @ x.
    """
    if self.penalization is None:
      raise RuntimeError("Split preconditioners are only available for penalized systems.")
    
    x_arr = self._check_array(x)
    X = x_arr.reshape(self.n1, self.n2, order='F')

    fftX = fft2(X)
    
    Y = ifft2(self._lambda_S_inv * fftX)
    term1 = self.penalization.domain_mask * Y

    Z = ifft2(self._lambda_S_pen_inv * fftX)
    term2 = self.penalization.domain_complement_mask * Z

    return (term1 + term2).ravel(order='F').real

  def _tau_solve(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Action of the Tau preconditioner T^-1 on x, using 2D DST.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of T^-1 @ x.
    """
    x_arr = self._check_array(x)
    X = x_arr.reshape(self.n1, self.n2, order='F')

    dstX = dstn(X, type=1, axes=(0, 1))
    Y = idstn(self._lambda_T_inv * dstX, type=1, axes=(0, 1))

    return Y.ravel(order='F')

  def _tau_split_solve(self, x: npt.ArrayLike) -> np.ndarray:
    """
    Action of the split Tau preconditioner T^-1 on x, using 2D DST.

    Args:
      x (array_like): 1D array of length N.

    Returns:
      np.ndarray: Result of T^-1 @ x.
    """
    if self.penalization is None:
      raise RuntimeError("Split preconditioners are only available for penalized systems.")
    
    x_arr = self._check_array(x)
    X = x_arr.reshape(self.n1, self.n2, order='F')

    dstX = dstn(X, type=1, axes=(0, 1))

    Y = idstn(self._lambda_T_inv * dstX, type=1, axes=(0, 1))
    term1 = self.penalization.domain_mask * Y

    Z = idstn(self._lambda_T_pen_inv * dstX, type=1, axes=(0, 1))
    term2 = self.penalization.domain_complement_mask * Z
    
    return (term1 + term2).ravel(order='F')


class BaseExample(ABC):
  """Abstract base class representing a numerical example setup."""

  # Domain defaults (overridden by subclasses if needed)
  domx: Tuple[float, float] = (0.0, 1.0)
  domy: Tuple[float, float] = (0.0, 1.0)

  def __init__(
    self,
    n1_arr: npt.ArrayLike,
    n2_arr: npt.ArrayLike,
    M: int,
    T: float,
    l: int
  ):
    """
    Initializes shared time-dependent and fractional coefficients.

    Args:
      n1_arr (array_like): 1D array with number of spatial points in x direction (for preallocation).
      n2_arr (array_like): 1D array with number of spatial points in y direction (for preallocation).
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

    # Precompute omega coefficients (Toeplitz generators for Bx, By)
    n_max = np.max((np.max(n1_arr), np.max(n2_arr)))

    alpha2 = self.alpha**2
    gamma_1 = (alpha2 + 3.0 * self.alpha + 2.0) / 12.0
    gamma_0 = (4.0 - alpha2) / 6.0
    gamma_m1 = (alpha2 - 3.0 * self.alpha + 2.0) / 12.0

    k_indices = np.arange(1, n_max + 1)
    g_coeffs = (k_indices - self.alpha[:, np.newaxis] - 1.0) / k_indices
    g = np.hstack([np.ones((self.l, 1)), np.cumprod(g_coeffs, axis=1)])

    self._omega = (
      gamma_1[:, np.newaxis] * g 
      + gamma_0[:, np.newaxis] * np.pad(g[:, :-1], ((0, 0), (1, 0)))
      + gamma_m1[:, np.newaxis] * np.pad(g[:, :-2], ((0, 0), (2, 0)))
    )

    self._base_factor = 0.5 * self.dt * self.dalpha * gamma(5.0 - self.alpha)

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
    cx = self._base_factor / (h1**self.alpha)
    vecx = np.sum(self._omega * cx[:, np.newaxis], axis=0)
    self.bx = np.concatenate(([2.0 * vecx[1], vecx[0] + vecx[2]], vecx[3:n1 + 1]))

    cy = self._base_factor / (h2**self.alpha)
    vecy = np.sum(self._omega * cy[:, np.newaxis], axis=0)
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
    n1_arr: npt.ArrayLike,
    n2_arr: npt.ArrayLike,
    M: int,
    T: float,
    l: int,
    eta: float,
  ) -> None:
    super().__init__(n1_arr, n2_arr, M, T, l)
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