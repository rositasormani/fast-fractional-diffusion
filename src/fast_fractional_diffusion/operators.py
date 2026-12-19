"""Linear operators and preconditioners for the discretized problem."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt
from scipy.fft import fft, rfft, irfft, rfft2, irfft2, dst, dstn, idstn
from scipy.sparse.linalg import LinearOperator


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
        self._eigsCx = rfft(np.concatenate([self.bx, [0.0], self.bx[-1:0:-1]]))
        self._eigsCy = rfft(np.concatenate([self.by, [0.0], self.by[-1:0:-1]]))

        # STRANG PRECONDITIONERS SETUP
        m1 = self.n1 // 2
        m2 = self.n2 // 2
        eigsSx = fft(np.concatenate((self.bx[0:m1+1], self.bx[self.n1-m1-1:0:-1]))).real
        eigsSy = rfft(np.concatenate((self.by[0:m2+1], self.by[self.n2-m2-1:0:-1]))).real

        _lambda_S = 1.0 - eigsSx[:, np.newaxis] - eigsSy[np.newaxis, :]
        self._lambda_S_inv = 1.0 / _lambda_S

        if self.penalization is not None:
            self._lambda_S_pen_inv = 1.0 / (_lambda_S + self.penalization.constant)

        # TAU PRECONDITIONERS SETUP
        tx = self.bx - np.concatenate((self.bx[2:], np.zeros(2)))
        ty = self.by - np.concatenate((self.by[2:], np.zeros(2)))
        alpha1 = np.pi * np.arange(1, self.n1 + 1) / (self.n1 + 1)
        # SciPy's DST-I has a factor 2 that is not in the definition of the eigenvalues
        eigsTx = dst(tx, type=1) / (2.0 * np.sin(alpha1))
        alpha2 = np.pi * np.arange(1, self.n2 + 1) / (self.n2 + 1)
        eigsTy = dst(ty, type=1) / (2.0 * np.sin(alpha2))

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
        Y1 = irfft(self._eigsCx[:, np.newaxis] * rfft(X, 2 * self.n1, axis=0), 2 * self.n1, axis=0)
        term1 = Y1[:self.n1, :]

        # Ay @ x
        Y2 = irfft(self._eigsCy[np.newaxis, :] * rfft(X, 2 * self.n2, axis=1), 2 * self.n2, axis=1)
        term2 = Y2[:, :self.n2]

        if self.penalization is not None:
            res = (term1 + term2).ravel(order='F') - self.penalization.diag * x_arr
        else:
            res = (term1 + term2).ravel(order='F')

        return res
      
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
        Y = irfft2(self._lambda_S_inv * rfft2(X), s=X.shape)

        return Y.ravel(order='F')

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

        fftX = rfft2(X)
        
        Y = irfft2(self._lambda_S_inv * fftX, s=X.shape)
        term1 = self.penalization.domain_mask * Y

        Z = irfft2(self._lambda_S_pen_inv * fftX, s=X.shape)
        term2 = self.penalization.domain_complement_mask * Z

        return (term1 + term2).ravel(order='F')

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