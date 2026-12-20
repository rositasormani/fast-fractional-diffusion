"""Matrix-free operators and preconditioners of the discretized problem, based on FFTs and DSTs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, rfft, irfft, rfft2, irfft2, dst, dstn, idstn, next_fast_len
from scipy.sparse.linalg import LinearOperator


@dataclass
class Penalization:
    """
    Penalization that pushes the solution to zero at the grid points outside the physical domain.

    Attributes:
        eta (float): Penalization parameter.
        dt (float): Time step size.
        outside (np.ndarray): Boolean mask of shape (nx, ny), True outside the physical domain.
        outside_flat (np.ndarray): The mask outside as a 1D array of length N (column-major).
        penalty (float): Value dt / (2 * eta) added to the diagonal at the points outside.
        diag (np.ndarray): Diagonal of the penalization matrix D, 1D array of length N.
    """
    eta: float
    dt: float
    outside: np.ndarray

    def __post_init__(self):
        self.outside_flat = self.outside.ravel(order='F')
        self.penalty = self.dt / (2.0 * self.eta)
        self.diag = self.penalty * self.outside_flat


def _strang_eigenvalues(b: np.ndarray) -> np.ndarray:
    """
    Computes the eigenvalues of the Strang approximation of the symmetric Toeplitz matrix with
    first column b. The approximation is a symmetric circulant matrix, so its eigenvalues are
    real and given by the FFT of its first column.
    """
    n = len(b)
    m = n // 2
    # First column of the circulant matrix, e.g. b0 b1 b2 b3 b2 b1 for n = 6
    c = np.concatenate((b[:m + 1], b[n - m - 1:0:-1]))
    return fft(c).real


def _tau_eigenvalues(b: np.ndarray) -> np.ndarray:
    """
    Computes the eigenvalues of the Tau approximation of the symmetric Toeplitz matrix with
    first column b. The approximation is diagonalized by the sine transform (DST-I), so its
    eigenvalues are obtained from the DST-I of its first column t.
    """
    n = len(b)
    # First column of the Tau matrix: b0-b2, b1-b3, ..., with the last two entries unchanged
    t = b - np.concatenate((b[2:], np.zeros(2)))
    theta = np.pi * np.arange(1, n + 1) / (n + 1)
    # SciPy's DST-I has a factor 2 that is not in the definition of the eigenvalues
    return dst(t, type=1) / (2.0 * np.sin(theta))


class Operators:
    """
    Matrix operators and preconditioners of the linear systems M @ u_new = R @ u_curr + dt * f.

    The matrices are never built: every operator computes its product with a vector. Grid
    functions are vectorized in column-major order, and the notation in the docstrings is:
        Bx, By: symmetric Toeplitz matrices with first columns bx, by
        Ax = I_ny ⊗ Bx, Ay = By ⊗ I_nx: discretized distributed-order fractional derivatives
            along x and y, multiplied by dt / 2
        D: diagonal penalization matrix (penalized systems only, otherwise zero)
        M = I - Ax - Ay + D: coefficient matrix
        R = I + Ax + Ay - D: right-hand side matrix

    Attributes:
        coeff_mat, rhs_mat (LinearOperator): Products with M and R.
        strang, tau (LinearOperator): Inverses of the Strang and Tau preconditioners.
        strang_split, tau_split (LinearOperator or None): Split variants, which treat the points
            inside and outside the domain separately (penalized systems only, otherwise None).
            They are not symmetric, so they need GMRES instead of CG.
    """

    def __init__(self, bx: np.ndarray, by: np.ndarray, penalization: Penalization | None = None):
        """
        Creates the operators and computes the FFTs and eigenvalues they use at every product.

        Args:
            bx (np.ndarray): First column of the Toeplitz matrix Bx, 1D array of length nx.
            by (np.ndarray): First column of the Toeplitz matrix By, 1D array of length ny.
            penalization (Penalization, optional): Penalization outside the physical domain
                (default: None, no penalization).
        """
        self.bx = bx
        self.by = by
        self.nx = len(bx)
        self.ny = len(by)
        self.penalization = penalization

        self._setup_matvec()
        self._setup_strang()
        self._setup_tau()

        # Matrices M and R
        self.coeff_mat = self._linear_operator(self._coeff_dot)
        self.rhs_mat = self._linear_operator(self._rhs_dot)

        # Preconditioners
        self.strang = self._linear_operator(self._strang_solve)
        self.tau = self._linear_operator(self._tau_solve)
        if self.penalization is not None:
            self.strang_split = self._linear_operator(self._strang_split_solve)
            self.tau_split = self._linear_operator(self._tau_split_solve)
        else:
            self.strang_split = None
            self.tau_split = None

    def _linear_operator(self, matvec: Callable) -> LinearOperator:
        """Wraps a matrix-vector product as a SciPy operator of the size of the linear system."""
        N = self.nx * self.ny
        return LinearOperator(shape=(N, N), matvec=matvec, dtype=float)

    def _setup_matvec(self) -> None:
        """
        Computes the eigenvalues of Cx and Cy, the circulant matrices that embed Bx and By. Only the
        first half is stored (rfft): the other half is its mirror image.
        """
        # Sizes of Cx and Cy: the embedding needs at least 2n - 1, and FFTs are fast when the length
        # has only small prime factors. The extra entries are filled with zeros
        self._len_x = next_fast_len(2 * self.nx - 1, real=True)
        self._len_y = next_fast_len(2 * self.ny - 1, real=True)

        cx = np.concatenate((self.bx, np.zeros(self._len_x - 2 * self.nx + 1), self.bx[-1:0:-1]))
        cy = np.concatenate((self.by, np.zeros(self._len_y - 2 * self.ny + 1), self.by[-1:0:-1]))
        self._eigs_Cx = rfft(cx)
        self._eigs_Cy = rfft(cy)

    def _setup_strang(self) -> None:
        """
        Computes the inverse eigenvalues of the Strang preconditioner
        S = I - I_ny ⊗ Sx - Sy ⊗ I_nx, where Sx and Sy are the Strang approximations of Bx
        and By. For penalized systems, also those of S + penalty * I, which the split variant
        uses outside the domain.
        """
        eigs_Sx = _strang_eigenvalues(self.bx)
        # rfft2 halves the second axis: keep only the matching eigenvalues
        eigs_Sy = _strang_eigenvalues(self.by)[:self.ny // 2 + 1]
        eigs_S = 1.0 - eigs_Sx[:, np.newaxis] - eigs_Sy[np.newaxis, :]
        self._inv_eigs_S = 1.0 / eigs_S
        if self.penalization is not None:
            self._inv_eigs_S_outside = 1.0 / (eigs_S + self.penalization.penalty)

    def _setup_tau(self) -> None:
        """
        Computes the inverse eigenvalues of the Tau preconditioner
        T = I - I_ny ⊗ Tx - Ty ⊗ I_nx, where Tx and Ty are the Tau approximations of Bx
        and By. For penalized systems, also those of T + penalty * I, which the split variant
        uses outside the domain.
        """
        eigs_Tx = _tau_eigenvalues(self.bx)
        eigs_Ty = _tau_eigenvalues(self.by)
        eigs_T = 1.0 - eigs_Tx[:, np.newaxis] - eigs_Ty[np.newaxis, :]
        self._inv_eigs_T = 1.0 / eigs_T
        if self.penalization is not None:
            self._inv_eigs_T_outside = 1.0 / (eigs_T + self.penalization.penalty)

    def _partial_dot(self, x: np.ndarray) -> np.ndarray:
        """
        Computes (Ax + Ay - D) @ x, the part that the products with M and R have in common.
        Ax and Ay are applied with FFTs (circulant embedding of Bx and By), in O(N log N)
        operations.
        """
        X = x.reshape(self.nx, self.ny, order='F')

        # Ax @ x: pad with zeros to length len_x (done by rfft), apply Cx, keep the first nx rows
        Yx = irfft(self._eigs_Cx[:, np.newaxis] * rfft(X, self._len_x, axis=0), self._len_x, axis=0)
        Yx = Yx[:self.nx, :]

        # Ay @ x: the same along the second axis
        Yy = irfft(self._eigs_Cy[np.newaxis, :] * rfft(X, self._len_y, axis=1), self._len_y, axis=1)
        Yy = Yy[:, :self.ny]

        y = (Yx + Yy).ravel(order='F')
        if self.penalization is not None:
            y -= self.penalization.diag * x
        return y

    def _coeff_dot(self, x: np.ndarray) -> np.ndarray:
        """Computes M @ x, with M = I - (Ax + Ay - D) the coefficient matrix."""
        return x - self._partial_dot(x)

    def _rhs_dot(self, x: np.ndarray) -> np.ndarray:
        """Computes R @ x, with R = I + (Ax + Ay - D) the right-hand side matrix."""
        return x + self._partial_dot(x)

    def _strang_solve(self, x: np.ndarray) -> np.ndarray:
        """
        Computes S^-1 @ x. S is block circulant with circulant blocks, so it is diagonalized by the
        2D FFT: transform, multiply by the inverse eigenvalues, transform back.
        """
        X = x.reshape(self.nx, self.ny, order='F')
        Y = irfft2(self._inv_eigs_S * rfft2(X), s=X.shape)
        return Y.ravel(order='F')

    def _strang_split_solve(self, x: np.ndarray) -> np.ndarray:
        """
        Applies the split Strang preconditioner to x: the result is S^-1 @ x at the points inside
        the domain and (S + penalty * I)^-1 @ x at the points outside.
        """
        X = x.reshape(self.nx, self.ny, order='F')
        X_hat = rfft2(X)
        Y_inside = irfft2(self._inv_eigs_S * X_hat, s=X.shape)
        Y_outside = irfft2(self._inv_eigs_S_outside * X_hat, s=X.shape)
        Y = np.where(self.penalization.outside, Y_outside, Y_inside)
        return Y.ravel(order='F')

    def _tau_solve(self, x: np.ndarray) -> np.ndarray:
        """
        Computes T^-1 @ x. T is diagonalized by the 2D discrete sine transform (DST-I): transform,
        multiply by the inverse eigenvalues, transform back.
        """
        X = x.reshape(self.nx, self.ny, order='F')
        Y = idstn(self._inv_eigs_T * dstn(X, type=1), type=1)
        return Y.ravel(order='F')

    def _tau_split_solve(self, x: np.ndarray) -> np.ndarray:
        """
        Applies the split Tau preconditioner to x: the result is T^-1 @ x at the points inside
        the domain and (T + penalty * I)^-1 @ x at the points outside.
        """
        X = x.reshape(self.nx, self.ny, order='F')
        X_hat = dstn(X, type=1)
        Y_inside = idstn(self._inv_eigs_T * X_hat, type=1)
        Y_outside = idstn(self._inv_eigs_T_outside * X_hat, type=1)
        Y = np.where(self.penalization.outside, Y_outside, Y_inside)
        return Y.ravel(order='F')
