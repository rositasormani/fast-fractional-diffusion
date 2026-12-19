"""
Tests on the linear operators.

The iterative solvers never build the matrices: the coefficient matrix is applied with FFTs
(circulant embedding of the Toeplitz matrices) and the preconditioners are inverted with FFTs
(Strang) or sine transforms (Tau). These tests compare the fast operators with the matrices
built explicitly from their formulas.
"""

import numpy as np
import pytest
from scipy.linalg import circulant, hankel, toeplitz

from fast_fractional_diffusion import Example1, Example2, Example3
from fast_fractional_diffusion.solvers import dense_coefficient_matrix


def strang_matrix(b):
    """
    Builds the Strang approximation of the symmetric Toeplitz matrix with first column b:
    the circulant matrix that keeps its central diagonals.
    """
    k = np.arange(len(b))
    return circulant(b[np.minimum(k, len(b) - k)])


def tau_matrix(b):
    """
    Builds the Tau approximation of the symmetric Toeplitz matrix with first column b:
    the Toeplitz matrix minus a Hankel correction in two opposite corners.
    """
    corner = np.concatenate((b[2:], [0.0, 0.0]))
    return toeplitz(b) - hankel(corner, corner[::-1])


def dense_preconditioner(ex, approximation):
    """
    Builds the preconditioner P = I - (I_ny ⊗ Px) - (Py ⊗ I_nx) explicitly, where Px, Py
    are the approximations (strang_matrix or tau_matrix) of the Toeplitz matrices Bx, By.
    """
    Px = approximation(ex.bx)
    Py = approximation(ex.by)
    return np.eye(ex.N) - np.kron(np.eye(ex.ny), Px) - np.kron(Py, np.eye(ex.nx))


APPROXIMATIONS = {"strang": strang_matrix, "tau": tau_matrix}


@pytest.fixture(params=[Example1, Example2, Example3])
def ex(request):
    """
    Each example on a small grid. The grid is rectangular (nx != ny) on purpose: on a square grid a
    swapped order of the Kronecker products, or of the x and y directions, would go unnoticed.
    """
    kwargs = {} if request.param is Example1 else {"eta": 1e-2}
    ex = request.param(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(12, 9)
    return ex


@pytest.fixture
def x(ex):
    """Random vector with one entry per unknown."""
    return np.random.default_rng(0).standard_normal(ex.N)


def test_coefficient_matrix(ex, x):
    y_dense = dense_coefficient_matrix(ex) @ x
    np.testing.assert_allclose(ex.coeff_mat @ x, y_dense, rtol=1e-12)


def test_rhs_matrix(ex, x):
    """The coefficient matrix M and the right-hand side matrix R satisfy M + R = 2I."""
    y_dense = 2 * x - dense_coefficient_matrix(ex) @ x
    np.testing.assert_allclose(ex._rhs_mat @ x, y_dense, rtol=1e-12)


@pytest.mark.parametrize("name", ["strang", "tau"])
def test_preconditioner(ex, x, name):
    """
    A wrong preconditioner still gives the right solution, only with different iterations, so
    the tests on the solutions cannot detect it. The tolerance is looser than for the
    matrix-vector product because solving a system amplifies round-off.
    """
    P = dense_preconditioner(ex, APPROXIMATIONS[name])
    y_fast = getattr(ex, name) @ x
    y_dense = np.linalg.solve(P, x)
    np.testing.assert_allclose(y_fast, y_dense, rtol=1e-10)


@pytest.mark.parametrize("name", ["strang", "tau"])
@pytest.mark.parametrize("ex", [Example2, Example3], indirect=True)
def test_split_preconditioner(ex, x, name):
    """
    The split preconditioners solve with P and with P + penalty * I, and take the first solution
    inside the domain and the second one outside.
    """
    P = dense_preconditioner(ex, APPROXIMATIONS[name])
    P_outside = P + ex.penalization.penalty * np.eye(ex.N)

    y_inside = np.linalg.solve(P, x)
    y_outside = np.linalg.solve(P_outside, x)

    y_dense = np.where(ex.penalization.outside_flat, y_outside, y_inside)
    y_fast = getattr(ex, name + "_split") @ x

    np.testing.assert_allclose(y_fast, y_dense, rtol=1e-10)
