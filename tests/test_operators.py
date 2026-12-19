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


@pytest.mark.parametrize(
    "example_class, kwargs",
    [
        (Example1, {}),
        (Example2, {"eta": 1e-2}),
        (Example3, {"eta": 1e-2})
    ]
)
def test_fft_matvec_matches_dense_matrix(example_class, kwargs):
    """
    The grid is rectangular (nx != ny) on purpose: on a square grid a swapped order of the
    Kronecker products, or of the x and y directions, would go unnoticed.
    """
    nx = 12
    ny = 9
    ex = example_class(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(nx, ny)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(ex.N)
    Ax_dense = dense_coefficient_matrix(ex) @ x
    Ax_fft = ex.coeff_mat @ x

    np.testing.assert_allclose(Ax_fft, Ax_dense, rtol=1e-12)


@pytest.mark.parametrize("name", ["strang", "tau"])
@pytest.mark.parametrize(
    "example_class, kwargs",
    [
        (Example1, {}),
        (Example2, {"eta": 1e-2}),
        (Example3, {"eta": 1e-2})
    ]
)
def test_preconditioner_matches_dense_matrix(example_class, kwargs, name):
    """
    A wrong preconditioner still gives the right solution, only with different iterations, so
    the tests on the solutions cannot detect it. The tolerance is looser than for the
    matrix-vector product because solving a system amplifies round-off.
    """
    nx = 12
    ny = 9
    ex = example_class(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(nx, ny)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(ex.N)

    P = dense_preconditioner(ex, APPROXIMATIONS[name])
    y_fast = getattr(ex, name) @ x
    y_dense = np.linalg.solve(P, x)

    np.testing.assert_allclose(y_fast, y_dense, rtol=1e-10)


@pytest.mark.parametrize("name", ["strang", "tau"])
@pytest.mark.parametrize(
    "example_class, kwargs",
    [
        (Example2, {"eta": 1e-2}),
        (Example3, {"eta": 1e-2})
    ]
)
def test_split_preconditioner_matches_dense_matrix(example_class, kwargs, name):
    """
    The split preconditioners take the solution with P inside the domain and the one with
    P + c*I outside, where c is the penalization constant.
    """
    nx = 12
    ny = 9
    ex = example_class(n_steps=10, T=1.0, n_quad=5, **kwargs)
    ex.set_grid(nx, ny)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(ex.N)

    P = dense_preconditioner(ex, APPROXIMATIONS[name])
    y_inside = np.linalg.solve(P, x)
    y_outside = np.linalg.solve(P + ex.penalization.penalty * np.eye(ex.N), x)
    y_dense = np.where(ex.penalization.outside_flat, y_outside, y_inside)
    y_fast = getattr(ex, name + "_split") @ x

    np.testing.assert_allclose(y_fast, y_dense, rtol=1e-10)
