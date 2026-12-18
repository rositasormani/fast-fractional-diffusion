"""
Tests on the linear operators.

The code never builds the coefficient matrix: it computes matrix-vector products with FFTs
(circulant embedding of the Toeplitz matrices). These tests compare that product with the
one obtained from the matrix built explicitly from its formula.
"""

import numpy as np
import pytest

from fast_fractional_diffusion import Example1, Example2, Example3
from fast_fractional_diffusion.solvers import dense_coefficient_matrix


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
    The grid is rectangular (n1 != n2) on purpose: on a square grid a swapped order of the
    Kronecker products, or of the x and y directions, would go unnoticed.
    """
    n1 = 12
    n2 = 9
    ex = example_class([n1], [n2], M=10, T=1.0, l=5, **kwargs)
    ex.set_example(n1, n2)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(ex.N)
    Ax_dense = dense_coefficient_matrix(ex) @ x
    Ax_fft = ex.coeff_mat @ x

    np.testing.assert_allclose(Ax_fft, Ax_dense, rtol=1e-12)
