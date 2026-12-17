import numpy as np
import pytest
from scipy.linalg import toeplitz

from examples_setup import Example1, Example2, Example3


def dense_coefficient_matrix(ex):
    """Builds the coefficient matrix explicitly, from its formula."""
    Bx = toeplitz(ex.bx)
    By = toeplitz(ex.by)
    A = np.eye(ex.N) - np.kron(np.eye(ex.n2), Bx) - np.kron(By, np.eye(ex.n1))
    if ex.is_penalized:
        A += np.diag(ex.pen.diag)
    return A


@pytest.mark.parametrize(
    "example_class, kwargs",
    [
        (Example1, {}),
        (Example2, {"eta": 1e-2}),
        (Example3, {"eta": 1e-2})
    ]
)
def test_fft_matvec_matches_dense_matrix(example_class, kwargs):
    """Tests that the FFT-based matrix-vector product matches the dense matrix-vector product."""
    n1 = 12
    n2 = 9
    ex = example_class([n1], [n2], M=10, T=1.0, l=5, **kwargs)
    ex.set_example(n1, n2)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(ex.N)
    Ax_dense = dense_coefficient_matrix(ex) @ x
    Ax_fft = ex.coeff_mat @ x

    np.testing.assert_allclose(Ax_fft, Ax_dense, rtol=1e-12)