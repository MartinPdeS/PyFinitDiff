import numpy as np
from PyFinitDiff import BoundaryValue
from PyFinitDiff.coefficients import FiniteCoefficients
from PyFinitDiff.finite_difference_1D import Boundaries, FiniteDifference


def test_central_stencil_is_antisymmetric():
    """Check that reflected offsets have opposite weights."""
    stencil = FiniteCoefficients(derivative=1, accuracy=8)
    np.testing.assert_array_equal(stencil.index, -stencil.index[::-1])
    np.testing.assert_array_equal(stencil.values, -stencil.values[::-1])


def test_matrix_differentiates_polynomials_through_degree_eight():
    """Check interior and one-sided rows against analytical derivatives."""
    positions = np.linspace(-1, 1, 17)
    operator = FiniteDifference(
        n_x=positions.size,
        dx=positions[1] - positions[0],
        derivative=1,
        accuracy=8,
        boundaries=Boundaries(left=BoundaryValue.NONE, right=BoundaryValue.NONE),
    ).triplet.to_scipy_sparse()
    np.testing.assert_allclose(operator @ np.ones_like(positions), 0, atol=1e-12)
    for degree in range(1, 9):
        expected = degree * positions ** (degree - 1)
        np.testing.assert_allclose(operator @ positions**degree, expected, rtol=0, atol=1e-12)
