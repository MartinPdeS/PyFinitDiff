"""Accuracy, boundary, indexing and caching checks for Cartesian volumes."""

import numpy as np
import pytest
from PyFinitDiff import BoundaryValue
from PyFinitDiff.finite_difference_3D import Boundaries, FiniteDifference, get_array_derivative


@pytest.mark.parametrize("axis", ("x", "y", "z"))
@pytest.mark.parametrize("order,accuracy", [(1, 2), (1, 8), (2, 4), (3, 6)])
def test_polynomial_on_all_faces(axis, order, accuracy):
    """Recover the derivative of an axis-dependent cubic on an anisotropic grid."""
    z, y, x = np.indices((15, 16, 34))
    x, y, z = 0.125 * x, 0.5 * y, 0.75 * z
    volume = ((2 * x**order + 3 * y**order + 5 * z**order) * (1 + 1j))[:, :, ::2]
    faces = Boundaries(**{name: BoundaryValue.NONE for name in Boundaries.__dataclass_fields__})
    result = get_array_derivative(
        array=volume,
        derivative=order,
        accuracy=accuracy,
        dx=0.25,
        dy=0.5,
        dz=0.75,
        x_derivative=axis == "x",
        y_derivative=axis == "y",
        z_derivative=axis == "z",
        boundaries=faces,
    )
    expected = {"x": 2, "y": 3, "z": 5}[axis] * (1, 2, 6)[order - 1] * (1 + 1j)
    np.testing.assert_allclose(result, expected, atol=1e-8)
    assert result.shape == volume.shape


@pytest.mark.parametrize(
    "axis,low,high", [(2, "left", "right"), (1, "bottom", "top"), (0, "front", "back")]
)
def test_distinct_reflections_at_opposing_faces(axis, low, high):
    """Even reflection doubles the neighbor weight and odd reflection cancels it."""
    volume = np.arange(60).reshape(3, 4, 5)
    result = get_array_derivative(
        array=volume,
        derivative=2,
        accuracy=2,
        x_derivative=axis == 2,
        y_derivative=axis == 1,
        z_derivative=axis == 0,
        boundaries=Boundaries(**{low: "symmetric", high: "anti-symmetric"}),
    )
    rows = np.moveaxis(volume, axis, 0)
    expected = -2 * rows.copy()
    expected[1:-1] += rows[:-2] + rows[2:]
    expected[0] += 2 * rows[1]
    np.testing.assert_allclose(np.moveaxis(result, axis, 0), expected)


def test_laplacian_convergence():
    """The relative eigenvalue error for a Dirichlet box mode falls quadratically."""
    errors = []
    for divisions in (8, 16, 32):
        counts = np.array([divisions, divisions + 2, divisions + 4])
        lengths = np.array([1.0, 1.5, 2.0])
        spacings = lengths / counts
        x, y, z = [np.sin(np.pi * np.arange(1, count) / count) for count in counts]
        mode = z[:, None, None] * y[None, :, None] * x
        result = get_array_derivative(
            array=mode, derivative=2, accuracy=2, dx=spacings[0], dy=spacings[1], dz=spacings[2]
        )
        exact = -np.sum((np.pi / lengths) ** 2) * mode
        errors.append(np.linalg.norm(result - exact) / np.linalg.norm(exact))
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.5)


def test_cache_disabled_axes_and_validation():
    """Grid edits and face edits replace the cached operator."""
    operator = FiniteDifference(n_x=5, n_y=4, n_z=3, derivative=2)
    original = operator.triplet
    assert operator.triplet is original
    operator.boundaries.front = BoundaryValue.SYMMETRIC
    assert operator.triplet is not original
    operator.dz = 2
    matrix = operator.triplet.to_scipy_sparse().tocsr()
    assert matrix[0, 20] == 0.5
    operator.x_derivative = operator.y_derivative = operator.z_derivative = False
    assert operator.triplet.to_scipy_sparse().nnz == 0
    with pytest.raises(ValueError):
        operator.dz = 0
    with pytest.raises(ValueError, match="one-sided"):
        FiniteDifference(
            n_x=2, n_y=2, n_z=2, boundaries=Boundaries(left="none")
        ).construct_triplet()
    with pytest.raises(ValueError, match="shape"):
        get_array_derivative(array=np.ones((4, 5)), derivative=2)
