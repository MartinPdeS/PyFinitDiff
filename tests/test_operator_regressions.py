"""Regression checks for grid layout, mutable operators, and sparse arithmetic."""

from dataclasses import replace
from unittest.mock import patch
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PyFinitDiff import BoundaryValue
from PyFinitDiff.finite_difference_1D import FiniteDifference as Operator1D
from PyFinitDiff.finite_difference_2D import FiniteDifference as Operator2D, get_array_derivative
from PyFinitDiff.triplet import Triplet


@pytest.mark.parametrize(("use_x", "use_y", "expected"), [(True, False, 3), (False, True, 5), (True, True, 8)])
def test_rectangular_linear_field(use_x, use_y, expected):
    """Recover the analytical partials on an anisotropic, noncontiguous grid."""
    y, x = np.indices((7, 22))
    samples = ((3 * x * 0.25 + 5 * y * 1.5) * (1 + 2j))[:, ::2]
    result = get_array_derivative(samples, derivative=1, accuracy=2, x_derivative=use_x,
                                  y_derivative=use_y, dx=0.5, dy=1.5)
    assert result.shape == samples.shape
    np.testing.assert_allclose(result[1:-1, 1:-1], expected * (1 + 2j))


@pytest.mark.parametrize("entries", [[], [[0, 0, 1]], [[0, 0, 1], [1, 1, 1], [2, 2, 1]]])
def test_shift_covers_full_diagonal(entries):
    """Shift all declared degrees of freedom, including those without entries."""
    triplet = Triplet(shape=(1, 3), array=np.array(entries).reshape(-1, 3))
    expected = triplet.to_dense() + 2 * np.eye(3)
    np.testing.assert_array_equal(triplet.shift_diagonal(2).to_dense(), expected)


def test_merge_keeps_first_coordinate_order_and_independent_storage():
    """Two duplicate groups sum independently and repeated calls agree."""
    entries = np.array([[1, 0, 2], [0, 0, 3], [1, 0, 5], [0, 0, -3], [1, 0, -1]])
    triplet = Triplet(shape=(2,), array=entries.copy())
    expected = [[1, 0, 6], [0, 0, 0]]
    for _ in range(2):
        result = triplet.remove_duplicate()
        np.testing.assert_array_equal(result.array, expected)
        np.testing.assert_array_equal(triplet.array, entries)
    unique = result.remove_duplicate()
    unique.values = 42
    np.testing.assert_array_equal(result.array, expected)
    triplet.merge_duplicate()
    np.testing.assert_array_equal(triplet.array, expected)


@pytest.mark.parametrize("operator_type, dimensions", [(Operator1D, {}), (Operator2D, {"n_y": 9})])
def test_operator_refreshes_after_configuration_changes(operator_type, dimensions):
    """Each edit matches a fresh operator and subsequent reads reuse its matrix."""
    operator = operator_type(n_x=12, **dimensions)
    original = operator.triplet
    operator.dx = 2.0
    assert operator.mesh_info.dx == 2.0
    assert operator.triplet is not original
    changes = [("n_x", 15), ("derivative", 2), ("accuracy", 4), ("x_derivative", False)]
    if dimensions:
        changes.extend([("dy", 3.0), ("n_y", 11), ("y_derivative", False)])
    for name, value in changes:
        setattr(operator, name, value)
        fresh = replace(operator, boundaries=replace(operator.boundaries))
        np.testing.assert_allclose(operator.triplet.to_dense(), fresh.triplet.to_dense())
        assert operator.triplet is operator.triplet
    operator.x_derivative = True
    previous = operator.triplet.to_dense()
    operator.boundaries.left = BoundaryValue.SYMMETRIC
    expected = replace(operator, boundaries=replace(operator.boundaries)).triplet.to_dense()
    assert not np.array_equal(previous, expected)
    np.testing.assert_allclose(operator.triplet.to_dense(), expected)
    operator.boundaries = replace(operator.boundaries, left=BoundaryValue.ZERO)
    np.testing.assert_allclose(operator.triplet.to_dense(), previous)


@pytest.mark.parametrize("operator_type, dimensions", [(Operator1D, {}), (Operator2D, {"n_y": 9})])
def test_shared_boundaries_use_each_operators_grid(operator_type, dimensions):
    """Building a second operator cannot change the stencil dimensions of the first."""
    first = operator_type(n_x=10, **dimensions)
    expected = first.triplet.to_dense()
    second = operator_type(n_x=14, boundaries=first.boundaries, **dimensions)
    second.construct_triplet()
    first.construct_triplet()
    np.testing.assert_array_equal(first.triplet.to_dense(), expected)


def test_sparse_plot_sums_duplicate_coordinates_without_dense_allocation():
    """The plot represents the full matrix extent and colors only nonzero sums."""
    triplet = Triplet(shape=(100, 100), array=[[7, 3, 1], [7, 3, 2], [9999, 2, 0]])
    figure, axis = plt.subplots()
    try:
        with patch.object(Triplet, "to_dense", side_effect=AssertionError), patch.object(plt, "show") as show:
            assert triplet.plot(ax=axis, show=False) is figure
            show.assert_not_called()
        points = axis.collections[0]
        np.testing.assert_array_equal(points.get_offsets(), [[3, 7]])
        np.testing.assert_array_equal(points.get_array(), [3])
        assert axis.get_ylim() == (9999.5, -0.5)
    finally:
        plt.close(figure)
