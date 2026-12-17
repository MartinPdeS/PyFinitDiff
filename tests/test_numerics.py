"""Accuracy tests against analytic functions and independent spectra."""

from math import factorial
import numpy as np
import pytest
from scipy.sparse.linalg import eigsh, spsolve
from PyFinitDiff import Boundaries, BoundaryValue, Dirichlet, Grid, Neumann, Robin, Stencil

even = BoundaryValue.SYMMETRIC
odd = BoundaryValue.ANTI_SYMMETRIC
periodic = BoundaryValue.PERIODIC
one_sided = BoundaryValue.ONE_SIDED


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("scheme", ["central", "forward", "backward"])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_moments(order, scheme, accuracy):
    """Polynomial moments through the requested degree, scaled to unit radius."""
    stencil = Stencil(derivative=order, accuracy=accuracy, scheme=scheme)
    offsets = np.asarray(stencil.offsets, dtype=float)
    scale = max(abs(offsets))
    for degree in range(order + accuracy):
        reference = factorial(order) / scale**order if degree == order else 0
        assert np.dot(stencil.weights, (offsets / scale) ** degree) == pytest.approx(reference, abs=1e-9)
    assert stencil.truncation_error[0] == accuracy


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("face", [even, odd])
def test_reflected_boundaries(axis, face):
    """Include both endpoints and the second row in the fourth-order error."""
    errors = []
    for count in (17, 33, 65):
        index = "xyz".index(axis)
        shape = [9, 7, 5]
        shape[index] = count
        spacing = [0.7, 0.3, 1.3]
        spacing[index] = 1 / (count - 1)
        names = (("left", "right"), ("bottom", "top"), ("front", "back"))[index]
        grid = Grid(
            shape=shape, spacing=spacing, accuracy=4, boundaries=Boundaries(**dict.fromkeys(names, face))
        )
        values = (np.cos if face == even else np.sin)(np.pi * grid.coordinates[index])
        field = np.moveaxis(
            np.broadcast_to(
                values, tuple(n for i, n in enumerate(shape[::-1]) if i != 2 - index) + (count,)
            ),
            -1,
            2 - index,
        )
        curvature = grid.derivative(axis=axis, order=2)
        errors.append(np.max(abs(curvature.apply(field) + np.pi**2 * field)))
    np.testing.assert_allclose(np.log2(np.array(errors[:-1]) / errors[1:]), 4, atol=0.03)


def test_rectangular_y_regression():
    """The near-boundary y stencil reflects offsets individually."""
    grid = Grid(
        shape=(9, 17), spacing=(0.7, 1 / 16), accuracy=4, boundaries=Boundaries(bottom=even, top=even)
    )
    field = np.cos(np.pi * grid.coordinates[1])[:, None] * np.ones(9)
    matrix = grid.derivative(axis="y", order=2).to_sparse()
    np.testing.assert_allclose(matrix @ field.ravel(), -(np.pi**2) * field.ravel(), atol=1.7e-4)
    weights = np.repeat([0.5] + [1] * 15 + [0.5], 9)
    weighted = matrix.multiply(weights[:, None])
    np.testing.assert_allclose((weighted - weighted.T).data, 0, atol=1e-12)


def test_nonuniform_convergence():
    """Check all rows on a smoothly graded mesh including one-sided edges."""
    errors = []
    for count in (17, 33, 65):
        parameter = np.linspace(0, 1, count)
        nodes = (parameter + parameter**2) / 2
        grid = Grid(
            coordinates=(nodes,), accuracy=4, boundaries=Boundaries(left=one_sided, right=one_sided)
        )
        field = np.exp(nodes)
        errors.append(max(abs(grid.laplacian().apply(field) - field)))
    assert np.all(np.log2(np.array(errors[:-1]) / errors[1:]) > 3.4)


def test_periodic_mixed_and_eigenvalues():
    """Check a complex Fourier mode and the discrete Dirichlet spectrum."""
    grid = Grid(
        shape=(48, 64),
        spacing=(2 * np.pi / 48, 2 * np.pi / 64),
        accuracy=4,
        boundaries=Boundaries(left=periodic, right=periodic, top=periodic, bottom=periodic),
    )
    x, y = grid.coordinates
    field = np.exp(1j * (x + 2 * y[:, None]))
    dx, dy = grid.gradient()
    np.testing.assert_allclose((dx @ dy).apply(field), -2 * field, atol=0.00013)
    string = Grid(shape=(39,), spacing=0.025)
    values = eigsh(
        -string.laplacian().to_linear_operator(),
        k=3,
        which="SA",
        return_eigenvectors=False,
        v0=np.arange(39, dtype=float),
    )
    np.testing.assert_allclose(
        np.sort(values), 4 * np.sin(np.pi * np.arange(1, 4) / 80) ** 2 / 0.025**2, rtol=1e-11
    )


@pytest.mark.parametrize("right", [Neumann(value=2), Robin(alpha=2, beta=3, value=10)])
def test_boundary_equations(right):
    """Solve u'' = 2 with u = 1 + x squared."""
    grid = Grid(shape=(21,), spacing=0.05, boundaries=Boundaries(left=Dirichlet(value=1), right=right))
    matrix, rhs = grid.system_matrix(operator=grid.laplacian(), rhs=np.full(21, 2.0))
    np.testing.assert_allclose(spsolve(matrix, rhs), 1 + grid.coordinates[0] ** 2, atol=1e-11)


def test_outward_normal_and_corners():
    """Use a linear manufactured solution with a nonzero low-face normal derivative."""
    grid = Grid(
        shape=(9, 7),
        spacing=(0.125, 0.25),
        boundaries=Boundaries(
            left=Neumann(value=-1), right=Dirichlet(value=1), top=Neumann(value=0), bottom=Neumann(value=0)
        ),
    )
    matrix, rhs = grid.system_matrix(operator=grid.laplacian(), rhs=np.zeros(grid.field_shape))
    np.testing.assert_allclose(spsolve(matrix, rhs), np.tile(grid.coordinates[0], 7), atol=1e-12)


@pytest.mark.parametrize("average", ["harmonic", "arithmetic"])
def test_conservative_flux(average):
    """Check interface transmission, global conservation and energy sign."""
    grid = Grid(shape=(6,), boundaries=Boundaries(left=even, right=even))
    operator = grid.diffusion(coefficient=[1, 1, 1, 4, 4, 4], average=average)
    matrix = operator.to_sparse()
    assert matrix[2, 3] == pytest.approx(1.6 if average == "harmonic" else 2.5)
    field = np.arange(6.0) ** 2
    flux = operator.apply(field)
    np.testing.assert_allclose(matrix @ field, flux)
    mass = np.array([0.5, 1, 1, 1, 1, 0.5])
    assert abs(mass @ flux) < 1e-12
    assert (mass * field) @ flux < 0


@pytest.mark.parametrize("system,expected", [("cylindrical", 4), ("spherical", 6)])
def test_radial_laplacian(system, expected):
    """The radial Laplacian of r squared is twice the geometric dimension."""
    radius = np.linspace(1, 2, 16)
    grid = Grid(
        system=system, coordinates=(radius,), boundaries=Boundaries(left=one_sided, right=one_sided)
    )
    np.testing.assert_allclose(grid.laplacian().apply(radius**2), expected, atol=1e-11)
    np.testing.assert_allclose(grid.divergence((radius**2,)), (expected / 2 + 1) * radius, atol=0.05)


def test_cartesian_vector_calculus():
    """Check axis ordering and curl orientation with a rotating field."""
    grid = Grid(
        shape=(7, 8, 9),
        spacing=(0.1, 0.2, 0.3),
        boundaries=Boundaries(
            **dict.fromkeys(("left", "right", "bottom", "top", "front", "back"), one_sided)
        ),
    )
    z, y, x = np.meshgrid(*grid.coordinates[::-1], indexing="ij")
    np.testing.assert_allclose(grid.divergence((x, y, z)), 3, atol=1e-12)
    np.testing.assert_allclose(grid.curl((-y, x, z)), [0 * x, 0 * y, 2 + 0 * z], atol=1e-12)


@pytest.mark.parametrize("system", ["spherical", "cylindrical"])
def test_angular_coordinates(system):
    """The Cartesian x coordinate is harmonic in either coordinate system."""
    radius = np.linspace(1, 2, 14)
    angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    if system == "spherical":
        polar = np.linspace(0.4, 2.7, 45)
        coordinates = (radius, polar, angle)
        faces = Boundaries(
            left=one_sided, right=one_sided, bottom=one_sided, top=one_sided, front=periodic, back=periodic
        )
        field = radius * np.sin(polar[:, None]) * np.cos(angle[:, None, None])
    else:
        coordinates = (radius, angle, np.linspace(0, 1, 7))
        faces = Boundaries(
            left=one_sided, right=one_sided, bottom=periodic, top=periodic, front=one_sided, back=one_sided
        )
        field = radius * np.cos(angle[:, None]) * np.ones((7, 1, 1))
    grid = Grid(coordinates=coordinates, system=system, boundaries=faces, accuracy=4)
    np.testing.assert_allclose(grid.laplacian().apply(field), 0, atol=2e-5)
    gradient = [component.apply(field) for component in grid.gradient()]
    np.testing.assert_allclose(sum(component**2 for component in gradient), 1, atol=1e-5)
    np.testing.assert_allclose(grid.curl(gradient), 0, atol=1e-9)


def test_periodic_diffusion_refinement():
    """Recover (a u')' for a = 2 + sin(x), u = cos(x)."""
    errors = []
    for count in (32, 64, 128):
        grid = Grid(
            shape=(count,), spacing=2 * np.pi / count, boundaries=Boundaries(left=periodic, right=periodic)
        )
        x = grid.coordinates[0]
        result = grid.diffusion(coefficient=2 + np.sin(x)).apply(np.cos(x))
        errors.append(max(abs(result + 2 * np.cos(x) + np.sin(2 * x))))
    np.testing.assert_allclose(np.log2(np.array(errors[:-1]) / errors[1:]), 2, atol=0.06)


def test_eighth_order_periodic_first_derivative():
    """Resolve eighth-order decay before reaching the floating point floor."""
    errors = []
    for count in (16, 32, 64):
        grid = Grid(
            shape=(count,),
            spacing=2 * np.pi / count,
            accuracy=8,
            boundaries=Boundaries(left=periodic, right=periodic),
        )
        x = grid.coordinates[0]
        errors.append(max(abs(grid.derivative(axis="x").apply(np.sin(x)) - np.cos(x))))
    np.testing.assert_allclose(np.log2(np.array(errors[:-1]) / errors[1:]), 8, atol=0.1)
