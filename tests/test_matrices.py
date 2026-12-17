"""Matrix layout, face closures and frequency-response regressions."""

import tracemalloc
import numpy as np
import pytest
from PyFinitDiff import Bloch, Boundaries, BoundaryValue, Diagonal, Grid, Stencil


@pytest.mark.parametrize("system", ["cartesian", "cylindrical", "spherical"])
def test_vector_blocks(system):
    """Check component-major layout and differential identities on unequal axes."""
    grid = Grid(
        coordinates=(np.linspace(1, 2, 7), np.linspace(0.4, 2.0, 8), np.arange(9) * 0.3), system=system
    )
    random = np.random.default_rng(42)
    field = random.normal(size=grid.field_shape)
    vector = random.normal(size=(3, *grid.field_shape))
    gradient = grid.gradient_matrix()
    divergence = grid.divergence_matrix()
    curl = grid.curl_matrix()
    np.testing.assert_allclose(
        gradient @ field.ravel(), np.stack([op.apply(field) for op in grid.gradient()]).ravel(), atol=1e-12
    )
    np.testing.assert_allclose(divergence @ vector.ravel(), grid.divergence(vector).ravel(), atol=1e-12)
    np.testing.assert_allclose(curl @ vector.ravel(), np.stack(grid.curl(vector)).ravel(), atol=1e-12)
    np.testing.assert_allclose((curl @ gradient).data, 0, atol=1e-12)
    np.testing.assert_allclose((divergence @ curl).data, 0, atol=1e-12)


@pytest.mark.parametrize(
    "face", [BoundaryValue.ZERO, BoundaryValue.SYMMETRIC, BoundaryValue.PERIODIC, Bloch(phase=0.73)]
)
def test_staggered_product(face):
    """Check all rows including exterior, reflected and wrapped faces."""
    grid = Grid(
        shape=(9, 7, 5),
        spacing=(0.2, 0.3, 0.5),
        boundaries=Boundaries(left=face, right=face, top=BoundaryValue.SYMMETRIC),
    )
    gradient, divergence = grid.staggered_matrices()
    reference = grid.laplacian().to_sparse()
    np.testing.assert_allclose((divergence @ gradient - reference).data, 0, atol=1e-12)
    flux = grid.diffusion(coefficient=np.ones(grid.field_shape))
    np.testing.assert_allclose((flux.to_sparse() - reference).data, 0, atol=1e-12)


def test_checkerboard_and_face_adjoint():
    """The periodic staggered pair retains the Nyquist mode."""
    periodic = BoundaryValue.PERIODIC
    grid = Grid(shape=(16,), spacing=0.25, boundaries=Boundaries(left=periodic, right=periodic))
    alternating = (-1.0) ** np.arange(16)
    gradient, divergence = grid.staggered_matrices()
    assert (gradient.getH() + divergence).nnz == 0
    np.testing.assert_allclose(divergence @ (gradient @ alternating), -64 * alternating)
    np.testing.assert_allclose(grid.gradient_matrix() @ alternating, 0)


@pytest.mark.parametrize("count", [2, 17])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_bloch_symbol(count, order):
    """Verify multiple wraps, signs and conjugation independently of grid size."""
    phase = 0.75
    step = 0.2
    face = Bloch(phase=phase)
    grid = Grid(shape=(count,), spacing=step, accuracy=8, boundaries=Boundaries(left=face, right=face))
    derivative = grid.derivative(axis="x", order=order)
    matrix = derivative.to_sparse()
    wavenumber = (phase + 2 * np.pi) / (count * step)
    wave = np.exp(1j * wavenumber * grid.coordinates[0])
    symbol = Stencil(derivative=order, accuracy=8).symbol(wavenumber=wavenumber, spacing=step)
    np.testing.assert_allclose(matrix @ wave, symbol * wave, atol=1e-11)
    np.testing.assert_allclose(derivative.apply(wave), symbol * wave, atol=1e-11)
    np.testing.assert_allclose(derivative.to_linear_operator().H @ wave, matrix.getH() @ wave, atol=1e-11)
    np.testing.assert_allclose((matrix.getH() - (-1) ** order * matrix).data, 0, atol=1e-11)
    assert derivative.to_triplet(dtype=np.complex64).values.dtype == np.complex64
    with pytest.raises(ValueError):
        derivative.to_sparse(dtype=np.float32)


def test_symbol_accuracy():
    """Compare against the analytic second-order three-point response."""
    frequencies = np.linspace(0, np.pi, 17)
    symbol = Stencil(derivative=2).symbol(wavenumber=frequencies)
    np.testing.assert_allclose(symbol, -4 * np.sin(frequencies / 2) ** 2, atol=1e-14)
    errors = abs(
        Stencil(derivative=1, accuracy=4).symbol(wavenumber=np.array([0.2, 0.1, 0.05]))
        / np.array([0.2, 0.1, 0.05])
        - 1j
    )
    np.testing.assert_allclose(np.log2(errors[:-1] / errors[1:]), 4, atol=0.02)


def test_storage_and_broadcast():
    """Keep compact metric factors until a full sparse matrix is requested."""
    coordinates = (np.linspace(1, 2, 96), np.linspace(0.1, 3, 96), np.arange(96) * 2 * np.pi / 96)
    tracemalloc.start()
    try:
        operator = Grid(coordinates=coordinates, system="spherical").laplacian()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert operator.shape == (96, 96, 96)
    assert peak < 2_000_000
    values = np.arange(4.0)
    diagonal = Diagonal(values, shape=(3, 4))
    values[:] = 0
    matrix = diagonal.to_sparse(format="csc", dtype=np.float32)
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix.diagonal(), np.tile(np.arange(4), 3))


def test_invalid_face_and_matrix_requests():
    """Reject ambiguous phase conventions and unsupported staggered closures."""
    with pytest.raises(ValueError):
        Grid(shape=(8,), boundaries=Boundaries(left=Bloch(phase=1), right=Bloch(phase=-1)))
    with pytest.raises(ValueError):
        Bloch(phase=np.inf)
    with pytest.raises(ValueError):
        Grid(shape=(8,), accuracy=4).staggered_matrices()
    with pytest.raises(ValueError):
        Grid(shape=(8, 9)).curl_matrix()
    with pytest.raises(ValueError):
        Grid(shape=(8,)).laplacian().to_sparse(dtype=int)
