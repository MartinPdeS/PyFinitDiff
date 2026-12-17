"""Public API, representation, memory and validation contracts."""

import tracemalloc
from timeit import repeat
import numpy as np
import pytest
from scipy import sparse
from PyFinitDiff import Boundaries, BoundaryValue, Diagonal, Dirichlet, Grid, Robin, Stencil


@pytest.mark.parametrize("shape", [(13,), (13, 8), (13, 8, 7)])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_composition(shape, accuracy):
    """Check all exports against the complex adjoint of a composed sparse map."""
    grid = Grid(
        shape=shape,
        spacing=(0.2, 0.7, 0.5)[: len(shape)],
        accuracy=accuracy,
        boundaries=Boundaries(left=BoundaryValue.SYMMETRIC, right=BoundaryValue.ANTI_SYMMETRIC),
    )
    random = np.random.default_rng(42)
    field = random.normal(size=grid.field_shape) + 1j * random.normal(size=grid.field_shape)
    operator = -0.5 * grid.laplacian() + 2j * Diagonal(field) @ grid.derivative(axis="x")
    matrix = operator.to_sparse(format="csc")
    entries = operator.to_triplet()
    exported = sparse.coo_matrix((entries.values, (entries.rows, entries.columns)), shape=matrix.shape)
    assert (exported - matrix).nnz == 0
    assert entries.rows.dtype.kind == "i"
    linear = operator.to_linear_operator()
    vector = field.ravel()
    np.testing.assert_allclose(operator.apply(field).ravel(), matrix @ vector, atol=1e-11)
    np.testing.assert_allclose(linear @ vector, matrix @ vector, atol=1e-11)
    np.testing.assert_allclose(linear.H @ vector, matrix.getH() @ vector, atol=1e-11)


@pytest.mark.parametrize("shape", [(19,), (19, 13), (19, 13, 9)])
def test_reference_laplacian(shape):
    """Compare every sparse entry against independent tridiagonal factors."""
    reference = sparse.csr_matrix((1, 1))
    for count in shape:
        line = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(count, count))
        reference = sparse.kronsum(reference, line)
    actual = Grid(shape=shape).laplacian().to_sparse()
    assert (reference - actual).nnz == 0


def test_matrix_free_storage(monkeypatch):
    """Construction should store line factors only, even for large volumes."""
    tracemalloc.start()
    try:
        operator = Grid(shape=(512, 512, 512)).laplacian().to_linear_operator()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4_000_000
    assert operator.shape == (512**3,) * 2
    monkeypatch.setattr(sparse, "kron", None)
    small = Grid(shape=(31, 17, 13)).laplacian()
    assert small.apply(np.ones(small.shape))[1, 1, 1] == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(shape=(0,)),
        dict(shape=(True,)),
        dict(shape=(3,), spacing=np.inf),
        dict(shape=(3,), accuracy=3),
        dict(shape=(1, 2, 3, 4)),
        dict(coordinates=([0, 2, 1],)),
        dict(shape=(4,), boundaries=Boundaries(top=BoundaryValue.SYMMETRIC)),
        dict(shape=(5,), boundaries=Boundaries(left=BoundaryValue.PERIODIC)),
        dict(shape=(7,), system="cylindrical"),
        dict(shape=(2,), spacing=(1, 2)),
        dict(coordinates=([1, 2], [0, 1]), system="spherical"),
    ],
)
def test_invalid_grids(options):
    """Reject invalid domains before entering a kernel."""
    with pytest.raises(ValueError):
        Grid(**options)


def test_invalid_operations():
    """Reject inconsistent shape, unsupported closures and degenerate equations."""
    grid = Grid(shape=(7,))
    with pytest.raises(ValueError):
        grid.laplacian().apply(np.ones((7, 1)))
    with pytest.raises(ValueError):
        grid.derivative(axis="y")
    with pytest.raises(ValueError):
        grid.laplacian() + Diagonal(np.ones(6))
    with pytest.raises(ValueError):
        Stencil(derivative=1, offsets=(0, 0))
    with pytest.raises(ValueError):
        Robin(alpha=0, beta=0, value=1)
    with pytest.raises(ValueError):
        grid.diffusion(coefficient=np.zeros(7))
    with pytest.raises(ValueError):
        Grid(shape=(3,), accuracy=4, boundaries=Boundaries(left=BoundaryValue.ONE_SIDED)).laplacian()
    with pytest.raises(ValueError):
        Grid(shape=(1,), boundaries=Boundaries(left=BoundaryValue.SYMMETRIC)).laplacian()
    corners = Grid(shape=(5, 6), boundaries=Boundaries(left=Dirichlet(value=0), top=Dirichlet(value=1)))
    with pytest.raises(ValueError, match="corner"):
        corners.system_matrix(operator=corners.laplacian(), rhs=np.zeros((6, 5)))


def test_custom_stencil():
    """Recover a polynomial derivative on an asymmetric physical stencil."""
    stencil = Stencil(derivative=2, offsets=(-0.4, -0.1, 0.2, 0.6))
    x = np.asarray(stencil.offsets)
    assert np.dot(stencil.weights, x**3 + 2 * x**2 + 3 * x + 4) == pytest.approx(4)


def test_gpu():
    """Check optional device CSR against the host implementation."""
    cupy = pytest.importorskip("cupy")
    if not cupy.cuda.runtime.getDeviceCount():
        pytest.skip("No CUDA device")
    operator = Grid(shape=(11, 9)).laplacian()
    field = np.arange(99, dtype=float)
    np.testing.assert_allclose(
        (operator.to_gpu() @ cupy.asarray(field)).get(), operator.to_sparse() @ field
    )


def test_assembly_cost_against_kronecker_sum():
    """Catch order-of-magnitude slowdowns relative to SciPy on the same host."""
    count = 128
    factor = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(count, count))
    baseline = min(repeat(lambda: sparse.kronsum(factor, factor, format="csr"), number=3, repeat=3))
    elapsed = min(repeat(lambda: Grid(shape=(count, count)).laplacian().to_sparse(), number=3, repeat=3))
    assert elapsed < 15 * baseline
