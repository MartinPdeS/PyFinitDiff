Getting started
===============

Install with ``python -m pip install PyFinitDiff``. Add the ``examples`` extra
for plotting. Version 3 uses a single grid API across dimensions.

Differentiate a sampled field
-----------------------------

Here the coordinate is in metres. The slope has units of inverse metres.
The endpoint formulas use only samples inside the domain.

.. code-block:: python

    import numpy as np
    from PyFinitDiff import Boundaries, BoundaryValue, Grid

    x = np.linspace(0, 1, 65)
    edge = BoundaryValue.ONE_SIDED
    grid = Grid(coordinates=(x,), accuracy=4, boundaries=Boundaries(left=edge, right=edge))
    slope = grid.derivative(axis="x").apply(np.sin(x))
    print(np.max(np.abs(slope - np.cos(x))))

Compose and export
------------------

Grid counts and spacings follow physical order. A grid with counts
``(nx, ny, nz)`` acts on fields of shape ``(nz, ny, nx)``. Sparse matrices
act on C-flattened vectors. Use matching physical coordinates and units
when combining maps. Shape checks alone cannot detect different spacings.

.. code-block:: python

    from PyFinitDiff import Diagonal

    grid = Grid(shape=(80, 60), spacing=(0.1, 0.2), accuracy=4)
    x, y = grid.coordinates
    potential = ((x - 4)**2 + (y[:, None] - 6)**2) / 2
    hamiltonian = -0.5 * grid.laplacian() + Diagonal(potential)
    matrix = hamiltonian.to_sparse(format="csc")
    linear = hamiltonian.to_linear_operator()
    dx, dy = grid.gradient()
    mixed = (dx @ dy).apply(potential)
    print(matrix.shape, linear.shape, mixed.shape)

The Hamiltonian uses dimensionless oscillator units. Multiplication by
``@`` applies the right operand first. Use ``to_triplet()`` to export
integer rows, integer columns and numeric values. Direct application and
SciPy linear operators avoid global sparse assembly. The optional
``to_gpu()`` method assembles on the host and transfers CSR to CuPy.
Install the ``gpu`` extra on CUDA 12 or install a compatible CuPy separately.

Solve a boundary value problem
------------------------------

For a dimensionless rod solve :math:`u''=2` with a prescribed left value
and a right outward derivative. The exact solution is :math:`1+x^2`.

.. code-block:: python

    from scipy.sparse.linalg import spsolve
    from PyFinitDiff import Dirichlet, Neumann

    faces = Boundaries(left=Dirichlet(value=1), right=Neumann(value=2))
    grid = Grid(shape=(41,), spacing=0.025, boundaries=faces)
    matrix, rhs = grid.system_matrix(operator=grid.laplacian(), rhs=np.full(41, 2.0))
    solution = spsolve(matrix, rhs)
    print(np.max(np.abs(solution - 1 - grid.coordinates[0]**2)))

See :doc:`theory` for face conventions and :doc:`validation` for error measurements.
