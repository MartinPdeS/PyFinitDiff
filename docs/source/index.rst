PyFinitDiff
===========

Construct sparse finite-difference matrices on one- and two-dimensional grids.
Choose the derivative order, grid spacing, stencil accuracy, and boundary
conditions, then apply the matrix to sampled data or use it in an eigenproblem.

Getting started
---------------

Install PyFinitDiff with Python 3.10 or later::

    python -m pip install PyFinitDiff

To differentiate samples of a quadratic on a uniform grid, use one-sided
differences at the two ends::

    import numpy as np
    from PyFinitDiff import BoundaryValue
    from PyFinitDiff.finite_difference_1D import Boundaries, FiniteDifference

    x = np.linspace(-1, 1, 17)
    operator = FiniteDifference(
        n_x=x.size,
        dx=x[1] - x[0],
        derivative=1,
        accuracy=4,
        boundaries=Boundaries(left=BoundaryValue.NONE, right=BoundaryValue.NONE),
    ).triplet.to_scipy_sparse()
    np.testing.assert_allclose(operator @ (x**2), 2 * x, atol=1e-12)

See the :doc:`gallery/index` for matrix visualizations and eigenmode examples.

.. toctree::
   :maxdepth: 2

   gallery/index
   code
   theory
   references
