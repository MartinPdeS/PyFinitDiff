Getting started
===============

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

Differentiate a volume
----------------------

Arrays use the order (z, y, x). For a Laplacian, enable all three axes and
request the second derivative. Here the exact result for the quadratic field
is 12 everywhere. One-sided stencils include the faces, edges, and corners
in that check.

.. code-block:: python

    import numpy as np
    from PyFinitDiff import BoundaryValue
    from PyFinitDiff.finite_difference_3D import Boundaries, get_array_derivative

    dz, dy, dx = 0.5, 0.25, 0.125
    z, y, x = np.indices((7, 9, 11))
    field = (x * dx)**2 + 2 * (y * dy)**2 + 3 * (z * dz)**2
    one_sided = BoundaryValue.NONE
    faces = Boundaries(left=one_sided, right=one_sided, bottom=one_sided,
                       top=one_sided, front=one_sided, back=one_sided)
    laplacian = get_array_derivative(array=field, derivative=2, accuracy=2,
                                     dx=dx, dy=dy, dz=dz, boundaries=faces)
    np.testing.assert_allclose(laplacian, 12)

For a sparse eigenproblem, see :ref:`sphx_glr_gallery_extras_box_mode_3d.py`.
