Getting started
===============

Suppose you know the temperature at evenly spaced points along a rod. How
quickly does it change from one point to the next? Build a derivative matrix,
apply it to the temperatures, and check the slopes at both ends and the center.

Install PyFinitDiff
-------------------

In a Python 3.10 or later environment, run:

.. code-block:: console

    $ python -m pip install PyFinitDiff

Measure the slope along a rod
-----------------------------

Place 17 samples along a rod extending from −1 to 1 metre. For a first check,
give it a known temperature profile: :math:`T(x)=20+3x^2` in degrees Celsius
when :math:`x` is measured in metres. Its exact slope is :math:`6x`.

.. code-block:: python

    import numpy as np
    from PyFinitDiff import BoundaryValue
    from PyFinitDiff.finite_difference_1D import Boundaries, FiniteDifference

    x = np.linspace(-1.0, 1.0, 17)
    temperature = 20 + 3 * x**2
    ends = Boundaries(left=BoundaryValue.NONE, right=BoundaryValue.NONE)
    slope_matrix = FiniteDifference(
        n_x=x.size, dx=x[1] - x[0], derivative=1, accuracy=2, boundaries=ends
    ).triplet.to_scipy_sparse()

    slope = slope_matrix @ temperature
    print(slope[[0, 8, 16]])  # [-6.  0.  6.] °C/m
    np.testing.assert_allclose(slope, 6 * x, atol=1e-12)

The negative slope on the left means the rod gets cooler as you move toward
its center. The slope reaches zero there and changes sign on the right.
Each interior row uses the samples on either side. At the ends,
``BoundaryValue.NONE`` selects a one-sided formula using samples inside the rod.

The matrix depends on the grid, spacing, stencil, and boundary conditions.
Reuse it for another temperature reading on the same grid. For example, a
uniform 5 °C rise leaves every slope unchanged:

.. code-block:: python

    warmer_slope = slope_matrix @ (temperature + 5)
    np.testing.assert_allclose(warmer_slope, slope, atol=1e-12)

Differentiate a volume
----------------------

For an array of measurements, ``get_array_derivative`` builds and applies the
operator in one call. A 2D array uses ``(y, x)`` order and a 3D array uses
``(z, y, x)``. Pass the physical spacings by name, especially when they differ.

The example below computes the **Laplacian** of a dimensionless field. Setting
``derivative=2`` with all axes enabled sums the three second derivatives.
For :math:`f=x^2+2y^2+3z^2`, their contributions are 2, 4, and 6 per square
metre.

.. code-block:: python

    import numpy as np
    from PyFinitDiff import BoundaryValue
    from PyFinitDiff.finite_difference_3D import Boundaries, get_array_derivative

    dz, dy, dx = 0.5, 0.25, 0.125  # metres
    z, y, x = np.indices((7, 9, 11))
    field = (x * dx)**2 + 2 * (y * dy)**2 + 3 * (z * dz)**2
    inside = BoundaryValue.NONE
    faces = Boundaries(left=inside, right=inside, bottom=inside,
                       top=inside, front=inside, back=inside)
    laplacian = get_array_derivative(
        array=field, derivative=2, accuracy=2, dx=dx, dy=dy, dz=dz, boundaries=faces
    )
    print(laplacian.shape)  # (7, 9, 11)
    np.testing.assert_allclose(laplacian, 12, atol=1e-12, rtol=0)

For a single directional derivative, enable only the axis you need.
For example, the same call with ``derivative=1``, ``y_derivative=False``, and
``z_derivative=False`` returns the x slope in every voxel.

Explore a worked problem
------------------------

* :ref:`sphx_glr_gallery_extras_derivative_convergence.py` measures what you
  gain by refining the grid or increasing the stencil accuracy.
* :ref:`sphx_glr_gallery_extras_cooling_plate.py` uses a 2D Laplacian to
  predict how a hot spot spreads over time.
* :ref:`sphx_glr_gallery_extras_spherical_harmonic_3d.py` uses a 3D Laplacian and a radial
  potential to compute the oscillator’s :math:`p_z` state and check its angular profile.
