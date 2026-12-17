Numerical validation
====================

Boundary accuracy
-----------------

On a unit interval, the exact second derivative of
:math:`u(y)=\cos(\pi y)` is :math:`-\pi^2 u`. With even reflection
on both faces the fourth-order stencil should reduce the maximum error
by about sixteen each time the spacing halves. Include endpoints and
the first interior row. Testing only the center can miss a reflection error.

.. list-table:: Maximum absolute error on a rectangular grid
   :header-rows: 1

   * - Samples along y
     - Error
     - Observed order
   * - 17
     - 1.6244e-4
     - —
   * - 33
     - 1.0178e-5
     - 4.00
   * - 65
     - 6.3657e-7
     - 4.00

.. figure:: gallery/extras/images/sphx_glr_derivative_convergence_001.png
   :alt: Log-log plot comparing second- and fourth-order slope errors.

   The :doc:`sine-wave example <gallery/extras/derivative_convergence>`
   independently checks the interior first derivative at fixed wavelength.
   The gallery rebuilds the figure from the computed errors.

Reproduce the checks
--------------------

Run ``python -m pytest`` from the checkout. The tests cover polynomial
moments, discrete string eigenvalues, graded grids, metric factors and
complex adjoints. Conservation and weighted symmetry are separate
invariants. Agreement of sparse and matrix-free outputs checks the
implementation across representations.

Run ``python benchmarks/assembly.py`` after installing the checkout.
It reports median elapsed times over seven runs and separately measures
peak traced allocations. These exclude some native allocations and are
not process peak RSS. Compare runs on the same hardware and Python stack.

Matrix identities
-----------------

Run ``python -m pytest tests/test_matrices.py`` to check the collocated
curl of a gradient and divergence of a curl, and to compare the staggered
product with the direct Laplacian. Bloch tests use a complex plane wave,
including a stencil wider than one period. The analytic three-point
symbol and the observed fourth-order slope error provide separate
frequency-response checks.
