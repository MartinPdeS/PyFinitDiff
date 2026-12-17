.. _theory:

Finite differences on tensor grids
====================================

For a uniform spacing :math:`h`, a row of a first-derivative matrix
approximates the slope at sample :math:`i` by summing weighted neighboring
samples:

.. math::

   (D f)_i = \frac{1}{h} \sum_j w_j f_{i+j}.

For example, the second-order central stencil uses weights
:math:`-1/2` and :math:`+1/2` at offsets :math:`-1` and :math:`+1`.
The weights sum to zero, so a constant has zero derivative. For a linear
function the weighted offsets sum to one, so the stencil recovers the slope.

At either end of a finite grid some neighbors fall outside the domain.
Set the corresponding boundary to ``BoundaryValue.ONE_SIDED`` to use a one-sided
stencil where the central stencil extends past that end. The
:doc:`getting-started example <getting_started>` applies this choice at
both ends.

Stencils and grids
------------------

Fornberg's recurrence computes weights at zero for offsets relative to
the evaluation point. Uniform central formulas exploit parity. One-sided
and irregular formulas use derivative order plus requested accuracy
samples. Coordinates must increase strictly. High orders, clustered
nodes and small spacings can amplify roundoff. Check refinement in the
physical regime of interest. See :doc:`references`.

For example, ``Stencil(derivative=2, accuracy=4).truncation_error``
gives the power and coefficient multiplying the leading higher derivative
under uniform dilation. Custom offsets carry their own physical spacing.

Face conventions
----------------

* Left/right, bottom/top and front/back refer to low/high values along
  successive physical axes. ZERO supplies zero exterior samples. The
  stored endpoints remain unknowns.
* SYMMETRIC and ANTI_SYMMETRIC reflect about the endpoint with even
  and odd parity. For odd continuation the supplied endpoint must vanish
  for a continuous field. Use explicit constraints to prescribe values.
* PERIODIC wraps a pair of uniform faces. Exclude the repeated endpoint.
* ONE_SIDED uses a shifted interior stencil. Dirichlet, Neumann and Robin
  faces also use interior stencils until ``system_matrix`` imposes equations.
  Robin data specify alpha times the field plus beta times its outward
  normal derivative. At corners a value condition wins, then physical
  axis order resolves derivative conditions. Conflicting values raise.
  Pure Neumann Poisson equations require compatible data and a gauge.
  Row replacement can break symmetry. Use a general linear solver.

Fluxes and geometry
-------------------

``grid.diffusion(coefficient=a)`` approximates the divergence of a weighted
gradient on uniform second-order Cartesian grids. The harmonic face mean
represents two half cells in series. Choose ``average="arithmetic"`` for
a linearly interpolated face value. Each shared flux enters adjacent cells
with opposite signs. Symmetric endpoints have half volumes. Periodic,
zero exterior and prescribed equation faces are also supported.

Use ``Grid(coordinates=(r, phi, z), system="cylindrical")`` or
``Grid(coordinates=(r, theta, phi), system="spherical")`` with positive
radii and angles in radians. Exclude the polar singularities at zero and
pi. Trailing axes may be omitted for invariant fields. The coordinate
derivative is a raw partial. Gradient, divergence, curl and the scalar
Laplacian include physical metric factors. Curl requires three components.

Vector matrices
---------------

For N scalar samples, stack d physical components as d consecutive
C-flattened vectors. On a three-dimensional grid the gradient is
3N by N, the divergence is N by 3N and the curl is 3N by 3N.
These collocated matrices use the same physical scale factors as the
field operations.

.. code-block:: python

    from PyFinitDiff import Grid

    grid = Grid(shape=(12, 10, 8), spacing=(0.1, 0.2, 0.3))
    gradient = grid.gradient_matrix()
    divergence = grid.divergence_matrix()
    curl = grid.curl_matrix()
    print(gradient.shape, divergence.shape, curl.shape)

For a direct second derivative use ``grid.laplacian().to_sparse()``.
Two centered first derivatives couple every other sample and lose
the alternating mode on an even periodic grid. If the fluxes themselves
matter, build a compatible pair on a uniform second-order Cartesian grid.

.. code-block:: python

    from PyFinitDiff import Boundaries, BoundaryValue

    periodic = BoundaryValue.PERIODIC
    grid = Grid(shape=(32,), spacing=0.1, boundaries=Boundaries(left=periodic, right=periodic))
    gradient, divergence = grid.staggered_matrices()
    laplacian = divergence @ gradient
    print(gradient.shape, laplacian.nnz)

The gradient maps nodes to faces oriented in the positive axis direction.
The divergence maps face fluxes back to nodes. For a line of n nodes,
start with n minus one internal faces. Include one face per zero exterior
end, omit a reflected end, or include one seam for a periodic or Bloch pair.
An even reflection uses half the nodal volume at that end. The matrices
use axis order for the face blocks and C order inside each block.

Bloch phases and Fourier symbols
--------------------------------

For a uniform axis of period L, store one period without repeating the
endpoint. Use the same signed phase on both faces. Positive wraps multiply
the field by exp(i phase) and negative wraps use the conjugate. For a
coefficient in a diffusion matrix the material itself repeats periodically.

.. code-block:: python

    import numpy as np
    from PyFinitDiff import Bloch, Boundaries, Grid, Stencil

    length = 2.0  # metres
    count = 64
    step = length / count
    phase = 0.6  # radians
    face = Bloch(phase=phase)
    grid = Grid(shape=(count,), spacing=step, boundaries=Boundaries(left=face, right=face))
    matrix = grid.laplacian().to_sparse(dtype=np.complex128)
    wavenumber = (2 * np.pi + phase) / length
    wave = np.exp(1j * wavenumber * grid.coordinates[0])
    symbol = Stencil(derivative=2).symbol(wavenumber=wavenumber, spacing=step)
    np.testing.assert_allclose(matrix @ wave, symbol * wave, atol=1e-10)

The symbol describes a translation-invariant row. Boundary rows with
one-sided or reflected stencils have different responses. Explicit
``dtype`` in sparse and triplet exports controls storage precision after
assembly. Complex matrices require complex storage.
