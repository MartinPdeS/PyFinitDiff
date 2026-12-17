.. title:: PyFinitDiff

.. image:: ../images/logo-light.svg
   :alt: PyFinitDiff — Sparse finite-difference matrices
   :align: center
   :width: 520px
   :class: only-light

.. image:: ../images/logo-dark.svg
   :alt: PyFinitDiff — Sparse finite-difference matrices
   :align: center
   :width: 520px
   :class: only-dark

Build sparse and matrix-free operators on Cartesian, cylindrical and spherical grids.
Choose the derivative order, grid spacing, stencil accuracy, and boundary
conditions, then apply the matrix to sampled data or use it in a numerical solver.

.. button-ref:: getting_started
   :ref-type: doc
   :color: primary

   Build your first derivative matrix

From grid points to a sparse matrix
-----------------------------------

A finite-difference stencil approximates a derivative by weighting nearby
samples. In a sparse matrix, each row stores the weights for one grid point.

.. figure:: _static/homepage-stencil.png
   :figclass: homepage-figure
   :alt: A five-point stencil with a central weight of minus four and four neighboring weights of plus one, next to the sparse matrix with that row highlighted.

   A unit-spaced 2D Laplacian uses the center and its four nearest neighbors.
   The highlighted matrix row contains the five weights shown on the grid.
   :ref:`See how the matrix is assembled <sphx_glr_gallery_triplets_plot_triplets_0.py>`.

Use the matrix in a solver
--------------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Heat flow on a plate
      :link: gallery/extras/cooling_plate
      :link-type: doc

      .. image:: _static/homepage-cooling-plate.png
         :class: homepage-figure
         :alt: Four temperature maps showing a copper plate cooling over six seconds.

      Evolve the temperature on a 2D grid with a sparse Laplacian and edges
      held at 0 °C.

   .. grid-item-card:: A four-lobed orbital
      :link: gallery/volumes/oscillator_dxy
      :link-type: doc

      .. image:: _static/homepage-orbital.png
         :class: homepage-figure
         :alt: A slice through the center of the oscillator showing four lobes with alternating wavefunction signs.

      Build a 3D Hamiltonian and use a sparse eigensolver to recover the
      d\ :sub:`xy` mode, shown here in a slice through the center.

.. toctree::
   :maxdepth: 2
   :hidden:

   Start <getting_started>
   Guide <theory>
   Validation <validation>
   Examples <gallery/index>
   API <code>
   Resources <references>
