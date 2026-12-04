PyFinitDiff
===========

.. image:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/HEAD/docs/images/logo.png
   :alt: PyFinitDiff logo
   :width: 100%

.. list-table::
   :width: 100%
   :widths: 35 65
   :header-rows: 1

   * - Badge
     - Status
   * - Python versions
     - |mps-python|
   * - Documentation
     - |mps-docs|
   * - Tests
     - |mps-ci| |mps-coverage|
   * - PyPI
     - |mps-pypi| |mps-downloads|
   * - Conda
     - |mps-conda| |mps-conda-downloads| |mps-conda-release|

A package for generating finite-difference matrices, particularly suited for physics and engineering applications.

Construct 1D, 2D and 3D sparse derivative operators from the mesh spacing, derivative order,
accuracy, and boundary conditions. Inspect the matrix entries before combining the
operator with a potential or solving an eigenvalue problem.

Installation
------------

Requires Python ``>=3.10``.

.. code-block:: console

   $ python -m pip install PyFinitDiff

Install from the ``martinpdes`` Conda channel:

.. code-block:: console

   $ conda install -c martinpdes pyfinitdiff

For an editable source installation:

.. code-block:: console

   $ git clone https://github.com/MartinPdeS/PyFinitDiff.git
   $ cd PyFinitDiff
   $ python -m pip install -e .

Inspect a two-dimensional finite-difference stencil
---------------------------------------------------

.. code-block:: python

   """
   Inspect the sparse pattern of a five-point stencil
   ==================================================

   On a square grid the second-order Laplacian couples each interior sample
   to its four nearest neighbors. The five stencil weights become five
   bands of nonzero entries when the grid is flattened into a vector.
   """

   import matplotlib.pyplot as plt
   import numpy as np
   from PyFinitDiff.finite_difference_2D import Boundaries, FiniteDifference

   n_x = n_y = 9
   laplacian = FiniteDifference(
       n_x=n_x, n_y=n_y, dx=1, dy=1, derivative=2, accuracy=2, boundaries=Boundaries()
   ).triplet.to_scipy_sparse().tocsr()
   center = n_y // 2 * n_x + n_x // 2
   stencil = laplacian.getrow(center).toarray().reshape(n_y, n_x)
   neighbor_y, neighbor_x = stencil.nonzero()
   matrix_rows, matrix_columns = laplacian.nonzero()
   np.testing.assert_array_equal(np.sort(stencil[neighbor_y, neighbor_x]), [-4, 1, 1, 1, 1])

   figure, (grid_axis, matrix_axis) = plt.subplots(1, 2, figsize=(7.6, 3.6), layout="constrained")
   grid_y, grid_x = np.indices(stencil.shape)
   grid_axis.scatter(grid_x, grid_y, color="#dbe4ef", s=17)
   grid_axis.scatter(neighbor_x, neighbor_y, color="#006fc7", s=250, zorder=2)
   grid_axis.scatter(n_x // 2, n_y // 2, color="#101d46", s=250, zorder=3)
   for y, x in zip(neighbor_y, neighbor_x):
       grid_axis.text(x, y, f"{stencil[y, x]:+.0f}", ha="center", va="center", color="white", zorder=4)
   grid_axis.set(
       aspect="equal",
       title="Five-point stencil",
       xlabel="x index",
       ylabel="y index",
       xlim=(-0.5, n_x - 0.5),
       ylim=(-0.5, n_y - 0.5),
       xticks=[0, 4, 8],
       yticks=[0, 4, 8],
   )
   matrix_axis.scatter(matrix_columns, matrix_rows, color="#006fc7", s=6, linewidths=0)
   matrix_axis.scatter(laplacian.getrow(center).indices, np.full(neighbor_x.size, center), color="#101d46", s=13)
   matrix_axis.set(
       aspect="equal",
       title="Sparse Laplacian",
       xlabel="Column",
       ylabel="Row",
       xlim=(-2, laplacian.shape[1] + 1),
       ylim=(laplacian.shape[0] + 1, -2),
       xticks=[0, center, laplacian.shape[1] - 1],
       yticks=[0, center, laplacian.shape[0] - 1],
   )
   for axis in (grid_axis, matrix_axis):
       axis.spines[["top", "right"]].set_visible(False)
   plt.show()

.. figure:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/HEAD/docs/source/_static/homepage-stencil.png

   Five-point stencil and the corresponding sparse Laplacian.

Documentation
-------------

Use the `PyFinitDiff documentation <https://martinpdes.github.io/PyFinitDiff/>`__ to work through
examples and look up the inputs and return values of individual functions.

Contributing
------------

Bug reports, worked examples, and documentation corrections are welcome.
To set up a development checkout and run the tests, follow the `contributing guide <https://github.com/MartinPdeS/PyFinitDiff/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=PyFinitDiff>`__.

License
-------

PyFinitDiff is licensed under `MIT <https://github.com/MartinPdeS/PyFinitDiff/blob/HEAD/LICENSE>`__.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/pyfinitdiff.svg
   :alt: Supported Python versions
   :target: https://pypi.org/project/pyfinitdiff/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/pyfinitdiff.svg
   :alt: PyPI version
   :target: https://pypi.org/project/pyfinitdiff/

.. |mps-downloads| image:: https://img.shields.io/pypi/dm/pyfinitdiff.svg
   :alt: Monthly PyPI downloads
   :target: https://pypistats.org/packages/pyfinitdiff

.. |mps-docs| image:: https://github.com/MartinPdeS/PyFinitDiff/actions/workflows/deploy_documentation.yml/badge.svg
   :alt: Documentation
   :target: https://martinpdes.github.io/PyFinitDiff/

.. |mps-ci| image:: https://github.com/MartinPdeS/PyFinitDiff/actions/workflows/tests.yml/badge.svg
   :alt: Tests
   :target: https://github.com/MartinPdeS/PyFinitDiff/actions/workflows/tests.yml

.. |mps-coverage| image:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/python-coverage-comment-action-data/badge.svg
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/PyFinitDiff/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://anaconda.org/martinpdes/pyfinitdiff/badges/version.svg
   :alt: Anaconda version
   :target: https://anaconda.org/martinpdes/pyfinitdiff

.. |mps-conda-downloads| image:: https://anaconda.org/martinpdes/pyfinitdiff/badges/downloads.svg
   :alt: Anaconda downloads
   :target: https://anaconda.org/martinpdes/pyfinitdiff

.. |mps-conda-release| image:: https://anaconda.org/martinpdes/pyfinitdiff/badges/latest_release_relative_date.svg
   :alt: Latest Anaconda release
   :target: https://anaconda.org/martinpdes/pyfinitdiff
