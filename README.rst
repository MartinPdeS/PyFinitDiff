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
   to its four nearest neighbors. Plot its matrix entries to see how those
   neighbors become five bands when the grid is flattened into a vector.
   """

   from PyFinitDiff.finite_difference_2D import Boundaries, FiniteDifference

   laplacian = FiniteDifference(
       n_x=20, n_y=20, dx=1, dy=1, derivative=2, accuracy=2, boundaries=Boundaries()
   )
   laplacian.triplet.plot()

.. figure:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/HEAD/docs/images/triplet_example_0.png

   Triplet representation of the finite-difference operator.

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
