PyFinitDiff
===========

.. image:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: PyFinitDiff logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/PyFinitDiff/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: PyFinitDiff logo
   :width: 100%

A package for generating finite-difference matrices, particularly suited for physics and engineering applications.

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

Construct 1D, 2D and 3D sparse derivative operators from the mesh spacing, derivative order,
accuracy, and boundary conditions. Inspect the matrix entries before combining the
operator with a potential or solving an eigenvalue problem.

|mps-docs| |mps-python|

Installation
------------

Requires Python ``>=3.10``.

**PyPI**

.. code-block:: bash

   python -m pip install PyFinitDiff

**Conda · martinpdes channel**

.. code-block:: bash

   conda install -c martinpdes pyfinitdiff

Inspect a two-dimensional finite-difference stencil
---------------------------------------------------

On a square grid the second-order Laplacian couples each interior sample
to its four nearest neighbors. The five stencil weights become five
bands of nonzero entries when the grid is flattened into a vector.

.. code-block:: python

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

   # %%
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

`View the example source <https://github.com/MartinPdeS/PyFinitDiff/blob/HEAD/docs/examples/triplets/plot_triplets_0.py>`__.

Documentation
-------------

Use the `PyFinitDiff documentation <https://martinpdes.github.io/PyFinitDiff/>`__ to work through
examples and look up the inputs and return values of individual functions.

Contributing
------------

|mps-ci| |mps-coverage|

For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/PyFinitDiff.git
   cd PyFinitDiff
   python -m pip install -e .

For development setup, tests, and pull requests, see the `contributing guide <https://github.com/MartinPdeS/PyFinitDiff/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=PyFinitDiff>`__.

License
-------

PyFinitDiff is licensed under `MIT <https://github.com/MartinPdeS/PyFinitDiff/blob/HEAD/LICENSE>`__.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/pyfinitdiff.svg?style=flat&labelColor=282D35&logoColor=white&label=Python&logo=python&color=505E70
   :height: 22px
   :alt: Supported Python versions
   :target: https://pypi.org/project/pyfinitdiff/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/pyfinitdiff.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI&logo=pypi&color=23679C
   :width: 110px
   :height: 22px
   :alt: PyPI version
   :target: https://pypi.org/project/pyfinitdiff/

.. |mps-downloads| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpepy.tech%2Fbadge%2Fpyfinitdiff&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=23679C
   :width: 165px
   :height: 22px
   :alt: Total PyPI downloads
   :target: https://pepy.tech/projects/pyfinitdiff

.. |mps-pypi-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpypi.org%2Frss%2Fproject%2Fpyfinitdiff%2Freleases.xml&query=substring%28%2Frss%2Fchannel%2Fitem%5B1%5D%2FpubDate%2C+6%2C+11%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=pypi&color=23679C
   :width: 167px
   :height: 22px
   :alt: Latest PyPI release date
   :target: https://pypi.org/project/pyfinitdiff/#history

.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/PyFinitDiff/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :height: 22px
   :alt: Documentation
   :target: https://martinpdes.github.io/PyFinitDiff/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/PyFinitDiff/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :height: 22px
   :alt: Tests
   :target: https://github.com/MartinPdeS/PyFinitDiff/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FPyFinitDiff%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/PyFinitDiff/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/pyfinitdiff?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :width: 110px
   :height: 22px
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/pyfinitdiff

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/pyfinitdiff?style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=286A50
   :width: 165px
   :height: 22px
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/pyfinitdiff

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Fpyfinitdiff%2Fbadges%2Flatest_release_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=anaconda&color=286A50
   :width: 167px
   :height: 22px
   :alt: Latest Conda release date
   :target: https://anaconda.org/martinpdes/pyfinitdiff
