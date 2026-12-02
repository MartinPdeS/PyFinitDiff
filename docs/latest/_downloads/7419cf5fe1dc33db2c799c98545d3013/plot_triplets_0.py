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
