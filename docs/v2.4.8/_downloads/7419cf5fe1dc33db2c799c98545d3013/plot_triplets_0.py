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
