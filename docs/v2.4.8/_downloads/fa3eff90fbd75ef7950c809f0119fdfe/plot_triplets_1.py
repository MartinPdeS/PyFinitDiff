"""
Read a fourth-order Laplacian one row at a time
===============================================

Which samples determine the curvature at one point? Reshape a single row of
the sparse Laplacian onto the grid. The interior row reaches two points in
each direction, while the corner row omits neighbors outside the domain.
"""

import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff.finite_difference_2D import Boundaries, FiniteDifference

n_x, n_y = 9, 7
operator = FiniteDifference(
    n_x=n_x, n_y=n_y, dx=1, dy=1, derivative=2, accuracy=4, boundaries=Boundaries()
).triplet.to_scipy_sparse().tocsr()

# %%
figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
for axis, (row, column) in zip(axes, [(3, 4), (0, 0)]):
    weights = operator.getrow(row * n_x + column).toarray().reshape(n_y, n_x)
    image = axis.imshow(weights, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    for y, x in zip(*np.nonzero(weights)):
        axis.text(x, y, f"{weights[y, x]:.2f}", ha="center", va="center",
                  color="white" if abs(weights[y, x]) > 3 else "black", fontsize=8)
    axis.set(xlabel="Column", title=f"Row {row}, column {column} · {np.count_nonzero(weights)} weights")
axes[0].set_ylabel("Row")
figure.colorbar(image, ax=axes, label="Stencil weight (unit spacing)")
plt.show()
