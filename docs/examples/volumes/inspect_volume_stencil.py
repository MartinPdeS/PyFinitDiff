"""
Read the seven-point Laplacian in physical space
================================================

Which six samples influence the curvature at a voxel? Read an interior
matrix row and map its indices back to physical offsets. Unequal voxel
spacings make the directional weights visibly different.
"""

import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff.finite_difference_3D import FiniteDifference

shape = (7, 9, 11)  # z, y, x
dx, dy, dz = 1.0, 1.5, 2.0  # mm
center = np.array(shape) // 2
operator = FiniteDifference(
    n_x=shape[2], n_y=shape[1], n_z=shape[0], dx=dx, dy=dy, dz=dz, derivative=2
)
matrix = operator.triplet.to_scipy_sparse().tocsr()
row = matrix.getrow(np.ravel_multi_index(center, shape))
offsets = (np.array(np.unravel_index(row.indices, shape)).T - center)[:, ::-1]
positions = offsets * [dx, dy, dz]

# %%
# Each opposing pair has weight 1/h². The center cancels their sum, so a
# spatially constant field has zero interior curvature.
inverse_squares = 1 / np.square([dx, dy, dz])
central_weight = -2 * inverse_squares.sum()
expected = np.where(
    offsets.any(axis=1), np.abs(offsets) @ inverse_squares, central_weight
)
assert row.nnz == 7
np.testing.assert_allclose(row.data, expected)
np.testing.assert_allclose(row.data.sum(), 0, atol=1e-14)

# %%
figure = plt.figure(figsize=(9, 4), layout="constrained")
spatial = figure.add_subplot(121, projection="3d")
for point, weight in zip(positions, row.data):
    spatial.plot(*np.stack([np.zeros(3), point]).T, color="0.65")
    spatial.scatter(*point, s=90, color="#bb4b35" if weight < 0 else "#217a9a")
spatial.set(
    xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", title="Neighbors of one voxel"
)
spatial.set_box_aspect((dx, dy, dz), zoom=0.82)
weights = figure.add_subplot(122)
bars = weights.barh(
    ["center", "±x", "±y", "±z"],
    [central_weight, *inverse_squares],
    color=["#bb4b35", "#217a9a", "#217a9a", "#217a9a"],
)
weights.axvline(0, color="0.4", lw=1)
weights.bar_label(bars, fmt="%.2f", padding=4)
weights.set(xlim=(-4.3, 1.6), xlabel="Coefficient (1/mm²)", title="Weight per sample")
weights.invert_yaxis()
plt.show()
