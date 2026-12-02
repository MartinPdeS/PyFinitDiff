"""
Find the fundamental mode of a rectangular box
==============================================

A scalar field with fixed boundaries vanishes on the six walls of a 3D box. Its lowest
Dirichlet Laplacian eigenmode has a single antinode at the center. Compute
the mode and compare its eigenvalue with the analytical prediction.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import eigsh
from PyFinitDiff.finite_difference_3D import FiniteDifference

# %%
# Store only the interior samples. With a seven-point Laplacian, the first
# omitted point in each direction lies on a zero-valued wall. Counts are
# specified in x, y, z order and the field is stored in z, y, x order.
lengths = np.array([1.2, 0.9, 0.6])  # m
n_x, n_y, n_z = 19, 15, 11
dx, dy, dz = lengths / np.array([n_x + 1, n_y + 1, n_z + 1])
operator = FiniteDifference(
    n_x=n_x, n_y=n_y, n_z=n_z, dx=dx, dy=dy, dz=dz, derivative=2, accuracy=2
)
laplacian = operator.triplet.to_scipy_sparse().tocsr()
eigenvalues, modes = eigsh(-laplacian, k=1, which="SA", v0=np.ones(laplacian.shape[0]))
reference = np.sum((np.pi / lengths) ** 2)
relative_error = abs(eigenvalues[0] / reference - 1)
print(f"Computed {eigenvalues[0]:.4f} m⁻²; exact {reference:.4f} m⁻²; error {relative_error:.2%}")
assert relative_error < 0.005

# %%
# Cut through the antinode in two planes. Both panels use the same normalized
# amplitude, and the shorter z axis is shown at its physical scale.
mode = modes[:, 0].reshape(n_z, n_y, n_x)
mode /= mode[n_z // 2, n_y // 2, n_x // 2]
x = dx * np.arange(1, n_x + 1)
y = dy * np.arange(1, n_y + 1)
z = dz * np.arange(1, n_z + 1)
figure, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
for axis, vertical, section, label, title in zip(
    axes,
    (y, z),
    (mode[n_z // 2], mode[:, n_y // 2]),
    ("y (m)", "z (m)"),
    ("Midplane in z", "Midplane in y"),
):
    image = axis.pcolormesh(x, vertical, section, vmin=0, vmax=1, cmap="viridis")
    axis.set(title=title, xlabel="x (m)", ylabel=label, aspect="equal")
figure.colorbar(image, ax=axes, label="Relative amplitude", shrink=0.8)
plt.show()
