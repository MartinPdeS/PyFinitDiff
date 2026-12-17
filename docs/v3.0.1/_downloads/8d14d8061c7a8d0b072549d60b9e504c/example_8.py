"""
Even reflection at the top edge
===============================

Compute four modes of a circular step potential with even reflection at the
top edge. Inspect how each mode approaches the reflection plane.
"""

from PyFinitDiff import Grid, Boundaries, BoundaryValue, Diagonal
from scipy.sparse import linalg
import matplotlib.pyplot as plt
import numpy as np

n_x = 40
n_y = 50

laplacian = Grid(
    shape=(n_x, n_y),
    spacing=(100 / n_x, 100 / n_y),
    boundaries=Boundaries(top=BoundaryValue.SYMMETRIC),
).laplacian()

# %%
# The diagonal potential has value 1 outside the step and 1.4444 inside.

x = np.linspace(-100, 100, n_x)
y = np.linspace(-100, 100, n_y)
distance = np.hypot(x - (0), y[:, None] - (+100))
potential = np.where(distance < 70, 1.4444, 1.0)

hamiltonian = laplacian + Diagonal(potential)

# %%
# Shift-invert selects modes near the interior potential. A seeded starting
# vector makes the example repeatable. An overall sign change of an
# eigenvector represents the same mode.
operator = hamiltonian.to_sparse(format="csc")
eigenvalues, modes = linalg.eigs(
    operator, k=4, sigma=1.4444, v0=np.random.default_rng(42).standard_normal(operator.shape[0])
)
order = np.argsort(np.abs(eigenvalues - 1.4444))
np.testing.assert_allclose(operator @ modes, modes * eigenvalues, atol=1e-8)

# %%
# Center the color scale at zero to reveal nodal lines. The peak absolute
# amplitude of each panel is one. Columns follow x, rows follow y.
figure, axes = plt.subplots(2, 2, figsize=(7, 6), sharex=True, sharey=True, layout="constrained")
for axis, index in zip(axes.flat, order):
    mode = modes[:, index].real.reshape(n_y, n_x)
    peak = mode.flat[np.argmax(np.abs(mode))]
    image = axis.imshow(mode / peak, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set(title=f"λ = {eigenvalues[index].real:.5f}", xlabel="x index", ylabel="y index")
    axis.label_outer()
figure.colorbar(image, ax=axes, label="Relative amplitude", shrink=0.8)
plt.show()
