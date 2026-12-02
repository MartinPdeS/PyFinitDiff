"""
Even reflection at the top edge
===============================

Compute four modes of a circular step potential with even reflection at the
top edge. Inspect how each mode approaches the reflection plane.
"""

from scipy.sparse import linalg
from PyFinitDiff.finite_difference_2D import FiniteDifference, get_circular_mesh_triplet, Boundaries
import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff import BoundaryValue

n_x = 40
n_y = 50

sparse_instance = FiniteDifference(
    n_x=n_x,
    n_y=n_y,
    dx=100 / n_x,
    dy=100 / n_y,
    derivative=2,
    accuracy=2,
    boundaries=Boundaries(top=BoundaryValue.SYMMETRIC)
)

# %%
# The diagonal potential has value 1 outside the step and 1.4444 inside.

mesh_triplet = get_circular_mesh_triplet(
    n_x=n_x,
    n_y=n_y,
    value_out=1.0,
    value_in=1.4444,
    x_offset=0,
    y_offset=+100,
    radius=70
)

dynamic_triplet = sparse_instance.triplet + mesh_triplet

# %%
# Shift-invert selects modes near the interior potential. A seeded starting
# vector makes the example repeatable. An overall sign change of an
# eigenvector represents the same mode.
operator = dynamic_triplet.to_scipy_sparse().tocsc()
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
