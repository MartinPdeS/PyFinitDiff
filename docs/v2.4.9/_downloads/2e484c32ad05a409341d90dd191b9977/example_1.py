"""
Reflect a left-edge potential evenly
====================================

Use even reflection at both ends and place the high-potential region at the
left edge. Inspect the mode amplitude where the potential meets the boundary.
"""

from scipy.sparse import linalg
import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff.finite_difference_1D import FiniteDifference, get_circular_mesh_triplet, Boundaries
from PyFinitDiff import BoundaryValue

n_x = 200

sparse_instance = FiniteDifference(
    n_x=n_x,
    dx=1,
    derivative=2,
    accuracy=6,
    boundaries=Boundaries(left=BoundaryValue.SYMMETRIC, right=BoundaryValue.SYMMETRIC)
)

# %%
# The diagonal potential has value 1 outside the step and 1.4444 inside.

mesh_triplet = get_circular_mesh_triplet(
    n_x=n_x,
    radius=60,
    value_out=1,
    value_in=1.4444,
    x_offset=-100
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
figure, axes = plt.subplots(2, 2, figsize=(8, 5), sharex=True, sharey=True, layout="constrained")
for axis, index in zip(axes.flat, order):
    mode = modes[:, index].real
    peak = mode[np.argmax(np.abs(mode))]
    axis.axhline(0, color="0.75", linewidth=0.8)
    axis.plot(mode / peak)
    axis.set(title=f"λ = {eigenvalues[index].real:.5f}", xlabel="Grid index", ylabel="Relative amplitude")
    axis.label_outer()
plt.show()
