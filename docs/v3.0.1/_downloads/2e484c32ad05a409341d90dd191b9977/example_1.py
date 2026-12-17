"""
Reflect a left-edge potential evenly
====================================

Use even reflection at both ends and place the high-potential region at the
left edge. Inspect the mode amplitude where the potential meets the boundary.
"""

from PyFinitDiff import Grid, Boundaries, BoundaryValue, Diagonal
from scipy.sparse import linalg
import matplotlib.pyplot as plt
import numpy as np

n_x = 200

laplacian = Grid(
    shape=(n_x,),
    accuracy=6,
    boundaries=Boundaries(left=BoundaryValue.SYMMETRIC, right=BoundaryValue.SYMMETRIC),
).laplacian()

# %%
# The diagonal potential has value 1 outside the step and 1.4444 inside.

x = np.linspace(-100, 100, n_x)
distance = np.abs(x - (-100))
potential = np.where(distance < 60, 1.4444, 1)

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

figure, axes = plt.subplots(2, 2, figsize=(8, 5), sharex=True, sharey=True, layout="constrained")
for axis, index in zip(axes.flat, order):
    mode = modes[:, index].real
    peak = mode[np.argmax(np.abs(mode))]
    axis.axhline(0, color="0.75", linewidth=0.8)
    axis.plot(mode / peak)
    axis.set(title=f"λ = {eigenvalues[index].real:.5f}", xlabel="Grid index", ylabel="Relative amplitude")
    axis.label_outer()
plt.show()
