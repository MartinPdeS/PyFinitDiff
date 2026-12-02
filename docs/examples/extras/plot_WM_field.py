"""
Smooth the same random field at three length scales
===================================================

A sparse elliptic solve turns white noise into a spatially correlated field.
Use one seeded noise realization for all three panels so that changes in
texture come from the filter length alone.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from PyFinitDiff.finite_difference_2D import Boundaries, FiniteDifference

# %%
# On a square grid with spacing 1 mm, solve (I − ℓ² Δ) u = noise.
# This is a finite-domain Whittle–Matérn-type filter. Its length parameter ℓ
# controls smoothing. Zero exterior values influence the texture near the edges.
size = 72
spacing = 1.0  # mm
laplacian = FiniteDifference(
    n_x=size, n_y=size, dx=spacing, dy=spacing, derivative=2, accuracy=2, boundaries=Boundaries()
).triplet.to_scipy_sparse().tocsc()
identity = eye(size**2, format="csc")
noise = np.random.default_rng(42).standard_normal(size**2)

# %%
# Filtering also lowers the amplitude. Show each image in units of its own
# standard deviation to compare texture, and report the raw RMS separately.
figure, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True, layout="constrained")
rms_values = []
for axis, length in zip(axes, [1.0, 3.0, 7.0]):
    system = identity - length**2 * laplacian
    field = spsolve(system, noise)
    np.testing.assert_allclose(system @ field, noise, atol=1e-11)
    rms = np.sqrt(np.mean(field**2))
    rms_values.append(rms)
    standardized = (field - field.mean()) / field.std()
    image = axis.imshow(
        standardized.reshape(size, size), origin="lower", extent=(0, size, 0, size),
        cmap="RdBu_r", vmin=-3, vmax=3,
    )
    axis.set(title=f"ℓ = {length:g} mm   ·   RMS {rms:.2f}", xlabel="x (mm)")
assert np.all(np.diff(rms_values) < 0)
axes[0].set_ylabel("y (mm)")
figure.colorbar(image, ax=axes, label="Field (standard deviations)", shrink=0.76)
plt.show()
