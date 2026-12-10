"""
How fast does a rectangular plate cool?
=======================================

Watch two temperature patterns decay on a copper plate with its edges held
at 0 °C. Narrow hot spots spread faster than broad ones. An exact solution
lets us measure the error of the spatial discretization at each snapshot.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import expm_multiply
from PyFinitDiff.finite_difference_2D import Boundaries, FiniteDifference

# %%
# A plate with cold edges
# -----------------------
# Store only the interior samples. The second-order stencil reads zero at
# the first omitted point on each side, which is exactly the fixed edge.
# Columns run along x, rows along y, and x varies fastest in the sparse vector.
length, width = 0.12, 0.08  # m
diffusivity = 1.1e-4  # m²/s
n_x, n_y = 63, 31
dx, dy = length / (n_x + 1), width / (n_y + 1)
x, y = np.meshgrid(dx * np.arange(1, n_x + 1), dy * np.arange(1, n_y + 1))
laplacian = FiniteDifference(
    n_x=n_x, n_y=n_y, dx=dx, dy=dy, derivative=2, accuracy=2, boundaries=Boundaries()
).triplet.to_scipy_sparse().tocsr()

# %%
# Each sine pattern has its own decay rate
# ----------------------------------------
# Both patterns vanish at the four edges. Their continuum decay rates are
# diffusivity times the squared spatial wave number. Applying the exponential
# of the sparse operator evolves the discrete model directly.
broad = 60 * np.sin(np.pi * x / length) * np.sin(np.pi * y / width)
narrow = 18 * np.sin(3 * np.pi * x / length) * np.sin(2 * np.pi * y / width)
broad_rate = diffusivity * np.pi**2 * (length**-2 + width**-2)
narrow_rate = diffusivity * np.pi**2 * (9 / length**2 + 4 / width**2)
times = np.linspace(0, 6, 4)
snapshots = expm_multiply(
    diffusivity * laplacian, (broad + narrow).ravel(), start=0, stop=6, num=len(times)
)

# %%
figure, axes = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True, sharey=True, layout="constrained")
for axis, time, values in zip(axes.flat, times, snapshots):
    temperature = values.reshape(n_y, n_x)
    reference = broad * np.exp(-broad_rate * time) + narrow * np.exp(-narrow_rate * time)
    error = np.max(np.abs(temperature - reference))
    assert error < 0.08  # °C across the interior at these four times
    image = axis.pcolormesh(100 * x, 100 * y, temperature, cmap="inferno", vmin=0, vmax=70)
    axis.set(title=f"{time:.0f} s  ·  max error {error:.3f} °C", aspect="equal")
    axis.label_outer()
figure.supxlabel("x (cm)")
figure.supylabel("y (cm)")
figure.colorbar(image, ax=axes, label="Temperature (°C)")
plt.show()
