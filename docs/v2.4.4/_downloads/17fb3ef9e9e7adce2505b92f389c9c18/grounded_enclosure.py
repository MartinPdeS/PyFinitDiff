r"""
Find the voltage inside a grounded enclosure
============================================

A long conducting enclosure has a rectangular cross section and grounded
walls. A charge density uniform along its length produces a two-dimensional
potential. Solve Poisson's equation :math:`-\nabla^2 V=\rho/\epsilon_0`
in the cross section, then check the voltage against an exact solution.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import spsolve
from PyFinitDiff.finite_difference_2D import FiniteDifference

# %%
# Choose a sinusoidal charge profile with opposite signs in the left and
# right halves. It vanishes on all four walls. The corresponding voltage
# has the same sine profile divided by its squared spatial wave number.
length, height = 0.08, 0.05  # m
n_x, n_y = 63, 39
dx, dy = length / (n_x + 1), height / (n_y + 1)
x, y = dx * np.arange(1, n_x + 1), dy * np.arange(1, n_y + 1)
kx, ky = 2 * np.pi / length, np.pi / height
source = 1e4 * np.sin(ky * y[:, None]) * np.sin(kx * x)  # ρ/ε₀ in V/m²
exact_voltage = source / (kx**2 + ky**2)

# %%
# Each omitted boundary sample has zero voltage. Flatten rows of constant
# y to match the operator's ordering, then restore the (y, x) cross section.
operator = FiniteDifference(n_x=n_x, n_y=n_y, dx=dx, dy=dy, derivative=2, accuracy=2)
laplacian = operator.triplet.to_scipy_sparse().tocsr()
voltage = spsolve(-laplacian, source.ravel()).reshape(n_y, n_x)
max_error = np.max(np.abs(voltage - exact_voltage))
assert max_error < 0.001  # V
print(f"Maximum voltage error: {1e3 * max_error:.2f} mV")

# %%
# Include the four grounded walls in the map. The midline cut crosses both
# charge regions and the zero-voltage line between them.
figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
full_x, full_y = np.linspace(0, length, n_x + 2), np.linspace(0, height, n_y + 2)
image = axes[0].pcolormesh(100 * full_x, 100 * full_y, np.pad(voltage, 1), cmap="RdBu_r")
axes[0].set(aspect="equal", xlabel="x (cm)", ylabel="y (cm)", title="Enclosure cross section")
figure.colorbar(image, ax=axes[0], label="Voltage (V)", shrink=0.8)
axes[1].plot(100 * x, exact_voltage[n_y // 2], label="Exact")
axes[1].plot(100 * x[::3], voltage[n_y // 2, ::3], "o", ms=4, label="Grid samples")
axes[1].set(xlabel="x (cm)", ylabel="Voltage (V)", title="Cut at mid-height")
axes[1].legend()
plt.show()
