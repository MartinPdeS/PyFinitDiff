"""
Measure the gradient of a tilted 3D spot
========================================

A Gaussian spot tilts toward increasing x as z increases. Even in the
central xy slice, its z derivative changes sign. Recover all three gradient
components and compare them with the derivatives of the continuous field.
"""

import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff.finite_difference_3D import get_array_derivative

x = np.linspace(-4, 4, 51)  # mm
y = np.linspace(-3, 3, 43)
z = np.linspace(-2, 2, 35)
zz, yy, xx = np.meshgrid(z, y, x, indexing="ij", sparse=True)
tilt = 0.8
width_x, width_y, width_z = 1.2, 0.8, 1.0  # mm
shifted_x = xx - tilt * zz
field = np.exp(
    -0.5 * ((shifted_x / width_x) ** 2 + (yy / width_y) ** 2 + (zz / width_z) ** 2)
)
settings = dict(
    array=field,
    derivative=1,
    accuracy=4,
    dx=x[1] - x[0],
    dy=y[1] - y[0],
    dz=z[1] - z[0],
)
partials = []
for axis in ("x", "y", "z"):
    partials.append(
        get_array_derivative(
            **settings,
            x_derivative=axis == "x",
            y_derivative=axis == "y",
            z_derivative=axis == "z",
        )
    )
slope_x, slope_y, slope_z = partials
reference = [
    -shifted_x * field / width_x**2,
    -yy * field / width_y**2,
    (tilt * shifted_x / width_x**2 - zz / width_z**2) * field,
]
interior = np.s_[2:-2, 2:-2, 2:-2]
for computed, exact in zip(partials, reference):
    np.testing.assert_allclose(computed[interior], exact[interior], atol=5e-4)

# %%
# The arrows show the in-plane gradient on the same slice as the signed
# z-derivative map. Positive values indicate a rise in amplitude with z.
middle = len(z) // 2

# %%
figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
image = axes[0].pcolormesh(x, y, field[middle], cmap="viridis")
axes[0].quiver(
    x[::4], y[::4], slope_x[middle, ::4, ::4], slope_y[middle, ::4, ::4], color="white", scale=8
)
figure.colorbar(image, ax=axes[0], label="Relative amplitude", shrink=0.8)
limit = np.abs(slope_z[middle]).max()
signed = axes[1].pcolormesh(
    x, y, slope_z[middle], cmap="RdBu_r", vmin=-limit, vmax=limit
)
figure.colorbar(signed, ax=axes[1], label="Slope (1/mm)", shrink=0.8)
axes[0].set(title="In-plane gradient at z = 0", ylabel="y (mm)")
axes[1].set_title("Out-of-plane slope at z = 0")
for axis in axes:
    axis.set(xlabel="x (mm)", aspect="equal")
plt.show()
