"""
Find the steepest slopes of an elliptical Gaussian
==================================================

Where is a smooth spot steepest, and which way is uphill? Compute its two
partial derivatives separately. The narrow direction has the larger peak
slope, and the gradient vanishes at the center.
"""

from PyFinitDiff import Grid
import matplotlib.pyplot as plt
import numpy as np

# %%
# Use a square array with different physical spacing along its two axes.
# Columns measure x and rows measure y. The spot has unit peak amplitude.
x = np.linspace(-4, 4, 81)  # mm
y = np.linspace(-6, 6, 81)  # mm
grid_x, grid_y = np.meshgrid(x, y)
sigma_x, sigma_y = 0.8, 1.6  # mm
spot = np.exp(-0.5 * ((grid_x / sigma_x) ** 2 + (grid_y / sigma_y) ** 2))
grid = Grid(coordinates=(x, y), accuracy=4)
slope_x, slope_y = (operator.apply(spot) for operator in grid.gradient())

# %%
# Compare with the exact partial derivatives inside the centered-stencil
# region. The two outer layers use the prescribed exterior values.
interior = np.s_[2:-2, 2:-2]
np.testing.assert_allclose(slope_x[interior], (-grid_x * spot / sigma_x**2)[interior], atol=1e-4)
np.testing.assert_allclose(slope_y[interior], (-grid_y * spot / sigma_y**2)[interior], atol=1e-4)

figure, axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True, layout="constrained")
intensity = axes[0].pcolormesh(x, y, spot, cmap="viridis")
figure.colorbar(intensity, ax=axes[0], label="Relative amplitude")
slope = axes[1].pcolormesh(x, y, np.hypot(slope_x, slope_y), cmap="magma")
figure.colorbar(slope, ax=axes[1], label="Slope magnitude (1/mm)")
samples = np.s_[4:-4:6, 4:-4:6]
axes[1].quiver(grid_x[samples], grid_y[samples], slope_x[samples], slope_y[samples], color="white")
axes[0].set(title="Gaussian spot", ylabel="y (mm)")
axes[1].set_title("Local uphill direction")
for axis in axes:
    axis.set(xlabel="x (mm)", aspect="equal")
plt.show()
