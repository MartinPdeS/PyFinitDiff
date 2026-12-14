"""
Predict the harmonics of a fixed string
=======================================

Predict the first three resonant frequencies of a 65 cm string. A fixed
string has a node at each end and frequencies in the ratio 1 : 2 : 3. How
closely do the modes of a finite grid follow that pattern?
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import eigsh
from PyFinitDiff.finite_difference_1D import Boundaries, FiniteDifference

# %%
# Put the fixed endpoints just outside the vector of unknown displacements.
# For the three-point stencil the omitted endpoint contributions are zero.
length = 0.65  # m
wave_speed = 143.0  # m/s
n_x = 95
spacing = length / (n_x + 1)
curvature = FiniteDifference(
    n_x=n_x, dx=spacing, derivative=2, accuracy=2, boundaries=Boundaries()
).triplet.to_scipy_sparse().tocsr()
wave_numbers_squared, modes = eigsh(-curvature, k=3, sigma=0, v0=np.linspace(1, 2, n_x))
order = np.argsort(wave_numbers_squared)
frequencies = wave_speed * np.sqrt(wave_numbers_squared[order]) / (2 * np.pi)
harmonics = np.arange(1, 4)
exact = harmonics * wave_speed / (2 * length)
np.testing.assert_allclose(frequencies, exact, rtol=5e-4)

# %%
# Mode amplitudes and signs are arbitrary. Scale each displacement to unit
# peak and choose its sign to match the analytical sine for the overlay.
positions = np.linspace(0, length, n_x + 2)

# %%
figure, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True, layout="constrained")
for axis, harmonic, index, frequency in zip(axes, harmonics, order, frequencies):
    reference = np.sin(harmonic * np.pi * positions / length)
    mode = np.pad(modes[:, index], 1)
    mode *= np.sign(mode @ reference) / np.max(np.abs(mode))
    axis.plot(positions, reference, color="0.35", label="Exact shape")
    axis.plot(positions[::4], mode[::4], "o", ms=4, color="#087db1", label="Grid samples")
    axis.set_title(f"Harmonic {harmonic}   ·   {frequency:.2f} Hz   (exact {exact[harmonic - 1]:.0f} Hz)")
axes[0].legend(ncol=2)
axes[-1].set_xlabel("Position (m)")
figure.supylabel("Relative displacement")
plt.show()
