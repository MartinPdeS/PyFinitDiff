"""
How much accuracy does a finer grid buy?
========================================

Differentiate one wavelength of a sine wave, then halve the spacing three
times. Compare the maximum interior error of second- and fourth-order
stencils against the exact slope.
"""

import matplotlib.pyplot as plt
import numpy as np
from PyFinitDiff import BoundaryValue
from PyFinitDiff.finite_difference_1D import Boundaries, FiniteDifference

# %%
# Hold the physical wavelength fixed. Use the same interior interval for
# both stencils at each resolution, excluding the two outer samples on each
# side so that one-sided boundary formulas do not enter the comparison.
wavelength = 1.0  # m
wave_number = 2 * np.pi / wavelength
intervals = np.array([16, 32, 64, 128])
spacings = wavelength / intervals
boundaries = Boundaries(left=BoundaryValue.NONE, right=BoundaryValue.NONE)

# %%
figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
for accuracy in (2, 4):
    errors = []
    for count, spacing in zip(intervals, spacings):
        positions = np.linspace(0, wavelength, count + 1)
        slope = FiniteDifference(
            n_x=positions.size, dx=spacing, derivative=1, accuracy=accuracy, boundaries=boundaries
        ).triplet.to_scipy_sparse() @ np.sin(wave_number * positions)
        exact = wave_number * np.cos(wave_number * positions)
        errors.append(np.max(np.abs((slope - exact)[2:-2])))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(rates, accuracy, atol=0.05)
    print(f"Order {accuracy}, observed on successive refinements: {rates.round(3)}")
    axis.loglog(spacings, errors, "o-", label=f"Order {accuracy}")
axis.set(xlabel="Grid spacing (m)", ylabel="Maximum interior slope error (1/m)")
axis.legend()
axis.grid(True, which="both", alpha=0.3)
plt.show()
