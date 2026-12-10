"""
Track heat redistribution in an insulated block
================================================

Insulate all six faces of a block initially warmer near one corner.
Diffusion smooths the temperature differences while preserving the mean.
Compare the sparse time evolution with a closed-form solution.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import expm_multiply
from PyFinitDiff import BoundaryValue
from PyFinitDiff.finite_difference_3D import Boundaries, FiniteDifference

lengths = np.array([4.0, 3.0, 2.0])  # cm
x, y, z = [
    np.linspace(0, length, count) for length, count in zip(lengths, (25, 21, 17))
]
dx, dy, dz = x[1], y[1], z[1]
insulated = BoundaryValue.SYMMETRIC
faces = Boundaries(
    left=insulated,
    right=insulated,
    bottom=insulated,
    top=insulated,
    front=insulated,
    back=insulated,
)
operator = FiniteDifference(
    n_x=x.size,
    n_y=y.size,
    n_z=z.size,
    dx=dx,
    dy=dy,
    dz=dz,
    derivative=2,
    boundaries=faces,
)
laplacian = operator.triplet.to_scipy_sparse().tocsr()
diffusivity = 0.12  # cm²/s
patterns = [
    12 * np.cos(np.pi * x / lengths[0]),
    8 * np.cos(np.pi * y[:, None] / lengths[1]),
    5 * np.cos(np.pi * z[:, None, None] / lengths[2]),
]
initial = 25 + sum(patterns)
times = np.linspace(0, 12, 4)
snapshots = expm_multiply(
    diffusivity * laplacian,
    initial.ravel(),
    start=times[0],
    stop=times[-1],
    num=len(times),
)

# %%
# Each cosine has zero normal derivative at both ends and decays at its own
# rate. For the volume average, face samples carry half the quadrature weight
# along their normal direction because the grid includes the walls.
rates = diffusivity * (np.pi / lengths) ** 2
weights = []
for coordinates in (x, y, z):
    weight = np.ones(coordinates.size)
    weight[[0, -1]] = 0.5
    weights.append(weight)
volume_weights = weights[2][:, None, None] * weights[1][:, None] * weights[0]

# %%
figure, axes = plt.subplots(
    2, 2, figsize=(8, 5), sharex=True, sharey=True, layout="constrained"
)
for axis, time, values in zip(axes.flat, times, snapshots):
    field = values.reshape(initial.shape)
    exact = 25 + sum(
        pattern * np.exp(-rate * time) for pattern, rate in zip(patterns, rates)
    )
    np.testing.assert_allclose(field, exact, atol=0.025, rtol=0)
    np.testing.assert_allclose(
        np.average(field, weights=volume_weights), 25, atol=1e-10, rtol=0
    )
    image = axis.pcolormesh(
        x, z, field[:, y.size // 2, :], cmap="inferno", vmin=8, vmax=42
    )
    axis.set(title=f"{time:g} s", aspect="equal")
figure.supxlabel("x (cm)")
figure.supylabel("z (cm)")
figure.colorbar(image, ax=axes, label="Midplane temperature (°C)")
plt.show()
