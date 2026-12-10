r"""
Resolve the four lobes of a d orbital
=====================================

The :math:`d_{xy}` orbital of an isotropic harmonic oscillator changes sign
across both the x = 0 and y = 0 planes. Select that symmetry on a Cartesian
grid and compare the result with :math:`\psi\propto xy\exp(-r^2/2)`.
Its angular factor :math:`xy/r^2` is a real combination of the
:math:`\ell=2,\ m=\pm2` spherical harmonics.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from PyFinitDiff.finite_difference_3D import FiniteDifference

# %%
# In oscillator units H = -½∇² + r²/2. Solve on x > 0 and y > 0, with
# zero values on both nodal planes and at the outer walls. Odd reflection
# in x and y then gives a state on the full cube. The lowest energy in this
# symmetry sector is 7/2 in units of ħω (one excitation on each of x and y).
half_intervals = 20
spacing = 5.0 / half_intervals
positive = spacing * np.arange(1, half_intervals)
z = spacing * np.arange(1 - half_intervals, half_intervals)
zz, yy, xx = np.meshgrid(z, positive, positive, indexing="ij", sparse=True)
radius_squared = xx**2 + yy**2 + zz**2
operator = FiniteDifference(
    n_x=positive.size,
    n_y=positive.size,
    n_z=z.size,
    dx=spacing,
    dy=spacing,
    dz=spacing,
    derivative=2,
    accuracy=2,
)
laplacian = operator.triplet.to_scipy_sparse().tocsr()
hamiltonian = -0.5 * laplacian + diags(radius_squared.ravel() / 2)
energy, states = eigsh(hamiltonian, k=1, which="SA", v0=np.ones(radius_squared.size))
orbital = states[:, 0].reshape(radius_squared.shape)
reference = xx * yy * np.exp(-radius_squared / 2)
# Both vectors are sampled on the same uniform grid, so the voxel volume
# cancels in the normalized overlap. Its magnitude is independent of sign.
overlap = np.vdot(orbital, reference) / np.linalg.norm(reference)
np.testing.assert_allclose(energy[0], 3.5, rtol=0.01)
assert abs(overlap) > 0.999
print(f"Energy: {energy[0]:.4f} ħω (exact 3.5); normalized overlap: {abs(overlap):.5f}")

# %%
# Reconstruct the equatorial slice. A zero row and column represent the
# nodal planes exactly, with alternating signs in neighboring quadrants.
quadrant = orbital[z.size // 2] * np.sign(overlap)
quadrant /= quadrant.max()
upper = np.concatenate((-quadrant[:, ::-1], np.zeros_like(quadrant[:, :1]), quadrant), axis=1)
section = np.concatenate((-upper[::-1], np.zeros_like(upper[:1]), upper))
coordinate = np.concatenate((-positive[::-1], [0.0], positive))

# %%
figure, axis = plt.subplots(figsize=(5.4, 4.2), layout="constrained")
image = axis.pcolormesh(coordinate, coordinate, section, cmap="RdBu_r", vmin=-1, vmax=1)
axis.set(aspect="equal", xlabel="x (oscillator lengths)", ylabel="y (oscillator lengths)", title=r"$d_{xy}$ wavefunction at $z=0$")
figure.colorbar(image, ax=axis, label="Relative amplitude")
plt.show()
