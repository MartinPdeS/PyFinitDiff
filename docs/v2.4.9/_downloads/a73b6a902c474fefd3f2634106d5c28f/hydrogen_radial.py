r"""
Where is the electron in hydrogen's 1s state?
=============================================

The 1s wavefunction is largest at the nucleus, yet the most probable radius
is one Bohr radius. Recover this peak by solving for the reduced radial
wavefunction :math:`u(r)=rR(r)`. For a normalized spherical harmonic,
:math:`|u(r)|^2\,dr` is the probability in a spherical shell of thickness
:math:`dr`, integrated over all directions.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from PyFinitDiff.finite_difference_1D import FiniteDifference

# %%
# In atomic units, the zero-angular-momentum Hamiltonian acting on u is
# -½ d²/dr² - 1/r. The regular solution has u(0) = 0. Put the outer wall at
# 20 Bohr radii, where the 1s tail is small. Only interior points enter the
# matrix, so the Coulomb term is always evaluated at positive radius.
outer_radius = 20.0
n_r = 799
spacing = outer_radius / (n_r + 1)
radius = spacing * np.arange(1, n_r + 1)
curvature = FiniteDifference(n_x=n_r, dx=spacing, derivative=2, accuracy=2)
hamiltonian = -0.5 * curvature.triplet.to_scipy_sparse().tocsr() - diags(1 / radius)
energy, states = eigsh(hamiltonian, k=1, which="SA", v0=np.ones(n_r))
# eigsh normalizes the sum of squares. Divide by the spacing to get a
# density whose integral over radius is one.
density = states[:, 0] ** 2 / spacing
exact_density = 4 * radius**2 * np.exp(-2 * radius)
np.testing.assert_allclose(energy[0], -0.5, atol=2e-4)
np.testing.assert_allclose(density, exact_density, atol=4e-4)
print(f"1s energy: {energy[0]:.6f} hartree; most probable radius: {radius[density.argmax()]:.2f} a₀")

# %%
figure, axis = plt.subplots(figsize=(6, 3.6), layout="constrained")
axis.plot(radius, exact_density, label="Exact 1s shell density")
axis.plot(radius[::8], density[::8], "o", ms=4, fillstyle="none", label="Finite difference")
axis.axvline(1, color="0.5", linestyle=":", label="One Bohr radius")
axis.set(xlim=(0, 7), xlabel=r"Radius ($a_0$)", ylabel=r"Radial probability density ($a_0^{-1}$)")
axis.legend()
plt.show()
