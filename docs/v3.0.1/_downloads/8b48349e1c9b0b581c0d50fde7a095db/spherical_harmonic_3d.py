r"""
Find a spherical harmonic in a radial potential
===============================================

In a spherically symmetric potential, a bound state separates into a radial
factor and a spherical harmonic, :math:`\psi=R(r)Y_\ell^m(\theta,\phi)`.
Use the 3D finite-difference Laplacian to find the :math:`p_z` state of the
isotropic harmonic oscillator. In oscillator units (length in
:math:`\sqrt{\hbar/(m\omega)}`, energy in :math:`\hbar\omega`), its
Hamiltonian and exact solution are

.. math::

   H=-\tfrac12\nabla^2+\tfrac12 r^2, \qquad
   \psi_{p_z}\propto r e^{-r^2/2}\cos\theta, \qquad E=\tfrac52.

The polar angle :math:`\theta` is measured from the positive z axis.
"""

from PyFinitDiff import Grid
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

# %%
# The three p states have the same energy. To select the one oriented along
# z, solve above its nodal plane with a zero boundary at z = 0. The lowest
# mode on this half-domain extends to the full domain by odd reflection.
# Place the outer walls five oscillator lengths from the origin, where the
# bound state has decayed. The default zero exterior values impose the walls
# one grid step beyond the stored samples.
half_width = 5.0
half_intervals = 20
spacing = half_width / half_intervals
x = y = np.arange(1 - half_intervals, half_intervals) * spacing
z = np.arange(1, half_intervals) * spacing
# Volume axes are (z, y, x), with x varying fastest in the sparse operator.
zz, yy, xx = np.meshgrid(z, y, x, indexing="ij", sparse=True)
potential = (xx**2 + yy**2 + zz**2) / 2
operator = Grid(
    shape=(
        x.size,
        y.size,
        z.size,
    ),
    spacing=(
        spacing,
        spacing,
        spacing,
    ),
).laplacian()
laplacian = operator.to_sparse()
hamiltonian = -0.5 * laplacian + diags(potential.ravel())
energies, states = eigsh(hamiltonian, k=1, which="SA", v0=np.ones(potential.size))
print(f"Computed energy: {energies[0]:.4f} ħω (exact: 2.5000 ħω)")
assert abs(energies[0] / 2.5 - 1) < 0.01

# %%
# Reflect the wavefunction across its node and choose its arbitrary overall
# sign so the upper lobe is positive. Sample it on the unit sphere, where
# the radial factor is constant. Dividing by the north-pole value makes the
# exact angular profile simply cos(θ) at every azimuth.
upper = states[:, 0].reshape(potential.shape)
upper /= upper.flat[np.argmax(np.abs(upper))]
wavefunction = np.concatenate((-upper[::-1], np.zeros_like(upper[:1]), upper))
full_z = np.concatenate((-z[::-1], [0.0], z))
sample = RegularGridInterpolator((full_z, y, x), wavefunction, method="cubic")
theta, phi = np.meshgrid(np.linspace(0, np.pi, 81), np.linspace(0, 2 * np.pi, 81))
sphere_z = np.cos(theta)
sphere_y = np.sin(theta) * np.sin(phi)
sphere_x = np.sin(theta) * np.cos(phi)
angular = sample((sphere_z, sphere_y, sphere_x))
angular /= angular[0, 0]
angular_error = np.max(np.abs(angular - np.cos(theta)))
print(f"Maximum angular amplitude error on the unit sphere: {angular_error:.4f}")
assert angular_error < 0.02

# %%
# The slice shows the signed wavefunction in physical space. In the angular
# plot, the distance from the origin gives the magnitude of the sampled
# angular amplitude. Red and blue denote the positive and negative lobes.
figure = plt.figure(figsize=(9, 4), layout="constrained")
slice_axis = figure.add_subplot(121)
image = slice_axis.pcolormesh(
    x,
    full_z,
    wavefunction[:, y.size // 2, :],
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    shading="nearest",
)
slice_axis.set(
    aspect="equal",
    xlabel="x (oscillator lengths)",
    ylabel="z (oscillator lengths)",
    title="Wavefunction at y = 0",
)
figure.colorbar(image, ax=slice_axis, label="Relative amplitude", shrink=0.8)

lobe_axis = figure.add_subplot(122, projection="3d")
radius = np.abs(angular)
lobe_axis.plot_surface(
    radius * sphere_x,
    radius * sphere_y,
    radius * sphere_z,
    facecolors=image.to_rgba(angular),
    shade=False,
    linewidth=0,
    antialiased=False,
    rcount=81,
    ccount=81,
)
lobe_axis.set(xlabel="x", ylabel="y", zlabel="z", title=r"Angular shape of $Y_1^0$")
lobe_axis.set_box_aspect((1, 1, 2))
lobe_axis.set(xlim=(-0.55, 0.55), ylim=(-0.55, 0.55), zlim=(-1.1, 1.1))
plt.show()
