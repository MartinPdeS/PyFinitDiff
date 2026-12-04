"""
Inspect the weights at an odd reflection plane
==============================================

Plot the fourth-order Laplacian with odd reflection on the left. Reflected
stencil contributions change the weights near that edge.
"""

from PyFinitDiff.finite_difference_2D import FiniteDifference, Boundaries
import matplotlib.pyplot as plt
from PyFinitDiff import BoundaryValue

# %%
# Setting up the finite difference instance and boundaries
# ---------------------------------------------------------
# We define the grid size and set up the finite difference instance with specified boundary conditions.

sparse_instance = FiniteDifference(
    n_x=12,
    n_y=12,
    dx=1,
    dy=1,
    derivative=2,
    accuracy=4,
    boundaries=Boundaries(left=BoundaryValue.ANTI_SYMMETRIC, right=BoundaryValue.ZERO, top=BoundaryValue.ZERO, bottom=BoundaryValue.ZERO)
)

# %%
# Visualizing the triplets with matplotlib
# -----------------------------------------
# We plot the triplets using matplotlib to visualize the finite difference operator.

sparse_instance.triplet.plot()

plt.show()

# -
