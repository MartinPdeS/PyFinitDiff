"""
Inspect the weights at an odd reflection plane
==============================================

Plot the fourth-order Laplacian with odd reflection on the left. Reflected
stencil contributions change the weights near that edge.
"""

from PyFinitDiff import Grid, Boundaries, BoundaryValue
import matplotlib.pyplot as plt

# %%
# Setting up the finite difference instance and boundaries
# ---------------------------------------------------------
# We define the grid size and set up the finite difference instance with specified boundary conditions.

laplacian = Grid(
    shape=(12, 12),
    accuracy=4,
    boundaries=Boundaries(
        left=BoundaryValue.ANTI_SYMMETRIC,
        right=BoundaryValue.ZERO,
        top=BoundaryValue.ZERO,
        bottom=BoundaryValue.ZERO,
    ),
).laplacian()

# %%
# Visualizing the triplets with matplotlib
# -----------------------------------------
# We plot the triplets using matplotlib to visualize the finite difference operator.

entries = laplacian.to_triplet()
plt.scatter(entries.columns, entries.rows, c=entries.values, cmap="coolwarm")
plt.gca().invert_yaxis()
plt.colorbar(label="Weight")

plt.show()

# -
