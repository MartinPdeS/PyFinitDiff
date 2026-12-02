"""Cache management shared by the mutable finite-difference operators."""

from copy import copy
from dataclasses import fields


class MutableOperator:
    """Refresh derived state after assignment and track edits to boundary values."""

    def __setattr__(self, name, value):
        """Reinitialize derived state when a public configuration field changes."""
        if "_triplet" not in self.__dict__ or name not in self.__dataclass_fields__:
            super().__setattr__(name, value)
            return
        previous = getattr(self, name)
        super().__setattr__(name, value)
        try:
            self.__post_init__()
        except Exception:
            super().__setattr__(name, previous)
            self.__post_init__()
            raise

    def _boundary_values(self):
        """Return the boundary conditions that determine the cached matrix."""
        return tuple(getattr(self.boundaries, field.name) for field in fields(self.boundaries))

    def _mesh_boundaries(self):
        """Bind boundary lookups to this grid even when operators share settings."""
        boundaries = copy(self.boundaries)
        boundaries.mesh_info = self.mesh_info
        return boundaries
