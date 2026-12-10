.. _source_code:

Source code
===========


Triplet
~~~~~~~

 .. autoclass:: PyFinitDiff.triplet.Triplet
     :members:
     :inherited-members:
     :member-order: bysource


Diagonal
~~~~~~~~

 .. autoclass:: PyFinitDiff.diagonal.Diagonal
     :members:
     :inherited-members:
     :member-order: bysource

 .. autoclass:: PyFinitDiff.diagonal.ConstantDiagonal
     :members:
     :inherited-members:
     :member-order: bysource


FiniteDifference1D
~~~~~~~~~~~~~~~~~~

 .. autoclass:: PyFinitDiff.finite_difference_1D.boundaries.Boundary
     :members:
     :inherited-members:
     :member-order: bysource

 .. autoclass:: PyFinitDiff.finite_difference_1D.finite_difference.FiniteDifference
     :members:
     :inherited-members:
     :member-order: bysource


FiniteDifference2D
~~~~~~~~~~~~~~~~~~

 .. autoclass:: PyFinitDiff.finite_difference_2D.boundaries.Boundary
     :members:
     :inherited-members:
     :member-order: bysource

 .. autoclass:: PyFinitDiff.finite_difference_2D.finite_difference.FiniteDifference
     :members:
     :inherited-members:
     :member-order: bysource


Cartesian volumes
~~~~~~~~~~~~~~~~~

.. autoclass:: PyFinitDiff.finite_difference_3D.FiniteDifference
   :members: triplet, shape, construct_triplet

.. autoclass:: PyFinitDiff.finite_difference_3D.Boundaries

.. autofunction:: PyFinitDiff.finite_difference_3D.get_array_derivative
