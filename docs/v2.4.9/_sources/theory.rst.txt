.. _theory:

Finite differences on a uniform grid
====================================

For a uniform spacing :math:`h`, a row of a first-derivative matrix
approximates the slope at sample :math:`i` by summing weighted neighboring
samples:

.. math::

   (D f)_i = \frac{1}{h} \sum_j w_j f_{i+j}.

For example, the second-order central stencil uses weights
:math:`-1/2` and :math:`+1/2` at offsets :math:`-1` and :math:`+1`.
The weights sum to zero, so a constant has zero derivative. For a linear
function the weighted offsets sum to one, so the stencil recovers the slope.

At either end of a finite grid some neighbors fall outside the domain.
Set the corresponding boundary to ``BoundaryValue.NONE`` to use a one-sided
stencil where the central stencil extends past that end. The
:doc:`getting-started example <getting_started>` applies this choice at
both ends.
