wall
====

Free-boundary equilibria (:doc:`../physics_models/vacuum_wall`, :doc:`../physics_models/resistive_wall`).

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - key
     - default
     - meaning
   * - ``wall``
     - ``1.0``
     - :math:`w`: the wall as radial coordinate of the vacuum region, :math:`0<w\le1`; 1 is the computational
       boundary. An ideal wall for ``spectrum`` and ``grad``, the resistive wall for ``rwm``.
   * - ``outer``
     - ``1.0``
     - Task ``rwm``: the ideal wall behind the resistive one.

For a wall on the plasma boundary use a fixed-boundary equilibrium (``eq.fixed_boundary()`` in Python), not
:math:`w\to0`.
