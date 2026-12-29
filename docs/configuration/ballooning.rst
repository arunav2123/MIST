ballooning
==========

Tasks ``ballooning`` and ``mrxbalo`` (:doc:`../physics_models/ballooning`). They do not use the window or the
radial setting. Angles are in degrees.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - key
     - default
     - meaning
   * - ``interfaces``
     - all
     - Interfaces, 1 the innermost.
   * - ``m``
     - ``[2, 4, ..., 1024]``
     - Poloidal mode numbers; ``mrxbalo`` reports the most unstable.
   * - ``theta0``, ``zeta0``
     - ``[0.0]``
     - Starting points of the field lines.
   * - ``periods``
     - ``20.0``
     - ``ballooning``: length of a line in field periods.
   * - ``points_per_period``
     - ``48``
     - ``ballooning``: nodes per field period.
   * - ``beltrami``
     - ``true``
     - The terms in :math:`\mu` of :eq:`coefficients`.
   * - ``divergence``
     - ``true``
     - The terms in :math:`\Gamma_\pm` of :eq:`coefficients`.
   * - ``neighbours``
     - ``"fixed"``
     - ``"fixed"``: :math:`c_\pm=\coth(k\Delta_\pm)`; ``"far"``: :math:`c_\pm=1`.
   * - ``k_w``
     - ``10``
     - ``mrxbalo``: helical wells of :eq:`xmax`.
   * - ``kth``
     - ``1``
     - ``mrxbalo``: mode label; 1 is the most unstable.

MRxBalo also reads its own nine-line input file, ``mist mrxbalo in_mrxbalo.EXT`` (``examples/mrxbalo``).
