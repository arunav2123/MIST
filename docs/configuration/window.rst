window
======

The harmonics of :eq:`fourier`, :math:`n=n_0+j\,\Nfp`.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - key
     - default
     - meaning
   * - ``n0``
     - ``-1``
     - Family :math:`n_0`. ``n0 = 0`` is the family :math:`n\equiv0` (mod :math:`\Nfp`).
   * - ``m_range``
     - ``[m0 - band, m0 + band]``
     - Poloidal mode numbers, first and last.
   * - ``j_range``
     - ``[-band, band]``
     - :math:`j`, first and last.
   * - ``m0``, ``band``
     - ``6``, ``3``
     - Centre and half width of the default window.
   * - ``grid``
     - ``48``
     - Angular points per direction: above twice the width of the window.
   * - ``parity``
     - ``"both"``
     - ``n0 = 0`` only: ``"sine"``, ``"cosine"`` or ``"both"`` (:doc:`../physics_models/mode_families`).

.. warning::

   The window must be wider than the harmonics of interest, and hold the field-aligned harmonics
   :math:`|n/m|\approx|\iota|` for both signs of :math:`m` (:doc:`../solver_details`).
