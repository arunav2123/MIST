Simulation output structure
===========================

Files are written beside the input file, named after ``[run] output``.

.. list-table::
   :header-rows: 1
   :widths: 15 30 55

   * - task
     - file
     - content
   * - ``spectrum``
     - ``<prefix>_spectrum.npz``
     - ``ritz`` (:math:`\lambda`, ascending), ``vectors``, ``mn`` (the harmonics), ``H``, ``M``, ``H_bend``,
       ``H_curv``, ``weights`` (share of every interface in the lowest mode), ``pressure``, ``fold``,
       ``defect``. With ``convergence``: ``ritz_finer``, ``ritz_change``. With ``kinetic`` or ``exb``:
       ``tau_A``.
   * -
     - the same with ``blocks``
     - ``negative`` (:math:`n_-`), ``ritz`` and ``vectors`` of the lowest ``modes``, ``residual``,
       ``weights``. No matrices.
   * -
     - ``<prefix>_spectrum_sine.npz``, ``<prefix>_spectrum_cosine.npz``
     - ``n0 = 0``: ``H``, ``M``, ``labels``, ``ritz``, ``vectors``, ``parity``. The cosines also ``volume``,
       ``dV``, ``dmu``.
   * - ``rwm``
     - ``<prefix>_rwm.npz``
     - ``rates`` (:math:`\gamma\mu_0\sigma d`), ``eta``, ``flux``, ``ideal_wall``, ``no_wall``, ``mn``,
       ``wall``, ``outer``.
   * - ``grad``
     - ``<prefix>_grad.npz``
     - ``value``, ``d_rz``, ``d_bc``, ``d_mu``, ``m``, ``n``.
   * - ``ballooning``
     - ``<prefix>_ballooning.csv``
     - One row per interface and starting point: ``interface``, ``theta0``, ``zeta0``, and
       :math:`\lambda_m` for every :math:`m`.
   * - ``mrxbalo``
     - ``mrxbalo_grate.<prefix>``
     - For every starting point: :math:`\zeta_0`, :math:`\theta_0`, and per interface its normalized
       toroidal flux and the growth rate :eq:`mrxbalo`.

Reading a file
--------------

.. code-block:: python

   import numpy as np

   f = np.load("mist2_spectrum.npz")
   lam, mn = f["ritz"], f["mn"]
   print("unstable modes:", int((lam < 0).sum()), "lowest:", lam[0])
   v = f["vectors"][:, 0].reshape(-1, len(mn))      # interface, harmonic
   print("largest harmonic of the lowest mode:", mn[np.abs(v).max(0).argmax()])

Checks printed with a spectrum
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - quantity
     - must be
   * - ``fold``
     - Positive in every region. Otherwise the coordinates :eq:`interpolation` fold and :math:`H` is wrong.
   * - ``raw_mode_residual``
     - Small: :math:`\|Hv-\lambda Mv\|/\|Hv\|` of the lowest mode.
   * - ``bending``, ``curvature``
     - :math:`v^{\T}H_\mathrm{bend}v` and :math:`v^{\T}H_\mathrm{curv}v` of the lowest mode, whose sum is
       :math:`\lambda`. The negative one tells whether the perturbed field of the regions or the drive
       :math:`D` destabilizes it.
   * - ``vectors``
     - The largest harmonics of a mode are not at the border of the window (:doc:`solver_details`).
