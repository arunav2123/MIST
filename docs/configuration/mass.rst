mass
====

The matrix :math:`M` of :math:`H\eta=\lambda M\eta` (:doc:`../physics_models/mass`).

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - key
     - default
     - meaning
   * - ``mass_norm``
     - ``"area"``
     - ``"area"`` :eq:`mass-area`, ``"kinetic"`` :eq:`mass-kinetic` or ``"exb"`` :eq:`mass-exb`.
   * - ``density``
     - ``"uniform"``
     - With ``kinetic`` or ``exb``: ``"uniform"``, ``"pressure"`` (:math:`\rho_i/\rho_0=p_i/p_0`) or one
       number per plasma region.
   * - ``density_floor``
     - ``0.0``
     - With ``"pressure"``: smallest density relative to the axis region.
   * - ``exb_pad``
     - ``[6, 3]``
     - With ``exb``: harmonics of :math:`\psi` beyond the window, in :math:`m` and in :math:`j`.
   * - ``gamma``
     - ``5/3``
     - ``n0 = 0``, cosines: the adiabatic index :math:`\gamma_a` of :eq:`cosine`; 0 is fixed pressure.

``exb`` needs the field inside the regions from the equilibrium file and ``axis = "zernike"``; it is refused
with ``blocks`` and by ``grad``.
