Glossary of Terms
=================

.. glossary::

   MRxMHD
      Multi-region relaxed magnetohydrodynamics: nested regions of Taylor-relaxed (Beltrami) field at uniform
      pressure, separated by ideal interfaces.

   interface
      An ideal surface :math:`S_j` between two regions. It carries a pressure jump and its normal displacement
      :math:`\eta` is the unknown of MIST.

   region
      A volume :math:`V_i` between two interfaces, with :math:`\nabla\times\B=\mu_i\B`.

   Hessian
      The matrix :math:`H` of the second variation of the energy in the displacement of the interfaces.

   mode family
      The modes with :math:`n=n_0+j\,\Nfp`; families do not couple.

   Fourier window
      The harmonics :math:`(m,n)` kept in a calculation.

   area mass
      :math:`M=\int\eta^2\,\dd S`: gives the sign of :math:`\lambda`, not a growth rate.

   drive
      :math:`D=\jump{\nv\cdot(\B\cdot\nabla)\B}`, which carries the pressure jump times the normal curvature.

   misalignment
      :math:`\Lambda=\B_+\cdot\nabla\Theta`: the angle between the fields of the two sides of an interface.

   MRxBalo
      The solver of the interface ballooning equation that reports one growth rate per interface and field
      line.

   SPEC, SPECTRE
      The codes that compute MRxMHD equilibria; MIST reads their HDF5 output.

   block route
      The Hessian kept as a block-tridiagonal matrix, for windows of tens of thousands of unknowns.
