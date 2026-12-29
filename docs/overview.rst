MIST Overview
=============

An MRxMHD equilibrium is a set of nested regions of Taylor-relaxed field, separated by ideal interfaces across
which the pressure jumps. It is stable if the second variation of its energy :math:`F` is positive for every
normal displacement :math:`\eta` of its interfaces :math:`S_j`,

.. math::
   :label: principle

   \delta^2F[\eta]=\frac12\sum_j\int_{S_j}\eta\,\mathcal H\eta\;\dd S>0 .

MIST solves :eq:`principle` in two ways.

.. list-table::
   :header-rows: 1
   :widths: 5 30 35 30

   * -
     - formulation
     - equation
     - result
   * - 1
     - Global spectrum by a spectral-Galerkin method
     - :math:`H\eta=\lambda M\eta`
     - Eigenvalues and modes in a window of Fourier harmonics. Unstable if :math:`\lambda<0`.
   * - 2
     - Interface ballooning equation, :math:`\eta=A(\zeta)\,e^{im\Theta}` along a field line
     - :math:`-(\mathcal PA')'-i(\mathcal CA'+\tfrac12\mathcal C'A)+\mathcal QA=\lambda_mJ_\Theta A`
     - :math:`\lambda_m` at large poloidal mode number :math:`m`, one interface at a time.

The first keeps the coupling between the interfaces; the second reaches mode numbers above any window.

Calculations
------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - calculation
     - physics
     - task of the input file
   * - Global spectrum, families :math:`n_0\not\equiv0` (mod :math:`\Nfp`)
     - :doc:`physics_models/second_variation`
     - ``spectrum``
   * - Global spectrum, family :math:`n\equiv0` (mod :math:`\Nfp`), sines and cosines
     - :doc:`physics_models/mode_families`
     - ``spectrum`` with ``n0 = 0``
   * - Vacuum region and ideal wall
     - :doc:`physics_models/vacuum_wall`
     - ``[wall] wall``
   * - Thin resistive wall
     - :doc:`physics_models/resistive_wall`
     - ``rwm``
   * - Growth rates with inertia
     - :doc:`physics_models/mass`
     - ``[mass] mass_norm``
   * - Derivative of an eigenvalue
     - :doc:`using_jax`
     - ``grad``
   * - Interface ballooning equation
     - :doc:`physics_models/ballooning`
     - ``ballooning``
   * - Ballooning growth rates (MRxBalo)
     - :doc:`physics_models/ballooning`
     - ``mrxbalo``
   * - Force balance of the equilibrium
     - :doc:`physics_models/equilibrium`
     - command ``mist pressure``

Packages
--------

The repository installs two packages. ``mist2`` holds the Galerkin operator. ``mist`` holds the equilibrium
reader, the force balance, the interface ballooning equation and MRxBalo. Units are those of SPEC and SPECTRE
with :math:`\mu_0=1`.
