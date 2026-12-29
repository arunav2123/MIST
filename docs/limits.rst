Limits
======

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - topic
     - limit
   * - symmetry
     - The Galerkin operator requires a stellarator-symmetric equilibrium. The ballooning equation does not.
   * - wall
     - A free-boundary equilibrium is treated up to an ideal wall on or inside its computational boundary.
       For a wall on the plasma boundary use ``eq.fixed_boundary()``, not :math:`w\to0`.
   * - family :math:`\nu=0`
     - Task ``spectrum`` only: no block route, no ``rwm``, no derivatives. The cosines take the area mass.
   * - window
     - Eigenvalues and :math:`n_-` depend on the window until it is wide enough (:doc:`solver_details`). The
       default radial setting is calibrated for :math:`|m|\le10`: use ``elements = "rule"`` and
       ``convergence`` beyond.
   * - growth rates
     - :math:`\lambda` of the area mass is not a rate. The masses :eq:`mass-kinetic`, :eq:`mass-exb` and
       :eq:`mrxbalo` are models of the inertia. A mode that exists through reconnection inside a region has a
       rate that follows the width of that region, which the equilibrium does not fix.
   * - ``exb``
     - Needs the field inside the regions from the equilibrium file and ``axis = "zernike"``. Not with
       ``blocks`` or ``grad``.
   * - resistive wall
     - :eq:`wall-rates` holds only if the plasma is stable with the wall ideal (``valid``).
   * - ballooning
     - One interface at a time, neighbours fixed. Requires the fields of the two sides to be nearly parallel.
   * - force balance
     - An error of the equilibrium does not show in :math:`H`: check ``mist pressure`` first.
   * - traced values
     - Under ``jax.jit``, ``jax.vmap`` or a derivative, ``Resolution.check`` cannot see ``n0``, ``wall`` or the
       equilibrium.
