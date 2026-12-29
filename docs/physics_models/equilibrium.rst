Equilibrium
===========

The volume is divided into :math:`N+1` nested regions :math:`V_i`, :math:`i=0,\dots,N`, numbered from the
magnetic axis. The interface :math:`S_j`, :math:`j=1,\dots,N`, separates :math:`V_{j-1}` from :math:`V_j`.

Energy
------

.. math::
   :label: energy

   F=\sum_{i=0}^{N}\left[\int_{V_i}\Big(\frac{B^2}{2}+\frac{p_i}{\gamma_a-1}\Big)\dd V
     -\frac{\mu_i}{2}(K_i-K_{i,0})\right],\qquad K_i=\int_{V_i}\mathbf A\cdot\B\,\dd V ,

at fixed fluxes and fixed :math:`p_iV_i^{\gamma_a}` in every region.

Stationary points
-----------------

.. math::
   :label: equilibrium

   \nabla\times\B=\mu_i\B \ \ \text{in } V_i,\qquad
   \B\cdot\nv=0,\quad \jump{p+\tfrac12B^2}=0 \ \ \text{on } S_j .

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - symbol
     - meaning
   * - :math:`\B=\nabla\times\mathbf A`
     - magnetic field
   * - :math:`p_i`, :math:`\gamma_a`
     - pressure of region :math:`i`, adiabatic index
   * - :math:`K_i`, :math:`\mu_i`
     - helicity; Beltrami multiplier, which holds :math:`K_i` at :math:`K_{i,0}`
   * - :math:`\nv`
     - unit normal of an interface, pointing outwards
   * - :math:`\jump{f}=f_+-f_-`
     - jump from the inner to the outer side of an interface

In a free-boundary equilibrium the last region is the vacuum (:math:`\mu=0`, :math:`p=0`) and :math:`S_N` is the
plasma boundary.

Force balance of a file
-----------------------

``mist pressure EQ.h5`` prints, for every interface, :math:`\jump{p}` and the root mean square of
:math:`\jump{p+B^2/2}` relative to :math:`\langle B^2/2\rangle`. An error of the equilibrium does not show in
the Hessian: check this number first.
