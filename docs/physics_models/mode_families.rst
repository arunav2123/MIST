Mode families
=============

In an equilibrium with :math:`\Nfp` field periods,

.. math::
   :label: fourier

   \eta=\sum_{m,j}\eta_{mj}\,e^{i(m\theta+n\zeta)},\qquad n=n_0+j\,\Nfp .

Harmonics couple only if their :math:`n` differ by a multiple of :math:`\Nfp`: the modes split into independent
families :math:`\nu=n_0\bmod\Nfp`.

Families :math:`\nu\ne0`
------------------------

Integrals over the torus vanish,

.. math::
   :label: constraints

   \delta V_i=\delta\mu_i=\delta p_i=0 ,

so :eq:`regions` at fixed :math:`\mu_i` is the second variation at fixed helicity and fluxes.
Function: ``mist2.assemble``.

Family :math:`\nu=0`, sines
---------------------------

In a stellarator-symmetric equilibrium :eq:`constraints` also holds for
:math:`\eta=\sum c_{mn}\sin(m\theta+n\zeta)`. The operator :math:`X\in\{H,M\}` is even in :math:`n_0` and is
extrapolated from two small values,

.. math::
   :label: sine

   X(0)=\frac{4X(\epsilon)-X(2\epsilon)}{3}+O(\epsilon^4),\qquad \epsilon=0.01 .

Function: ``mist2.assemble_sine``.

Family :math:`\nu=0`, cosines
-----------------------------

:math:`\eta=\sum c_{mn}\cos(m\theta+n\zeta)`, the uniform displacement included, changes the volumes and the
helicities. With :math:`\delta K_i` the change of the helicity at fixed :math:`\mu_i` and fluxes and
:math:`K_i'=\partial K_i/\partial\mu_i`, the conservation of :math:`K_i` and of :math:`p_iV_i^{\gamma_a}` gives

.. math::
   :label: response

   \delta\mu_i=-\frac{\delta K_i}{K_i'},\qquad
   \delta p_i=-\gamma_a\,p_i\,\frac{\delta V_i}{V_i},

.. math::
   :label: cosine

   \delta^2F=\delta^2F\big|_{\mu,p}
   +\frac12\sum_i\left[\frac{(\delta K_i)^2}{2K_i'}+\gamma_a\,p_i\,\frac{(\delta V_i)^2}{V_i}\right],

where :math:`\delta^2F|_{\mu,p}` is :eq:`regions` and the sum extends over the plasma regions.
Function: ``mist2.assemble_cosine``, with the area mass.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - family
     - constraints
     - input file
   * - :math:`\nu\ne0`
     - none, :eq:`constraints`
     - ``n0`` not a multiple of :math:`\Nfp`
   * - :math:`\nu=0`, sines
     - none, :eq:`constraints`
     - ``n0 = 0``, ``parity = "sine"``
   * - :math:`\nu=0`, cosines
     - fluxes, helicity, :math:`pV^{\gamma_a}`: :eq:`cosine`
     - ``n0 = 0``, ``parity = "cosine"``
