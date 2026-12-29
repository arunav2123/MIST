Second variation
================

The operator of the energy principle :eq:`principle` is the perturbed total pressure on the displaced
interface,

.. math::
   :label: operator

   \mathcal{H}\eta=\jump{\B\cdot\bv}+D\,\eta+\jump{\delta p},\qquad
   D=\jump{\nv\cdot(\B\cdot\nabla)\B} .

Perturbed field
---------------

.. math::
   :label: perturbed

   \nabla\times\bv=\mu_i\bv+\delta\mu_i\,\B \ \ \text{in } V_i,\qquad
   \bv\cdot\nv=\nabla_s\cdot(\eta\,\B) \ \ \text{on } S_j ,

with the surface divergence :math:`\nabla_s\cdot`.

Energy of the regions
---------------------

With :math:`\bv=\nabla\times\av` and :math:`\delta\mu_i=\delta p_i=0`,

.. math::
   :label: regions

   \delta^2F=\sum_iW_i+\frac12\sum_j\int_{S_j}D\,\eta^2\,\dd S,\qquad
   W_i=\min_{\av}\frac12\int_{V_i}\big(|\bv|^2-\mu_i\,\av\cdot\bv\big)\,\dd V ,

where the tangential part of :math:`\av` on the faces of a region is
:math:`\eta_\mathrm{out}\,\nv_\mathrm{out}\times\B`.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - term
     - meaning
   * - :math:`W_i`
     - Magnetic energy of the perturbed field: the field-line bending. In the matrices, ``H_bend``.
   * - :math:`D`
     - The drive. For parallel fields on the two sides :math:`D=-2\jump{p}\kappa_n`, with the normal curvature
       :math:`\kappa_n`, :math:`\nv\cdot(\B\cdot\nabla)\B=B^2\kappa_n`. In the matrices, ``H_curv``.

:eq:`perturbed` fixes :math:`\bv\cdot\nv` on the interfaces only. Inside a region the field may reconnect, so
:eq:`operator` describes the ideal modes of the interfaces and the tearing modes that are resonant inside a
region.
