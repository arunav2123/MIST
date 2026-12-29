Thin resistive wall
===================

A wall at :math:`s=w` with conductivity :math:`\sigma` and thickness :math:`d` has vacuum on both sides and an
ideal wall behind it at :math:`s=w_\mathrm{o}` (``outer``). The jump :math:`\kappa_w=\jump{\phi}` across it is
the stream function of its current, and

.. math::
   :label: wall-law

   \gamma\,\bv\cdot\nv=-\frac{1}{\sigma d}\,\nabla_s^2\kappa_w .

Rates
-----

With the flux potential :math:`\alpha_w` of the wall as additional unknown, the energy of
:math:`(\eta,\alpha_w)` has the matrix

.. math::
   :label: wall-matrix

   \ms K=\begin{pmatrix}H&\ms K_{bw}\\ \ms K_{bw}^{\T}&\ms K_{ww}\end{pmatrix},

with :math:`H` the Hessian for an ideal wall at :math:`s=w`. On the time scale of the wall the plasma stays in
balance, :math:`H\eta+\ms K_{bw}\alpha_w=0`, and

.. math::
   :label: wall-rates

   \gamma\,\sigma d\;\alpha_w=-\big(\ms n^{-1}\ms L_s\ms n^{-1}\big)\,\ms S_w\,\alpha_w,\qquad
   \ms S_w=\ms K_{ww}-\ms K_{bw}^{\T}H^{-1}\ms K_{bw} ,

where :math:`\ms L_s` is the stiffness matrix of :math:`-\nabla_s^2` and :math:`\ms n` the diagonal matrix of the
toroidal mode numbers. Every :math:`\gamma` is real.

Number of growing modes
-----------------------

With :math:`n_-` the number of negative eigenvalues of the Hessian,

.. math::
   :label: wall-count

   \#\{\gamma>0\}=n_-(\text{wall removed})-n_-(\text{wall ideal}).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - output
     - meaning
   * - ``rates``
     - :math:`\gamma\mu_0\sigma d`, an inverse length
   * - ``valid``
     - :eq:`wall-rates` requires :math:`n_-(\text{wall ideal})=0`. Otherwise ``valid = False``: the plasma
       moves on the Alfvén time and the rates do not apply.
