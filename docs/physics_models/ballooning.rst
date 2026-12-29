Interface ballooning equation
=============================

Local eigenvalue
----------------

For a wavelength that is short compared with the scale of the equilibrium, let :math:`u` be the distance from
the interface along :math:`\nv`, :math:`\kv` a tangential wavevector, :math:`k=|\kv|`,
:math:`\mathbf e_k=\kv/k` and :math:`\mathbf e_t=\nv\times\mathbf e_k`. :eq:`perturbed` becomes

.. math::
   :label: local

   \frac{\dd^2\bv}{\dd u^2}=(k^2-\mu^2)\,\bv,\qquad
   b_k=\frac ik\,\frac{\dd b_n}{\dd u},\qquad b_t=-\frac{i\mu}{k}\,b_n .

With the neighbouring interfaces fixed at the normal distances :math:`\Delta_\pm` and :math:`k\gg|\mu|`,

.. math::
   :label: symbol

   \lambda(\kv)=\sum_\pm c_\pm\frac{(\kv\cdot\B_\pm)^2}{k}
     +\jump{\mu\,(\B\cdot\mathbf e_t)(\B\cdot\mathbf e_k)}+D,\qquad c_\pm=\coth(k\,\Delta_\pm) :

field-line bending, parallel current and drive. Only the bending grows with :math:`k`, so the modes of lowest
energy follow the field.

Equation along a field line
---------------------------

Let :math:`\Theta` label the field lines of the inner side,

.. math::
   :label: ansatz

   \eta=A(\zeta)\,e^{im\Theta},\qquad \B_-\cdot\nabla\Theta=0,\qquad \kv=m\nabla\Theta,\qquad k=m|\nabla\Theta| .

Then :math:`\bv\cdot\nv=i\,U_\pm e^{im\Theta}` with

.. math::
   :label: flux

   U_-=-i\,(B_-^\zeta A'+\Gamma_-A),\qquad
   U_+=m\Lambda A-i\,(B_+^\zeta A'+\Gamma_+A),

.. math::

   \Lambda=\B_+\cdot\nabla\Theta,\qquad \Gamma_\pm=\nabla_s\cdot\B_\pm ,\qquad A'=\dd A/\dd\zeta .

With the area element :math:`J_\Theta\,\dd\Theta\,\dd\zeta` and :math:`B_{t\pm}=\B_\pm\cdot\mathbf e_t`, the
energy per unit area is

.. math::
   :label: rayleigh

   \lambda_m=\min_A\frac{\int J_\Theta\,\mathcal W\,\dd\zeta}{\int J_\Theta\,|A|^2\,\dd\zeta},\qquad
   \mathcal W=\sum_\pm\frac{c_\pm|U_\pm|^2}{k}+D\,|A|^2+\frac1k\,\mathrm{Re}\big(A^*\jump{\mu B_tU}\big) ,

and its stationary point is the interface ballooning equation

.. math::
   :label: balloon

   -(\mathcal PA')'-i\big(\mathcal CA'+\tfrac12\mathcal C'A\big)+\mathcal QA=\lambda_mJ_\Theta A ,

with :math:`A=0` at both ends of the line and

.. math::
   :label: coefficients

   \begin{aligned}
   \mathcal P&=\frac{J_\Theta}{k}\sum_\pm c_\pm(B_\pm^\zeta)^2, \qquad
   \mathcal C=\frac{J_\Theta}{k}\Big(2c_+m\Lambda B_+^\zeta+\jump{\mu B_tB^\zeta}\Big), \\
   \mathcal Q&=J_\Theta D+\frac{J_\Theta}{k}\Big(c_+m^2\Lambda^2+m\Lambda\,\mu_+B_{t+}
     +\sum_\pm c_\pm\Gamma_\pm^2\Big)-\Big(\frac{J_\Theta}{k}\sum_\pm c_\pm B_\pm^\zeta\Gamma_\pm\Big)' .
   \end{aligned}

.. list-table::
   :header-rows: 1
   :widths: 20 55 25

   * - term
     - meaning
     - key of ``[ballooning]``
   * - :math:`\mathcal P`
     - bending along the line, :math:`\propto1/m`
     -
   * - :math:`\Lambda`
     - misalignment of the fields of the two sides; its energy grows as :math:`m` wherever
       :math:`\Lambda\ne0`
     -
   * - :math:`\Gamma_\pm`
     - convergence of the flux tubes
     - ``divergence``
   * - terms in :math:`\mu`
     - parallel current
     - ``beltrami``
   * - :math:`c_\pm`
     - neighbouring interfaces held fixed; ``"far"`` sets :math:`c_\pm=1`
     - ``neighbours``
   * - :math:`D`
     - the drive, independent of :math:`m`: where :math:`D<0`, :math:`\lambda_m` can be negative above the
       window of a global calculation
     -

Limit of large mode number
--------------------------

With :math:`A=\tilde A\exp(-\tfrac i2\int^\zeta\mathcal C/\mathcal P\,\dd\zeta')`,

.. math::
   :label: schroedinger

   -(\mathcal P\tilde A')'+J_\Theta\mathcal V_\mathrm{eff}\tilde A=\lambda_mJ_\Theta\tilde A,\qquad
   \mathcal V_\mathrm{eff}=\frac{1}{J_\Theta}\Big(\mathcal Q-\frac{\mathcal C^2}{4\mathcal P}\Big)
   =m\mathcal V_1+D+\mathcal V_0+O(m^{-1}) ,

.. math::

   \mathcal V_1=\frac{(B_-^\zeta)^2\Lambda^2}{|\nabla\Theta|\,[(B_-^\zeta)^2+(B_+^\zeta)^2]},\qquad
   \mathcal V_0=\frac{\Lambda B_-^\zeta\,(\mu_+B_{t+}B_-^\zeta+\mu_-B_{t-}B_+^\zeta)}
                     {|\nabla\Theta|\,[(B_-^\zeta)^2+(B_+^\zeta)^2]} .

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - misalignment along the line
     - :math:`\lambda_m` for :math:`m\to\infty`
   * - :math:`\Lambda\ne0` everywhere
     - :math:`m\,\min_\zeta\mathcal V_1\to+\infty`: stable at high :math:`m`
   * - :math:`\Lambda\equiv0`
     - :math:`\min_\zeta D=\min_\zeta(-2\jump{p}\kappa_n)`
   * - simple zeros :math:`\Lambda(\zeta_0)=0`
     - :math:`\displaystyle\min_{\Lambda(\zeta_0)=0}\Big(D(\zeta_0)+\frac{|B_-^\zeta\Lambda'(\zeta_0)|}{|\nabla\Theta(\zeta_0)|}\Big)`

The limit holds at fixed number of regions for :math:`k\Delta_\pm\gg1`. It is not the ballooning limit of ideal
MHD, in which many interfaces move together.

Growth rate (MRxBalo)
---------------------

MRxMHD has no density. MRxBalo assumes incompressible fluid of uniform density :math:`\rho` on both sides of the
interface,

.. math::
   :label: mrxbalo

   \omega^2=\frac{\int J_\Theta\,\mathcal W\,\dd\zeta}{\rho\int J_\Theta\,(c_-+c_+)\,|A|^2/k\;\dd\zeta},\qquad
   \tau_A=\frac{R_0\sqrt{\mu_0\rho}}{B_0},\qquad R_0=\tfrac12(R_\mathrm{max}+R_\mathrm{min}) ,

and reports :math:`+\sqrt{-\omega^2\tau_A^2}` if unstable and :math:`-\sqrt{\omega^2\tau_A^2}` if stable.

- For uniform fields this is the surface Alfvén wave,
  :math:`\omega^2=[(\kv\cdot\B_-)^2+(\kv\cdot\B_+)^2]/2\rho`.
- The sign does not depend on the assumed inertia.
- On a sharp interface the rate keeps its dependence on :math:`m`: :math:`\gamma^2\propto m|D|` once
  :math:`D<0` wins.
