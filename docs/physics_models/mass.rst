Mass matrix and growth rate
===========================

The sign of :math:`\lambda` in :math:`H\eta=\lambda M\eta` decides stability for any positive :math:`M`.
``mass_norm`` chooses among three:

.. math::
   :label: mass-area

   \texttt{area:}\qquad \langle\eta,\eta\rangle_M=\sum_j\int_{S_j}\eta^2\,\dd S ,

.. math::
   :label: mass-kinetic

   \texttt{kinetic:}\qquad \langle\eta,\eta\rangle_M=\sum_i\rho_i\int_{V_i}|\nabla\chi|^2\,\dd V,
   \qquad \nabla^2\chi=0,\quad \nv\cdot\nabla\chi=\eta \text{ on the faces},

.. math::
   :label: mass-exb

   \texttt{exb:}\qquad \langle\eta,\eta\rangle_M=\sum_i\rho_i\min_\psi\int_{V_i}
   \frac{|(\av+\nabla\psi)_\perp|^2}{B^2}\,\dd V .

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - mass
     - model
   * - ``area``
     - :math:`\lambda` is an energy per unit area. It gives the sign only.
   * - ``kinetic``
     - Incompressible flow of density :math:`\rho_i` that is not tied to the field.
   * - ``exb``
     - :math:`E\times B` drift of the static response :math:`\av` of :eq:`regions`; :math:`\psi` is the time
       integral of the electrostatic potential.

Growth rate
-----------

With ``kinetic`` and ``exb``, :math:`\lambda=\omega^2` and

.. math::
   :label: growth

   \gamma\,\tau_A=\sqrt{-\lambda}\;\tau_A,\qquad \tau_A=\frac{R_0}{B_0}\ \ \text{(unit density on the axis)} ,

with :math:`R_0` the major radius and :math:`B_0` the root-mean-square field on the innermost interface
(``mist2.alfven_time``). The density is uniform or follows the stepped pressure,
:math:`\rho_i/\rho_0=p_i/p_0` (``density``).

The mass changes neither the number of negative eigenvalues nor the marginal point.
