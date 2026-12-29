MIST equation summary
=====================

The equations that MIST solves, in one place. Each links to the page that defines its symbols.

Energy principle
----------------

.. math::

   \delta^2F[\eta]=\frac12\sum_j\int_{S_j}\eta\,\mathcal H\eta\;\dd S>0,\qquad
   \mathcal{H}\eta=\jump{\B\cdot\bv}+D\,\eta+\jump{\delta p},\qquad
   D=\jump{\nv\cdot(\B\cdot\nabla)\B} .

.. math::

   \nabla\times\bv=\mu_i\bv+\delta\mu_i\,\B \ \ \text{in } V_i,\qquad
   \bv\cdot\nv=\nabla_s\cdot(\eta\,\B) \ \ \text{on } S_j .

See :doc:`physics_models/equilibrium` and :doc:`physics_models/second_variation`.

Matrix eigenvalue problem
-------------------------

.. math::

   H\eta=\lambda M\eta,\qquad
   H_{j,j}=\ms R^{(j)}_{00}+\ms R^{(j-1)}_{11}+\ms U_j,\qquad
   H_{j,j+1}=\ms R^{(j)}_{01}=H_{j+1,j}^{\T} .

Unstable if :math:`\lambda<0`. See :doc:`solver_details`.

Mode families
-------------

.. math::

   \eta=\sum_{m,j}\eta_{mj}\,e^{i(m\theta+n\zeta)},\qquad n=n_0+j\,\Nfp,\qquad \nu=n_0\bmod\Nfp .

.. math::

   \nu=0,\ \text{cosines:}\qquad
   \delta^2F=\delta^2F\big|_{\mu,p}
   +\frac12\sum_i\left[\frac{(\delta K_i)^2}{2K_i'}+\gamma_a\,p_i\,\frac{(\delta V_i)^2}{V_i}\right] .

See :doc:`physics_models/mode_families`.

Vacuum and walls
----------------

.. math::

   W_v=\frac12\int_{V_v}|\nabla\phi|^2\,\dd V,\qquad \nabla^2\phi=0,\qquad
   \nv\cdot\nabla\phi=\nabla_s\cdot(\eta\Bv)\ \text{on } S_b,\quad 0\ \text{on the wall} .

.. math::

   \gamma\,\sigma d\;\alpha_w=-\big(\ms n^{-1}\ms L_s\ms n^{-1}\big)\,\ms S_w\,\alpha_w,\qquad
   \#\{\gamma>0\}=n_-(\text{wall removed})-n_-(\text{wall ideal}) .

See :doc:`physics_models/vacuum_wall` and :doc:`physics_models/resistive_wall`.

Growth rate
-----------

.. math::

   \gamma\,\tau_A=\sqrt{-\lambda}\;\tau_A,\qquad \tau_A=\frac{R_0}{B_0} ,

with the mass of incompressible flow or of the :math:`E\times B` drift. See :doc:`physics_models/mass`.

Interface ballooning equation
-----------------------------

.. math::

   \eta=A(\zeta)\,e^{im\Theta}:\qquad
   -(\mathcal PA')'-i\big(\mathcal CA'+\tfrac12\mathcal C'A\big)+\mathcal QA=\lambda_mJ_\Theta A .

.. math::

   m\to\infty:\qquad \lambda_m\to\min_{\Lambda(\zeta_0)=0}\Big(D(\zeta_0)
   +\frac{|B_-^\zeta\Lambda'(\zeta_0)|}{|\nabla\Theta(\zeta_0)|}\Big) .

See :doc:`physics_models/ballooning`.

Derivatives
-----------

.. math::

   \dd\lambda=\eta^{\T}(\dd H-\lambda\,\dd M)\,\eta ,\qquad
   \dd\lambda_m=\ms a^{\dagger}(\dd\ms K-\lambda_m\,\dd\ms N)\,\ms a .

See :doc:`using_jax`.
