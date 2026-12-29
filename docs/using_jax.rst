Using JAX in MIST
=================

Derivatives
-----------

For a simple eigenvalue with :math:`\eta^{\T}M\eta=1`, and for the ballooning eigenvalue with
:math:`\ms a^{\dagger}\ms N\ms a=1`,

.. math::
   :label: derivative

   \dd\lambda=\eta^{\T}(\dd H-\lambda\,\dd M)\,\eta ,\qquad
   \dd\lambda_m=\ms a^{\dagger}(\dd\ms K-\lambda_m\,\dd\ms N)\,\ms a .

Reverse-mode differentiation gives the gradient with respect to all coefficients of the equilibrium in one
pass:

.. code-block:: python

   lam, g = mist2.sensitivity.value_and_grad(eq, res)   # g.rz, g.bc, g.mu

Along a family of equilibria :math:`\mathrm{eq}(c)`,

.. math::
   :label: total

   \frac{\dd\lambda}{\dd c}=\frac{\partial\lambda}{\partial\,\mathrm{eq}}\cdot\frac{\dd\,\mathrm{eq}}{\dd c},\qquad
   \frac{\dd\,\mathrm{eq}}{\dd c}\approx\frac{\mathrm{eq}(c+h)-\mathrm{eq}(c-h)}{2h} ,

or with the tangent from the implicit function theorem applied to the force balance of SPECTRE
(``mist.implicit``, which needs SPECTRE in the same environment). :eq:`derivative` does not apply at a crossing
of eigenvalues.

Compilation
-----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - what
     - behaviour
   * - first call of ``assemble``
     - Compiles for the window, the grid and the radial setting.
   * - ``n0``, ``wall``
     - Numbers of the compiled program: a scan over them does not recompile.
   * - cache
     - Compiled programs are kept on disk between runs (:doc:`installation`).
   * - scans
     - ``assemble`` can be mapped over ``n0``, wall positions or stacked equilibria with ``jax.vmap``.

Devices
-------

- One calculation runs on one GPU or on the CPU cores.
- A large window is shared among MPI ranks, one GPU per rank (:doc:`running`).
- Under ``jax.jit``, ``jax.vmap`` or a derivative, ``Resolution.check`` cannot see ``n0``, ``wall`` or the
  equilibrium: check them before.
