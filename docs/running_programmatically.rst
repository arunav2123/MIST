Running simulations programmatically
====================================

.. code-block:: python

   import numpy as np
   import mist2

   eq  = mist2.load_equilibrium("tests/data/tokamak_opt.h5")       # SPEC or SPECTRE
   res = mist2.Resolution(n0=1, m_range=(-10, 10), j_range=(0, 0), grid=64, wall=0.5).rule(eq)
   op  = mist2.assemble(eq, res)                   # H, M, H_bend, H_curv; the first call compiles
   sp  = mist2.spectrum(op.H, op.M)                # eigenvalues (ascending) and eigenvectors
   conv = mist2.convergence(eq, res, k=4)          # change at the next finer radial setting

   rw = mist2.resistive_wall(eq, res)              # thin wall at s = 0.5, ideal wall at s = 1
   print(rw.valid, rw.unstable, rw.rates[0])
   fields = mist2.mode_fields(eq, res, sp.vectors[:, 0])           # J b^s, J b^theta, J b^zeta per region
   lam, g = mist2.sensitivity.value_and_grad(eq, res)              # d lambda_min / d (rz, bc, mu)

Functions
---------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - function
     - returns
   * - ``load_equilibrium(path)``
     - The equilibrium: ``rz``, ``bc``, ``mu``, ``pressure``, ``nfp``, ``regions``.
       ``eq.fixed_boundary()`` holds the plasma boundary fixed.
   * - ``Resolution(...)``
     - Window and radial setting, with the keys of :doc:`configuration`. Methods ``rule(eq)``, ``finer()``,
       ``check(eq)``, ``labels(nfp)``.
   * - ``assemble(eq, res)``
     - ``Operator``: ``H``, ``M``, ``H_bend``, ``H_curv``, ``mn``, ``fold``. Families :math:`\nu\ne0`.
   * - ``assemble_sine(eq, res)``
     - ``SineOperator``: ``H``, ``M``, ``labels``, ``basis``; :eq:`sine`.
   * - ``assemble_cosine(eq, res, gamma=5/3)``
     - ``CosineOperator``: also ``volume``, ``dV``, ``dmu``; :eq:`cosine`.
   * - ``spectrum(H, M)``
     - ``values``, ``vectors``.
   * - ``convergence(eq, res, k)``
     - ``values``, ``finer``, ``change``.
   * - ``resistive_wall(eq, res, outer=1.0)``
     - ``rates``, ``eta``, ``flux``, ``valid``, ``unstable``, ``ideal_wall``, ``no_wall``.
   * - ``mode_fields(eq, res, eta)``
     - Per region: radii and the harmonics of :math:`Jb^s`, :math:`Jb^\theta`, :math:`Jb^\zeta`.
   * - ``alfven_time(eq)``
     - :math:`\tau_A` of :eq:`growth`.
   * - ``sensitivity.value_and_grad(eq, res)``
     - :math:`\lambda` and its gradient. ``directional_derivative(eq, res, tangent)`` along a family of
       equilibria.
   * - ``blocks.assemble(eq, res, comm)``
     - The block route, with ``blocks.reduce``, ``count_below`` and ``lowest``.
   * - ``inputfile.run(file)``
     - Carries out an input file; returns the files written.
   * - ``mist.ballooning.m_scan(eq, j, ms)``
     - :math:`\lambda_m` on interface :math:`j`.
   * - ``mist.pressure.force_balance(eq)``
     - The residual of :eq:`equilibrium`.

The family :math:`\nu=0`
------------------------

.. code-block:: python

   res = mist2.Resolution(n0=0, m_range=(-10, 10), j_range=(-3, 3), grid=64)
   op  = mist2.assemble_sine(eq, res)              # or assemble_cosine(eq, res)
   sp  = mist2.spectrum(op.H, op.M)
   c   = np.asarray(sp.vectors[:, 0]).reshape(eq.interfaces, -1)
   eta = c @ op.basis.T                            # in the harmonics res.labels(eq.nfp)

Large windows
-------------

.. code-block:: python

   from mpi4py import MPI
   from mist2 import blocks

   res = mist2.Resolution(n0=-1, m_range=(-60, 60), j_range=(-20, 20), grid=244).rule(eq)
   op = blocks.assemble(eq, res, comm=MPI.COMM_WORLD)   # operator on rank 0, else None
   if op is not None:
       red = blocks.reduce(op)
       unstable = blocks.count_below(red, 0.0)          # number of negative eigenvalues
       sp = blocks.lowest(red, k=6)                     # values, vectors, residual
