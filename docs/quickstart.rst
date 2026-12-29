Quickstart
==========

An input file
-------------

.. code-block:: console

   mist2 template mist2.toml      # a commented input file with every key at its default
   mist2 run mist2.toml           # carry out its tasks

.. code-block:: toml

   [equilibrium]
   file = "tests/data/tokamak_opt.h5"

   [run]
   tasks = ["spectrum", "rwm"]

   [window]
   n0 = 1                           # n = n0 + j Nfp
   m_range = [-10, 10]
   j_range = [0, 0]
   grid = 64

   [wall]
   wall = 0.5                       # radial coordinate of the vacuum region

This writes ``mist2_spectrum.npz`` and ``mist2_rwm.npz`` beside the input file. The keys are in
:doc:`configuration`, the files in :doc:`output`.

The command line
----------------

.. code-block:: console

   EQ=tests/data/G3V08L3Fi_compare.h5
   mist pressure  $EQ                                               # force balance
   mist2 spectrum $EQ spec.npz --n0 -1 --m-range -8 8 --j-range -2 2 --convergence 4
   mist ballooning $EQ --theta0 0 3.1416                            # lambda_m on every interface

Python
------

.. code-block:: python

   import mist2

   eq   = mist2.load_equilibrium("tests/data/G3V08L3Fi_compare.h5")
   res  = mist2.Resolution(n0=-1, m_range=(-8, 8), j_range=(-2, 2), grid=48).rule(eq)
   op   = mist2.assemble(eq, res)            # H and M; the first call compiles
   sp   = mist2.spectrum(op.H, op.M)         # eigenvalues (ascending) and eigenvectors
   print(sp.values[:4])

Reading a result
----------------

- :math:`\lambda<0`: unstable. With the area mass :math:`\lambda` is an energy per unit area, not a growth rate
  (:doc:`physics_models/mass`).
- Compare two windows before reading a number of unstable modes as a result (:doc:`solver_details`).
- Check the force balance of the equilibrium first: ``mist pressure``.
