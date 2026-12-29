Examples
========

Input files
-----------

``examples/mist2`` holds one input file per case; run each with ``mist2 run``.

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - file
     - case
     - tasks
   * - ``tokamak.toml``
     - free-boundary tokamak, :math:`n_0=1`
     - ``spectrum``, ``rwm``
   * - ``w7x.toml``
     - W7-X-like vacuum field with a free boundary, :math:`n_0=1`
     - ``spectrum``, ``rwm``
   * - ``ncsx.toml``
     - NCSX at :math:`\beta=4.3\%`, 1794 harmonics by the block route
     - ``spectrum``, ``ballooning``

Notebook
--------

``examples/notebook/stability.ipynb`` analyses one equilibrium from start to finish: force balance, drive,
ballooning scan, MRxBalo growth rates, global windows.

.. code-block:: console

   MIST_EQ=EQ.h5 python -m nbconvert --to notebook --execute examples/notebook/stability.ipynb

``examples/notebook/reports`` holds the executed notebook for four equilibria.

MRxBalo
-------

``examples/mrxbalo`` holds the nine-line input files and the growth-rate files of NCSX at two pressures.

.. code-block:: console

   mist mrxbalo examples/mrxbalo/in_mrxbalo.ncsx_p1.00

Scripts
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - script in ``examples/mist2``
     - what it does
   * - ``compare.py``
     - 45 cases against an independent finite-difference solution (:doc:`verification`)
   * - ``convergence.py``
     - error of the lowest eigenvalue against the time of a call
   * - ``mode_fields.py``
     - the perturbed field of the lowest mode of the tokamak
   * - ``large_window.py``
     - a window of 24 805 unknowns over four MPI ranks
