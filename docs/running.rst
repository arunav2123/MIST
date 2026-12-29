Running simulations
===================

From an input file
------------------

.. code-block:: console

   mist2 template mist2.toml      # write a commented input file
   mist2 run mist2.toml           # carry out its tasks

The keys are in :doc:`configuration`, the files written in :doc:`output`.

From the command line
---------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - command
     - result
   * - ``mist pressure EQ.h5 [--json F]``
     - force balance :eq:`equilibrium` and local :math:`\beta` of every interface
   * - ``mist2 spectrum EQ.h5 OUT.npz [--convergence K] [--blocks --modes 6]``
     - :eq:`eigenproblem`: eigenvalues and modes
   * - ``mist2 rwm EQ.h5 --wall W [--outer 1.0] [--out F]``
     - rates :math:`\gamma\mu_0\sigma d` of :eq:`wall-rates`
   * - ``mist2 grad EQ.h5 OUT.npz [--index 0]``
     - gradient of an eigenvalue
   * - ``mist ballooning EQ.h5 [--m ...] [--theta0 ...] [--out F.csv]``
     - :math:`\lambda_m` of :eq:`balloon`
   * - ``mist mrxbalo in_mrxbalo.EXT``
     - growth rates :eq:`mrxbalo`, file ``mrxbalo_grate.EXT``

The window, radial, wall and mass options of the ``mist2`` commands are the keys of the input file written
as options: ``--n0 -1``, ``--m-range -8 8``, ``--j-range -2 2``, ``--grid 48``, ``--elements 2``,
``--wall 0.5``, ``--mass-norm exb``. ``-h`` lists them.

.. note::

   The angles of ``mist ballooning`` are in radians; those of the input file and of MRxBalo are in degrees.

.. code-block:: console

   EQ=tests/data/G3V08L3Fi_compare.h5
   mist pressure $EQ
   mist2 spectrum $EQ spec.npz --n0 -1 --m-range -8 8 --j-range -2 2 --convergence 4
   mist2 rwm tests/data/tokamak_opt.h5 --wall 0.5 --n0 1 --m-range -10 10 --j-range 0 0 --grid 64

Large windows under MPI
-----------------------

The block route shares the assembly among MPI ranks, one GPU or one group of CPU cores per rank.

.. code-block:: console

   mpirun -np 4 examples/mist2/rank_gpu.sh mist2 spectrum EQ.h5 OUT.npz --blocks \
          --m-range -60 60 --j-range -20 20 --grid 244 --elements 6

``rank_gpu.sh`` gives every rank its own GPU before JAX starts.

On a cluster
------------

A Slurm script for one GPU; partition, modules and limits are those of your site.

.. code-block:: bash

   #!/bin/bash
   #SBATCH -p <gpu partition>
   #SBATCH --gres=gpu:1
   #SBATCH -c 16
   #SBATCH --mem=64G
   #SBATCH -t 2:00:00
   source .venv/bin/activate
   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   mist2 run mist2.toml
