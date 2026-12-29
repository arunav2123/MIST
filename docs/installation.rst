Installation Guide
==================

Requirements
------------

- Python 3.10 or newer.
- An equilibrium file of SPEC or SPECTRE in toroidal geometry (``Igeometry = 3``).
- JAX, NumPy, SciPy, h5py and Matplotlib are installed with the package.

Install from source
-------------------

.. code-block:: console

   git clone https://github.com/arunav2123/MIST.git
   cd MIST
   python -m venv .venv
   .venv/bin/pip install -e ".[test]"     # CPU build of JAX
   .venv/bin/pip install -e ".[gpu]"      # optional: CUDA build of JAX for NVIDIA GPUs
   .venv/bin/pip install -e ".[mpi]"      # optional: mpi4py, for large windows under mpirun

Check the installation
----------------------

.. code-block:: console

   python -m pytest -q -m "not slow and not spectre"

The equilibria of the tests and of the examples are in ``tests/data``.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - setting
     - effect
   * - double precision
     - Enabled on import and required. On a GPU use a card with full FP64 throughput (A100, H100).
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - JAX does not reserve the whole memory of a shared GPU.
   * - ``JAX_PLATFORMS=cpu``
     - Run on the CPU.
   * - ``MIST_CACHE_DIR``
     - Folder of the compiled programs (default ``~/.cache/mist/jax``). ``MIST_CACHE=0`` switches the cache
       off, ``mist cache --clear`` empties it.
