Simulation input configuration
==============================

A run is one TOML file. ``mist2 template`` writes a commented file with every key at its default, and
``mist2 run FILE`` carries out its tasks.

- Only ``[equilibrium] file`` is required.
- A section or a key that does not exist is refused with a message that names it.
- Paths are relative to the input file.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - section
     - content
   * - :doc:`configuration/equilibrium_run`
     - the equilibrium file, the tasks and the prefix of the output files
   * - :doc:`configuration/window`
     - the Fourier window and the angular grid
   * - :doc:`configuration/radial`
     - the spectral elements of the regions
   * - :doc:`configuration/wall`
     - the ideal wall and the wall behind a resistive one
   * - :doc:`configuration/mass`
     - the mass matrix and the density
   * - :doc:`configuration/spectrum`
     - options of the tasks ``spectrum``, ``rwm`` and ``grad``
   * - :doc:`configuration/ballooning`
     - the interface ballooning equation and MRxBalo

Example
-------

``examples/mist2/ncsx.toml``:

.. code-block:: toml

   [equilibrium]
   file = "../../tests/data/ncsx_p1.00_refined.h5"

   [run]
   tasks = ["spectrum", "ballooning"]

   [window]
   n0 = -1
   m_range = [-12, 56]
   j_range = [-7, 18]
   grid = 152

   [radial]
   elements = "rule"

   [spectrum]
   blocks = true
   modes = 6

   [ballooning]
   m = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
   theta0 = [0, 90, 180, 270]

.. toctree::
   :hidden:

   configuration/equilibrium_run
   configuration/window
   configuration/radial
   configuration/wall
   configuration/mass
   configuration/spectrum
   configuration/ballooning
