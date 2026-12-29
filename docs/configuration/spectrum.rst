spectrum, rwm and grad
======================

``[spectrum]``
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - key
     - default
     - meaning
   * - ``blocks``
     - ``false``
     - Keep the Hessian in blocks: the number of unstable modes and the lowest ``modes``, for large windows
       (:doc:`../solver_details`).
   * - ``modes``
     - ``6``
     - Lowest modes kept with ``blocks``.
   * - ``convergence``
     - ``0``
     - :math:`K>0`: the :math:`K` lowest eigenvalues also at the next finer radial setting.
   * - ``progress``
     - ``false``
     - With ``blocks``: one line per call of the elements.

``[rwm]``
---------

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - key
     - default
     - meaning
   * - ``show``
     - ``6``
     - Number of rates printed.

``[grad]``
----------

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - key
     - default
     - meaning
   * - ``index``
     - ``0``
     - Eigenvalue whose gradient is taken; 0 is the lowest.
