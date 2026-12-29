equilibrium and run
===================

``[equilibrium]``
-----------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - key
     - default
     - meaning
   * - ``file``
     - required
     - Output of SPEC or SPECTRE, relative to the input file.

``[run]``
---------

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - key
     - default
     - meaning
   * - ``tasks``
     - ``["spectrum"]``
     - Any of ``"spectrum"``, ``"rwm"``, ``"grad"``, ``"ballooning"``, ``"mrxbalo"``, carried out in this
       order.
   * - ``output``
     - name of the input file
     - Prefix of the files written (:doc:`../output`).

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - task
     - computes
   * - ``spectrum``
     - :math:`H\eta=\lambda M\eta`, :eq:`eigenproblem`
   * - ``rwm``
     - the rates of a thin resistive wall, :eq:`wall-rates`
   * - ``grad``
     - the gradient of an eigenvalue with respect to the equilibrium
   * - ``ballooning``
     - :math:`\lambda_m` of the interface ballooning equation, :eq:`balloon`
   * - ``mrxbalo``
     - the growth rates :eq:`mrxbalo`

``rwm`` and ``grad`` are refused with ``n0 = 0``.
