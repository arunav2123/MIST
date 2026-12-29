radial
======

The spectral elements of the regions (:doc:`../solver_details`).

.. list-table::
   :header-rows: 1
   :widths: 22 23 55

   * - key
     - default
     - meaning
   * - ``order``
     - ``6``
     - Polynomial order :math:`q` of an annular element, :eq:`legendre`.
   * - ``elements``
     - ``2``
     - Elements per annular region, or ``"rule"``:
       :math:`\lceil\tfrac{M}{4}\ln(a_\mathrm{out}/a_\mathrm{in})\rceil\ge2`.
   * - ``quad``
     - the order
     - Gauss points per annular element.
   * - ``axis``
     - ``"zernike"``
     - Axis region: ``"zernike"``, the element :eq:`zernike`; ``"cut"``, a conducting core of radius
       ``axis_radius``.
   * - ``axis_order``
     - follows the window
     - Interior functions per harmonic of the axis element.
   * - ``axis_quad``
     - follows the window
     - Gauss points of the axis element.
   * - ``axis_radius``
     - ``1.0``
     - Radius of the axis element in the coordinate :math:`s` of the axis region.
   * - ``axis_elements``
     - ``0``
     - Annular elements between ``axis_radius`` and 1.
   * - ``region_batch``
     - all
     - Annular regions mapped at a time; fewer take less memory.
   * - ``element_memory``
     - ``4.0``
     - GiB of device memory for the elements of a region taken at once.

The default is calibrated for windows with :math:`|m|\le10`. Beyond, use ``elements = "rule"`` and
``[spectrum] convergence``.
