Verification
============

Eigenvalues are for the area mass :eq:`mass-area`. The reference of the first two comparisons is an
independent solution of :eq:`perturbed` by radial finite differences with 112 steps per region; :math:`H_c`
is its Hessian.

Against finite differences
--------------------------

``examples/mist2/compare.py``, 45 cases. The number of negative eigenvalues is the same in all cases.

.. list-table::
   :header-rows: 1
   :widths: 30 12 8 10 20 20

   * - case
     - unknowns
     - :math:`n_-`
     - scale
     - finite differences
     - ``mist2``, default
   * - G3V08 (SPEC)
     - 343
     - 0
     - :math:`10^{-6}`
     - 1.00101816
     - 1.00101816
   * - tokamak, :math:`n_0=1`, wall 1
     - 168
     - 2
     - :math:`10^{-6}`
     - −2.14593599
     - −2.14593599
   * - tokamak, :math:`n_0=1`, wall 0.1
     - 168
     - 1
     - :math:`10^{-7}`
     - −8.91047057
     - −8.91047057
   * - tokamak, :math:`n_0=3`, fixed
     - 147
     - 2
     - :math:`10^{-6}`
     - −4.00586048
     - −4.00586048
   * - W7-X-like, :math:`n_0=1`, wall 1
     - 130
     - 1
     - :math:`10^{-5}`
     - −2.15023016
     - −2.15023016
   * - W7-X-like, :math:`n_0=2`, fixed
     - 65
     - 0
     - :math:`10^{-3}`
     - 2.21508580
     - 2.21508623
   * - NCSX, :math:`m\in[-8,8]`
     - 425
     - 2
     - :math:`10^{-4}`
     - −1.08122038
     - −1.08122023
   * - NCSX, :math:`m\in[14,30]`
     - 510
     - 10
     - :math:`10^{-2}`
     - −1.01582524
     - −1.01582370

.. list-table:: :math:`\|H-H_c\|/\|H_c\|`
   :header-rows: 1
   :widths: 30 10 30 30

   * - group
     - cases
     - default
     - ``elements = "rule"``
   * - G3V08
     - 1
     - :math:`3.7\times10^{-11}`
     -
   * - tokamak
     - 18
     - 3.2 to :math:`6.5\times10^{-10}`
     -
   * - W7-X-like vacuum
     - 12
     - 0.59 to :math:`3.8\times10^{-7}`
     -
   * - NCSX, :math:`m\in[-8,8]`
     - 7
     - 0.21 to :math:`2.0\times10^{-7}`
     -
   * - NCSX, :math:`m\in[14,30]`
     - 7
     - 0.78 to :math:`1.8\times10^{-6}`
     - 4.3 to :math:`7.7\times10^{-7}`

With the rule the last row of the first table is −1.01582514. The two NCSX windows are too narrow for a
stability result (:doc:`solver_details`); they are used because the reference can be run in them.

Convergence
-----------

.. figure:: images/convergence.svg
   :width: 70%
   :align: center

   Relative error of the lowest eigenvalue against the time of a repeated call of ``assemble`` on one A100.
   (a) W7-X-like vacuum field, plasma boundary fixed, :math:`n_0=2`, 65 unknowns. (b) NCSX at
   :math:`\beta=4.3\%`, :math:`m\in[-8,8]`, 425 unknowns. Filled markers: ``mist2`` with 1, 2 or 4 elements of
   order 4 to 12 per region. Open circles: finite differences with 14 to 448 steps. Grey band: difference of
   the two references.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * -
     - W7-X-like: error
     - time
     - NCSX: error
     - time
   * - ``mist2``, default
     - :math:`2.0\times10^{-7}`
     - 7.1 ms
     - :math:`1.2\times10^{-7}`
     - 12.6 ms
   * - ``mist2``, a finer setting
     - :math:`8.9\times10^{-12}`
     - 18 ms
     - :math:`2.4\times10^{-10}`
     - 23 ms
   * - finite differences, 14 steps
     - :math:`6.2\times10^{-7}`
     - 7.2 ms
     - :math:`2.6\times10^{-5}`
     - 12.2 ms
   * - finite differences, at that error
     - :math:`1.5\times10^{-11}`
     - 70 ms
     - :math:`2.7\times10^{-10}`
     - 196 ms

Cylinder
--------

A multi-region screw pinch with Bessel-function fields, embedded in a torus of aspect ratio :math:`A`. The
differences from the exact matrices scale as the toroidal correction.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - quantity
     - :math:`A=10^2`
     - :math:`A=10^4`
   * - worst block of :math:`H`, fixed boundary
     - :math:`9.7\times10^{-4}`
     - :math:`9.7\times10^{-8}`
   * - worst block of :math:`H`, free boundary with wall
     - :math:`1.9\times10^{-3}`
     - :math:`1.9\times10^{-7}`
   * - growing rate :math:`\gamma\mu_0\sigma d` of the resistive wall
     -
     - :math:`1.1\times10^{-7}`
   * - :math:`Jb^s`, :math:`Jb^\theta`, :math:`Jb^\zeta` of a mode
     -
     - :math:`4.5\times10^{-9}`, :math:`5.5\times10^{-9}`, :math:`4.1\times10^{-8}`

The cosines of the family :math:`\nu=0` reproduce the exact response of every harmonic of the cylinder to
:math:`10^{-6}`.

Derivatives
-----------

NCSX, :math:`|m|\le5`, :math:`|j|\le1`, lowest eigenvalue. The derivative :eq:`derivative` along a random
direction agrees with central differences to :math:`1.9\times10^{-8}` for the interface harmonics and
:math:`2.8\times10^{-8}` for :math:`\mu`.

Mode fields
-----------

.. figure:: images/mode_fields.svg
   :width: 100%
   :align: center

   Lowest mode of the free-boundary tokamak (:math:`n_0=1`, :math:`|m|\le10`, wall on the computational
   boundary). (a) The five largest harmonics of :math:`|Jb^s|` against the region index plus the radial
   coordinate :math:`s`; region 8 is the vacuum. Lines: ``mist2.mode_fields``. Circles: finite differences
   with 14 steps. (b) Largest difference between the two, for 14 and for 112 steps.

Outside the axis region the field of ``mode_fields`` differs from that of the reference by at most
:math:`4.5\times10^{-9}`, :math:`6.1\times10^{-8}` and :math:`3.3\times10^{-8}` of the largest
:math:`Jb^s`, :math:`Jb^\theta`, :math:`Jb^\zeta` of a region. Close to the axis the two differ by construction:
the finite differences have a conducting core there, the element :eq:`zernike` is regular.

Cost
----

One NVIDIA A100, repeated call, compilation excluded.

.. list-table::
   :header-rows: 1
   :widths: 45 15 15 25

   * - calculation
     - unknowns
     - time
     - memory
   * - ``assemble``, tokamak, :math:`|m|\le10`
     - 147 to 168
     - 2.3 to 2.7 ms
     -
   * - ``assemble``, NCSX, :math:`m\in[-8,8]`
     - 425
     - 11.2 to 11.5 ms
     -
   * - ``assemble``, NCSX vacuum, :math:`|m|\le20`, :math:`|j|\le6`
     - 2665
     - 0.25 s
     - 6.3 GiB
   * - ``assemble``, a stellarator with 12 interfaces, :math:`|m|\le32`, :math:`|j|\le7`
     - 11 700
     - 1.83 s
     - 6.0 GiB
   * - ``resistive_wall``, tokamak
     - 168
     - 8 to 10 ms
     -
   * - ``mode_fields``, 21 to 35 harmonics
     -
     - 17 to 22 ms
     -
   * - blocks, NCSX vacuum, :math:`|m|\le60`, :math:`|j|\le20`, four A100: assembly with compilation
     - 24 805
     - 45.2 s
     - 42.9 GiB on rank 0, 12.5 GiB on the others
   * - count of :math:`n_-`; six lowest modes
     -
     - 2.1 s; 1.7 s
     -
