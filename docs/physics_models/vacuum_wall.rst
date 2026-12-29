Vacuum and ideal wall
=====================

In the vacuum :math:`V_v` between the plasma boundary :math:`S_b` and a perfectly conducting wall,
:math:`\bv=\nabla\phi` with

.. math::
   :label: laplace

   \nabla^2\phi=0,\qquad
   \nv\cdot\nabla\phi=\begin{cases}\nabla_s\cdot(\eta\Bv) & \text{on } S_b,\\ 0 & \text{on the wall},\end{cases}

where :math:`\Bv` is the vacuum field of the equilibrium. Its energy is positive,

.. math::
   :label: vacuum

   W_v=\frac12\int_{V_v}|\nabla\phi|^2\,\dd V=\frac12\int_{S_b}\eta\,\Bv\cdot\nabla\phi\;\dd S .

Position of the wall
--------------------

The wall is the coordinate surface :math:`s=w` of the vacuum region of the equilibrium file, :math:`0<w\le1`;
:math:`w=1` is the computational boundary (``[wall] wall``). The field outside the wall is not modelled.

Cylinder
--------

For a cylinder of radius :math:`r_p` with the wall at :math:`r_w`, a harmonic of wavevector :math:`\kv` and long
axial wavelength has the energy per unit area

.. math::
   :label: cylinder

   \frac{r_p}{2|m|}\,\frac{1+(r_p/r_w)^{2|m|}}{1-(r_p/r_w)^{2|m|}}\,(\kv\cdot\Bv)^2|\eta|^2 .

The wall acts mostly at low :math:`|m|`, and no eigenvalue falls as the wall approaches the plasma.
