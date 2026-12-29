MIST solver details
===================

Coordinates and gauge
---------------------

The interfaces are Fourier series in cylindrical coordinates :math:`(R,\zeta,Z)` with the geometric toroidal
angle :math:`\zeta`,

.. math::
   :label: surface

   \mathbf x_j=R_j\,\mathbf e_R(\zeta)+Z_j\,\mathbf e_Z ,\qquad
   R_j=\sum_{m,n}\big[R^c_{j,mn}\cos(m\theta-n\zeta)+R^s_{j,mn}\sin(m\theta-n\zeta)\big] ,

with :math:`m\ge0` and :math:`n` a multiple of :math:`\Nfp` (the sign of :math:`n` is opposite to that of
:eq:`fourier`). The Galerkin operator requires stellarator symmetry, :math:`R^s=Z^c=0`; its matrices are then
real. Each region is mapped to :math:`s\in[0,1]`,

.. math::
   :label: interpolation

   f_{mn}(s)=f_{i,mn}+\varrho_m(s)\big(f_{i+1,mn}-f_{i,mn}\big),\qquad
   \varrho_m=\begin{cases} s & \text{annular region,}\\ s^{e_m} & \text{axis region,}\end{cases}

with :math:`e_m=|m|` for :math:`m\ne0` and :math:`e_0=2`. With the metric :math:`g_{ab}`, the Jacobian
:math:`J`, :math:`\varsigma=\operatorname{sign}J` and the gauge :math:`a_\zeta=0`, :math:`a_\theta=\alpha(s)`,
:math:`a_s=i\beta(s)` for the :math:`L` harmonics of the window,

.. math::
   :label: gauge

   Jb^s=-i\,\ms n\,\alpha,\qquad Jb^\theta=-\ms n\,\beta,\qquad Jb^\zeta=\alpha'+\ms m\,\beta ,

which is divergence free for any :math:`\alpha`, :math:`\beta`; :math:`\ms m` and :math:`\ms n` are the diagonal
matrices of the mode numbers.

Region energy
-------------

The geometry enters through convolution matrices :math:`\ms f_{kl}=\hat f_{m_k-m_l,\,n_k-n_l}`:
:math:`\ms J^{ab}` of :math:`Jh^{ab}`, :math:`\ms E` of :math:`(g_{ss}-g_{sa}v^a)/J` and :math:`i\ms A_a` of
:math:`v^a`, with :math:`h^{ab}` the inverse of the angular metric and :math:`v^a=h^{ab}g_{bs}`. Eliminating
:math:`\beta` at every radius leaves

.. math::
   :label: quadratic

   2W=\int_0^1\big[\alpha'^{\T}\ms Q_{11}\alpha'+2\,\alpha'^{\T}\ms Q_{10}\alpha
      +\alpha^{\T}\ms Q_{00}\alpha\big]\dd s,

.. math::

   \begin{aligned}
   \ms Q_{11}&=\varsigma\ms X^{-1},\qquad \ms Q_{10}=\varsigma\ms X^{-1}\ms F, \\
   \ms Q_{00}&=\varsigma\big[\ms n\ms E\ms n+\mu(\ms A_\theta\ms n-\ms n\ms A_\theta)
      -\mu^2\ms J^{\theta\theta}+\ms F^{\T}\ms X^{-1}\ms F\big], \\
   \ms X&=\ms J^{\zeta\zeta}+\ms J^{\theta\zeta}\ms c+\ms c\,\ms J^{\theta\zeta}+\ms c\,\ms J^{\theta\theta}\ms c,
   \qquad \ms c=\ms m\ms n^{-1}, \\
   \ms F&=(\ms c\,\ms A_\theta+\ms A_\zeta)\,\ms n-\mu\,(\ms J^{\theta\zeta}+\ms c\,\ms J^{\theta\theta}) .
   \end{aligned}

Spectral elements
-----------------

:math:`\alpha(s)` is expanded in elements. An annular element :math:`x\in[-1,1]` of order :math:`q` carries
the two linear vertex functions and

.. math::
   :label: legendre

   \varphi_k(x)=\frac{P_k(x)-P_{k-2}(x)}{\sqrt{2(2k-1)}},\qquad 2\le k\le q ,

with the Legendre polynomials :math:`P_k`. The element at the axis carries :math:`s^{e_m}`, which holds the
face value, and

.. math::
   :label: zernike

   Z_k\propto s^{e_m}(1-s^2)\,P_k^{(1,e_m)}(2s^2-1) ,

with Jacobi polynomials. Static condensation of the interior coefficients leaves the potentials on the two
faces, which the displacement fixes,

.. math::
   :label: face

   \alpha=\ms T\eta,\qquad \ms T=-\ms n^{-1}(\ms m\,\ms C_\theta+\ms n\,\ms C_\zeta),

with :math:`\ms C_\theta`, :math:`\ms C_\zeta` the convolution matrices of :math:`\varsigma J_SB^\theta`,
:math:`\varsigma J_SB^\zeta` and :math:`J_S\,\dd\theta\,\dd\zeta` the area element. The energy of region
:math:`i` is

.. math::
   :label: region-blocks

   2W_i=\begin{pmatrix}\eta_i\\ \eta_{i+1}\end{pmatrix}^{\T}
   \begin{pmatrix}\ms R^{(i)}_{00}&\ms R^{(i)}_{01}\\ \ms R^{(i)\T}_{01}&\ms R^{(i)}_{11}\end{pmatrix}
   \begin{pmatrix}\eta_i\\ \eta_{i+1}\end{pmatrix} ,

where the diagonal blocks include the surface terms :math:`\mp\mu\varsigma\ms G`,
:math:`\ms G=-\sym(\ms C_\theta\ms T)`, of the gauge.

Matrix eigenvalue problem
-------------------------

With :math:`\ms U_j` the convolution matrix of :math:`J_SD` on :math:`S_j`,

.. math::
   :label: eigenproblem

   H\eta=\lambda M\eta,\qquad
   H_{j,j}=\ms R^{(j)}_{00}+\ms R^{(j-1)}_{11}+\ms U_j,\qquad
   H_{j,j+1}=\ms R^{(j)}_{01}=H_{j+1,j}^{\T} ,

for the :math:`NL` coefficients of the interfaces; :math:`H_\mathrm{curv}=\operatorname{diag}(\ms U_j)` and
:math:`H_\mathrm{bend}=H-H_\mathrm{curv}`. The vacuum is a region with :math:`\mu=0` and :math:`\alpha=0` on the
wall; it adds

.. math::
   :label: vacuum-block

   2W_v=\eta_N^{\T}\,\ms T_b^{\T}\ms S^{(v)}_{00}\ms T_b\,\eta_N

to the block of the plasma boundary.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - route
     - what is computed
     - use
   * - dense (default)
     - :math:`H`, :math:`M` as full matrices; all eigenvalues and eigenvectors
     - up to about :math:`10^4` unknowns on one 80 GB GPU (11 700 measured)
   * - blocks (``blocks = true``)
     - the blocks of :eq:`eigenproblem`, shared among MPI ranks; :math:`n_-` from the inertia of the block
       factorization; the lowest modes by shift-and-invert iteration
     - tens of thousands of unknowns

Fourier window and resolution
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - setting
     - rule
   * - window
     - :math:`m\in` ``m_range``, :math:`n=n_0+j\Nfp` with :math:`j\in` ``j_range``; :math:`L` harmonics. The
       modes of lowest energy have :math:`|n/m|\approx|\iota|`: the window must hold these harmonics for both
       signs of :math:`m`, and be wider than the harmonics of interest.
   * - angular grid
     - ``grid`` :math:`>2\max(\Delta m,\Delta j)`, the widths of the window, and not below the harmonics of
       the equilibrium.
   * - annular elements
     - Order 6, two per region by default. ``elements = "rule"``:
       :math:`\lceil\tfrac{M}{4}\ln(a_\mathrm{out}/a_\mathrm{in})\rceil\ge2`, with :math:`M=\max|m|` and
       :math:`a` the mean minor radius of the faces of the widest region.
   * - axis element
     - :math:`\min(16,\max(8,\lceil M/2\rceil+4))` interior functions per harmonic.
   * - radial error
     - ``convergence = K``: the :math:`K` lowest eigenvalues again at twice the elements and axis order
       :math:`+4`, with their relative change.

.. warning::

   A window that cuts a mode returns eigenvalues that are not converged: the lowest modes then carry their
   weight on the border of the window, and the number of negative eigenvalues grows with the window. Compare
   two windows before reading a count as a result.

Example: NCSX, six regions, volume-averaged :math:`\beta=4.3\%`, family :math:`n_0=-1`.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - window
     - harmonics
     - :math:`n_-`
     - lowest :math:`\lambda`
   * - :math:`-12\le m\le56`, :math:`-22\le n\le53`
     - 1794
     - 15
     - :math:`-7.72\times10^{-3}`
   * - :math:`-12\le m\le68`, :math:`-25\le n\le68`
     - 2592
     - 18
     - :math:`-7.78\times10^{-3}`

The lowest eigenvalue has settled to 0.9 %; the count has not.

Interface ballooning equation
-----------------------------

The equation :eq:`balloon` is solved on one field line of the inner side at a time, in the angles
:math:`(\theta,\zeta)` of the interface; no magnetic coordinates are built and stellarator symmetry is not
used. With the pitch :math:`\varpi_\pm=B_\pm^\theta/B_\pm^\zeta`, the line through
:math:`(\theta_0,\zeta_0)` and :math:`X=\partial\theta/\partial\Theta` follow from

.. math::
   :label: line

   \frac{\dd\theta}{\dd\zeta}=\varpi_-,\qquad \frac{\dd X}{\dd\zeta}=\frac{\partial\varpi_-}{\partial\theta}\,X,
   \qquad X(\zeta_0)=1

(fourth-order Runge--Kutta), and

.. math::
   :label: line-coefficients

   \begin{gathered}
   \nabla\Theta=\frac{\nabla\theta-\varpi_-\nabla\zeta}{X},\qquad J_\Theta=XJ_S, \qquad
   \Lambda=\frac{B_+^\zeta(\varpi_+-\varpi_-)}{X},\qquad \Delta_\pm=\frac{|J_\pm|}{J_S}, \\
   \Gamma_\pm=\frac{1}{J_S}\Big[\frac{\partial(J_SB_\pm^\theta)}{\partial\theta}
            +\frac{\partial(J_SB_\pm^\zeta)}{\partial\zeta}\Big] .
   \end{gathered}

The line covers ``periods`` field periods in cells of equal length :math:`h` (``points_per_period``). The
envelope is piecewise linear,

.. math::
   :label: cell

   A'=\frac{A_{i+1}-A_i}{h},\qquad A=\frac{A_i+A_{i+1}}{2}\quad\text{at the midpoint of a cell,}

and the norm is lumped at the nodes:

.. math::
   :label: tridiagonal

   \ms K(m)\,\ms a=\lambda_m\,\ms N\,\ms a ,

with a Hermitian tridiagonal :math:`\ms K` and a diagonal :math:`\ms N`. The envelope narrows as
:math:`m^{-1/2}` around a zero of :math:`\Lambda`: the number of nodes per field period must grow with
:math:`m`.

MRxBalo centres the line on its starting point with the half length

.. math::
   :label: xmax

   x_\mathrm{max}=\frac{\pi\,(2k_w-1)}{2\,\Nfp\,|\iota|}

for :math:`k_w` helical wells, and halves :math:`h` until three successive grids agree to :math:`10^{-3}`
(Richardson extrapolation).
