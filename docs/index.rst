MIST: linear stability of stepped-pressure equilibria in JAX
============================================================

MIST (**M**\ RxMHD **I**\ nterface **ST**\ ability) computes the linear stability of the stepped-pressure
equilibria of multi-region relaxed magnetohydrodynamics (MRxMHD) that SPEC and SPECTRE produce. MIST is written
in Python using the `JAX <https://docs.jax.dev/>`_ library.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: Energy principle

      The second variation of the MRxMHD energy at fixed helicity and fluxes, for the normal displacement of
      the interfaces: ideal modes of the interfaces and tearing modes inside the regions.

   .. grid-item-card:: Global and local

      A spectral-Galerkin Hessian in a window of Fourier harmonics, with vacuum, ideal and resistive walls,
      and an interface ballooning equation at large mode number.

   .. grid-item-card:: Fast and differentiable

      JAX compiles the operator for CPUs and GPUs and differentiates the eigenvalues with respect to the
      equilibrium.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Installation & Quickstart
      :link: installation
      :link-type: doc

      Install MIST from source and run a first calculation.

   .. grid-item-card:: Examples
      :link: examples
      :link-type: doc

      Input files, a notebook and the verification scripts.

   .. grid-item-card:: Input configuration
      :link: configuration
      :link-type: doc

      The window, the radial setting, the walls, the mass and the tasks.

   .. grid-item-card:: Physics & Derivations
      :link: equation_summary
      :link-type: doc

      The energy principle, the mode families, the walls and the interface ballooning equation.

   .. grid-item-card:: Solver details
      :link: solver_details
      :link-type: doc

      Spectral elements, the matrix eigenvalue problem and the block route.

   .. grid-item-card:: Verification & Citing
      :link: verification
      :link-type: doc

      Measured accuracy and cost, limits, and how to cite MIST.

.. toctree::
   :hidden:
   :caption: Getting Started

   overview
   installation
   quickstart

.. toctree::
   :hidden:
   :caption: Tutorials & Examples

   examples

.. toctree::
   :hidden:
   :caption: User Guide

   configuration
   running
   running_programmatically
   output
   using_jax

.. toctree::
   :hidden:
   :caption: Physics & Derivations

   equation_summary
   solver_details
   physics_models
   verification
   limits
   glossary

.. toctree::
   :hidden:
   :caption: Community & Project

   citing
   contact
