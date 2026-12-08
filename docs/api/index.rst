.. xFieldDyn | Author: Jivesh Dixit

API reference
=============

Everything listed here is importable from the top-level package (``import xfielddyn as xf``), except the layers and losses, which live in ``xfielddyn.nn``.

Several classes have short aliases that refer to the same object:

========================================  ======================
Class                                     Aliases
========================================  ======================
``MaximumCovarianceAnalysis``             ``MCA``
``CanonicalCorrelationAnalysis``          ``CCA``
``EmpiricalOrthogonalTeleconnection``     ``EOT``
``ExtendedEOF``                           ``EEOF``, ``MSSA``
``ComplexEOF``                            ``CEOF``, ``HilbertEOF``
``RotatedPCA``                            ``REOF``
``LinearInverseModel``                    ``POP``
``CyclostationaryLIM``                    ``CSLIM``
========================================  ======================

.. toctree::
   :maxdepth: 1

   pipelines
   preprocessing
   decomposition
   dynamics
   forecasters
   neural
   nn
   filters
   spectral
   diagnostics
   metrics
   statistics
   splitters
   experiment
   xarray
   nlle
   base
