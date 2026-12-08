# xFieldDyn
# Author: Jivesh Dixit
"""
Field decomposition.

Single-field methods (``BaseDecomposition``: ``fit(X)`` / ``transform`` /
``inverse_transform``) drop straight into the decomposition slot of
``LIMPipeline``. ``MaximumCovarianceAnalysis`` is a ``BaseCrossDecomposition``
and takes a *pair* of fields, so it is not a drop-in replacement there.

Choosing between them
---------------------
PCA              domain-wide orthogonal modes; the default.
EOT              modes anchored to real grid points; easier to interpret and
                 to turn into a named index.
CombinedEOF      several fields decomposed jointly; required for RMM.
ExtendedEOF      lag-embedded state, so one mode carries propagation.
ComplexEOF       amplitude and phase per grid point; cheaper than EEOF but
                 assumes a narrowband signal, so bandpass first.
RotatedPCA       varimax-rotated EOFs; simpler, more localised patterns.
MCA              coupled patterns between two fields (maximum covariance).
CCA              coupled patterns between two fields (maximum correlation),
                 Barnett-Preisendorfer form; also a regression forecast.
"""

from .pca import PCA
from .mca import MaximumCovarianceAnalysis, MCA
from .eot import EmpiricalOrthogonalTeleconnection, EOT
from .combined import CombinedEOF
from .eeof import ExtendedEOF, EEOF, MSSA
from .ceof import ComplexEOF, CEOF, HilbertEOF
from .rotation import RotatedPCA, REOF, varimax
from .cca import CanonicalCorrelationAnalysis, CCA

__all__ = [
    "PCA",
    "MaximumCovarianceAnalysis", "MCA",
    "EmpiricalOrthogonalTeleconnection", "EOT",
    "CombinedEOF",
    "ExtendedEOF", "EEOF", "MSSA",
    "ComplexEOF", "CEOF", "HilbertEOF",
    "RotatedPCA", "REOF", "varimax",
    "CanonicalCorrelationAnalysis", "CCA",
]
