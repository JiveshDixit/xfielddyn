# xFieldDyn
# Author: Jivesh Dixit
import jax.numpy as jnp
import numpy as np

from ..base import BaseDecomposition
from .pca import PCA


class CombinedEOF(BaseDecomposition):
    """
    Multivariate (combined) EOF analysis over several fields at once.

    Each field is normalized to comparable amplitude, flattened, concatenated
    along the feature axis, and decomposed jointly. This is how the standard
    MJO index is built: the RMM pair is the leading combined EOF of OLR, zonal
    wind at 850 hPa and zonal wind at 200 hPa. Without this you cannot reproduce
    RMM, and any single-field EOF of OLR alone will mix convective noise into the
    mode you are trying to track.

    Parameters
    ----------
    n_components : int
    normalization : {'std', 'first_singular_value', None}
        'std' -- divide each field by its domain-averaged standard deviation
        (the RMM convention). 'first_singular_value' divides by the leading
        singular value of that field, which is more robust when one field has a
        few very high-variance points. None assumes the caller has already put
        the fields on a common footing.

    Notes
    -----
    Normalization is not optional in practice: OLR anomalies run to tens of
    W/m2 while wind anomalies are a few m/s, so an unnormalized joint
    decomposition is simply an EOF of whichever field has the larger units.

    Area-weight each field before passing it in (``preprocessing.AreaWeighter``);
    the normalization here equalises fields against each other, not grid cells
    against each other.
    """

    def __init__(self, n_components, normalization='std'):
        self.n_components = n_components
        self.normalization = normalization
        self.pca_ = PCA(n_components)
        self.field_shapes_ = None
        self.field_slices_ = None
        self.norm_factors_ = None
        self.pc_std_ = None

    # -- helpers ------------------------------------------------------------

    def _flatten_fields(self, fields):
        flats, shapes = [], []
        n_samples = None
        for f in fields:
            f = jnp.asarray(f)
            if n_samples is None:
                n_samples = f.shape[0]
            elif f.shape[0] != n_samples:
                raise ValueError("All fields must share the sample axis length.")
            shapes.append(f.shape[1:])
            flats.append(f.reshape(f.shape[0], -1))
        return flats, shapes

    def _compute_norms(self, flats):
        factors = []
        for f in flats:
            if self.normalization is None:
                factors.append(jnp.asarray(1.0))
            elif self.normalization == 'std':
                # domain-averaged variance -> a single scalar per field
                factors.append(jnp.sqrt(jnp.mean(jnp.var(f, axis=0))))
            elif self.normalization == 'first_singular_value':
                s = jnp.linalg.svd(f - f.mean(axis=0), compute_uv=False)
                factors.append(s[0] / jnp.sqrt(f.shape[0] - 1))
            else:
                raise ValueError(f"Unknown normalization {self.normalization!r}")
        return [jnp.where(c == 0, 1.0, c) for c in factors]

    def _assemble(self, flats):
        scaled = [f / c for f, c in zip(flats, self.norm_factors_)]
        return jnp.concatenate(scaled, axis=1)

    # -- API ----------------------------------------------------------------

    def fit(self, fields, compute_significance=False, effective_dof=None):
        """`fields` is a list/tuple of arrays, each ``(samples, *feature_dims)``."""
        if isinstance(fields, (jnp.ndarray, np.ndarray)):
            raise TypeError("CombinedEOF.fit expects a sequence of fields, not one array.")

        flats, shapes = self._flatten_fields(fields)
        self.field_shapes_ = shapes
        sizes = [f.shape[1] for f in flats]
        bounds = np.cumsum([0] + sizes)
        self.field_slices_ = [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]

        self.norm_factors_ = self._compute_norms(flats)
        X = self._assemble(flats)

        self.pca_.fit(X, compute_significance=compute_significance,
                      effective_dof=effective_dof)
        self.components_ = self.pca_.components_
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        self.singular_values_ = self.pca_.singular_values_
        self.significance_errors_ = self.pca_.significance_errors_
        self.modes_distinct_ = self.pca_.modes_distinct_
        # Training-period PC standard deviations, kept so that new data (a
        # real-time segment, a forecast) are normalised on the training scale.
        self.pc_std_ = jnp.std(self.pca_.transform(X), axis=0)
        return self

    def transform(self, fields):
        flats, _ = self._flatten_fields(fields)
        return self.pca_.transform(self._assemble(flats))

    def inverse_transform(self, X_reduced):
        """Returns a list of fields restored to their original shapes and units."""
        joint = self.pca_.inverse_transform(jnp.asarray(X_reduced))
        out = []
        for sl, shape, c in zip(self.field_slices_, self.field_shapes_, self.norm_factors_):
            block = joint[:, sl] * c
            out.append(block.reshape(block.shape[0], *shape))
        return out

    def patterns_per_field(self):
        """Split the joint EOFs back into one pattern array per field."""
        return [
            (self.components_[:, sl] * c).reshape(self.n_components, *shape)
            for sl, shape, c in zip(self.field_slices_, self.field_shapes_, self.norm_factors_)
        ]

    def normalized_pcs(self, fields):
        """
        Unit-variance principal components -- the RMM convention.

        RMM1/RMM2 are the leading two PCs divided by their standard deviations
        over the *training* period, so that MJO amplitude is
        sqrt(RMM1^2 + RMM2^2) and the familiar phase-space diagram has a
        meaningful unit circle. The divisor is fixed at fit time (as Wheeler and
        Hendon fix theirs): normalising a real-time segment or a forecast by its
        own standard deviation would force its amplitude to one and destroy
        exactly the information the index is meant to carry.
        """
        if getattr(self, 'pc_std_', None) is None:
            raise RuntimeError("CombinedEOF must be fitted before normalized_pcs.")
        return self.transform(fields) / (self.pc_std_ + 1e-12)
