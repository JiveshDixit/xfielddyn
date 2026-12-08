# xFieldDyn
# Author: Jivesh Dixit
import jax.numpy as jnp

from ..base import BaseDecomposition
from ..preprocessing import LaggedEmbedder
from .pca import PCA


class ExtendedEOF(BaseDecomposition):
    """
    Extended EOF analysis (multichannel SSA) -- EOFs of a lag-embedded state.

    An ordinary EOF sees only instantaneous covariance, so a propagating wave has
    to be represented as a pair of standing patterns in quadrature, and which of
    the pair comes first is left to the eigenvalue ordering. Embedding `window`
    consecutive time steps into the state vector lets a single mode carry the
    propagation directly: each EOF is a short spatial *movie*, and the associated
    frequency and direction fall out of the pattern rather than out of a
    post-hoc lag-correlation analysis.

    For MJO/BSISO work this is usually the better instantaneous-EOF replacement:
    a window covering roughly one cycle (e.g. ~40-60 days at daily resolution)
    isolates the eastward-propagating signal cleanly.

    Parameters
    ----------
    n_components : int
    window : int
        Embedding length in samples. Longer windows resolve lower frequencies but
        cost degrees of freedom: the effective sample count drops to
        n_samples - window + 1, and the feature dimension grows by a factor of
        `window`. Prefilter with PCA if the product gets large.
    stride : int
    n_pre_pca : int, optional
        Project onto this many ordinary EOFs before embedding. Recommended --
        embedding a full grid multiplies the feature count by `window`, and MSSA
        is conventionally run on a modest number of leading PCs for exactly this
        reason.

    Attributes
    ----------
    components_ : (k, window * features)
    space_time_patterns_ : ``(k, window, *feature_shape)``
        The same EOFs reshaped so the lag axis is explicit -- this is what you
        animate to see the propagation.
    """

    def __init__(self, n_components, window, stride=1, n_pre_pca=None):
        self.n_components = n_components
        self.window = window
        self.stride = stride
        self.n_pre_pca = n_pre_pca
        self.embedder_ = LaggedEmbedder(window, stride=stride, flatten=False)
        self.pca_ = PCA(n_components)
        self.pre_pca_ = None
        self.feature_shape_ = None

    def _pre(self, X):
        X = jnp.asarray(X)
        self.feature_shape_ = X.shape[1:]
        X = X.reshape(X.shape[0], -1)
        if self.n_pre_pca is not None:
            if self.pre_pca_ is None:
                self.pre_pca_ = PCA(self.n_pre_pca).fit(X)
            X = self.pre_pca_.transform(X)
        return X

    def _embed_flat(self, X2d):
        emb = self.embedder_.transform(X2d)           # (n_win, window, f)
        return emb.reshape(emb.shape[0], -1)

    def fit(self, X, compute_significance=False, effective_dof=None):
        X2d = self._pre(X)
        self.pca_.fit(self._embed_flat(X2d),
                      compute_significance=compute_significance,
                      effective_dof=effective_dof)

        self.components_ = self.pca_.components_
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        self.singular_values_ = self.pca_.singular_values_
        self.significance_errors_ = self.pca_.significance_errors_
        self.modes_distinct_ = self.pca_.modes_distinct_

        n_feat = X2d.shape[1]
        stp = self.components_.reshape(self.n_components, self.window, n_feat)
        if self.pre_pca_ is not None:
            stp = stp @ self.pre_pca_.components_          # back to grid space
        self.space_time_patterns_ = stp.reshape(
            self.n_components, self.window, *self.feature_shape_)
        return self

    def transform(self, X):
        """(samples, ...) -> (n_windows, n_components), indexed by window start."""
        return self.pca_.transform(self._embed_flat(self._pre(X)))

    def inverse_transform(self, X_reduced, n_samples=None):
        """
        Reconstruct a time series from mode amplitudes by diagonal averaging over
        the overlapping windows -- the standard SSA reconstruction.
        """
        flat = self.pca_.inverse_transform(jnp.asarray(X_reduced))
        n_feat = flat.shape[1] // self.window
        emb = flat.reshape(flat.shape[0], self.window, n_feat)

        if self.pre_pca_ is not None:
            emb = emb @ self.pre_pca_.components_ + self.pre_pca_.mean_

        self.embedder_.flatten = False
        self.embedder_.feature_shape_ = emb.shape[2:]
        series = self.embedder_.unembed(emb, n_samples=n_samples)
        return series.reshape(series.shape[0], *self.feature_shape_)

    def reconstruct_modes(self, X, modes):
        """Reconstruct the field using only the listed mode indices."""
        pcs = self.transform(X)
        mask = jnp.zeros_like(pcs).at[:, jnp.asarray(modes)].set(1.0)
        return self.inverse_transform(pcs * mask, n_samples=jnp.asarray(X).shape[0])


EEOF = ExtendedEOF
MSSA = ExtendedEOF
