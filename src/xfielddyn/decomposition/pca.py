# xFieldDyn
# Author: Jivesh Dixit
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from ..base import BaseDecomposition


@jax.jit
def _sign_convention(Vh):
    """
    Flip each row so that its largest-magnitude loading is positive.

    The sign of an SVD singular vector is arbitrary and is not stable across
    LAPACK builds, CPU vs GPU, or JAX versions. Pinning it makes results
    reproducible; it does not make them match a published sign convention
    (e.g. positive PDO = cold central North Pacific), which is still the
    caller's choice.
    """
    idx = jnp.argmax(jnp.abs(Vh), axis=1)
    s = jnp.sign(Vh[jnp.arange(Vh.shape[0]), idx])
    s = jnp.where(s == 0, 1.0, s)
    return Vh * s[:, None]


class PCA(BaseDecomposition):
    """
    Empirical Orthogonal Function analysis via SVD of the centred data matrix.

    Notes
    -----
    Pass area-weighted data (see ``preprocessing.AreaWeighter``). On an
    unweighted lat-lon grid the leading modes are biased toward high latitudes.

    ``compute_significance=True`` applies North's rule of thumb to every retained
    mode, including the last one, which is compared with the first discarded
    eigenvalue. Supply ``effective_dof`` from ``validation.effective_dof_field``
    -- using the raw sample count on autocorrelated geophysical data makes the
    error bars far too tight and will declare modes distinct that are not.

    The sign of each EOF is fixed so that its largest-magnitude loading is
    positive (reproducible, but arbitrary).

    Scaling
    -------
    ``transform`` returns raw principal components (variance = eigenvalue).
    ``standardized_pcs`` returns unit-variance PCs, normalised by the training
    eigenvalues so that new data stay on the same scale, and ``pattern_maps``
    gives the matching regression maps (field units per standard deviation of
    the PC) or correlation maps.
    """

    def __init__(self, n_components):
        self.n_components = n_components
        self.mean_, self.components_, self.singular_values_ = None, None, None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.significance_errors_ = None
        self.modes_distinct_ = None
        self.feature_std_ = None
        self.n_samples_ = None

    @staticmethod
    @partial(jax.jit, static_argnames=['n_components'])
    def _fit_core(X, n_components):
        mean = jnp.mean(X, axis=0)
        Xc = X - mean
        U, S, Vh = jnp.linalg.svd(Xc, full_matrices=False)
        total_var = jnp.sum(S ** 2)
        n_next = min(n_components + 1, S.shape[0])
        Vk = _sign_convention(Vh[:n_components, :])
        return mean, Vk, S[:n_components], total_var, S[:n_next]

    def fit(self, X, compute_significance=False, effective_dof=None):
        X = jnp.asarray(X)
        n = X.shape[0]
        if self.n_components > min(X.shape[0], int(np.prod(X.shape[1:]))):
            raise ValueError(f"n_components={self.n_components} exceeds the rank "
                             f"bound min(samples, features) of {X.shape}.")
        self.mean_, self.components_, self.singular_values_, total, s_next = \
            self._fit_core(X, self.n_components)

        self.n_samples_ = n
        denom = max(1, n - 1)
        self.explained_variance_ = (self.singular_values_ ** 2) / denom
        self.explained_variance_ratio_ = (self.singular_values_ ** 2) / total
        self.feature_std_ = jnp.sqrt(jnp.sum((X - self.mean_) ** 2, axis=0) / denom)

        if compute_significance:
            N = n if effective_dof is None else effective_dof
            lam = np.asarray(s_next) ** 2 / denom          # k or k+1 eigenvalues
            err_all = lam * np.sqrt(2.0 / max(1.0, float(N)))

            # North et al. (1982): dlambda ~ lambda * sqrt(2/N*). A mode is
            # distinct only if its error bar clears both neighbours -- for the
            # last retained mode, that includes the first discarded one.
            k = self.n_components
            distinct = np.ones(k, dtype=bool)
            for i in range(k):
                if i > 0 and lam[i - 1] - err_all[i - 1] < lam[i] + err_all[i]:
                    distinct[i] = False
                if i + 1 < lam.size and lam[i] - err_all[i] < lam[i + 1] + err_all[i + 1]:
                    distinct[i] = False
            self.significance_errors_ = err_all[:k]
            self.next_eigenvalue_ = float(lam[k]) if lam.size > k else None
            self.modes_distinct_ = distinct
            self.effective_dof_ = N

        return self

    def transform(self, X):
        return (jnp.asarray(X) - self.mean_) @ self.components_.T

    def inverse_transform(self, X_reduced):
        return (jnp.asarray(X_reduced) @ self.components_) + self.mean_

    # -- scaling ------------------------------------------------------------

    def standardized_pcs(self, X):
        """PCs divided by the *training* standard deviation sqrt(eigenvalue)."""
        return self.transform(X) / jnp.sqrt(self.explained_variance_)

    def pattern_maps(self, kind='regression'):
        """
        Spatial patterns in interpretable units, shape (n_components, features).

        kind='regression'  -- covariance of each feature with the unit-variance
                              PC: the anomaly (in the units of the data passed to
                              ``fit``) that accompanies a one-standard-deviation
                              PC. If the data were area-weighted, undo the weight
                              with ``AreaWeighter.inverse_transform``.
        kind='correlation' -- correlation of each feature with the PC; invariant
                              to any per-feature weighting.
        """
        reg = self.components_ * jnp.sqrt(self.explained_variance_)[:, None]
        if kind == 'regression':
            return reg
        if kind == 'correlation':
            return reg / jnp.where(self.feature_std_ > 0, self.feature_std_, jnp.inf)
        raise ValueError("kind must be 'regression' or 'correlation'")
