# xFieldDyn
# Author: Jivesh Dixit
import jax.numpy as jnp
import numpy as np

from ..base import BaseCrossDecomposition
from .pca import PCA


class CanonicalCorrelationAnalysis(BaseCrossDecomposition):
    """
    Canonical Correlation Analysis in the Barnett-Preisendorfer (1987) form.

    Each field is first reduced to its leading EOFs and the principal
    components are whitened (scaled to unit variance), which makes the problem
    well posed on grids with far more points than samples. CCA then finds the
    pairs of linear combinations, one per field, with maximum *correlation*
    (MCA maximises covariance instead). It is the workhorse of statistical
    seasonal prediction (e.g. the IRI Climate Predictability Tool): canonical
    pairs give the coupled patterns, and ``predict`` gives the CCA regression
    forecast of Y from X.

    Parameters
    ----------
    n_components : int
        Canonical pairs to keep; at most min(n_pre_pca_x, n_pre_pca_y).
    n_pre_pca : int or (int, int)
        EOFs retained for X and Y. Required whenever a field has at least as
        many features as samples. Keep it well below the sample size: with too
        many PCs CCA will find near-perfect canonical correlations in noise.

    Attributes
    ----------
    canonical_correlations_ : (k,)
    x_patterns_, y_patterns_ : (features, k)
        Homogeneous regression patterns: covariance of each field with its own
        unit-variance canonical variate, i.e. the anomaly accompanying a
        one-standard-deviation variate (in the units of the data passed in).
    x_weights_, y_weights_ : (n_pcs, k)
        Canonical weights in the whitened PC space.

    Notes
    -----
    Signs are pinned so that each X pattern's largest loading is positive, with
    the Y side flipped alongside (canonical correlations stay positive).
    Area-weight gridded fields before fitting (``AreaWeighter``) and undo it on
    the patterns afterwards.
    """

    def __init__(self, n_components, n_pre_pca=None):
        self.n_components = n_components
        self.n_pre_pca = n_pre_pca
        self.canonical_correlations_ = None

    def _n_pcs(self, X, which):
        npp = self.n_pre_pca
        if isinstance(npp, (tuple, list)):
            npp = npp[which]
        n, p = X.shape[0], int(np.prod(X.shape[1:]))
        if npp is None:
            if p >= n:
                raise ValueError(
                    f"Field {'XY'[which]} has {p} features for {n} samples; pass "
                    "n_pre_pca to reduce it to a few leading EOFs first.")
            npp = p
        return int(npp)

    @staticmethod
    def _flat(A):
        A = jnp.asarray(A)
        return A.reshape(A.shape[0], -1)

    def _whiten(self, pca, A):
        return np.asarray(pca.transform(A), dtype=float) / np.sqrt(
            np.asarray(pca.explained_variance_, dtype=float))

    def fit(self, X, Y):
        X, Y = self._flat(X), self._flat(Y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must share the sample axis.")
        n = X.shape[0]
        nx, ny = self._n_pcs(X, 0), self._n_pcs(Y, 1)
        k = self.n_components
        if k > min(nx, ny):
            raise ValueError(f"n_components={k} exceeds min(n_pcs_x, n_pcs_y)={min(nx, ny)}.")

        self.pca_x_ = PCA(nx).fit(X)
        self.pca_y_ = PCA(ny).fit(Y)
        Px, Py = self._whiten(self.pca_x_, X), self._whiten(self.pca_y_, Y)

        Cxy = Px.T @ Py / (n - 1)
        U, s, Vh = np.linalg.svd(Cxy, full_matrices=False)
        U, V, s = U[:, :k], Vh[:k, :].T, s[:k]

        ex = np.sqrt(np.asarray(self.pca_x_.explained_variance_, dtype=float))
        ey = np.sqrt(np.asarray(self.pca_y_.explained_variance_, dtype=float))
        Ex = np.asarray(self.pca_x_.components_, dtype=float).T          # (p, nx)
        Ey = np.asarray(self.pca_y_.components_, dtype=float).T
        xpat = Ex @ (ex[:, None] * U)                                     # (p, k)
        ypat = Ey @ (ey[:, None] * V)

        idx = np.argmax(np.abs(xpat), axis=0)
        sign = np.sign(xpat[idx, np.arange(k)])
        sign[sign == 0] = 1.0
        U, V, xpat, ypat = U * sign, V * sign, xpat * sign, ypat * sign

        self.x_weights_, self.y_weights_ = U, V
        self.x_patterns_, self.y_patterns_ = xpat, ypat
        self.canonical_correlations_ = s
        self.all_canonical_correlations_ = np.linalg.svd(Cxy, compute_uv=False)
        self.n_samples_ = n
        self.n_pcs_ = (nx, ny)
        return self

    def transform(self, X, Y):
        """Unit-variance canonical variates (u, v) of new data, each (samples, k)."""
        u = self._whiten(self.pca_x_, self._flat(X)) @ self.x_weights_
        v = self._whiten(self.pca_y_, self._flat(Y)) @ self.y_weights_
        return u, v

    def predict(self, X):
        """
        CCA regression forecast of Y from X.

        E[v_k | u] = r_k u_k, and each unit of v_k carries the pattern
        ``y_patterns_[:, k]``, so the forecast anomaly is
        sum_k r_k u_k y_pattern_k, added to the training mean of Y.
        Returned in Y's flattened feature layout, (samples, features_y).
        """
        u = self._whiten(self.pca_x_, self._flat(X)) @ self.x_weights_
        anom = (u * self.canonical_correlations_) @ self.y_patterns_.T
        return anom + np.asarray(self.pca_y_.mean_, dtype=float)

    def bartlett_test(self, n_eff=None):
        """
        Bartlett's chi-square test that canonical correlations k, k+1, ... are
        all zero, for k = 0..n_components-1:

            chi2 = -(N - 1 - (nx + ny + 1)/2) * sum_{i>=k} ln(1 - r_i^2),
            dof  = (nx - k)(ny - k)

        Uses every canonical correlation of the retained PC spaces. ``n_eff``
        replaces the sample count for autocorrelated data (strongly advised).

        Returns p-values, one per retained pair.
        """
        from scipy import stats

        N = self.n_samples_ if n_eff is None else float(n_eff)
        nx, ny = self.n_pcs_
        r = np.clip(self.all_canonical_correlations_, 0.0, 0.999999)
        out = []
        for k in range(self.n_components):
            chi2 = -(N - 1.0 - 0.5 * (nx + ny + 1.0)) * np.sum(np.log(1.0 - r[k:] ** 2))
            out.append(stats.chi2.sf(chi2, (nx - k) * (ny - k)))
        return np.array(out)


CCA = CanonicalCorrelationAnalysis
