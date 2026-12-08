# xFieldDyn
# Author: Jivesh Dixit
import jax.numpy as jnp
import numpy as np

from ..base import BaseDecomposition
from .pca import PCA


def varimax(loadings, gamma=1.0, normalize=True, max_iter=1000, tol=1e-10):
    """
    Orthogonal varimax rotation (Kaiser 1958) of a loading matrix.

    Parameters
    ----------
    loadings : (features, k)
    gamma : float
        1 for varimax, 0 for quartimax.
    normalize : bool
        Kaiser normalisation: rows are scaled to unit communality before
        rotating and scaled back afterwards, so that points with large total
        loading do not dominate the criterion.

    Returns
    -------
    rotated (features, k), R (k, k) orthogonal, with rotated = loadings @ R.
    """
    A = np.asarray(loadings, dtype=np.float64)
    p, k = A.shape
    h = np.sqrt(np.sum(A ** 2, axis=1)) if normalize else np.ones(p)
    h = np.where(h > 0, h, 1.0)
    An = A / h[:, None]

    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        Lam = An @ R
        G = An.T @ (Lam ** 3 - (gamma / p) * Lam @ np.diag(np.sum(Lam ** 2, axis=0)))
        U, s, Vt = np.linalg.svd(G)
        R = U @ Vt
        d_old, d = d, np.sum(s)
        if d_old != 0 and d / d_old < 1.0 + tol:
            break
    return (An @ R) * h[:, None], R


class RotatedPCA(BaseDecomposition):
    """
    Varimax-rotated EOFs (REOF; Richman 1986).

    Unrotated EOFs are constrained to be orthogonal in space *and* time, which
    often forces domain-wide dipoles and mixes physically distinct patterns.
    Rotating the leading m scaled loadings (EOF x sqrt(eigenvalue)) by varimax
    trades the variance-maximising property for simple, localised patterns
    that tend to be more robust to the choice of domain.

    Parameters
    ----------
    n_components : int
        Number of leading EOFs to rotate (m). The rotated solution depends on
        m, so choose it from the eigenvalue spectrum (e.g. modes that pass
        North's rule) rather than arbitrarily.
    gamma, normalize : passed to ``varimax``.

    Attributes
    ----------
    components_ : (m, features)
        Rotated loadings: covariance of each feature with the unit-variance
        rotated PC, in data units (sorted by explained variance).
    unit_components_ : (m, features)
        The same patterns scaled to unit length.
    explained_variance_, explained_variance_ratio_ : (m,)
        Variance carried by each rotated mode; the total equals that of the m
        unrotated modes.
    rotation_matrix_ : (m, m)

    Notes
    -----
    ``transform`` returns rotated PCs with unit variance; they remain
    uncorrelated because the rotation is orthogonal and is applied to
    standardised PCs. ``inverse_transform`` reconstructs exactly what the m
    unrotated modes reconstruct.
    """

    def __init__(self, n_components, gamma=1.0, normalize=True):
        self.n_components = n_components
        self.gamma = gamma
        self.normalize = normalize
        self.pca_ = PCA(n_components)

    def fit(self, X, compute_significance=False, effective_dof=None):
        X = jnp.asarray(X)
        self.pca_.fit(X, compute_significance=compute_significance,
                      effective_dof=effective_dof)
        ev = np.asarray(self.pca_.explained_variance_, dtype=float)
        A = np.asarray(self.pca_.components_, dtype=float).T * np.sqrt(ev)   # (p, m)
        Ar, R = varimax(A, self.gamma, self.normalize)

        var = np.sum(Ar ** 2, axis=0)
        order = np.argsort(-var)
        Ar, R, var = Ar[:, order], R[:, order], var[order]
        idx = np.argmax(np.abs(Ar), axis=0)
        sign = np.sign(Ar[idx, np.arange(Ar.shape[1])])
        sign[sign == 0] = 1.0
        Ar, R = Ar * sign, R * sign

        total = float(np.sum(ev) / np.asarray(self.pca_.explained_variance_ratio_).sum())
        self.mean_ = self.pca_.mean_
        self.rotation_matrix_ = R
        self.components_ = jnp.asarray(Ar.T)
        self.unit_components_ = jnp.asarray((Ar / np.linalg.norm(Ar, axis=0)).T)
        self.explained_variance_ = var
        self.explained_variance_ratio_ = var / total
        self.unrotated_ = self.pca_
        return self

    def transform(self, X):
        """Rotated principal components with unit variance, (samples, m)."""
        return self.pca_.standardized_pcs(X) @ jnp.asarray(self.rotation_matrix_)

    def inverse_transform(self, X_reduced):
        return jnp.asarray(X_reduced) @ self.components_ + self.mean_


REOF = RotatedPCA
