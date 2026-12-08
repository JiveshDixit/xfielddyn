# xFieldDyn
# Author: Jivesh Dixit
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from ..base import BaseCrossDecomposition
from .pca import PCA


@partial(jax.jit, static_argnames=['n_components'])
def _mca_core(Xc, Yc, n_components):
    n = Xc.shape[0]
    C = (Xc.T @ Yc) / (n - 1)
    U, S, Vh = jnp.linalg.svd(C, full_matrices=False)
    total_sq_cov = jnp.sum(S ** 2)
    U, V = U[:, :n_components], Vh[:n_components, :].T
    # Pin the arbitrary sign of each pair: largest left loading positive, with
    # the right pattern flipped alongside so the pair's covariance stays positive.
    idx = jnp.argmax(jnp.abs(U), axis=0)
    s = jnp.sign(U[idx, jnp.arange(U.shape[1])])
    s = jnp.where(s == 0, 1.0, s)
    return U * s, V * s, S[:n_components], total_sq_cov


def _block_permutation(key, n, block_length):
    """
    Permute the order of contiguous blocks (random circular offset), keeping
    each block's internal ordering -- a moving-block permutation that preserves
    autocorrelation up to the block length while destroying the cross-field
    coupling.
    """
    k_off, k_perm = jax.random.split(key)
    offset = int(jax.random.randint(k_off, (), 0, n))
    idx = np.roll(np.arange(n), -offset)
    n_blocks = int(np.ceil(n / block_length))
    blocks = [idx[i * block_length:(i + 1) * block_length] for i in range(n_blocks)]
    order = np.asarray(jax.random.permutation(k_perm, n_blocks))
    return np.concatenate([blocks[i] for i in order])


@jax.jit
def _leading_singular_values(Xc, Yc):
    n = Xc.shape[0]
    return jnp.linalg.svd((Xc.T @ Yc) / (n - 1), compute_uv=False)


@jax.jit
def _corr_maps(F, T):
    """Correlation between every column of F (n, p) and every column of T (n, k)."""
    Fa = F - F.mean(axis=0)
    Ta = T - T.mean(axis=0)
    num = (Fa.T @ Ta) / F.shape[0]
    den = jnp.outer(Fa.std(axis=0), Ta.std(axis=0))
    return num / (den + 1e-12)


class MaximumCovarianceAnalysis(BaseCrossDecomposition):
    """
    Maximum Covariance Analysis (a.k.a. SVD analysis) of two fields.

    Finds the pairs of spatial patterns whose expansion coefficients have
    maximum covariance -- the standard tool for coupled problems (SST vs. an
    atmospheric field, precipitation vs. circulation) and for building
    statistical predictors of one field from another.

    Parameters
    ----------
    n_components : int
        Number of coupled mode pairs to retain.
    n_pre_pca : int, optional
        If given, each field is first projected onto this many EOFs and the MCA
        is performed in PC space, with patterns projected back to grid space
        afterwards. Strongly recommended for real grids: the raw cross-covariance
        matrix is (p x q) and its SVD becomes the bottleneck long before the data
        does. Prefiltering also suppresses the noise modes that otherwise leak
        into the leading singular vectors.

    Attributes
    ----------
    left_patterns_, right_patterns_ : (p, k), (q, k)
        Singular vectors -- the coupled spatial patterns.
    singular_values_ : (k,)
        Covariance explained by each mode pair.
    squared_covariance_fraction_ : (k,)
        Fraction of total squared covariance per mode. The standard MCA
        importance measure; note it is *not* a variance fraction of either field.
        With ``n_pre_pca`` the total is that of the truncated PC spaces, so the
        fractions are larger than they would be on the full grid.
    mode_correlation_ : (k,)
        Correlation between the paired expansion coefficients. A mode with high
        SCF but low correlation is describing amplitude coincidence rather than a
        reliable coupling, and is usually not worth interpreting.
    """

    def __init__(self, n_components, n_pre_pca=None):
        self.n_components = n_components
        self.n_pre_pca = n_pre_pca
        self.left_patterns_ = None
        self.right_patterns_ = None
        self.singular_values_ = None
        self.squared_covariance_fraction_ = None
        self.mode_correlation_ = None
        self.x_mean_ = None
        self.y_mean_ = None

    def fit(self, X, Y):
        X, Y = jnp.asarray(X), jnp.asarray(Y)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X and Y must share the sample axis: {X.shape[0]} vs {Y.shape[0]}.")

        self.x_mean_, self.y_mean_ = jnp.mean(X, axis=0), jnp.mean(Y, axis=0)
        Xc, Yc = X - self.x_mean_, Y - self.y_mean_

        if self.n_pre_pca is not None:
            self._pca_x = PCA(self.n_pre_pca).fit(X)
            self._pca_y = PCA(self.n_pre_pca).fit(Y)
            Xw, Yw = self._pca_x.transform(X), self._pca_y.transform(Y)
            Xw, Yw = Xw - Xw.mean(0), Yw - Yw.mean(0)
            U, V, S, total = _mca_core(Xw, Yw, self.n_components)
            # back-project pattern coefficients from PC space onto the grid
            self.left_patterns_ = self._pca_x.components_.T @ U
            self.right_patterns_ = self._pca_y.components_.T @ V
            # the permutation null must be built in the same space as S
            self._perm_X, self._perm_Y = Xw, Yw
        else:
            U, V, S, total = _mca_core(Xc, Yc, self.n_components)
            self.left_patterns_, self.right_patterns_ = U, V
            self._perm_X, self._perm_Y = Xc, Yc

        self.singular_values_ = S
        self.squared_covariance_fraction_ = (S ** 2) / total
        self.total_squared_covariance_ = total

        A, B = self.transform(X, Y)
        self.mode_correlation_ = jnp.array([
            jnp.corrcoef(A[:, k], B[:, k])[0, 1] for k in range(self.n_components)
        ])
        self._fit_X, self._fit_Y = Xc, Yc
        return self

    def transform(self, X, Y):
        """Expansion coefficients (temporal amplitudes) of each field."""
        Xc = jnp.asarray(X) - self.x_mean_
        Yc = jnp.asarray(Y) - self.y_mean_
        return Xc @ self.left_patterns_, Yc @ self.right_patterns_

    # -- interpretation aids ------------------------------------------------

    def homogeneous_maps(self):
        """corr(field, its own expansion coefficient) -- where the mode lives."""
        A, B = self._fit_X @ self.left_patterns_, self._fit_Y @ self.right_patterns_
        return _corr_maps(self._fit_X, A), _corr_maps(self._fit_Y, B)

    def heterogeneous_maps(self):
        """
        corr(field, the *other* field's expansion coefficient).

        This is the map to plot when arguing for a coupling: it shows how much of
        one field is actually predictable from the partner's amplitude.
        """
        A, B = self._fit_X @ self.left_patterns_, self._fit_Y @ self.right_patterns_
        return _corr_maps(self._fit_X, B), _corr_maps(self._fit_Y, A)

    def permutation_test(self, n_permutations=200, seed=0, block_length=None):
        """
        Null distribution for the squared covariance fraction by permuting the
        sample axis of Y, destroying the coupling but preserving both fields'
        spatial covariance structure.

        The null is computed in the same space as the fit: the truncated PC
        spaces when ``n_pre_pca`` was used, the grid otherwise. Comparing a
        PC-space SCF with a grid-space null would make every mode look
        significant.

        Parameters
        ----------
        block_length : int, optional
            Permute contiguous blocks of this length instead of single samples.
            Plain shuffling assumes exchangeable samples; for autocorrelated data
            set it to a few decorrelation times (``validation.suggest_gap``).

        Returns p-values for each retained mode, (count + 1) / (n + 1).
        """
        key = jax.random.PRNGKey(seed)
        Xp, Yp = self._perm_X, self._perm_Y
        n = Xp.shape[0]
        k = self.n_components
        observed = np.asarray(self.squared_covariance_fraction_)

        exceed = np.zeros(k)
        for _ in range(n_permutations):
            key, sub = jax.random.split(key)
            if block_length is None or block_length <= 1:
                perm = np.asarray(jax.random.permutation(sub, n))
            else:
                perm = _block_permutation(sub, n, int(block_length))
            S = _leading_singular_values(Xp, Yp[perm])
            scf = np.asarray((S ** 2) / jnp.sum(S ** 2))[:k]
            exceed += (scf >= observed)

        return (exceed + 1.0) / (n_permutations + 1.0)


# Short alias, matching how the method is usually written in papers.
MCA = MaximumCovarianceAnalysis
