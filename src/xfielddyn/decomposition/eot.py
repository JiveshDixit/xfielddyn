# xFieldDyn
# Author: Jivesh Dixit
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from ..base import BaseDecomposition


@partial(jax.jit, static_argnames=['n_modes'])
def _eot_core(Xc, n_modes, eps=1e-10):
    """
    Greedy base-point selection with Gram-matrix deflation.

    The naive algorithm re-scans every candidate base point and re-regresses the
    whole field at each iteration. That is unnecessary: writing G = Xc^T Xc, the
    variance explained by base point i is

        ev_i = sum_j cov(x_i, x_j)^2 / var(x_i) = sum_j G_ij^2 / G_ii

    and removing the regression on base point i updates the Gram matrix in closed
    form as G <- G - G[:,i] G[i,:] / G_ii. So the entire selection loop runs on G
    alone -- one rank-one update per mode, which is exactly a step of pivoted
    Cholesky. Deflating an exhausted point drives G_ii to zero, so guarding the
    denominator is enough to stop a point being chosen twice.
    """
    n_features = Xc.shape[1]
    G = Xc.T @ Xc

    ts = jnp.zeros((Xc.shape[0], n_modes), dtype=Xc.dtype)
    patterns = jnp.zeros((n_features, n_modes), dtype=Xc.dtype)
    evs = jnp.zeros((n_modes,), dtype=Xc.dtype)
    idxs = jnp.zeros((n_modes,), dtype=jnp.int32)

    def body(k, carry):
        X, G, ts, patterns, evs, idxs = carry
        diag = jnp.diag(G)
        # exhausted points get an infinite denominator -> zero score, never chosen
        safe = jnp.where(diag > eps, diag, jnp.inf)
        ev = jnp.sum(G ** 2, axis=1) / safe
        i = jnp.argmax(ev)

        gi = G[:, i]
        gii = jnp.where(diag[i] > eps, diag[i], 1.0)
        pattern = gi / gii                  # regression of every point on base point i
        y = X[:, i]                         # base-point time series (deflated data)

        X = X - jnp.outer(y, pattern)
        G = G - jnp.outer(gi, gi) / gii

        return (X, G,
                ts.at[:, k].set(y),
                patterns.at[:, k].set(pattern),
                evs.at[k].set(ev[i]),
                idxs.at[k].set(i.astype(jnp.int32)))

    X, G, ts, patterns, evs, idxs = jax.lax.fori_loop(
        0, n_modes, body, (Xc, G, ts, patterns, evs, idxs))

    total = jnp.trace(Xc.T @ Xc)
    return ts, patterns, evs / total, idxs


class EmpiricalOrthogonalTeleconnection(BaseDecomposition):
    """
    Empirical Orthogonal Teleconnections (van den Dool et al., 2000).

    An alternative to EOF analysis that builds modes around *actual grid points*
    rather than domain-wide eigenvectors. At each step it picks the single point
    whose time series explains the most variance across the whole domain,
    regresses that series out everywhere, and repeats.

    Why bother when you already have PCA: EOT patterns are localized and each one
    is anchored to a physical location you can name, which makes them far easier
    to interpret as teleconnections and to turn into an index. They are also only
    orthogonal in one domain, not both, which sidesteps the artefactual dipoles
    that double-orthogonality forces onto EOFs.

    Parameters
    ----------
    n_components : int
        Number of base points to extract.
    orthogonal : {'time', 'space'}
        'time'  -- classical EOT: expansion coefficients are mutually orthogonal,
                   the spatial patterns are not. Base points are grid points.
        'space' -- the alternative EOT: patterns are orthogonal, coefficients are
                   not. Base points are time steps (useful for compositing).

    Notes
    -----
    Cost is O(n_features^2) in memory for the Gram matrix. On a full-resolution
    global grid, coarsen or restrict the domain first -- unlike MCA this method
    cannot simply be run in PC space, since the whole point is that base points
    are physical locations.
    """

    def __init__(self, n_components, orthogonal='time'):
        if orthogonal not in ('time', 'space'):
            raise ValueError("orthogonal must be 'time' or 'space'")
        self.n_components = n_components
        self.orthogonal = orthogonal
        self.mean_ = None
        self.patterns_ = None
        self.base_indices_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = jnp.asarray(X)
        self.mean_ = jnp.mean(X, axis=0)
        Xc = X - self.mean_
        work = Xc if self.orthogonal == 'time' else Xc.T

        if self.n_components > work.shape[1]:
            raise ValueError(
                f"n_components={self.n_components} exceeds the {work.shape[1]} "
                f"available base points.")

        ts, patterns, evr, idxs = _eot_core(work, self.n_components)

        if self.orthogonal == 'time':
            self.components_ = patterns.T            # (k, features), row-major convention
            self.expansion_coefficients_ = ts        # (samples, k)
        else:
            # roles are transposed: 'patterns' are the temporal structures
            self.components_ = ts.T                  # (k, features)
            self.expansion_coefficients_ = patterns  # (samples, k)

        self.patterns_ = self.components_
        self.base_indices_ = np.asarray(idxs)
        self.explained_variance_ratio_ = evr
        return self

    def transform(self, X):
        """
        Project new data by replaying the deflation sequence.

        This is not a simple dot product: EOT patterns are non-orthogonal, so
        each coefficient must be taken after the preceding modes have been
        removed, exactly as during fitting.
        """
        Xc = jnp.asarray(X) - self.mean_
        if self.orthogonal == 'space':
            raise NotImplementedError(
                "transform() is defined for orthogonal='time' only; in space mode "
                "the base points are time steps and do not generalise to new data.")

        coeffs = []
        for k, i in enumerate(self.base_indices_):
            y = Xc[:, int(i)]
            coeffs.append(y)
            Xc = Xc - jnp.outer(y, self.components_[k])
        return jnp.stack(coeffs, axis=1)

    def inverse_transform(self, X_reduced):
        return (jnp.asarray(X_reduced) @ self.components_) + self.mean_


EOT = EmpiricalOrthogonalTeleconnection
