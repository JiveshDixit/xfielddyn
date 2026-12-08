# xFieldDyn
# Author: Jivesh Dixit
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from ..base import BaseDecomposition


@jax.jit
def _analytic_signal(X):
    """
    Analytic signal along axis 0 (the JAX equivalent of scipy.signal.hilbert).

    Zero the negative frequencies and double the positive ones, keeping DC and
    Nyquist as they are.
    """
    n = X.shape[0]
    Xf = jnp.fft.fft(X, axis=0)
    h = jnp.zeros(n, dtype=jnp.real(X).dtype)
    if n % 2 == 0:
        h = h.at[0].set(1.0).at[n // 2].set(1.0).at[1:n // 2].set(2.0)
    else:
        h = h.at[0].set(1.0).at[1:(n + 1) // 2].set(2.0)
    return jnp.fft.ifft(Xf * h.reshape(-1, *([1] * (X.ndim - 1))), axis=0)


@partial(jax.jit, static_argnames=['n_components'])
def _ceof_core(Z, n_components):
    mean = jnp.mean(Z, axis=0)
    Zc = Z - mean
    U, S, Vh = jnp.linalg.svd(Zc, full_matrices=False)
    total = jnp.sum(jnp.abs(S) ** 2)
    V = Vh[:n_components, :]
    # Pin the arbitrary complex phase of each mode: the largest-amplitude
    # loading is made real and positive. Reproducible, not physical.
    idx = jnp.argmax(jnp.abs(V), axis=1)
    lead = V[jnp.arange(V.shape[0]), idx]
    V = V * jnp.conj(lead / jnp.abs(lead))[:, None]
    return mean, V, S[:n_components], total


class ComplexEOF(BaseDecomposition):
    """
    Complex (Hilbert) EOF analysis.

    Replaces each field value by its analytic signal before decomposing, so every
    mode is complex-valued and carries amplitude *and* phase at each grid point.
    A single complex EOF therefore describes a propagating disturbance that
    ordinary EOF analysis would split across two degenerate real modes -- and the
    propagation direction is read straight off the spatial phase gradient rather
    than inferred from lag correlations.

    Complements ``ExtendedEOF``: same target, opposite approach. CEOF is cheaper
    (no feature-dimension blow-up) and gives a clean instantaneous phase, but
    assumes a reasonably narrowband signal, so bandpass filter first
    (``filters.LanczosFilter``) for anything like the MJO band. EEOF is more
    general and needs no prefiltering, but costs a factor of `window` in size.

    Attributes
    ----------
    components_ : complex (k, features)
    spatial_amplitude_ : (k, features)      -- where the mode is active
    spatial_phase_ : (k, features)          -- radians; the gradient gives propagation.
                                               Time dependence is exp(+i omega t), so a
                                               disturbance moving toward increasing x has
                                               spatial phase *decreasing* with x.
    temporal_amplitude_ : (samples, k)      -- envelope of the mode
    temporal_phase_ : (samples, k)          -- unwrapped phase gives instantaneous frequency
    """

    def __init__(self, n_components, taper_fraction=0.05, edge='ar', ar_order=10,
                 pad_fraction=0.25):
        if edge not in ('ar', 'taper', None):
            raise ValueError("edge must be 'ar', 'taper' or None")
        self.n_components = n_components
        self.taper_fraction = taper_fraction
        self.edge = edge
        self.ar_order = ar_order
        self.pad_fraction = pad_fraction
        self.mean_ = None
        self.components_ = None

    def _taper(self, X):
        """
        Cosine taper on the ends of the record (``edge='taper'``).

        Kept for backward compatibility. It multiplies the data, so the mode
        amplitude is damped to zero at the ends of whatever record is passed,
        including a short segment given to ``transform``.
        """
        n = X.shape[0]
        m = min(n - 1, max(1, int(self.taper_fraction * n)))
        w = jnp.ones(n, dtype=X.dtype)
        ramp = 0.5 * (1.0 - jnp.cos(jnp.pi * jnp.arange(m) / m))
        w = w.at[:m].set(ramp).at[n - m:].set(ramp[::-1])
        return X * w.reshape(-1, *([1] * (X.ndim - 1)))

    def _ar_extend(self, X):
        """
        Extend every feature backward and forward by autoregressive prediction.

        A Yule-Walker AR(``ar_order``) model is fitted to each (demeaned)
        feature, using the biased autocovariance so the fitted model is always
        stable and its predictions decay towards the mean. The same coefficients
        run on the time-reversed series give the backward extension (valid for a
        stationary process, whose autocovariance is symmetric in lag).
        """
        from scipy.linalg import solve_toeplitz

        Xn = np.asarray(X, dtype=np.float64)
        n, F = Xn.shape
        p = int(min(self.ar_order, max(1, n // 4)))
        m = int(min(n, max(2 * p, int(self.pad_fraction * n))))
        mu = Xn.mean(axis=0)
        Xa = Xn - mu

        nfft = 1 << int(np.ceil(np.log2(2 * n)))
        spec = np.fft.rfft(Xa, n=nfft, axis=0)
        acov = np.fft.irfft(np.abs(spec) ** 2, n=nfft, axis=0)[:p + 1] / n   # biased

        coefs = np.zeros((F, p))
        for j in range(F):
            if acov[0, j] > 0:
                coefs[j] = solve_toeplitz(acov[:p, j], acov[1:p + 1, j])

        def extend(series):                      # series: (n, F) -> (m, F) ahead
            hist = series[-p:][::-1].copy()      # most recent first
            out = np.empty((m, F))
            for i in range(m):
                nxt = np.einsum('fp,pf->f', coefs, hist)
                out[i] = nxt
                hist = np.vstack([nxt[None, :], hist[:-1]])
            return out

        fwd = extend(Xa)
        bwd = extend(Xa[::-1])[::-1]
        return jnp.asarray(np.vstack([bwd, Xa, fwd]) + mu, dtype=X.dtype), m

    def _to_analytic(self, X):
        """
        Analytic signal of each feature, with the FFT edge problem handled.

        The Hilbert transform is computed by FFT and therefore treats the record
        as periodic; the jump between the last and first samples contaminates
        amplitude and phase near both ends.

        edge='ar' (default)  -- extend the record at both ends by autoregressive
                                prediction, take the analytic signal, crop the
                                extension. Does not alter the data, so a short
                                segment passed to ``transform`` keeps its
                                amplitude; the first and last few samples are
                                still less reliable than the interior.
        edge='taper'         -- the previous behaviour (cosine taper on the data).
        edge=None            -- no treatment.

        The same treatment is applied in ``fit`` and ``transform``.
        """
        X = jnp.asarray(X)
        if not jnp.issubdtype(X.dtype, jnp.floating):
            X = X.astype(jnp.result_type(float))
        orig_shape = X.shape
        X = X.reshape(X.shape[0], -1)
        self.feature_shape_ = orig_shape[1:]
        n = X.shape[0]

        if self.edge == 'taper' and self.taper_fraction:
            return _analytic_signal(self._taper(X))
        if self.edge == 'ar' and n > 8:
            Xe, m = self._ar_extend(X)
            return _analytic_signal(Xe)[m:m + n]
        return _analytic_signal(X)

    def fit(self, X):
        Z = self._to_analytic(X)
        self.mean_, self.components_, S, total = _ceof_core(Z, self.n_components)
        self.singular_values_ = jnp.abs(S)
        self.explained_variance_ratio_ = (jnp.abs(S) ** 2) / total

        self.spatial_amplitude_ = jnp.abs(self.components_)
        self.spatial_phase_ = jnp.angle(self.components_)

        pcs = self.transform(X)
        self.temporal_amplitude_ = jnp.abs(pcs)
        self.temporal_phase_ = jnp.angle(pcs)
        return self

    def transform(self, X):
        Z = self._to_analytic(X)
        return (Z - self.mean_) @ jnp.conj(self.components_).T

    def inverse_transform(self, X_reduced):
        """Reconstruct the real field (the analytic signal's real part)."""
        Z = (jnp.asarray(X_reduced) @ self.components_) + self.mean_
        return jnp.real(Z).reshape(Z.shape[0], *self.feature_shape_)

    def phase_composite(self, mode=0, n_phases=8):
        """
        Reconstruct one mode at `n_phases` equally spaced phase angles.

        This is the CEOF analogue of the eight-phase MJO composite: it renders
        the mode's life cycle as a sequence of maps.
        """
        theta = jnp.linspace(0, 2 * jnp.pi, n_phases, endpoint=False)
        amp = jnp.mean(self.temporal_amplitude_[:, mode])
        coeff = amp * jnp.exp(1j * theta)
        maps = jnp.real(coeff[:, None] * self.components_[mode][None, :])
        return maps.reshape(n_phases, *self.feature_shape_)


CEOF = ComplexEOF
HilbertEOF = ComplexEOF
