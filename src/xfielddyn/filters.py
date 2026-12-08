# xFieldDyn
# Author: Jivesh Dixit
"""
Temporal filtering along the sample axis.

All frequencies are in cycles per sample, so a 20-100 day bandpass on daily data
is ``(1/100, 1/20)``. Use ``from_periods`` if you would rather specify the band in
samples, which is how filters are usually quoted in the climate literature.

A note on what is and is not compilable
---------------------------------------
Lanczos, Gaussian and boxcar filters are FIR: applying them is a convolution, so
they are pure XLA and fit anywhere in a jitted pipeline. Butterworth is IIR --
its recursion has a sequential dependence that does not vectorize onto an
accelerator, and zero-phase ``filtfilt`` compounds the problem. Rather than
producing a slow or subtly wrong JAX emulation, ``ButterworthFilter`` runs on
host via SciPy and is flagged ``is_fir = False``. For climate work this is rarely
a real cost, since filtering happens once during preprocessing rather than inside
a training loop, but do not place it inside a jitted function.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .base import BaseFilter


# ---------------------------------------------------------------------------
# Weight construction
# ---------------------------------------------------------------------------

def lanczos_weights(cutoff, n_weights):
    """
    Lowpass Lanczos (sigma-factor) weights, Duchon (1979).

    A truncated ideal lowpass filter rings badly in the frequency domain; the
    Lanczos sigma factor sin(pi k / n)/(pi k / n) tapers the truncated sinc so
    the Gibbs oscillations in the response are suppressed, at the cost of a
    slightly wider transition band. Increasing `n_weights` sharpens the cutoff
    and costs (n_weights - 1) / 2 points at each end of the record.

    Following Duchon, ``n = (n_weights + 1) / 2`` in the sigma factor and the
    weights run over k = -(n-1)..(n-1), so all ``n_weights`` coefficients are
    non-zero (the convention of NCL's ``filwgts_lanczos``). Taking
    ``n = (n_weights - 1) / 2`` instead would make the outermost pair exactly
    zero and silently give an ``n_weights - 2`` filter.
    """
    if n_weights % 2 == 0:
        raise ValueError("n_weights must be odd so the filter is symmetric.")
    if n_weights < 3:
        raise ValueError("n_weights must be at least 3.")
    if not 0.0 < cutoff < 0.5:
        raise ValueError("cutoff must lie in (0, 0.5) cycles per sample.")

    n = (n_weights + 1) // 2
    k = np.arange(1, n, dtype=np.float64)
    sigma = np.sin(np.pi * k / n) / (np.pi * k / n)
    w_pos = sigma * np.sin(2.0 * np.pi * cutoff * k) / (np.pi * k)
    return np.concatenate([w_pos[::-1], [2.0 * cutoff], w_pos])


def gaussian_weights(sigma, n_weights=None, truncate=4.0):
    """Normalized Gaussian lowpass weights with standard deviation `sigma` samples."""
    if n_weights is None:
        n = int(truncate * sigma)
        n_weights = 2 * n + 1
    if n_weights % 2 == 0:
        raise ValueError("n_weights must be odd.")
    n = (n_weights - 1) // 2
    k = np.arange(-n, n + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return w / w.sum()


def boxcar_weights(n_weights):
    """Running-mean weights. Cheap, but its frequency response has large sidelobes."""
    if n_weights % 2 == 0:
        raise ValueError("n_weights must be odd.")
    return np.full(n_weights, 1.0 / n_weights)


def _to_highpass(w):
    """Spectral inversion: delta minus lowpass."""
    out = -np.asarray(w, dtype=np.float64).copy()
    out[len(out) // 2] += 1.0
    return out


# ---------------------------------------------------------------------------
# FIR application
# ---------------------------------------------------------------------------

def _apply_fir(X_flat, w, edge):
    m = w.size // 2

    if edge == 'reflect':
        Xp = jnp.pad(X_flat, ((m, m), (0, 0)), mode='reflect')
        conv = jax.vmap(lambda c: jnp.convolve(c, w, mode='valid'),
                        in_axes=1, out_axes=1)
        return conv(Xp)

    conv = jax.vmap(lambda c: jnp.convolve(c, w, mode='same'),
                    in_axes=1, out_axes=1)
    out = conv(X_flat)

    if edge == 'nan' and m > 0:
        out = out.at[:m].set(jnp.nan).at[X_flat.shape[0] - m:].set(jnp.nan)
    return out


class FIRFilter(BaseFilter):
    """
    Base class for symmetric finite-impulse-response filters.

    Parameters
    ----------
    edge : {'nan', 'reflect', 'same'}
        'nan' (default) blanks the (n_weights - 1) / 2 points at each end that the
        filter cannot legitimately produce. This is the honest choice and matches
        NCL's behaviour -- those points are genuinely unconstrained, and silently
        filling them is how spurious trends get into filtered indices.
        'reflect' mirrors the record at the boundaries, which is defensible for
        exploratory work. 'same' zero-pads and will damp the ends toward zero.
    """
    is_fir = True

    def __init__(self, weights, edge='nan'):
        if edge not in ('nan', 'reflect', 'same'):
            raise ValueError("edge must be 'nan', 'reflect' or 'same'")
        self.weights_ = jnp.asarray(np.asarray(weights), dtype=jnp.float32)
        self.edge = edge

    @property
    def n_weights(self):
        return int(self.weights_.size)

    @property
    def edge_loss(self):
        """Samples lost at each end of the record."""
        return self.n_weights // 2

    def apply(self, X):
        X = jnp.asarray(X)
        orig_shape = X.shape
        out = _apply_fir(X.reshape(X.shape[0], -1), self.weights_, self.edge)
        return out.reshape(orig_shape)

    def response(self, frequencies=None, n=512):
        """
        Amplitude response ``|H(f)|`` on cycles per sample.

        Worth plotting before trusting any filtered index: it shows exactly how
        much of the neighbouring band is leaking through, which is the usual
        reason a "20-100 day" signal turns out to contain a seasonal residual.
        """
        f = np.linspace(0, 0.5, n) if frequencies is None else np.asarray(frequencies)
        w = np.asarray(self.weights_, dtype=np.float64)
        k = np.arange(w.size) - w.size // 2
        H = np.array([np.sum(w * np.cos(2.0 * np.pi * fi * k)) for fi in f])
        return f, H


class LanczosFilter(FIRFilter):
    """
    Lanczos low/high/bandpass filter -- the standard choice for intraseasonal work.

    Parameters
    ----------
    cutoff : float or (float, float)
        Cycles per sample. A scalar for 'low'/'high'; a (low, high) pair for 'band'.
    n_weights : int
        Odd. Longer means a sharper cutoff and more lost record. A common rule of
        thumb for a bandpass is roughly twice the longest period in the band.
    btype : {'low', 'high', 'band'}

    Examples
    --------
    MJO band on daily data (20-100 days), 201 weights::

        LanczosFilter.from_periods((20, 100), n_weights=201, btype='band')
    """

    def __init__(self, cutoff, n_weights, btype='low', edge='nan'):
        self.cutoff = cutoff
        self.btype = btype

        if btype == 'low':
            w = lanczos_weights(cutoff, n_weights)
        elif btype == 'high':
            w = _to_highpass(lanczos_weights(cutoff, n_weights))
        elif btype == 'band':
            f_lo, f_hi = cutoff
            if not f_lo < f_hi:
                raise ValueError("For a bandpass, cutoff must be (f_low, f_high).")
            w = lanczos_weights(f_hi, n_weights) - lanczos_weights(f_lo, n_weights)
        else:
            raise ValueError("btype must be 'low', 'high' or 'band'")

        super().__init__(w, edge=edge)

    @classmethod
    def from_periods(cls, periods, n_weights, btype='band', edge='nan'):
        """Specify the band in samples per cycle rather than cycles per sample."""
        if btype == 'band':
            p_short, p_long = sorted(np.atleast_1d(periods))
            cutoff = (1.0 / p_long, 1.0 / p_short)
        else:
            cutoff = 1.0 / float(np.atleast_1d(periods)[0])
        return cls(cutoff, n_weights, btype=btype, edge=edge)


class GaussianFilter(FIRFilter):
    """
    Gaussian-weighted filter. No ringing at all, but a gentle rolloff -- prefer it
    for smoothing and Lanczos for band isolation.
    """

    def __init__(self, sigma, n_weights=None, btype='low', truncate=4.0, edge='nan'):
        self.sigma = sigma
        self.btype = btype

        if btype == 'low':
            w = gaussian_weights(sigma, n_weights, truncate)
        elif btype == 'high':
            w = _to_highpass(gaussian_weights(sigma, n_weights, truncate))
        elif btype == 'band':
            s_lo, s_hi = sorted(np.atleast_1d(sigma))       # narrow, wide
            n = n_weights or (2 * int(truncate * s_hi) + 1)
            w = gaussian_weights(s_lo, n, truncate) - gaussian_weights(s_hi, n, truncate)
        else:
            raise ValueError("btype must be 'low', 'high' or 'band'")

        super().__init__(w, edge=edge)


class RunningMeanFilter(FIRFilter):
    """Boxcar running mean; the 5-day smoother applied to OLR before MJO diagnostics."""

    def __init__(self, n_weights, edge='nan'):
        super().__init__(boxcar_weights(n_weights), edge=edge)


# ---------------------------------------------------------------------------
# IIR (host-side)
# ---------------------------------------------------------------------------

class ButterworthFilter(BaseFilter):
    """
    Zero-phase Butterworth filter, executed on host via SciPy.

    Butterworth is recursive, so unlike the FIR filters above it cannot be
    expressed as a convolution and does not compile to XLA. It is included
    because it gives a maximally flat passband with far fewer coefficients than
    Lanczos and loses no samples at the record ends, which matters for short
    records. It is applied forward and backward (``sosfiltfilt``) so the phase
    response is exactly zero -- important, since a phase-shifted index would
    corrupt any lag analysis downstream.

    This class calls ``np.asarray`` on its input and returns a NumPy array.
    Do not place it inside a jitted function; use it in preprocessing.

    Parameters
    ----------
    cutoff : float or (float, float)
        Cycles per sample.
    order : int
        Effective order is doubled by the forward-backward pass.
    btype : {'low', 'high', 'band', 'bandstop'}
    """
    is_fir = False

    def __init__(self, cutoff, order=4, btype='band'):
        from scipy import signal
        self.cutoff = cutoff
        self.order = order
        self.btype = btype
        wn = np.atleast_1d(np.asarray(cutoff, dtype=float)) * 2.0   # normalize to Nyquist
        if np.any(wn <= 0) or np.any(wn >= 1):
            raise ValueError("cutoff must lie in (0, 0.5) cycles per sample.")
        self.sos_ = signal.butter(order, wn if wn.size > 1 else wn[0],
                                  btype=btype, output='sos')

    @classmethod
    def from_periods(cls, periods, order=4, btype='band'):
        if btype in ('band', 'bandstop'):
            p_short, p_long = sorted(np.atleast_1d(periods))
            cutoff = (1.0 / p_long, 1.0 / p_short)
        else:
            cutoff = 1.0 / float(np.atleast_1d(periods)[0])
        return cls(cutoff, order=order, btype=btype)

    def apply(self, X):
        from scipy import signal
        X = np.asarray(X)
        orig_shape = X.shape
        flat = X.reshape(X.shape[0], -1)
        out = signal.sosfiltfilt(self.sos_, flat, axis=0)
        return out.reshape(orig_shape)

    def response(self, n=512):
        from scipy import signal
        w, h = signal.sosfreqz(self.sos_, worN=n)
        return w / (2.0 * np.pi), np.abs(h)


__all__ = [
    "lanczos_weights", "gaussian_weights", "boxcar_weights",
    "FIRFilter", "LanczosFilter", "GaussianFilter", "RunningMeanFilter",
    "ButterworthFilter",
]
