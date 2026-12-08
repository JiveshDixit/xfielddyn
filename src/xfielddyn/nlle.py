# xFieldDyn
# Author: Jivesh Dixit
"""
Nonlinear Local Lyapunov Exponent (NLLE) predictability analysis.

The core routines here -- ``detrend_month_wise``, ``estimate_embedding_params``,
``embed_time_series``, ``vectorized_nlle_analysis`` and the quadratic grid
detrending -- are ported **verbatim** from a working PDO predictability study.
The arithmetic is unchanged, including the burn-in offsets, the saturation
window, and the ``+61`` index convention in the crossing search. Anything that
would alter a number is exposed as an opt-in argument whose default reproduces
the original exactly.

Method
------
Predictability is estimated by tracking how fast initially close analogues in a
delay-embedded phase space diverge. For each reference state the K nearest
analogues are found (excluding temporally adjacent ones), and the relative growth
of initial error (RGIE) is followed out to ``tau_max``. Where the growth curve
saturates, the system has forgotten its initial condition; the lead time at which
it first reaches 95% of that saturation level is the practical predictability
limit ``T_p``.

Two conventions inherited from the source, worth knowing because they are not
arbitrary defaults:

* Analogues closer in time than ``min_time_sep`` (24 months) are rejected, and so
  are analogues more than a quarter of the record away. The first rule stops the
  method rediscovering the same event and calling it an analogue; the second
  keeps the analogue pool statistically comparable across reference states.
* The crossing search starts at index 60 -- a 60-month burn-in -- because the
  low-pass filter leaves the first few years of the growth curve dominated by
  the filter's own response rather than by the dynamics.

Interpreting T_p
----------------
``T_p`` is the lead time at which the growth curve reaches 95% of **its own**
saturation level, so it is a relative measure and does not rank series by
absolute predictability. Adding noise to a series raises its saturation level
(errors end up larger) while also changing where 95% of that larger level is
crossed, and the two effects do not move ``T_p`` in a single direction -- in
tests, ``T_p`` is non-monotonic in noise amplitude while ``saturation_level``
increases monotonically. Report both, and compare ``T_p`` only across series
that have had identical preprocessing, which is what the scenario-vs-piControl
design in the source does.

Typical use
-----------
::

    from xfielddyn.nlle import NLLEAnalysis

    nlle = NLLEAnalysis().fit(pdo_index)      # defaults reproduce the original
    nlle.predictability_limit_years_          # T_p in years
    nlle.growth_curve_                        # mean RGIE vs lead time
"""

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .base import BaseEstimator

try:                                    # xarray is a hard dependency, but keep
    import xarray as xr                 # the grid helper importable either way
except ImportError:                     # pragma: no cover
    xr = None


__all__ = [
    "detrend_month_wise", "detrend_quadratic_grid",
    "estimate_embedding_params", "estimate_delay_mutual_information",
    "estimate_embedding_dimension_fnn", "select_embedding",
    "embed_time_series", "vectorized_nlle_analysis",
    "preprocess_index", "NLLEAnalysis", "NLLEResult",
    "mme_aggregate", "signal_to_noise_emergence", "paired_wilcoxon",
    "global_wavelet_spectrum", "eof_index",
]


# ===========================================================================
# 1. Detrending  (verbatim)
# ===========================================================================

def detrend_month_wise(ts_1d):
    """
    Remove a separate linear trend from each calendar month.

    Verbatim from the source. Detrending month by month removes a trend without
    touching the seasonal cycle, which a single trend fitted to the whole series
    would otherwise alias into.

    Assumes monthly data starting at any month, with a 12-month cycle.
    """
    ts_1d = np.asarray(ts_1d)
    detrended_ts = np.empty_like(ts_1d)
    for month in range(12):
        month_data = ts_1d[month::12]
        detrended_ts[month::12] = signal.detrend(month_data)
    return detrended_ts


def detrend_quadratic_grid(da):
    """
    Grid-point quadratic detrending of a ``(time, ...)`` field.

    Verbatim from the source. Fits a quadratic in scaled time at every grid point
    that has no missing values, and subtracts it -- the step that isolates
    internal variability from the forced response before an EOF is taken.

    Points with any NaN in time are left as NaN rather than partially fitted.
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("detrend_quadratic_grid requires xarray.")

    vals = da.values
    orig_shape = vals.shape
    vals_2d = vals.reshape(orig_shape[0], -1)

    valid_mask = ~np.isnan(vals_2d).any(axis=0)
    detrended_2d = np.full_like(vals_2d, np.nan)

    if np.any(valid_mask):
        valid_vals = vals_2d[:, valid_mask]
        t = np.arange(orig_shape[0], dtype=np.float64)
        t_scaled = (t - t.mean()) / t.std()

        coeffs = np.polyfit(t_scaled, valid_vals, 2)
        trend = np.polyval(coeffs, t_scaled[:, np.newaxis])
        detrended_2d[:, valid_mask] = valid_vals - trend

    detrended_vals = detrended_2d.reshape(orig_shape)
    return xr.DataArray(detrended_vals, coords=da.coords, dims=da.dims)


# ===========================================================================
# 2. Embedding  (verbatim, plus opt-in alternatives)
# ===========================================================================

def estimate_embedding_params(ts, max_delay=150):
    """
    Original embedding rule: fixed dimension 4, delay at the first lag where the
    autocorrelation drops below 0.9.

    Verbatim from the source. The dimension is fixed rather than estimated, and
    the 0.9 threshold is deliberately conservative -- on a heavily low-passed
    index the autocorrelation decays slowly, and a stricter threshold (1/e, say)
    would push the delay far enough out that the embedding window exceeds the
    timescale being studied.

    Returns ``(m, tau_e)``. See ``select_embedding`` for data-driven alternatives.
    """
    ts = np.asarray(ts)
    ts_norm = (ts - np.mean(ts)) / (np.std(ts) + 1e-8)
    acf = np.array([
        np.corrcoef(ts_norm[:-lag], ts_norm[lag:])[0, 1] if lag > 0 else 1.0
        for lag in range(max_delay + 1)
    ])
    below_09 = np.where(acf < 0.9)[0]
    return 4, (int(below_09[0]) if len(below_09) > 0 else 1)


def estimate_delay_mutual_information(ts, max_delay=150, n_bins=16):
    """
    Delay from the first local minimum of the time-delayed mutual information.

    Opt-in alternative to the autocorrelation rule. Mutual information captures
    nonlinear dependence, so its first minimum marks the lag at which successive
    coordinates are maximally independent in a sense autocorrelation cannot see.
    Standard for chaotic systems (Fraser & Swinney 1986).

    Falls back to the autocorrelation delay if no local minimum is found within
    ``max_delay``.
    """
    ts = np.asarray(ts, dtype=float)
    n = ts.size
    mi = np.empty(max_delay + 1)

    for lag in range(max_delay + 1):
        a, b = (ts, ts) if lag == 0 else (ts[:-lag], ts[lag:])
        hist, _, _ = np.histogram2d(a, b, bins=n_bins)
        pab = hist / max(1, hist.sum())
        pa = pab.sum(axis=1, keepdims=True)
        pb = pab.sum(axis=0, keepdims=True)
        nz = pab > 0
        mi[lag] = np.sum(pab[nz] * np.log(pab[nz] / (pa @ pb)[nz]))

    for lag in range(1, max_delay):
        if mi[lag] < mi[lag - 1] and mi[lag] < mi[lag + 1]:
            return int(lag), mi

    return int(estimate_embedding_params(ts, max_delay)[1]), mi


def estimate_embedding_dimension_fnn(ts, tau_e, max_dim=10, rtol=15.0, atol=2.0,
                                     threshold=0.01):
    """
    Embedding dimension by the false-nearest-neighbours criterion.

    Opt-in alternative to the fixed dimension of 4. A neighbour is "false" if it
    separates sharply when the embedding gains a dimension, meaning it was only
    adjacent because the attractor was projected too flat. The dimension is the
    smallest at which the false fraction drops below ``threshold``
    (Kennel et al. 1992).

    Returns ``(m, false_fractions)``. On short records the estimate is noisy;
    inspect ``false_fractions`` rather than trusting the returned integer blindly.
    """
    ts = np.asarray(ts, dtype=float)
    sigma = ts.std()
    fractions = []

    for m in range(1, max_dim + 1):
        X = embed_time_series(ts, m, tau_e)
        n_states = X.shape[0] - tau_e
        if n_states < 10:
            break
        X = X[:n_states]

        d = cdist(X, X)
        np.fill_diagonal(d, np.inf)
        nn = np.argmin(d, axis=1)
        d_m = d[np.arange(n_states), nn]

        future = ts[(m - 1) * tau_e + tau_e:]
        if future.size < n_states:
            break
        extra = np.abs(future[:n_states] - future[nn])

        safe = d_m > 1e-12
        crit1 = np.zeros(n_states, dtype=bool)
        crit1[safe] = (extra[safe] / d_m[safe]) > rtol
        crit2 = np.sqrt(d_m ** 2 + extra ** 2) / sigma > atol
        fractions.append(float(np.mean(crit1 | crit2)))

        if fractions[-1] < threshold:
            return m, np.array(fractions)

    if not fractions:                                       # pragma: no cover
        return 4, np.array([])
    return int(np.argmin(fractions) + 1), np.array(fractions)


def select_embedding(ts, method='acf', max_delay=150, m=None, tau_e=None, **kwargs):
    """
    Choose embedding parameters.

    method='acf'      -- the original rule: m = 4, tau at acf < 0.9. Default.
    method='mi_fnn'   -- delay from mutual information, dimension from false
                         nearest neighbours. Data-driven, slower, and it will
                         generally not return m = 4.
    method='manual'   -- use the ``m`` and ``tau_e`` given.

    Explicit ``m`` or ``tau_e`` always override the estimate, whichever method
    is selected.

    Returns ``(m, tau_e, diagnostics)`` where diagnostics is a dict that may hold
    ``mutual_information`` and ``fnn_fractions``.
    """
    diagnostics = {}

    if method == 'manual':
        if m is None or tau_e is None:
            raise ValueError("method='manual' requires both m and tau_e.")
        return int(m), int(tau_e), diagnostics

    if method == 'acf':
        m_est, tau_est = estimate_embedding_params(ts, max_delay)
    elif method == 'mi_fnn':
        tau_est, mi = estimate_delay_mutual_information(ts, max_delay,
                                                        kwargs.get('n_bins', 16))
        m_est, fnn = estimate_embedding_dimension_fnn(
            ts, tau_est, kwargs.get('max_dim', 10), kwargs.get('rtol', 15.0),
            kwargs.get('atol', 2.0), kwargs.get('threshold', 0.01))
        diagnostics = {"mutual_information": mi, "fnn_fractions": fnn}
    else:
        raise ValueError("method must be 'acf', 'mi_fnn' or 'manual'")

    return int(m if m is not None else m_est), int(tau_e if tau_e is not None else tau_est), diagnostics


def embed_time_series(ts, m, tau_e):
    """
    Delay embedding: ``(n_states, m)``, coordinates ordered **newest first**.

    Verbatim from the source. Column ``i`` holds the value at lag
    ``(m-1-i)*tau_e`` counted from the start, which works out so that column 0 is
    the present state and the last column is the oldest lag::

        embed_time_series(np.arange(20.), m=3, tau_e=2)[0]  ->  [4., 2., 0.]

    Euclidean distances are invariant to the ordering, so NLLE results do not
    depend on it, but anything that reads individual coordinates does.
    """
    ts = np.asarray(ts)
    n_states = len(ts) - (m - 1) * tau_e
    X = np.zeros((n_states, m))
    for i in range(m):
        X[:, i] = ts[(m - 1 - i) * tau_e:(m - 1 - i) * tau_e + n_states]
    return X


# ===========================================================================
# 3. NLLE core  (verbatim)
# ===========================================================================

def vectorized_nlle_analysis(X, ref_states, K=100, tau_max=240, min_time_sep=24):
    """
    Relative growth of initial error for every reference state.

    Verbatim from the source, including the saturation window
    ``min(179, tau_max-20)``, the 60-month burn-in on the crossing search, the
    95% saturation threshold and the ``+61`` index offset.

    Parameters
    ----------
    X : (n_states, m)
        Delay-embedded trajectory.
    ref_states : (n_refs,) int
        Indices of the reference states to track.
    K : int
        Analogues per reference state.
    tau_max : int
        Maximum lead time, in samples.
    min_time_sep : int
        Analogues closer in time than this are rejected, as are analogues more
        than ``len(X)//4`` away.

    Returns
    -------
    T_p : (n_refs,)
        Predictability limit per reference state, NaN where no crossing was found.
    e_growth_all : (n_refs, tau_max)
        RGIE curves. NaN beyond the point where a reference state runs off the
        end of the record.
    """
    X = np.asarray(X)
    ref_states = np.asarray(ref_states)

    n_refs = len(ref_states)
    T_p = np.full(n_refs, np.nan)
    e_growth_all = np.full((n_refs, tau_max), np.nan)

    all_dists = cdist(X[ref_states], X)
    ref_grid = ref_states[:, np.newaxis]
    time_sep = np.abs(np.arange(len(X))[np.newaxis, :] - ref_grid)
    mask_sep = (time_sep >= min_time_sep) & (time_sep < len(X) // 4)
    valid_dists = np.where(mask_sep, all_dists, np.inf)
    analogue_idx_all = np.argpartition(valid_dists, K, axis=1)[:, :K]

    for tau_p in range(1, tau_max + 1):
        ref_future = ref_states + tau_p
        ana_future = analogue_idx_all + tau_p
        valid_refs = (ref_future < len(X)) & (ana_future >= 0).all(axis=1) & \
                     (ana_future < len(X)).all(axis=1)
        if not np.any(valid_refs):
            break

        valid_idx = np.where(valid_refs)[0]
        init_dists = np.linalg.norm(
            X[analogue_idx_all[valid_idx]] - X[ref_states[valid_idx]][:, np.newaxis, :], axis=2)
        final_dists = np.linalg.norm(
            X[ana_future[valid_idx]] - X[ref_future[valid_idx]][:, np.newaxis, :], axis=2)

        safe_mask = (init_dists > 1e-8) & (final_dists > 1e-8)
        ratios = np.full_like(final_dists, np.nan)
        ratios[safe_mask] = final_dists[safe_mask] / init_dists[safe_mask]
        mean_log_ratio = np.nanmean(np.log(np.clip(ratios, 1e-8, 1e4)), axis=1)
        e_growth_all[valid_idx, tau_p - 1] = np.exp((mean_log_ratio / tau_p) * tau_p)

    for i in range(n_refs):
        sat_window = e_growth_all[i, min(179, tau_max - 20):]
        if len(sat_window[~np.isnan(sat_window)]) >= 5:
            sat_level = np.nanmean(sat_window[~np.isnan(sat_window)])
            crossings = np.where(e_growth_all[i, 60:] >= 0.95 * sat_level)[0]
            if len(crossings) > 0:
                T_p[i] = float(crossings[0] + 61)

    return T_p, e_growth_all


# ===========================================================================
# 4. Preprocessing with a choice of filter
# ===========================================================================

def preprocess_index(ts, filter_kind='gaussian', sigma=20.3, periods=None,
                     cutoff=None, btype='low', n_weights=None, order=4,
                     trim='auto', trim_factor=3, detrend=True, standardize=True,
                     edge='reflect'):
    """
    Detrend, low-pass and standardise a 1-D index ahead of embedding.

    **Defaults reproduce the original exactly**: month-wise linear detrending,
    ``scipy.ndimage.gaussian_filter1d`` with ``sigma=20.3``, trimming
    ``int(3*sigma) = 60`` samples from each end, then standardisation.

    Why filter at all: NLLE tracks divergence in a reconstructed phase space, and
    month-to-month noise dominates the nearest-neighbour distances if left in --
    analogues get selected on weather rather than on the low-frequency state.
    A sigma of 20.3 months suppresses everything well inside the decadal band the
    PDO occupies.

    Why trim: the filter's response is unreliable within a few sigma of the record
    ends, and those samples would otherwise become reference states.

    Parameters
    ----------
    filter_kind : {'gaussian', 'lanczos', 'gaussian_fir', 'butterworth', None}
        'gaussian'     -- the original ``gaussian_filter1d`` path (default).
        'lanczos'      -- ``filters.LanczosFilter``; sharp band isolation, and
                          the right choice for a band-pass.
        'gaussian_fir' -- ``filters.GaussianFilter``, the convolution form.
        'butterworth'  -- ``filters.ButterworthFilter``, zero-phase, loses no
                          samples; note it is IIR and not jittable.
        None           -- no filtering.
    sigma : float
        Gaussian width in samples. Used by 'gaussian' and 'gaussian_fir'.
    periods : float or (float, float)
        Band in samples per cycle, e.g. ``(60, 240)`` for 5-20 years of monthly
        data. Converted to cycles per sample internally.
    cutoff : float or (float, float)
        Band in cycles per sample. Alternative to `periods`.
    btype : {'low', 'high', 'band'}
        Only meaningful for the non-default filters.
    n_weights : int
        FIR length; must be odd. Defaults to a length that resolves the band.
    trim : int, 'auto' or None
        Samples removed from each end. 'auto' gives ``int(trim_factor * sigma)``
        for Gaussian filtering and half the FIR length otherwise.
    detrend, standardize : bool
        Both default True, matching the original.

    Returns
    -------
    (processed, info) -- the filtered series and a dict recording every choice
    made, including the effective trim and the filter object used.
    """
    ts = np.asarray(ts, dtype=np.float64).flatten()
    info = {"filter_kind": filter_kind, "detrended": detrend,
            "standardized": standardize, "n_input": ts.size}

    work = detrend_month_wise(ts) if detrend else ts.copy()

    # -- filtering -----------------------------------------------------------
    filt = None
    if filter_kind is None:
        filtered = work
        auto_trim = 0

    elif filter_kind == 'gaussian':
        # The original path, kept bit-for-bit.
        filtered = gaussian_filter1d(work, sigma=sigma)
        auto_trim = int(trim_factor * sigma)
        info["sigma"] = sigma

    elif filter_kind in ('lanczos', 'gaussian_fir', 'butterworth'):
        from .filters import LanczosFilter, GaussianFilter, ButterworthFilter

        cut = _resolve_cutoff(periods, cutoff, sigma, btype, filter_kind)

        if filter_kind == 'lanczos':
            nw = n_weights or _default_n_weights(cut, btype)
            filt = LanczosFilter(cut, nw, btype=btype, edge=edge)
            auto_trim = filt.edge_loss
        elif filter_kind == 'gaussian_fir':
            filt = GaussianFilter(sigma, n_weights, btype=btype, edge=edge)
            auto_trim = filt.edge_loss
        else:
            filt = ButterworthFilter(cut, order=order, btype=btype)
            auto_trim = 0

        filtered = np.asarray(filt.apply(work[:, None])).ravel()
        info["cutoff"] = cut
        info["btype"] = btype

    else:
        raise ValueError(
            "filter_kind must be 'gaussian', 'lanczos', 'gaussian_fir', "
            f"'butterworth' or None; got {filter_kind!r}")

    # -- trimming ------------------------------------------------------------
    if trim == 'auto':
        n_trim = auto_trim
    elif trim is None:
        n_trim = 0
    else:
        n_trim = int(trim)

    trimmed = filtered[n_trim:-n_trim] if n_trim > 0 else filtered
    if trimmed.size < 10:
        raise ValueError(
            f"Only {trimmed.size} samples survive filtering and trimming "
            f"(trim={n_trim} per end). Shorten the filter or the trim.")

    if np.isnan(trimmed).any():
        n_nan = int(np.isnan(trimmed).sum())
        raise ValueError(
            f"{n_nan} NaN(s) remain after trimming. FIR filters blank their edges "
            "by default; pass edge='reflect' or a larger trim.")

    out = (trimmed - np.mean(trimmed)) / np.std(trimmed) if standardize else trimmed

    info.update({"trim": n_trim, "n_output": out.size, "filter": filt})
    return out, info


def _resolve_cutoff(periods, cutoff, sigma, btype, filter_kind):
    """Turn whichever band specification was given into cycles per sample."""
    if cutoff is not None:
        return cutoff
    if periods is not None:
        p = np.atleast_1d(np.asarray(periods, dtype=float))
        if btype == 'band':
            if p.size != 2:
                raise ValueError("btype='band' needs two periods, e.g. (60, 240).")
            lo, hi = sorted(p)
            return (1.0 / hi, 1.0 / lo)
        return float(1.0 / p[0])
    if filter_kind == 'gaussian_fir':
        return None                     # GaussianFilter is parameterised by sigma
    if btype == 'band':
        raise ValueError("btype='band' requires `periods` or `cutoff`.")
    # Match the Gaussian's half-power point so the default band is comparable.
    return float(1.0 / (2.0 * np.pi * sigma / np.sqrt(2.0 * np.log(2.0))))


def _default_n_weights(cut, btype):
    """FIR length that actually resolves the requested band, rounded to odd."""
    longest = 1.0 / min(np.atleast_1d(cut)) if cut is not None else 100.0
    n = int(2 * longest) + 1
    return n if n % 2 else n + 1


# ===========================================================================
# 5. Estimator wrapper
# ===========================================================================

@dataclass
class NLLEResult:
    """Everything the analysis produced, in one place."""
    predictability_limit_months: float
    predictability_limit_years: float
    T_p: np.ndarray                     # per reference state, months
    e_growth_all: np.ndarray            # (n_refs, tau_max)
    growth_curve: np.ndarray            # nanmean over reference states
    log_growth_curve: np.ndarray
    saturation_level: float
    ref_states: np.ndarray
    embedded: np.ndarray
    m: int
    tau_e: int
    processed_series: np.ndarray
    lead_times: np.ndarray
    n_valid_refs: int
    preprocessing: dict = field(default_factory=dict)
    embedding_diagnostics: dict = field(default_factory=dict)

    def to_frame(self, model_name="model"):
        """Per-reference-state limits, matching the original's DataFrame layout."""
        import pandas as pd
        return pd.DataFrame({
            "model": model_name,
            "ref_state_idx": self.ref_states,
            "pred_limit_months": self.T_p,
        })


class NLLEAnalysis(BaseEstimator):
    """
    Nonlinear Local Lyapunov Exponent predictability analysis of a 1-D index.

    Default parameters reproduce the reference PDO study exactly: month-wise
    detrending, a Gaussian low-pass with sigma = 20.3 months, 60-sample trimming,
    embedding dimension 4 with the delay at acf < 0.9, 500 reference states,
    K = 100 analogues, and lead times to 240 months.

    Parameters
    ----------
    n_ref_states : int
    K : int
        Analogues per reference state. Raising it stabilises the growth curve but
        forces the method to accept poorer matches, which flattens the early
        growth and biases ``T_p`` long.
    tau_max, min_time_sep : int
    filter_kind, sigma, periods, cutoff, btype, n_weights, trim :
        Passed to ``preprocess_index``. Defaults give the original Gaussian path.
    embedding_method : {'acf', 'mi_fnn', 'manual'}
    m, tau_e : int, optional
        Override the estimated embedding.

    Attributes (after ``fit``)
    --------------------------
    predictability_limit_months_, predictability_limit_years_,
    T_p_, e_growth_all_, growth_curve_, log_growth_curve_, saturation_level_,
    ref_states_, embedded_, m_, tau_e_, processed_series_, result_

    Notes
    -----
    The record must be long enough that ``len(X) > tau_max + 1`` after filtering
    and trimming. With the defaults that means roughly 45 years of monthly data;
    ``fit`` raises with a specific count rather than failing obscurely.
    """

    def __init__(self, n_ref_states=500, K=100, tau_max=240, min_time_sep=24,
                 filter_kind='gaussian', sigma=20.3, periods=None, cutoff=None,
                 btype='low', n_weights=None, trim='auto', detrend=True,
                 standardize=True, edge='reflect', embedding_method='acf',
                 m=None, tau_e=None, max_delay=150, embedding_kwargs=None):
        self.n_ref_states = n_ref_states
        self.K = K
        self.tau_max = tau_max
        self.min_time_sep = min_time_sep
        self.filter_kind = filter_kind
        self.sigma = sigma
        self.periods = periods
        self.cutoff = cutoff
        self.btype = btype
        self.n_weights = n_weights
        self.trim = trim
        self.detrend = detrend
        self.standardize = standardize
        self.edge = edge
        self.embedding_method = embedding_method
        self.m = m
        self.tau_e = tau_e
        self.max_delay = max_delay
        self.embedding_kwargs = embedding_kwargs or {}

    def fit(self, ts):
        ts = np.asarray(ts, dtype=np.float64).flatten()
        ts = ts[~np.isnan(ts)]

        processed, pre_info = preprocess_index(
            ts, filter_kind=self.filter_kind, sigma=self.sigma,
            periods=self.periods, cutoff=self.cutoff, btype=self.btype,
            n_weights=self.n_weights, trim=self.trim, detrend=self.detrend,
            standardize=self.standardize, edge=self.edge)

        m, tau_e, diag = select_embedding(
            processed, method=self.embedding_method, max_delay=self.max_delay,
            m=self.m, tau_e=self.tau_e, **self.embedding_kwargs)

        X = embed_time_series(processed, m, tau_e)

        needed = self.tau_max + 1
        if len(X) < needed:
            raise ValueError(
                f"Embedded trajectory has {len(X)} states but tau_max={self.tau_max} "
                f"needs more than {needed}. Supply a longer record, reduce tau_max, "
                f"or reduce the filter width (currently trimming "
                f"{pre_info['trim']} samples per end).")
        if self.K >= len(X):
            raise ValueError(f"K={self.K} must be smaller than the {len(X)} states available.")

        # Identical to the original: reference states span the usable range.
        ref_states = np.linspace(0, len(X) - (self.tau_max + 1), self.n_ref_states,
                                 dtype=int)

        T_p, e_growth_all = vectorized_nlle_analysis(
            X, ref_states, K=self.K, tau_max=self.tau_max,
            min_time_sep=self.min_time_sep)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            growth = np.nanmean(e_growth_all, axis=0)
            log_growth = np.log(np.clip(growth, 1e-8, np.inf))
            sat = float(np.nanmean(growth[min(179, self.tau_max - 20):]))
            limit_months = float(np.nanmean(T_p))

        self.result_ = NLLEResult(
            predictability_limit_months=limit_months,
            predictability_limit_years=limit_months / 12.0,
            T_p=T_p,
            e_growth_all=e_growth_all,
            growth_curve=growth,
            log_growth_curve=log_growth,
            saturation_level=sat,
            ref_states=ref_states,
            embedded=X,
            m=m,
            tau_e=tau_e,
            processed_series=processed,
            lead_times=np.arange(1, self.tau_max + 1),
            n_valid_refs=int(np.sum(~np.isnan(T_p))),
            preprocessing=pre_info,
            embedding_diagnostics=diag,
        )

        for name in ("predictability_limit_months", "predictability_limit_years",
                     "T_p", "e_growth_all", "growth_curve", "log_growth_curve",
                     "saturation_level", "ref_states", "embedded",
                     "processed_series", "n_valid_refs"):
            setattr(self, f"{name}_", getattr(self.result_, name))
        self.m_, self.tau_e_ = m, tau_e
        return self

    def fit_analyze(self, ts, model_name="model"):
        """Convenience: fit and return ``(DataFrame, e_growth_all, result)``."""
        self.fit(ts)
        return self.result_.to_frame(model_name), self.e_growth_all_, self.result_


# ===========================================================================
# 6. Multi-model aggregation and testing
# ===========================================================================

def mme_aggregate(growth_curves):
    """
    Multi-model-ensemble mean of RGIE curves, in log space.

    Verbatim in arithmetic: the mean is taken over models in **linear** space and
    logged afterwards (log-of-means, not mean-of-logs), and the spread is the
    delta-method approximation ``std / mean``. The two orderings differ by
    Jensen's inequality, and mixing them across figures is a common way to end up
    with curves that do not match.

    Parameters
    ----------
    growth_curves : sequence of (tau_max,) arrays
        One per model, each already averaged over reference states.

    Returns
    -------
    (log_mean, log_spread, linear_mean)
    """
    arr = np.asarray([np.asarray(g) for g in growth_curves], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_gr = np.nanmean(arr, axis=0)
        s_gr = np.nanstd(arr, axis=0)
        log_m = np.log(np.clip(m_gr, 1e-8, np.inf))
        log_s = s_gr / m_gr
    return log_m, log_s, m_gr


def signal_to_noise_emergence(curves, spreads, baseline='piControl',
                              window=slice(149, 240)):
    """
    Does a scenario's growth curve fall entirely below the baseline's -1 sigma
    envelope during saturation?

    Verbatim: the window is indices 149-239, i.e. months 150-240.

    A True here means the scenario's predictability is separated from internal
    variability across the whole saturation phase -- a stricter bar than a
    difference of means, since it must hold at every lead time in the window.

    Returns ``{scenario: bool}``.
    """
    if baseline not in curves:
        raise KeyError(f"baseline {baseline!r} not among {sorted(curves)}")
    lower = curves[baseline] - spreads[baseline]
    return {
        s: bool(np.all(curves[s][window] < lower[window]))
        for s in curves if s != baseline
    }


def paired_wilcoxon(baseline, scenario, alpha=0.10):
    """
    Exact paired Wilcoxon signed-rank test across models.

    Verbatim, including the requirement of at least 5 paired models and the
    ``alpha = 0.10`` threshold the source used (note the source's docstring said
    0.05 while the code used 0.10; the code's value is kept).

    Pairing by model is the point: models differ from each other far more than a
    scenario shifts any one of them, so an unpaired test would drown the signal
    in inter-model spread.

    Returns ``(p_value, count_lower, n_common, is_significant)``.
    """
    from scipy.stats import wilcoxon

    baseline = np.asarray(baseline, dtype=float)
    scenario = np.asarray(scenario, dtype=float)
    valid_idx = ~(np.isnan(baseline) | np.isnan(scenario))
    base_clean = baseline[valid_idx]
    scen_clean = scenario[valid_idx]
    n_common = len(base_clean)

    if n_common < 5:
        return np.nan, 0, n_common, False

    try:                     # scipy renamed mode -> method; both give the same p
        stat, p_val = wilcoxon(base_clean, scen_clean, method='exact')
    except TypeError:        # pragma: no cover - older scipy
        stat, p_val = wilcoxon(base_clean, scen_clean, mode='exact')

    count_lower = int(np.sum(scen_clean < base_clean))
    return float(p_val), count_lower, n_common, bool(p_val < alpha)


# ===========================================================================
# 7. Global wavelet spectrum (optional dependency)
# ===========================================================================

def global_wavelet_spectrum(ts, dt=1 / 12, dj=1 / 12, s0=2 / 12, J=None,
                            mother_param=6, significance_level=0.95):
    """
    Global (time-averaged) wavelet power spectrum with a red-noise significance
    level, following the source's settings.

    Requires ``pycwt`` (``pip install pycwt``), which is not a dependency of this
    package. Defaults reproduce the original: Morlet-6, monthly sampling,
    ``J = int(8.3 / dt)`` giving scales out to roughly 8 years.

    The AR(1) coefficient is estimated from the **raw** series, as in the source,
    while the transform runs on the month-wise detrended and normalised series.

    Returns ``(period, global_power, red_noise_level)`` in years, or
    ``(None, None, None)`` if the transform fails.
    """
    try:
        import pycwt as wavelet
    except ImportError as exc:                              # pragma: no cover
        raise ImportError(
            "global_wavelet_spectrum requires pycwt: pip install pycwt") from exc

    if not hasattr(np, "int"):                              # pragma: no cover
        np.int = int                                        # older pycwt shim

    try:
        ts = np.asarray(ts, dtype=np.float64).flatten()
        J = int(8.3 / dt) if J is None else int(J)
        mother = wavelet.Morlet(mother_param)

        dat_detrended = detrend_month_wise(ts)
        std = dat_detrended.std()
        var = std ** 2
        dat_norm = dat_detrended / std if std > 1e-8 else dat_detrended

        alpha, _, _ = wavelet.ar1(ts)
        wave, scales, freqs, coi, fft, fftfreqs = wavelet.cwt(
            dat_norm, dt, dj, s0, J, mother)

        power = (np.abs(wave)) ** 2
        period = 1 / freqs
        glbl_power = power.mean(axis=1) * var

        _, fft_theor = wavelet.significance(
            1.0, dt, scales, 0, alpha, significance_level=significance_level,
            wavelet=mother)
        return period, glbl_power, fft_theor * var
    except Exception:                                       # pragma: no cover
        import traceback
        print("  >> Wavelet analysis failed entirely. Traceback:")
        print(traceback.format_exc())
        return None, None, None


# ===========================================================================
# 8. Field -> index helper
# ===========================================================================

def eof_index(da, lat_slice=(70, 20), lon_slice=(110, 260), time_dim="time",
              lat_name="lat", lon_name="lon", remove_seasonal=True,
              quadratic_detrend=True, return_pattern=False):
    """
    Build a standardised EOF1 index from a gridded field -- the PDO recipe.

    Reproduces the source pipeline: monthly anomalies, regional subset,
    grid-point quadratic detrending, sqrt(cos(lat)) area weighting, then the
    leading EOF with a unit-variance principal component (``eofs``' ``pcscaling=1``).

    Defaults select the North Pacific (20-70N, 110-260E), giving the PDO. Pass
    different slices for other basins.

    Sign convention
    ---------------
    An EOF's sign is arbitrary. ``eofs`` and this implementation may return
    opposite signs for the same data, which flips the index but leaves NLLE
    results untouched -- the analysis depends only on distances in phase space.
    Fix the sign yourself if you need it to match a published index (for the PDO,
    conventionally negative SST anomalies in the central North Pacific during the
    positive phase).

    Parameters
    ----------
    lat_slice, lon_slice : tuple
        Passed straight to ``.sel``, so the order must match the coordinate's
        own ordering (the default (70, 20) suits descending latitude).

    Returns
    -------
    pc1, or ``(pc1, eof1_correlation_map)`` when ``return_pattern=True``.
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("eof_index requires xarray.")

    from .decomposition import PCA
    from .preprocessing import cosine_latitude_weights

    if remove_seasonal:
        try:
            clim = da.groupby(f"{time_dim}.month").mean(time_dim)
            da = da.groupby(f"{time_dim}.month") - clim
        except (AttributeError, KeyError) as exc:
            raise ValueError(
                f"remove_seasonal=True needs a datetime-like {time_dim!r} coordinate "
                f"so that '{time_dim}.month' resolves; got dtype "
                f"{da[time_dim].dtype}. Decode the calendar (use_cftime=True on "
                "open_dataset) or pass remove_seasonal=False.") from exc

    region = da.sel({lat_name: slice(*lat_slice), lon_name: slice(*lon_slice)})
    if region[lat_name].size == 0 or region[lon_name].size == 0:
        raise ValueError(
            f"Region selection returned an empty field. Check that lat_slice="
            f"{lat_slice} matches the ordering of the {lat_name!r} coordinate "
            f"(it runs {float(da[lat_name][0])} -> {float(da[lat_name][-1])}).")

    if quadratic_detrend:
        region = detrend_quadratic_grid(region)

    stacked = region.stack(features=(lat_name, lon_name)).dropna(dim="features")
    lats = np.asarray(stacked.coords[lat_name].values, dtype=float)
    weights = cosine_latitude_weights(lats, power=0.5)

    X = np.asarray(stacked.transpose(time_dim, "features").values) * weights
    valid_time = ~np.isnan(X).any(axis=1)
    X = X[valid_time]

    pca = PCA(1).fit(X)
    pc1 = np.asarray(pca.transform(X)).ravel()
    pc1 = (pc1 - pc1.mean()) / pc1.std()           # pcscaling=1: unit variance

    if not return_pattern:
        return pc1

    anom = X - X.mean(axis=0)
    corr = ((anom * pc1[:, None]).mean(axis=0) /
            (anom.std(axis=0) * pc1.std() + 1e-12))
    pattern = xr.DataArray(
        corr, dims=["features"],
        coords={"features": stacked.coords["features"]},
        name="eof1_correlation").unstack("features")
    return pc1, pattern
