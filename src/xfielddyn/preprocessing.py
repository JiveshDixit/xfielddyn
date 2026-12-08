# xFieldDyn
# Author: Jivesh Dixit
"""
Dimension-agnostic preprocessing utilities.

Every transformer here follows the same contract: the sample axis is axis 0 and
everything after it is treated as feature structure that is flattened for the
mathematics and restored before returning. Nothing hardcodes a 2D shape.
"""

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from .base import BaseEstimator


# ---------------------------------------------------------------------------
# Design-matrix helpers (host-side; shapes are static so they never enter JIT)
# ---------------------------------------------------------------------------

def _as_time_steps(n_steps, start=0, time_steps=None):
    """
    Positions of the samples on the original time axis, in samples.

    ``time_steps`` (one value per sample, any order, gaps allowed, repeats
    allowed -- e.g. ensemble members sharing a date) takes precedence. Without
    it the samples are assumed contiguous from ``start``.
    """
    if time_steps is None:
        return np.arange(start, start + n_steps, dtype=np.float64)
    t = np.asarray(time_steps, dtype=np.float64).ravel()
    if t.size != n_steps:
        raise ValueError(
            f"time_steps has {t.size} entries but the data has {n_steps} samples.")
    return t


def _linear_design(t, scale=1.0):
    t = np.asarray(t, dtype=np.float64) / scale
    return np.stack([t, np.ones_like(t)], axis=1)


def _harmonic_design(t, period, n_harmonics=3, include_trend=False, scale=1.0):
    """
    Columns: [1, cos(2*pi*k*t/P), sin(2*pi*k*t/P) for k=1..n_harmonics] (+ t).

    Removing the first few annual harmonics is the standard way to strip a
    seasonal cycle in climate work. Regression is used rather than a groupby
    climatology so that it behaves sensibly for records that are not a whole
    number of years, and so that the fitted cycle can be evaluated at any time
    step, including the verification time of a forecast.
    """
    t = np.asarray(t, dtype=np.float64)
    cols = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        ang = 2.0 * np.pi * k * t / period
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    if include_trend:
        # Scaled, so the trend column stays O(1) alongside the harmonics. An
        # unscaled column running 0..N makes the design matrix badly conditioned
        # and, in JAX's default float32, the pinv solve then fails outright --
        # on a 45-year daily record the "detrended" output came back with more
        # variance than the signal it was meant to isolate.
        cols.append(t / scale)
    return np.stack(cols, axis=1)


@jax.jit
def _lstsq_remove(X_flat, A):
    """Least-squares fit of X_flat (time, features) onto A; returns residual and coefficients."""
    coefs = jnp.linalg.pinv(A) @ X_flat
    return X_flat - (A @ coefs), coefs


def _masked_lstsq(X_flat, A):
    """
    Per-feature least squares using only the finite samples of each feature.

    Solved on host in float64 through the normal equations
    ``(A^T M_j A) c_j = A^T M_j x_j`` with ``M_j`` the finite-value mask of
    feature j. The Gram matrices for all features come out of one matrix
    product, so the cost is a single (p*p, time) x (time, features) GEMM rather
    than a Python loop over grid points. A feature with fewer finite samples
    than design columns gets NaN coefficients, and therefore NaN output, rather
    than an under-determined fit.
    """
    X = np.asarray(X_flat, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    M = np.isfinite(X)
    X0 = np.where(M, X, 0.0)
    n_t, p = A.shape

    outer = (A[:, :, None] * A[:, None, :]).reshape(n_t, p * p)      # (t, p*p)
    AtMA = (outer.T @ M.astype(np.float64)).T.reshape(-1, p, p)     # (f, p, p)
    AtMx = (A.T @ X0).T                                             # (f, p)

    coefs = np.einsum('fij,fj->fi', np.linalg.pinv(AtMA), AtMx)    # (f, p)
    coefs[M.sum(axis=0) < p] = np.nan
    return coefs.T                                                  # (p, f)


# ---------------------------------------------------------------------------
# Detrending / seasonal-cycle removal
# ---------------------------------------------------------------------------

class Detrender(BaseEstimator):
    """
    Remove a deterministic component from each feature independently.

    Parameters
    ----------
    method : {'mean', 'linear', 'harmonic'}
        'mean'     -- subtract the time mean.
        'linear'   -- subtract an ordinary least-squares linear trend.
        'harmonic' -- subtract the mean plus `n_harmonics` harmonics of `period`
                      (the standard seasonal-cycle removal), optionally together
                      with a linear trend via `include_trend=True`.
    period : float
        Cycle length in samples for the harmonic method (12 for monthly data,
        365.25 for daily, 365 for a noleap model calendar, 4 for seasonal).
    n_harmonics : int
        Number of harmonics retained. Three is the usual choice for the annual
        cycle; more will start absorbing genuine intraseasonal variance.
    include_trend : bool
        Add a linear term to the harmonic design matrix.

    Time stamps
    -----------
    The linear and harmonic methods are time dependent, so every call needs to
    know where its samples sit on the original time axis. Pass ``time_steps``
    (one value per sample, in samples; gaps, arbitrary order and repeats are all
    allowed, so ensemble members sharing a date simply repeat the step) or, for
    a contiguous block, ``start_time_step``. Without either the samples are taken
    to start at step 0.

    Missing values
    --------------
    NaNs are allowed. Each feature is fitted on its own finite samples only, and
    NaNs are kept in the output. A feature with fewer finite samples than design
    columns comes back entirely NaN.
    """

    def __init__(self, method='linear', period=12.0, n_harmonics=3, include_trend=False):
        self.method = method
        self.period = period
        self.n_harmonics = n_harmonics
        self.include_trend = include_trend
        self.coefs_ = None
        self.mean_ = None
        self.time_scale_ = 1.0

    def _design(self, t, dtype=jnp.float32):
        """
        Build the design matrix at time steps ``t``, with time scaled by
        ``time_scale_``.

        The scale is fixed at fit time and reused by ``transform`` and
        ``inverse_transform``, so fitted coefficients stay meaningful when the
        same Detrender is applied at a later time offset.
        """
        scale = self.time_scale_
        if self.method == 'linear':
            A = _linear_design(t, scale)
        elif self.method == 'harmonic':
            A = _harmonic_design(t, self.period, self.n_harmonics,
                                 self.include_trend, scale)
        else:
            raise ValueError(f"No design matrix for method={self.method!r}")
        return jnp.asarray(A, dtype=dtype)

    def fit_transform(self, X, time_steps=None, start_time_step=0):
        X = jnp.asarray(X)
        orig_shape = X.shape
        X_flat = X.reshape(X.shape[0], -1)
        has_nan = bool(jnp.any(jnp.isnan(X_flat)))

        if self.method == 'mean':
            self.mean_ = jnp.nanmean(X_flat, axis=0) if has_nan else jnp.mean(X_flat, axis=0)
            X_out = X_flat - self.mean_
        elif self.method in ('linear', 'harmonic'):
            t = _as_time_steps(X_flat.shape[0], start_time_step, time_steps)
            # Normalise the time axis so every design column is O(1). For a
            # contiguous record this is the record length, as before.
            self.time_scale_ = max(1.0, float(t.max() - t.min() + 1.0))
            if has_nan:
                coefs = _masked_lstsq(X_flat, self._design_np(t))
                self.coefs_ = jnp.asarray(coefs, dtype=X_flat.dtype)
                A = self._design(t, dtype=X_flat.dtype)
                X_out = X_flat - A @ self.coefs_
            else:
                A = self._design(t, dtype=X_flat.dtype)
                X_out, self.coefs_ = _lstsq_remove(X_flat, A)
        else:
            raise ValueError(f"Unknown method {self.method!r}")

        return X_out.reshape(orig_shape)

    def _design_np(self, t):
        """float64 design matrix on host, independent of JAX's x64 setting."""
        if self.method == 'linear':
            return _linear_design(t, self.time_scale_)
        return _harmonic_design(t, self.period, self.n_harmonics,
                                self.include_trend, self.time_scale_)

    def fit(self, X, time_steps=None, start_time_step=0):
        self.fit_transform(X, time_steps=time_steps, start_time_step=start_time_step)
        return self

    def transform(self, X, start_time_step=0, time_steps=None):
        """
        Apply the already-fitted trend / cycle to new data.

        `start_time_step` (or, more generally, `time_steps`) says where the new
        samples sit on the original time axis. Leaving it at zero when the data
        actually starts later subtracts the wrong part of the trend and the wrong
        phase of the cycle.
        """
        X = jnp.asarray(X)
        orig_shape = X.shape
        X_flat = X.reshape(X.shape[0], -1)

        if self.method == 'mean':
            if self.mean_ is None:
                raise RuntimeError("Detrender must be fitted before transform.")
            X_out = X_flat - self.mean_
        else:
            if self.coefs_ is None:
                raise RuntimeError("Detrender must be fitted before transform.")
            t = _as_time_steps(X_flat.shape[0], start_time_step, time_steps)
            X_out = X_flat - (self._design(t, dtype=X_flat.dtype) @ self.coefs_)

        return X_out.reshape(orig_shape)

    def inverse_transform(self, X_detrended, start_time_step=0, time_steps=None):
        X_detrended = jnp.asarray(X_detrended)
        orig_shape = X_detrended.shape
        X_flat = X_detrended.reshape(X_detrended.shape[0], -1)

        if self.method == 'mean':
            X_inv = X_flat + self.mean_
        else:
            t = _as_time_steps(X_flat.shape[0], start_time_step, time_steps)
            X_inv = X_flat + (self._design(t, dtype=X_flat.dtype) @ self.coefs_)

        return X_inv.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Lead-dependent climatology for initialised hindcasts
# ---------------------------------------------------------------------------

class HindcastClimatology(BaseEstimator):
    """
    Lead-dependent (drift-removing) climatology for initialised hindcasts.

    Initialised predictions drift from the observed climate towards the model's
    own, so the climatology of a hindcast set depends on lead time and, for
    seasonal and decadal systems, on the start month. The standard remedy
    (ICPO 2011; Boer et al. 2016, DCPP) is to express every forecast as an
    anomaly from the mean over all start dates at the same lead and start month.

    Input layout is ``(n_init, n_lead, *feature_dims)``. Ensemble members can be
    averaged beforehand or folded into the trailing feature dimensions; members
    are exchangeable, so either gives the same climatology.

    Parameters
    ----------
    cross_validate : bool
        In ``fit_transform``, compute each start date's anomaly against a
        climatology that excludes that start date (leave-one-out). Use this when
        the anomalies feed a skill estimate: an in-sample climatology contains
        the verifying forecast itself and inflates skill, noticeably so for the
        short hindcast sets typical of DCPP and S2S.

    Notes
    -----
    NaN-aware: missing (init, lead) entries are skipped in the means.
    """

    def __init__(self, cross_validate=False):
        self.cross_validate = cross_validate
        self.climatology_ = None
        self.groups_ = None

    @staticmethod
    def _groups(n_init, groups):
        if groups is None:
            return np.zeros(n_init, dtype=int)
        g = np.asarray(groups)
        if g.shape != (n_init,):
            raise ValueError(f"groups must have shape ({n_init},), got {g.shape}.")
        return g

    def fit(self, H, groups=None):
        """
        Parameters
        ----------
        H : array (n_init, n_lead, ...)
        groups : array (n_init,), optional
            Label of each start date's climatology class, typically the start
            month. Omit for a single class.
        """
        H = np.asarray(H, dtype=float)
        g = self._groups(H.shape[0], groups)
        self.groups_ = np.unique(g)
        self.climatology_ = {lab: np.nanmean(H[g == lab], axis=0) for lab in self.groups_}
        return self

    def transform(self, H, groups=None):
        if self.climatology_ is None:
            raise RuntimeError("HindcastClimatology must be fitted before transform.")
        H = np.asarray(H, dtype=float)
        g = self._groups(H.shape[0], groups)
        out = np.empty_like(H)
        for i, lab in enumerate(g):
            if lab not in self.climatology_:
                raise KeyError(f"No climatology was fitted for group {lab!r}.")
            out[i] = H[i] - self.climatology_[lab]
        return out

    def fit_transform(self, H, groups=None):
        self.fit(H, groups)
        if not self.cross_validate:
            return self.transform(H, groups)

        H = np.asarray(H, dtype=float)
        g = self._groups(H.shape[0], groups)
        out = np.empty_like(H)
        for lab in self.groups_:
            idx = np.where(g == lab)[0]
            block = H[idx]
            finite = np.isfinite(block)
            total = np.where(finite, block, 0.0).sum(axis=0)
            count = finite.sum(axis=0)
            for j, i in enumerate(idx):
                fj = finite[j]
                s = total - np.where(fj, block[j], 0.0)
                c = count - fj
                with np.errstate(invalid='ignore', divide='ignore'):
                    clim = np.where(c > 0, s / np.maximum(c, 1), np.nan)
                out[i] = H[i] - clim
        return out


# ---------------------------------------------------------------------------
# Latitude / area weighting
# ---------------------------------------------------------------------------

def cosine_latitude_weights(lat, power=0.5, eps=1e-6):
    """
    Grid-cell weights for a regular latitude-longitude grid.

    power=0.5 gives sqrt(cos(phi)), which is what belongs in front of an EOF,
    MCA or LIM calculation: it makes the Euclidean inner product of the weighted
    state equal the area-integrated variance, so the leading modes are the ones
    that dominate the domain's energy rather than the ones that happen to sit
    where the grid boxes are small.

    power=1.0 gives cos(phi), the correct weight for area *averages* (spatial
    means, area-weighted skill scores) -- not for decompositions.
    """
    lat = np.asarray(lat, dtype=np.float64)
    w = np.cos(np.deg2rad(lat))
    w = np.clip(w, eps, None)
    return np.asarray(w ** power)


class AreaWeighter(BaseEstimator):
    """
    Multiply a field by grid-cell weights before decomposition and undo it after.

    Two construction modes:

    1. Gridded input, weights along one axis::

           AreaWeighter(lat=lats, lat_axis=1)   # X is (time, lat, lon, ...)

    2. Already-flattened features, one weight per feature -- this is what
       ``XarrayLIMPipeline`` uses after stacking, since the stacked feature index
       carries a latitude per point::

           AreaWeighter(weights=w_per_feature)

    Applying this is not cosmetic. On an unweighted regular lat-lon grid a
    high-latitude cell contributes as much variance as an equatorial one despite
    covering a fraction of the area, which systematically pulls the leading EOFs
    poleward on any extratropical or global domain.
    """

    def __init__(self, lat=None, lat_axis=1, weights=None, power=0.5):
        if (lat is None) == (weights is None):
            raise ValueError("Provide exactly one of `lat` or `weights`.")
        self.lat = lat
        self.lat_axis = lat_axis
        self.power = power
        self._explicit_weights = weights
        self.weights_ = None

    def _build(self, X):
        if self._explicit_weights is not None:
            w = jnp.asarray(self._explicit_weights, dtype=X.dtype)
            if w.ndim != 1:
                return w
            n_feat = int(np.prod(X.shape[1:]))
            if w.size != n_feat:
                raise ValueError(
                    f"weights has {w.size} entries but X has {n_feat} features.")
            return w.reshape(X.shape[1:])

        w1d = jnp.asarray(cosine_latitude_weights(self.lat, self.power), dtype=X.dtype)
        if X.shape[self.lat_axis] != w1d.size:
            raise ValueError(
                f"lat_axis={self.lat_axis} has length {X.shape[self.lat_axis]} "
                f"but {w1d.size} latitudes were given.")
        shape = [1] * X.ndim
        shape[self.lat_axis] = w1d.size
        return w1d.reshape(shape)

    def fit(self, X):
        self.weights_ = self._build(jnp.asarray(X))
        return self

    def transform(self, X):
        X = jnp.asarray(X)
        if self.weights_ is None:
            self.fit(X)
        return X * self.weights_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_weighted):
        X_weighted = jnp.asarray(X_weighted)
        if self.weights_ is None:
            raise RuntimeError("AreaWeighter must be fitted before inverting.")
        return X_weighted / self.weights_


# ---------------------------------------------------------------------------
# Scalers
# ---------------------------------------------------------------------------

class BaseScaler(BaseEstimator):
    """
    Base class that handles multi-dimensional reshaping automatically.

    Statistics are estimated over the sample axis and, depending on ``per``,
    over parts of the feature structure:

    per='feature' (default) -- one set of statistics per feature (per grid
                               point and channel). The classical choice for
                               PCA/LIM input and tabular predictors.
    per='channel'           -- one set per channel (last axis), pooled over
                               samples and space. Preserves spatial gradients
                               within each variable, which is usually what a
                               CNN / U-Net should see when channels are
                               different variables.
    per='global'            -- a single set for the whole array.

    NaNs are ignored when estimating the statistics and stay NaN in the output.

    Fit scalers on training data only. In cross-validation the
    ``experiment`` module refits them inside every fold; fitting on the full
    record first leaks the test period's mean and spread into training.
    """

    _per_options = ('feature', 'channel', 'global')

    def _check_per(self):
        per = getattr(self, 'per', 'feature')
        if per not in self._per_options:
            raise ValueError(f"per must be one of {self._per_options}")
        return per

    def _view(self, X):
        """2-D view (rows, groups) over which statistics are taken per column."""
        per = self._check_per()
        if per == 'feature':
            return X.reshape(X.shape[0], -1)
        if per == 'channel':
            return X.reshape(-1, X.shape[-1])
        return X.reshape(-1, 1)

    def fit(self, X):
        X = jnp.asarray(X)
        self._fit_params(self._view(X))
        self.n_features_in_shape_ = X.shape[1:]
        return self

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def transform(self, X):
        X = jnp.asarray(X)
        return self._transform_core(self._view(X)).reshape(X.shape)

    def inverse_transform(self, X_scaled):
        X_scaled = jnp.asarray(X_scaled)
        return self._inverse_transform_core(self._view(X_scaled)).reshape(X_scaled.shape)

    # Backward-compatible hooks used by older subclasses.
    def _fit_transform_core(self, X_flat):
        self._fit_params(X_flat)
        return self._transform_core(X_flat)


class StandardScaler(BaseScaler):
    """Standardizes features by removing the mean and scaling to unit variance."""

    def __init__(self, per='feature'):
        self.per = per

    def _fit_params(self, V):
        self.mean_ = jnp.nanmean(V, axis=0)
        self.std_ = jnp.nanstd(V, axis=0)

    def _transform_core(self, X_flat):
        return (X_flat - self.mean_) / (self.std_ + 1e-8)

    def _inverse_transform_core(self, X_flat):
        return (X_flat * (self.std_ + 1e-8)) + self.mean_


class MinMaxScaler(BaseScaler):
    """Scales features to a given range, default (0, 1). Great for CNNs."""

    def __init__(self, feature_range=(0, 1), per='feature'):
        self.feature_range = feature_range
        self.per = per

    def _fit_params(self, V):
        self.data_min_ = jnp.nanmin(V, axis=0)
        self.data_max_ = jnp.nanmax(V, axis=0)
        rng = self.data_max_ - self.data_min_
        self.data_range_ = jnp.where(rng == 0, 1.0, rng)

    def _transform_core(self, X_flat):
        X_std = (X_flat - self.data_min_) / self.data_range_
        min_val, max_val = self.feature_range
        return X_std * (max_val - min_val) + min_val

    def _inverse_transform_core(self, X_flat):
        min_val, max_val = self.feature_range
        X_std = (X_flat - min_val) / (max_val - min_val)
        return (X_std * self.data_range_) + self.data_min_


class PercentileScaler(BaseScaler):
    """Scales using percentiles. Robust to extreme outliers like heavy precipitation."""

    def __init__(self, lower=1.0, upper=99.0, per='feature'):
        self.lower = lower
        self.upper = upper
        self.per = per

    def _fit_params(self, V):
        self.p_low_ = jnp.nanpercentile(V, self.lower, axis=0)
        self.p_high_ = jnp.nanpercentile(V, self.upper, axis=0)
        rng = self.p_high_ - self.p_low_
        self.data_range_ = jnp.where(rng == 0, 1.0, rng)

    def _transform_core(self, X_flat):
        return (X_flat - self.p_low_) / self.data_range_

    def _inverse_transform_core(self, X_flat):
        return (X_flat * self.data_range_) + self.p_low_


class RobustScaler(BaseScaler):
    """
    Centre on the median and scale by the inter-quantile range (25-75% by
    default). Insensitive to outliers in both location and scale, unlike
    ``PercentileScaler`` which only makes the scale robust.
    """

    def __init__(self, quantile_range=(25.0, 75.0), per='feature'):
        self.quantile_range = quantile_range
        self.per = per

    def _fit_params(self, V):
        lo, hi = self.quantile_range
        self.center_ = jnp.nanmedian(V, axis=0)
        iqr = jnp.nanpercentile(V, hi, axis=0) - jnp.nanpercentile(V, lo, axis=0)
        self.scale_ = jnp.where(iqr == 0, 1.0, iqr)

    def _transform_core(self, X_flat):
        return (X_flat - self.center_) / self.scale_

    def _inverse_transform_core(self, X_flat):
        return X_flat * self.scale_ + self.center_


_SCALERS = {
    'standard': StandardScaler,
    'minmax': MinMaxScaler,
    'percentile': PercentileScaler,
    'robust': RobustScaler,
}


def make_scaler(spec, **kwargs):
    """
    Build a fresh, unfitted scaler from a name, an instance or None.

    'standard' | 'minmax' | 'percentile' | 'robust' (keyword arguments such as
    ``per='channel'`` are passed on), an existing scaler (deep-copied, so the
    original is never fitted as a side effect), or None / 'none' for no scaling.
    Used by the ``experiment`` module so that ablations and tuning can switch
    the standardization by name.
    """
    import copy
    if spec is None or (isinstance(spec, str) and spec.lower() == 'none'):
        return None
    if isinstance(spec, str):
        key = spec.lower()
        if key not in _SCALERS:
            raise ValueError(f"Unknown scaler {spec!r}; choose from {sorted(_SCALERS)} or None.")
        return _SCALERS[key](**kwargs)
    if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
        return make_scaler(spec[0], **spec[1])
    return copy.deepcopy(spec)


# ---------------------------------------------------------------------------
# Lagged embedding (shared by Extended EOF / MSSA and the sequence models)
# ---------------------------------------------------------------------------

class LaggedEmbedder(BaseEstimator):
    """
    Slide a window of `window` consecutive states along the sample axis.

    Feeds two consumers:

    * ``ExtendedEOF`` / MSSA, with ``flatten=True`` -> (n_windows, window*features)
    * ConvLSTM-style sequence models, with ``flatten=False``
      -> (n_windows, window, *spatial)

    ``unembed`` inverts the operation by diagonal averaging -- the standard SSA
    reconstruction -- so a filtered or forecast set of windows collapses back
    onto a single time series.
    """

    def __init__(self, window, stride=1, flatten=False):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.stride = stride
        self.flatten = flatten
        self.n_samples_ = None
        self.feature_shape_ = None

    @staticmethod
    @partial(jax.jit, static_argnames=['window', 'stride'])
    def _gather(X, window, stride):
        n_windows = (X.shape[0] - window) // stride + 1
        starts = jnp.arange(n_windows) * stride
        idx = starts[:, None] + jnp.arange(window)[None, :]
        return X[idx]

    def transform(self, X):
        X = jnp.asarray(X)
        if X.shape[0] < self.window:
            raise ValueError(
                f"Need at least {self.window} samples, got {X.shape[0]}.")
        self.n_samples_ = X.shape[0]
        self.feature_shape_ = X.shape[1:]
        out = self._gather(X, self.window, self.stride)   # (n_win, window, *feat)
        if self.flatten:
            out = out.reshape(out.shape[0], -1)
        return out

    def fit_transform(self, X):
        return self.transform(X)

    def unembed(self, X_embedded, n_samples=None):
        """Diagonal-average overlapping windows back to (n_samples, *feature_shape)."""
        X_embedded = jnp.asarray(X_embedded)
        if self.flatten:
            X_embedded = X_embedded.reshape(
                X_embedded.shape[0], self.window, *self.feature_shape_)

        n_windows = X_embedded.shape[0]
        n_samples = n_samples or self.n_samples_
        if n_samples is None:
            n_samples = (n_windows - 1) * self.stride + self.window

        starts = jnp.arange(n_windows) * self.stride
        idx = (starts[:, None] + jnp.arange(self.window)[None, :]).reshape(-1)
        flat = X_embedded.reshape(-1, *X_embedded.shape[2:])

        acc = jnp.zeros((n_samples, *flat.shape[1:]), dtype=flat.dtype)
        acc = acc.at[idx].add(flat)
        counts = jnp.zeros((n_samples,), dtype=flat.dtype).at[idx].add(1.0)
        counts = jnp.where(counts == 0, 1.0, counts)
        return acc / counts.reshape(-1, *([1] * (flat.ndim - 1)))
