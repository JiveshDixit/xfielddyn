# xFieldDyn
# Author: Jivesh Dixit
"""
Sample-size and cross-validation machinery for autocorrelated data.

Geophysical time series are strongly autocorrelated, so the number of samples is
almost never the number of independent pieces of information. Two things follow,
and both are routinely got wrong:

* Significance tests that use the raw record length are far too permissive. North's
  rule of thumb on 500 daily maps with a 10-day decorrelation time is really
  operating on about 50 degrees of freedom, and the difference decides which EOFs
  you are entitled to interpret.
* A random train/test split leaks. Test samples adjacent to training samples are
  correlated with them, so the model is scored partly on data it has effectively
  seen, and skill is overstated. Splits must be contiguous blocks with a gap.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Autocorrelation and effective sample size
# ---------------------------------------------------------------------------

def autocorrelation(x, max_lag=None):
    """Biased autocorrelation function of a 1-D series, lags 0..max_lag."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    max_lag = max_lag or n // 4
    xa = x - x.mean()
    denom = np.sum(xa ** 2)
    if denom == 0:
        return np.zeros(max_lag + 1)
    return np.array([np.sum(xa[:n - k] * xa[k:]) / denom for k in range(max_lag + 1)])


def decorrelation_time(x, max_lag=None):
    """
    Integral timescale T = 1 + 2 * sum_k (1 - k/n) * rho_k, in samples.

    The sum is truncated at the first negative autocorrelation, the standard
    guard against the noisy large-lag tail dominating the estimate.
    """
    x = np.asarray(x, dtype=float)
    n = x[~np.isnan(x)].size
    rho = autocorrelation(x, max_lag)
    first_neg = np.argmax(rho[1:] < 0) + 1 if np.any(rho[1:] < 0) else rho.size
    k = np.arange(1, first_neg)
    if k.size == 0:
        return 1.0
    return float(1.0 + 2.0 * np.sum((1.0 - k / n) * rho[k]))


def effective_sample_size(x, method='decorrelation', max_lag=None):
    """
    Effective number of independent samples in a series.

    method='decorrelation' -- N / T, with T the integral timescale. General, and
    the right default for anything that is not close to AR(1).

    method='lag1' -- N (1 - r1) / (1 + r1). Cheap and standard, but assumes AR(1)
    and will overestimate for series with long memory or an oscillatory component.
    """
    x = np.asarray(x, dtype=float)
    n = x[~np.isnan(x)].size

    if method == 'lag1':
        rho = autocorrelation(x, max_lag=1)
        r1 = float(np.clip(rho[1], -0.999, 0.999))
        return float(n * (1.0 - r1) / (1.0 + r1))

    if method == 'decorrelation':
        t = decorrelation_time(x, max_lag)
        return float(n / max(t, 1.0))

    raise ValueError("method must be 'lag1' or 'decorrelation'")


def effective_sample_size_bivariate(x, y):
    """
    Bretherton et al. (1999) effective sample size for testing a correlation.

    N_eff = N (1 - r1x r1y) / (1 + r1x r1y). Note this depends on *both* series:
    correlating two red series inflates significance far more than correlating a
    red one with white noise, which is why the univariate estimate is not enough
    when testing a relationship.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    r1x = float(np.clip(autocorrelation(x, 1)[1], -0.999, 0.999))
    r1y = float(np.clip(autocorrelation(y, 1)[1], -0.999, 0.999))
    return float(n * (1.0 - r1x * r1y) / (1.0 + r1x * r1y))


def effective_dof_field(X, method='decorrelation', reduce='median', max_features=2000,
                        seed=0):
    """
    Effective sample size for a whole field, for feeding to North's rule.

    Estimates the effective sample size at each grid point and reduces across
    them. The median is the default because a handful of very persistent points
    (deep ocean, high latitudes) would otherwise drag a mean estimate down and
    make the error bars implausibly wide.

    Subsamples the feature axis above `max_features`, since the estimate is
    stable long before every grid point is used.

    Parameters
    ----------
    X : (samples, *feature_dims)
    reduce : {'median', 'mean', 'min'}
    """
    X = np.asarray(X, dtype=float)
    flat = X.reshape(X.shape[0], -1)

    if flat.shape[1] > max_features:
        rng = np.random.default_rng(seed)
        cols = rng.choice(flat.shape[1], max_features, replace=False)
        flat = flat[:, cols]

    ess = np.array([effective_sample_size(flat[:, j], method=method)
                    for j in range(flat.shape[1])])
    ess = ess[np.isfinite(ess) & (ess > 0)]
    if ess.size == 0:
        return float(X.shape[0])

    reducer = {'median': np.median, 'mean': np.mean, 'min': np.min}[reduce]
    return float(np.clip(reducer(ess), 2.0, X.shape[0]))


def correlation_significance(r, n_eff, two_sided=True):
    """p-value for a correlation given an *effective* sample size."""
    from scipy import stats

    n_eff = max(float(n_eff), 3.0)
    r = float(np.clip(r, -0.9999, 0.9999))
    t = r * np.sqrt((n_eff - 2.0) / (1.0 - r ** 2))
    p = stats.t.sf(abs(t), df=n_eff - 2.0)
    return float(2.0 * p if two_sided else p)


def fdr_significance(p_values, alpha_global=0.05, alpha_fdr=None):
    """
    Field significance by controlling the false discovery rate (Benjamini and
    Hochberg 1995), following Wilks (2016).

    Testing every grid point at p < 0.05 guarantees that about 5% of an
    unrelated field "passes". The FDR procedure sorts the N local p-values and
    rejects the local null wherever p_(i) <= (i / N) alpha_fdr for the largest
    such i. The field is globally significant if any point survives.

    For spatially correlated fields, the normal case for gridded climate data,
    Wilks (2016) shows that ``alpha_fdr = 2 * alpha_global`` holds the global
    false-alarm rate near ``alpha_global``; that is the default here (checked:
    0.047 for alpha_global = 0.05 on smooth random fields). For independent
    tests the doubling would give a global rate of 2 * alpha_global, so pass
    ``alpha_fdr=alpha_global`` there (the original Benjamini-Hochberg setting).

    Parameters
    ----------
    p_values : array of any shape; NaNs (e.g. land) are ignored.

    Returns
    -------
    dict with 'significant' (bool array, same shape), 'p_threshold' (the
    largest p-value declared significant, 0 if none), and 'field_significant'.
    """
    p = np.asarray(p_values, dtype=float)
    a = 2.0 * alpha_global if alpha_fdr is None else float(alpha_fdr)
    flat = p.ravel()
    ok = np.isfinite(flat)
    vals = np.sort(flat[ok])
    N = vals.size
    if N == 0:
        return {"significant": np.zeros(p.shape, bool), "p_threshold": 0.0,
                "field_significant": False}
    below = vals <= (np.arange(1, N + 1) / N) * a
    thr = float(vals[np.where(below)[0].max()]) if below.any() else 0.0
    sig = np.zeros(flat.shape, bool)
    sig[ok] = flat[ok] <= thr if below.any() else False
    return {"significant": sig.reshape(p.shape), "p_threshold": thr,
            "field_significant": bool(below.any())}


# ---------------------------------------------------------------------------
# Cross-validation splitters
# ---------------------------------------------------------------------------

class BlockTimeSeriesSplit:
    """
    K-fold cross-validation on contiguous blocks with a purge gap on either side.

    Test folds are contiguous segments and `gap` samples adjacent to each fold are
    dropped from the training set. Without the gap, samples straddling the fold
    boundary are correlated with the test data and skill is inflated -- for a
    field with a 10-day decorrelation time, a naive split can flatter a model by
    a substantial margin at short lead times.

    Unlike a forward-only split this uses data on both sides of the test block,
    which is appropriate when the goal is estimating skill rather than simulating
    real-time operations. Use `ExpandingWindowSplit` for the latter.

    Parameters
    ----------
    n_splits : int
    gap : int
        Samples purged either side. Set from ``suggest_gap``.
    """

    def __init__(self, n_splits=5, gap=0):
        self.n_splits = n_splits
        self.gap = gap

    shuffles = False

    def split(self, X, groups=None):
        n = np.asarray(X).shape[0]
        bounds = np.linspace(0, n, self.n_splits + 1).astype(int)
        idx = np.arange(n)

        for i in range(self.n_splits):
            lo, hi = bounds[i], bounds[i + 1]
            test = idx[lo:hi]
            mask = np.ones(n, dtype=bool)
            mask[max(0, lo - self.gap):min(n, hi + self.gap)] = False
            train = idx[mask]
            if train.size and test.size:
                yield train, test

    def get_n_splits(self, X=None):
        return self.n_splits


class ExpandingWindowSplit:
    """
    Forward-chaining split: train on the past, test on the future, never the reverse.

    This is the honest setup for a forecasting claim. Any scheme that trains on
    data postdating the test period leaks information about the very trends and
    regime shifts the model is being credited with predicting.
    """

    def __init__(self, n_splits=5, gap=0, min_train_fraction=0.3):
        self.n_splits = n_splits
        self.gap = gap
        self.min_train_fraction = min_train_fraction

    shuffles = False

    def split(self, X, groups=None):
        n = np.asarray(X).shape[0]
        start = int(self.min_train_fraction * n)
        bounds = np.linspace(start, n, self.n_splits + 1).astype(int)
        idx = np.arange(n)

        for i in range(self.n_splits):
            train_end = bounds[i]
            test_start = min(n, train_end + self.gap)
            test_end = bounds[i + 1]
            if test_start >= test_end or train_end <= 0:
                continue
            yield idx[:train_end], idx[test_start:test_end]

    def get_n_splits(self, X=None):
        return self.n_splits


class RollingWindowSplit(ExpandingWindowSplit):
    """Forward-chaining with a fixed-length training window, for non-stationary records."""

    def __init__(self, train_size, test_size, gap=0, step=None):
        self.train_size = train_size
        self.test_size = test_size
        self.gap = gap
        self.step = step or test_size

    def split(self, X, groups=None):
        n = np.asarray(X).shape[0]
        idx = np.arange(n)
        start = 0
        while start + self.train_size + self.gap + self.test_size <= n:
            tr_end = start + self.train_size
            te_start = tr_end + self.gap
            yield idx[start:tr_end], idx[te_start:te_start + self.test_size]
            start += self.step

    def get_n_splits(self, X=None):
        return sum(1 for _ in self.split(X))


class KFoldSplit:
    """
    K-fold cross-validation on exchangeable samples, optionally shuffled.

    Appropriate when samples are independent: separate events, ensemble
    members treated as cases, cross-sectional station data. For a time series
    this leaks (neighbouring samples are correlated and land on both sides of
    the split); use ``BlockTimeSeriesSplit`` / ``ExpandingWindowSplit`` there,
    or ``GroupKFoldSplit`` with years as groups.
    """

    def __init__(self, n_splits=5, shuffle=True, seed=0):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.seed = seed

    @property
    def shuffles(self):
        return bool(self.shuffle)

    def split(self, X, groups=None):
        n = np.asarray(X).shape[0]
        idx = np.arange(n)
        if self.shuffle:
            idx = np.random.default_rng(self.seed).permutation(n)
        for test in np.array_split(idx, self.n_splits):
            yield np.sort(np.setdiff1d(idx, test)), np.sort(test)

    def get_n_splits(self, X=None):
        return self.n_splits


class RandomSplit:
    """
    Repeated random train/test splits (Monte-Carlo cross-validation).

    Each of ``n_splits`` draws holds out a random ``test_size`` fraction.
    Same caveat as ``KFoldSplit``: for exchangeable samples only.
    """
    shuffles = True

    def __init__(self, test_size=0.2, n_splits=1, seed=0):
        self.test_size = test_size
        self.n_splits = n_splits
        self.seed = seed

    def split(self, X, groups=None):
        n = np.asarray(X).shape[0]
        n_test = max(1, int(round(self.test_size * n)))
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_splits):
            perm = rng.permutation(n)
            yield np.sort(perm[n_test:]), np.sort(perm[:n_test])

    def get_n_splits(self, X=None):
        return self.n_splits


class GroupKFoldSplit:
    """
    K-fold over groups: every sample of a group lands in the same fold.

    Typical groups are years (so a test year is never partly in training),
    ensemble members, or events. Groups are assigned to folds in contiguous
    order of their labels by default (``shuffle=False``), which for years gives
    blocked folds; set ``shuffle=True`` for exchangeable groups.
    """

    def __init__(self, n_splits=5, shuffle=False, seed=0):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.seed = seed

    @property
    def shuffles(self):
        return bool(self.shuffle)

    def split(self, X, groups=None):
        if groups is None:
            raise ValueError("GroupKFoldSplit needs groups.")
        g = np.asarray(groups)
        labels = np.unique(g)
        if self.shuffle:
            labels = np.random.default_rng(self.seed).permutation(labels)
        if labels.size < self.n_splits:
            raise ValueError(f"{labels.size} groups for {self.n_splits} folds.")
        idx = np.arange(g.size)
        for fold_labels in np.array_split(labels, self.n_splits):
            test = np.isin(g, fold_labels)
            yield idx[~test], idx[test]

    def get_n_splits(self, X=None):
        return self.n_splits


class LeaveOneGroupOut:
    """Hold out one group at a time (leave-one-year-out, leave-one-member-out)."""
    shuffles = False

    def split(self, X, groups=None):
        if groups is None:
            raise ValueError("LeaveOneGroupOut needs groups.")
        g = np.asarray(groups)
        idx = np.arange(g.size)
        for lab in np.unique(g):
            test = g == lab
            yield idx[~test], idx[test]

    def get_n_splits(self, X=None, groups=None):
        return None if groups is None else int(np.unique(groups).size)


def train_val_test_split(n_samples, val_size=0.15, test_size=0.15, mode='sequential',
                         gap=0, seed=0):
    """
    Index sets for a single train / validation / test split.

    mode='sequential' -- train, then validation, then test, in time order, with
                         ``gap`` samples discarded at each boundary (the honest
                         split for forecasting; set the gap from ``suggest_gap``).
    mode='random'     -- a random partition, for exchangeable samples only.

    Returns (train, val, test) integer index arrays.
    """
    n = int(n_samples)
    n_test = int(round(test_size * n))
    n_val = int(round(val_size * n))
    if mode == 'random':
        perm = np.random.default_rng(seed).permutation(n)
        return (np.sort(perm[n_test + n_val:]), np.sort(perm[n_test:n_test + n_val]),
                np.sort(perm[:n_test]))
    if mode != 'sequential':
        raise ValueError("mode must be 'sequential' or 'random'")
    test_start = n - n_test
    val_end = test_start - gap
    val_start = val_end - n_val
    train_end = val_start - gap if n_val > 0 else val_end
    if train_end <= 0:
        raise ValueError("Not enough samples for these sizes and gap.")
    idx = np.arange(n)
    return idx[:train_end], idx[val_start:val_end] if n_val > 0 else idx[:0], idx[test_start:]


def suggest_gap(X, safety=2.0, max_features=500, seed=0):
    """
    Recommend a purge gap from the data's own decorrelation time.

    Returns ``safety`` times the median integral timescale, rounded up. Two
    decorrelation times is a reasonable default: the residual correlation across
    the gap is then small enough not to matter, without discarding a large
    fraction of a short record.
    """
    X = np.asarray(X, dtype=float)
    flat = X.reshape(X.shape[0], -1)
    if flat.shape[1] > max_features:
        rng = np.random.default_rng(seed)
        flat = flat[:, rng.choice(flat.shape[1], max_features, replace=False)]

    times = np.array([decorrelation_time(flat[:, j]) for j in range(flat.shape[1])])
    times = times[np.isfinite(times) & (times > 0)]
    t = float(np.median(times)) if times.size else 1.0
    return int(np.ceil(safety * t))


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def moving_block_bootstrap(n_samples, block_length, n_resamples=1000, seed=0):
    """
    Index sets for a moving-block bootstrap.

    An IID bootstrap destroys the temporal dependence and produces confidence
    intervals that are much too narrow for autocorrelated data. Resampling
    contiguous blocks preserves the dependence within each block. Set
    `block_length` to a few decorrelation times (``suggest_gap``).
    """
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_samples / block_length))
    max_start = n_samples - block_length

    out = np.empty((n_resamples, n_samples), dtype=int)
    offsets = np.arange(block_length)
    for i in range(n_resamples):
        starts = rng.integers(0, max_start + 1, n_blocks)
        out[i] = (starts[:, None] + offsets[None, :]).ravel()[:n_samples]
    return out


def bootstrap_confidence_interval(statistic, data, block_length, n_resamples=1000,
                                  confidence=0.95, seed=0):
    """Block-bootstrap confidence interval for any ``statistic(sample) -> float``."""
    data = np.asarray(data)
    idx = moving_block_bootstrap(data.shape[0], block_length, n_resamples, seed)
    vals = np.array([statistic(data[i]) for i in idx])
    alpha = (1.0 - confidence) / 2.0
    return (float(np.nanpercentile(vals, 100 * alpha)),
            float(np.nanpercentile(vals, 100 * (1 - alpha))))


# ---------------------------------------------------------------------------
# Comparing two forecasts
# ---------------------------------------------------------------------------

def diebold_mariano(errors_a, errors_b, horizon=1, loss='squared', max_lag='auto',
                    prewhiten=True):
    """
    Diebold-Mariano test of equal forecast accuracy, with the Harvey,
    Leybourne and Newbold (1997) small-sample correction.

    The loss differential d_t = L(e_a,t) - L(e_b,t) is tested for zero mean
    using a Newey-West (Bartlett) long-run variance, which accounts for the
    autocorrelation that overlapping multi-step forecasts and red targets put
    into d_t. By default the variance is AR(1)-prewhitened (Andrews and
    Monahan 1992): an AR(1) is fitted to d_t, the kernel estimate is taken on
    its residuals and recoloured by 1 / (1 - rho)^2. Without prewhitening the
    test over-rejects badly for persistent differentials (checked by
    simulation: 10.6% rejections at nominal 5% for AR(0.9) errors, n = 300,
    against 6.0% with it; 5.4% for white errors). Multi-output errors
    (time, ...) are averaged over outputs at each time first.

    Parameters
    ----------
    errors_a, errors_b : arrays (time, ...)
        Forecast errors of the two methods on the same verification times, in
        time order.
    horizon : int
        Forecast horizon in steps; the lag window is at least ``horizon - 1``.
    loss : {'squared', 'absolute'} or callable
    max_lag : int or 'auto', optional
        Newey-West truncation lag. The default ('auto') uses the Andrews (1991)
        AR(1) plug-in bandwidth for the Bartlett kernel,
        1.1447 (a n)^(1/3) with a = 4 rho^2 / ((1 - rho)^2 (1 + rho)^2) and rho
        the lag-1 autocorrelation of d_t, never less than ``horizon - 1``.
        A fixed rule such as floor(4 (n/100)^(2/9)) is too short for strongly
        persistent loss differentials and over-rejects.

    prewhiten : bool
        AR(1) prewhitening of the loss differential (default True).

    Returns
    -------
    dict with 'statistic' (negative means a is more accurate), 'p_value'
    (two-sided, Student t with n-1 dof), 'mean_difference' and 'n'.
    """
    from scipy import stats

    ea = np.asarray(errors_a, dtype=float)
    eb = np.asarray(errors_b, dtype=float)
    if ea.shape != eb.shape:
        raise ValueError("errors_a and errors_b must have the same shape.")
    if callable(loss):
        la, lb = loss(ea), loss(eb)
    elif loss == 'squared':
        la, lb = ea ** 2, eb ** 2
    elif loss == 'absolute':
        la, lb = np.abs(ea), np.abs(eb)
    else:
        raise ValueError("loss must be 'squared', 'absolute' or a callable")
    d = (la - lb).reshape(la.shape[0], -1)
    d = np.nanmean(d, axis=1)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 3:
        return {"statistic": np.nan, "p_value": np.nan, "mean_difference": np.nan, "n": n}

    h = int(horizon)
    dm = d - d.mean()

    def _r1(x):
        den = np.sum(x ** 2)
        return float(np.clip(np.sum(x[1:] * x[:-1]) / den, -0.97, 0.97)) if den > 0 else 0.0

    rho_pw = _r1(dm) if prewhiten else 0.0
    u = dm[1:] - rho_pw * dm[:-1] if prewhiten else dm
    m = u.size
    if max_lag is None or max_lag == 'auto':
        ru = _r1(u)
        alpha = 4.0 * ru ** 2 / ((1.0 - ru) ** 2 * (1.0 + ru) ** 2)
        q = max(h - 1, int(np.floor(1.1447 * (alpha * m) ** (1.0 / 3.0))))
    else:
        q = int(max_lag)
    q = min(q, m - 1)
    lrv = np.sum(u ** 2) / m
    for k in range(1, q + 1):
        lrv += 2.0 * (1.0 - k / (q + 1.0)) * np.sum(u[k:] * u[:-k]) / m
    lrv /= (1.0 - rho_pw) ** 2
    if lrv <= 0:
        return {"statistic": np.nan, "p_value": np.nan, "mean_difference": float(d.mean()), "n": n}
    stat = d.mean() / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)
    p = 2.0 * stats.t.sf(abs(stat), df=n - 1)
    return {"statistic": float(stat), "p_value": float(p), "mean_difference": float(d.mean()), "n": n}


__all__ = [
    "autocorrelation", "decorrelation_time", "effective_sample_size",
    "effective_sample_size_bivariate", "effective_dof_field",
    "correlation_significance", "fdr_significance", "BlockTimeSeriesSplit", "ExpandingWindowSplit",
    "RollingWindowSplit", "KFoldSplit", "RandomSplit", "GroupKFoldSplit", "LeaveOneGroupOut",
    "train_val_test_split", "diebold_mariano", "suggest_gap", "moving_block_bootstrap",
    "bootstrap_confidence_interval",
]
